# -*- coding: utf-8 -*-
"""单因子 tear sheet CLI：从既有 ``scores.parquet`` + 面板缓存**只读取值列**渲染分位表。

为什么是一个独立脚本
    ``alphaagent/factor/evaluation/tear_sheet.py`` 是纯函数（不 IO）；把它接到真实文件
    的任务交给这里。逐因子分位表此前在本项目根本不存在，导致「这个因子赚的是什么钱、
    在哪些票上有效」无法判读。

口径与纪律
    · **绝不调用面板加载器**（``load_panel_from_cne`` / ``load_panel`` 一律不碰）：
      ``--panel-cache`` 直接 ``pd.read_parquet`` **只读指定列**（``close``，如存在则加
      ``tot_cap`` / ``industry_sw_l1``）。缓存文件不存在 ⇒ 打印原因、**退出码 2**，
      绝不回落到全量加载（那会触发十几分钟的重建并把内存打满）。
    · 前向收益在**本脚本**里算：``close`` pivot → ``shift(-label_days)/close - 1``。
      这是**重叠**标签——相邻交易日共享 ``label_days`` 天的未来窗口，所以显著性必须用
      HAC（``ic_significance`` 的 ``z``，``lags=label_days-1``），``n_eff_overlap =
      n_days / label_days`` 只是重叠上界读数。边界自然为 NaN（不会补 0）。
    · 比率一律「数值或 ``None``」：没测到就印 ``—``，**不印 0**（仓库 §70.220 / §70.242）。
    · 所有 print 走 ``io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')``，
      否则中文在 GBK 控制台直接崩。

用法
    .venv\\Scripts\\python.exe scripts\\factor_tear_sheet.py ^
        --scores artifacts\\...\\scores.parquet --panel-cache testtmp\\panel_small.parquet ^
        --start 2024-07-01 --end 2024-12-31 --label-days 5 --quantiles 5 --out testtmp\\ts.json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaagent.factor.evaluation.tear_sheet import (  # noqa: E402
    CAP_COLS,
    INDUSTRY_COL,
    factor_tear_sheet,
)

_SCORE_DATE_COLS = ("date", "trade_date", "dt")
_SCORE_CODE_COLS = ("code", "ts_code", "instrument", "symbol")
_SCORE_VALUE_COLS = ("score", "factor", "value", "pred")
_PANEL_DATE_COLS = ("trade_date", "date", "dt")
_PANEL_CODE_COLS = ("ts_code", "instrument", "code", "symbol")


def _pick(columns, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in columns:
            return c
    return None


def _code6(s: pd.Series) -> pd.Series:
    """统一成 6 位数字代码：``000001.SZ`` / ``1`` / ``1.0`` 都归一成 ``000001``。"""
    t = s.astype(str).str.strip()
    t = t.str.split(".").str[0]
    return t.str.zfill(6)


def _fmt(v, digits: int = 4, signed: bool = True) -> str:
    """数值 → 字符串；``None`` / NaN → 「—」（**不印 0**，见 §70.220）。"""
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _panel_columns(path: Path) -> list[str]:
    """只读 parquet 的 schema（不加载数据），用于挑选需要的列。"""
    try:
        import pyarrow.parquet as pq

        return list(pq.read_schema(path).names)
    except Exception:  # noqa: BLE001 - 退回「先读第一行探列」
        return list(pd.read_parquet(path).head(1).columns)


def _build_frame(
    scores_path: Path,
    panel_path: Path,
    *,
    label_days: int,
    start: str | None,
    end: str | None,
    date_col: str = "date",
    code_col: str = "code",
) -> tuple[pd.DataFrame, dict]:
    """读分数 + 只读面板列，算出前向收益并拼成长表。"""
    sc = pd.read_parquet(scores_path)
    s_date = date_col if date_col in sc.columns else _pick(sc.columns, _SCORE_DATE_COLS)
    s_code = code_col if code_col in sc.columns else _pick(sc.columns, _SCORE_CODE_COLS)
    s_val = _pick(sc.columns, _SCORE_VALUE_COLS)
    if s_date is None or s_code is None or s_val is None:
        raise SystemExit(
            f"scores 缺列：需要日期/代码/分数列（现有 {list(sc.columns)}）"
        )
    sc = sc.loc[:, [s_date, s_code, s_val]].rename(
        columns={s_date: "date", s_code: "code", s_val: "factor"}
    )
    sc["code"] = _code6(sc["code"])
    sc["date"] = pd.to_datetime(sc["date"])
    sc["factor"] = pd.to_numeric(sc["factor"], errors="coerce")

    cols = _panel_columns(panel_path)
    p_date = _pick(cols, _PANEL_DATE_COLS)
    p_code = _pick(cols, _PANEL_CODE_COLS)
    if p_date is None or p_code is None or "close" not in cols:
        raise SystemExit(f"面板缓存缺必需列（需日期/代码/close，现有 {cols[:20]}…）")
    wanted = [p_date, p_code, "close"]
    extra: list[str] = []
    for c in (INDUSTRY_COL, *CAP_COLS):
        if c in cols and c not in wanted:
            wanted.append(c)
            extra.append(c)
    panel = pd.read_parquet(panel_path, columns=wanted)
    panel = panel.rename(columns={p_date: "date", p_code: "code"})
    panel["code"] = _code6(panel["code"])
    panel["date"] = pd.to_datetime(panel["date"])

    close = panel.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0)
    # 重叠标签：第 t 日的收益 = t+label_days / t - 1（边界天然 NaN，不补 0）
    fwd = close.shift(-int(label_days)) / close - 1.0
    fwd_long = fwd.stack().rename("fwd_ret").reset_index()
    fwd_long.columns = ["date", "code", "fwd_ret"]  # 两列索引 + 一列值，名字随 pandas 版本变

    df = sc.merge(fwd_long, on=["date", "code"], how="inner")
    if extra:
        expo = panel.loc[:, ["date", "code", *extra]].drop_duplicates(subset=["date", "code"])
        df = df.merge(expo, on=["date", "code"], how="left")

    if start:
        df = df.loc[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df.loc[df["date"] <= pd.Timestamp(end)]

    info = {
        "scores": str(scores_path),
        "panel_cache": str(panel_path),
        "panel_columns_read": wanted,
        "score_rows": int(len(sc)),
        "panel_rows_read": int(len(panel)),
        "merged_rows": int(len(df)),
        "label_days": int(label_days),
        "start": start,
        "end": end,
    }
    return df.reset_index(drop=True), info


def _print_report(res: dict, info: dict, out: io.TextIOWrapper) -> None:
    p = lambda s="": out.write(str(s) + "\n")  # noqa: E731
    meta = res["meta"]
    p("=" * 74)
    p("单因子 tear sheet（分位 × 前向收益；只读，不做中性化、不做回测）")
    p("=" * 74)
    p(f"分数文件     : {info['scores']}")
    p(f"面板缓存     : {info['panel_cache']}")
    p(f"读取面板列   : {', '.join(info['panel_columns_read'])}")
    p(
        f"窗口         : {info['start'] or '（不限）'} ~ {info['end'] or '（不限）'} | "
        f"label_days={meta['label_days']} | quantiles={meta['quantiles']} | "
        f"min_names={meta['min_names']}"
    )
    p(
        f"样本         : 合并 {meta['n_rows']} 行，可用 {meta['rows_used']} 行 / "
        f"{meta['n_dates']} 期；跳过 {meta['dropped_periods']} 期（{meta['dropped_rows']} 行）"
    )
    p("")

    qr = res["quantile_returns"]
    if qr:
        p("【分位前向收益】每期截面等权，t_hac = Bartlett-HAC（lags=label_days-1）")
        p(f"{'分位':<6}{'均值(每期)':>14}{'t_hac':>10}{'n_dates':>10}{'n_eff_overlap':>15}")
        for key in sorted(qr, key=lambda k: int(k)):
            b = qr[key]
            p(
                f"Q{int(key) + 1:<5}"
                f"{_fmt(b['mean'], 6):>14}"
                f"{_fmt(b['t_hac'], 3):>10}"
                f"{b['n_dates']:>10}"
                f"{_fmt(b['n_eff_overlap'], 2, False):>15}"
            )
        p(f"单调性（分位序号 vs 均值，Spearman）: {_fmt(res['monotonicity'], 4)}")
        p("")
    else:
        p("【分位前向收益】没有任何一期达到 min_names ⇒ 整块为空（不是 0）")
        p("")

    sp = res["spread"]
    p("【多空两端】")
    for name, label in (("top_minus_bottom", "top − bottom"), ("top_minus_middle", "top − middle")):
        b = sp[name]
        p(
            f"  {label:<16} 均值 {_fmt(b['mean'], 6):>11}  t_hac {_fmt(b['t_hac'], 3):>8}  "
            f"n_dates {b['n_dates']:>5}  n_eff_overlap {_fmt(b['n_eff_overlap'], 2, False):>7}"
        )
    p("")

    ic = res["ic"]
    p("【逐日截面 Spearman IC】")
    p(
        f"  ic_mean {_fmt(ic['ic_mean'], 5)}  ic_ir {_fmt(ic['ic_ir'], 4)}  "
        f"z(HAC) {_fmt(ic['z'], 3)}  z_iid {_fmt(ic['z_iid'], 3)}  "
        f"n_days {ic['n_days']}  n_eff_overlap {_fmt(ic['n_eff_overlap'], 1, False)}  "
        f"lag1自相关 {_fmt(ic['autocorr_lag1'], 3)}"
    )
    p("  注：z 只是分辨率指标，不是显著性裁决；z_iid 只用于对账。")
    p("")

    tv = res["turnover"]
    p("【换手代理（成分重叠，不是成交额换手）】")
    p(
        f"  相邻期同分位成分重叠均值 {_fmt(tv['membership_overlap_mean'], 4, False)}"
        f"（{tv['membership_overlap_n']} 个分位对）  "
        f"因子截面排名 lag-1 秩相关 {_fmt(tv['rank_autocorr_lag1_mean'], 4)}"
        f"（{tv['rank_autocorr_n']} 个日期对）"
    )
    p("")

    ex = res["exposure"]
    if ex is None:
        p(f"【暴露画像】缺失列不产出（exposure_missing={res['exposure_missing']}）——不给半张画像")
    else:
        p(f"【暴露画像】行业列 {ex['industry_column']} / 市值列 {ex['cap_column']}（只描述，不中性化）")
        for key in sorted(ex["by_quantile"], key=lambda k: int(k)):
            b = ex["by_quantile"][key]
            top = " / ".join(
                f"{t['industry']}:{_fmt(t['share'], 3, False)}" for t in b["industry_top3"]
            ) or "—"
            p(
                f"  Q{int(key) + 1:<3} 行业前3 {top:<48} "
                f"log市值 均值 {_fmt(b['log_cap_mean'], 2, False)} 中位 {_fmt(b['log_cap_median'], 2, False)}"
            )
    p("")
    p(f"口径：{meta['horizon_note']}")
    p(f"       {meta['t_hac_note']}")


def main(argv: list[str] | None = None) -> int:
    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    ap = argparse.ArgumentParser(description="单因子 tear sheet（只读，不加载面板）")
    ap.add_argument("--scores", required=True, help="scores.parquet（date, code, score）")
    ap.add_argument("--panel-cache", required=True, help="面板缓存 parquet（只读 close 等列）")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--label-days", type=int, default=5)
    ap.add_argument("--quantiles", type=int, default=5)
    ap.add_argument("--min-names", type=int, default=20)
    ap.add_argument("--out", default=str(Path("testtmp") / "tear_sheet.json"))
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--code-col", default="code")
    args = ap.parse_args(argv)

    panel_path = Path(args.panel_cache)
    if not panel_path.exists():
        out.write(f"[错误] 面板缓存不存在：{panel_path}\n")
        out.write("[退出 2] 不回落到全量加载（那会触发面板重建，十几分钟 + 峰值十几 GB）\n")
        out.flush()
        return 2
    scores_path = Path(args.scores)
    if not scores_path.exists():
        out.write(f"[错误] 分数文件不存在：{scores_path}\n")
        out.write("[退出 2] 没有分数就没有截面排序，不猜、不用别处的分数顶替\n")
        out.flush()
        return 2
    if int(args.label_days) < 1:
        out.write("[错误] --label-days 至少为 1\n")
        out.flush()
        return 2
    if int(args.quantiles) < 2:
        out.write("[错误] --quantiles 至少为 2\n")
        out.flush()
        return 2

    try:
        df, info = _build_frame(
            scores_path,
            panel_path,
            label_days=int(args.label_days),
            start=args.start,
            end=args.end,
            date_col=str(args.date_col),
            code_col=str(args.code_col),
        )
    except SystemExit as e:  # 结构性缺列 ⇒ 退出 2（不回退、不猜）
        out.write(f"[错误] {e}\n")
        out.flush()
        return 2

    res = factor_tear_sheet(
        df,
        date_col="date",
        code_col="code",
        factor_col="factor",
        ret_col="fwd_ret",
        quantiles=int(args.quantiles),
        label_days=int(args.label_days),
        min_names=int(args.min_names),
    )
    res["source"] = info

    _print_report(res, info, out)
    out.write("\n")
    out.write(f"label_days 口径：前向收益 = close.shift(-{int(args.label_days)}) / close - 1（重叠标签）\n")
    out.flush()

    out_path = Path(args.out)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    out.write(f"JSON 已写入：{out_path}\n")
    out.flush()
    # TextIOWrapper 析构会关掉底层 stdout.buffer，显式 detach 避免解释器退出时报错
    out.detach()
    return 0


if __name__ == "__main__":
    sys.exit(main())
