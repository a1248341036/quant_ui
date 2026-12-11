"""ML 组合推理通道：加载 ``served_model.joblib`` → 新数据打分 → pred 通道。

这是「训练/推理分离」的推理侧：**不拟合、不评估**，只做
物化 → 截面变换 → 模型预测 → 频段融合 → 分数平滑。每日收盘后跑一次即可
（建议 17:00 计划任务），产出最新的 ``data/stock/pred_demo.parquet``，
供回测页 / 模拟盘 / ML 运营页消费。

用法：

  # 日常：用最新 served model 增量补分（只算最新交易日，追加到 pred）
  python scripts/predict_ml_composite.py --model latest --append

  # 补一段历史 / 指定模型
  python scripts/predict_ml_composite.py \\
      --model artifacts/alphaagent/stacking/<run>/served_model.joblib \\
      --start 2026-09-29 --end 2026-10-29 --append

  # 只算不写（核对分数）
  python scripts/predict_ml_composite.py --model latest --start 2026-10-20 --dry-run

纪律：本脚本不碰训练/盲测——模型权重与融合权重全部来自 served model，
同模型同数据 → 同分数（幂等）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # Windows 控制台/重定向下保证中文不乱码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from alphaagent.factor.stacking.serve import (  # noqa: E402
    load_served_model,
    predict_served,
    resolve_latest_served_model,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ML 组合推理通道（加载 served model 出分）")
    ap.add_argument("--model", default="latest",
                    help="served_model.joblib 路径，或 latest=自动取最新（按 mtime）")
    ap.add_argument("--stacking-root", default=None,
                    help="stacking 产物目录（默认 artifacts/alphaagent/stacking）")
    ap.add_argument("--start", default=None,
                    help="推理起始日（默认=end，即只算最新一天；补历史时显式给）")
    ap.add_argument("--end", default=None,
                    help="推理截止日（默认取数据源最新交易日，受 TEST_END_CAP 约束）")
    ap.add_argument("--warmup-days", type=int, default=400,
                    help="面板起点提前量（因子窗口+平滑窗口预热，默认 400 与训练一致）")
    ap.add_argument("--out", default=None,
                    help="pred 输出路径（默认按 --channel 解析：demo→data/stock/pred_demo.parquet，"
                         "其它→data/stock/pred_<channel>.parquet）")
    ap.add_argument("--channel", default=None,
                    help="pred 通道名（不传=环境变量 QUANT_PRED_CHANNEL，再回落 demo）。"
                         "多通道互不覆盖：训练/实验可用独立通道，生产仍走 demo")
    ap.add_argument("--append", action="store_true",
                    help="与现有 pred 合并（同 date+code 以本次为准）；不加则整体覆盖")
    ap.add_argument("--low-price-floor", type=float, default=None,
                    help="低价池掩码：当日 close 高于该值的置 NaN（0=关闭）。"
                         "默认取 core.trading_config.GATE_PRICE_CEILING（当前 10），"
                         "该常量同时是回测页/交付门禁的同一口径（缺陷 HS，docs §70.143）")
    ap.add_argument("--keep-st", action="store_true",
                    help="保留 ST 股（默认剔除：处于风险警示板的 (date,code) 分数置 NaN）")
    ap.add_argument("--board", default=None,
                    help="可买板块集合（默认取 core.trading_config.GATE_BOARD，即交付门禁/"
                         "回测页同一口径；all=全板池不过滤，复现 2026-12-09 之前的 pred）")
    ap.add_argument("--dry-run", action="store_true", help="只算不写")
    ap.add_argument("--json", action="store_true", help="末尾打印一行 JSON 摘要（供计划任务/监控消费）")
    return ap.parse_args(argv)


def _resolve_model_path(args: argparse.Namespace) -> Path:
    if str(args.model).strip().lower() != "latest":
        return Path(args.model)
    root = Path(args.stacking_root) if args.stacking_root else (
        ROOT / "artifacts" / "alphaagent" / "stacking")
    return resolve_latest_served_model(root)


def _resolve_end(end_arg: str | None) -> pd.Timestamp:
    from alphaagent.factor.window_config import resolve_test_end

    if end_arg:
        return pd.Timestamp(end_arg)
    try:
        return pd.Timestamp(resolve_test_end())
    except Exception:  # noqa: BLE001 — 数据源不可用时退回今天（panel 加载会再收敛）
        return pd.Timestamp(datetime.now().date())


def _apply_low_price_floor(frame: pd.DataFrame, panel: pd.DataFrame,
                           floor: float) -> tuple[pd.DataFrame, int]:
    """低价池掩码：当日 close > floor 的分数置 NaN（与 11-08 pred 口径一致）。"""
    if floor is None or float(floor) <= 0 or frame.empty:
        return frame, 0
    close = panel.reset_index()[["datetime", "instrument", "close"]].copy()
    close.columns = ["date", "instrument", "close"]
    close["date"] = pd.to_datetime(close["date"])
    import re

    def _norm(v: object) -> str:
        m = re.search(r"(\d{6})", str(v))
        return (m.group(1) if m else str(v)).zfill(6)

    close["code"] = [_norm(v) for v in close["instrument"]]
    merged = frame.merge(close[["date", "code", "close"]], on=["date", "code"], how="left")
    blocked = merged["close"] > float(floor)
    merged.loc[blocked, "score"] = np.nan
    out = merged.drop(columns=["close"]).dropna(subset=["score"])
    return out.reset_index(drop=True), int(blocked.sum())


def _apply_st_mask(frame: pd.DataFrame, panel: pd.DataFrame,
                   enabled: bool) -> tuple[pd.DataFrame, int]:
    """ST 剔除：把处于风险警示板的 (date, code) 分数置 NaN。

    与因子评估层同一份真源（``alphaagent.factor.metrics.st_mask`` → CNE curated
    ``stock_st``，已与 baostock 逐日 isST 对账 precision/recall=1.0）。
    此前 ST 掩码只接入了因子评估 / submit / 群体筛，**没有接入 ML 组合的预测链**，
    导致模型选出的 Top10 全是 ST 股（2026-10 实测 9~10 只）。

    注意：``st_row_mask`` 按 panel 的 (datetime, instrument) 精确 join，instrument
    带交易所后缀（``000698.SZ``）。传 6 位 code 会一行都匹配不上（静默失效），
    所以这里用 panel 索引算掩码，再按 (date, 6 位 code) 映射回分数表。
    """
    if not enabled or frame.empty or panel is None or panel.empty:
        return frame, 0
    try:
        from alphaagent.factor.metrics.st_mask import st_row_mask
    except Exception:  # noqa: BLE001
        return frame, 0
    try:
        mask = st_row_mask(panel, asset_type="stock")
    except Exception:  # noqa: BLE001
        return frame, 0
    if mask is None or not bool(np.asarray(mask, dtype=bool).any()):
        return frame, 0

    import re

    idx = panel.index
    st_idx = idx[np.asarray(mask, dtype=bool)]
    if len(st_idx) == 0:
        return frame, 0
    st_keys = pd.DataFrame({
        "date": pd.to_datetime(st_idx.get_level_values("datetime")),
        "code": [(_norm_code(v)) for v in st_idx.get_level_values("instrument")],
    }).drop_duplicates()

    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["code"] = [_norm_code(v) for v in work["code"]]
    merged = work.merge(st_keys.assign(_st=True), on=["date", "code"], how="left")
    blocked = merged["_st"].eq(True).to_numpy(dtype=bool)
    merged.loc[blocked, "score"] = np.nan
    out = merged.drop(columns=["_st"]).dropna(subset=["score"]).reset_index(drop=True)
    return out, int(blocked.sum())


def _norm_code(v: object) -> str:
    import re

    m = re.search(r"(\d{6})", str(v))
    return (m.group(1) if m else str(v)).zfill(6)


def _apply_board_mask(frame: pd.DataFrame, board: str | None) -> tuple[pd.DataFrame, int, str, tuple[str, ...]]:
    """可买板块集合掩码（缺陷 HF，§70.133）：非目标板块的 (date, code) 分数整行丢弃。

    为什么必须在这里：这是**真正被模拟盘执行**的那条链路的入口。`trading_config`
    的注释声称「① 每周名单只出主板、② 实盘推分只推主板」，但 `stacking_ops_service`
    只影响展示名单，`push_pred_scores.py` 写的是**另一个**产物（`pred_demo_lowprice`）
    ——`pred_demo.parquet`（模拟盘因子通道）由本脚本产出，修前对「板块」grep 命中 **0**，
    实测最后一日 2,077 只里 435 只非主板（创业板 381 + 科创板 54 = 21%）。
    门禁（`GATE_BOARD="main"`）与模拟盘因此买的不是同一个池。

    判据复用 `core/boards`（唯一真源，缺陷 HC）：`in_boards` 收 6 位 code。
    `board=None` 取 `trading_config.GATE_BOARD`；显式 `all` 不过滤（复现旧 pred）。
    """
    from core import boards as boards_mod
    from core import trading_config

    name = str(trading_config.GATE_BOARD if board is None else board).strip().lower()
    allowed = boards_mod.resolve_boards(name)
    if frame.empty:
        return frame, 0, name, tuple(allowed)
    keep = [boards_mod.in_boards(c, allowed) for c in frame["code"]]
    kept = frame.loc[np.asarray(keep, dtype=bool)]
    return kept.reset_index(drop=True), int(len(frame) - len(kept)), name, tuple(allowed)


def _report_blend_diag(diag: dict, served, threshold: float = 0.05) -> list[str]:
    """打印「名义权重 vs 本次推理实际生效权重」的差异，返回差异超阈的腿。

    ``model_card.json`` 的 ``blend_effective_weights`` 来自最后一折训练 OOS 窗口，
    描述的不是部署对象（纪律 340）；推理面板的逐腿覆盖不同 ⇒ 两个读数会不相等，
    差多少必须看得见（缺陷 OA，§70.266）。
    """
    if not diag:
        return []
    nominal = diag.get("nominal_weights") or {}
    effective = diag.get("effective_weights") or {}
    n_days = int(diag.get("n_days") or 0)
    if n_days <= 0 or not nominal:
        return []
    off = [
        k for k in nominal
        if abs(float(effective.get(k, 0.0)) - float(nominal.get(k, 0.0))) > threshold
    ]
    print(f"  融合生效权重（本次推理 {n_days} 天）：" + "、".join(
        f"{k}={float(effective.get(k, 0.0)):.3f}（名义 {float(nominal.get(k, 0.0)):.3f}）"
        for k in served.group_keys() if k in nominal
    ))
    if off:
        print(
            "[告警] 名义权重与本次推理的生效权重不一致（|差|>{:.2f}）：{}——"
            "model_card.json 里那份来自最后一折训练 OOS 窗口，不是部署对象的读数".format(
                threshold, "、".join(off)
            ),
            file=sys.stderr,
        )
    zero_days = int(diag.get("n_days_no_leg") or 0)
    if zero_days:
        print(f"[告警] {zero_days}/{n_days} 天所有腿都没有有限分数 ⇒ 那些天无分数",
              file=sys.stderr)
    return off


def _write_pred(frame: pd.DataFrame, out_path: Path, append: bool) -> tuple[int, int]:
    """写 pred；append 时按 date+code 去重（本次为准），返回 (总行数, 新增行数)。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if append and out_path.is_file():
        old = pd.read_parquet(out_path)
        old["date"] = pd.to_datetime(old["date"])
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        before = len(old)
        merged = pd.concat([old, frame], ignore_index=True)
        merged = (merged.drop_duplicates(subset=["date", "code"], keep="last")
                  .sort_values(["date", "code"]).reset_index(drop=True))
        merged.to_parquet(out_path, index=False)
        return len(merged), len(merged) - before
    from core.store import backup_pred_if_shrinking
    backup = backup_pred_if_shrinking(out_path, frame["date"])
    if backup is not None:
        print(f"警告: 本次只预测 {pd.to_datetime(frame['date']).min().date()}~"
              f"{pd.to_datetime(frame['date']).max().date()}，会把 {out_path.name} "
              f"的覆盖区间缩短；原件已备份到 {backup.name}"
              "（要保留历史分数请加 --append）")
    frame.to_parquet(out_path, index=False)
    return len(frame), len(frame)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # 低价池上界的唯一真源是 `core.trading_config.GATE_PRICE_CEILING`（缺陷 HS，
    # docs §70.143）：这条链路过去把 10.0 写死在 argparse 里，而门禁/回测页那侧
    # 一个字都没有 ⇒ 「实盘池」与「读数池」不是同一个池。现在两边读同一个常量，
    # 显式 `--low-price-floor 0` 仍可关闭（0 是有意义的取值，不做 `or` 回落）。
    if args.low_price_floor is None:
        from core import trading_config

        args.low_price_floor = float(trading_config.GATE_PRICE_CEILING)
    started = datetime.now()

    model_path = _resolve_model_path(args)
    served = load_served_model(model_path)
    card = served.model_card()
    print(f"served model：{model_path}")
    print(f"  训练至 {served.trained_until} · {len(served.groups)} 组 · "
          f"{sum(int(g['n_features']) for g in card['groups'].values())} 特征 · "
          f"平滑 WMA-{served.smooth_window}")
    print("  融合权重：" + "、".join(
        f"{k}={served.blend_weights.get(k, 0.0):.3f}" for k in served.group_keys()))

    end = _resolve_end(args.end)
    start = pd.Timestamp(args.start) if args.start else end
    if start > end:
        print(f"[error] start={start.date()} 晚于 end={end.date()}")
        return 2
    panel_start = start - pd.Timedelta(days=max(int(args.warmup_days), 120))
    print(f"推理区间 {start.date()} ~ {end.date()}；面板起点 {panel_start.date()}（warmup {args.warmup_days} 天）")

    from alphaagent.data.adapters.cnequity import load_panel_from_cne

    print("加载 CNE panel …")
    panel = load_panel_from_cne(start=panel_start, end=end, include_fundamentals=True)
    print(f"panel: {len(panel)} 行 × {panel.shape[1]} 列")

    blend_diag: dict = {}
    frame = predict_served(
        served, panel, start=start, end=end,
        progress=lambda msg: print(" ", msg, flush=True),
        diag=blend_diag,
    )
    if frame.empty:
        print("[error] 推理结果为空（检查 panel 区间/因子物化）")
        return 3

    blend_off = _report_blend_diag(blend_diag, served)

    scored_days = frame["date"].nunique()
    n_before = len(frame)
    frame, n_blocked = _apply_low_price_floor(frame, panel, args.low_price_floor)
    frame, n_st = _apply_st_mask(frame, panel, not args.keep_st)
    frame, n_board, board_name, board_tuple = _apply_board_mask(frame, args.board)
    print(f"分数：{len(frame)} 行 / {scored_days} 个交易日 / "
          f"{frame['code'].nunique()} 只；低价池掩码剔除 {n_blocked} 行（close>{args.low_price_floor}）"
          f"；ST 剔除 {n_st} 行（{'关闭' if args.keep_st else '开启'}）"
          f"；板块 {board_name}{list(board_tuple)} 剔除 {n_board} 行（缺陷 HF）")

    if frame.empty:
        print(f"[error] 板块掩码后分数为空（board={board_name}）：检查 --board 与 code 格式")
        return 4

    written = 0
    new_rows = 0
    if args.out:
        out_path = Path(args.out)
    else:
        from core.store import pred_file as _pred_file

        out_path = _pred_file(args.channel)
    if args.dry_run:
        print("[dry-run] 不写 pred")
    else:
        written, new_rows = _write_pred(frame, out_path, append=args.append)
        print(f"已写入 {out_path}：{written} 行（本次新增 {new_rows}），"
              f"覆盖 {start.date()} ~ {frame['date'].max().date()}")
        # 部署对象的融合读数随 pred 落盘（纪律 303/340，§70.266）：
        # 「这份分数到底是哪几条腿按什么份额产出的」不能只存在于控制台里。
        diag_path = out_path.with_name(out_path.stem + "_blend_diag.json")
        diag_path.write_text(
            json.dumps(
                {
                    "model": str(model_path),
                    "pred_path": str(out_path),
                    "score_start": str(frame["date"].min().date()),
                    "score_end": str(frame["date"].max().date()),
                    "weights_off_nominal": blend_off,
                    **blend_diag,
                },
                ensure_ascii=False, indent=1,
            ),
            encoding="utf-8",
        )
        print(f"融合读数已写入 {diag_path}")

    summary = {
        "ts": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": str(model_path),
        "trained_until": served.trained_until,
        "score_start": str(frame["date"].min().date()),
        "score_end": str(frame["date"].max().date()),
        "n_days": int(scored_days),
        "rows": int(len(frame)),
        "rows_before_floor": int(n_before),
        # 缺陷 HF：口径随读数走（纪律 79）——这条 pred 到底是哪个可买集合产出的。
        "board": board_name,
        "boards": list(board_tuple),
        "rows_dropped_board": int(n_board),
        "rows_dropped_st": int(n_st),
        "written_rows": int(written),
        "new_rows": int(new_rows),
        "dry_run": bool(args.dry_run),
        "pred_path": str(out_path),
        # 缺陷 OA（§70.266）：名义权重与本次推理实际生效权重的差值随读数下发
        "weights_off_nominal": blend_off,
        "blend_effective_weights": (blend_diag.get("effective_weights") or None),
        "blend_nominal_weights": (blend_diag.get("nominal_weights") or None),
        "elapsed_sec": round((datetime.now() - started).total_seconds(), 1),
    }
    if args.json:
        print("[PREDICT_JSON] " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
