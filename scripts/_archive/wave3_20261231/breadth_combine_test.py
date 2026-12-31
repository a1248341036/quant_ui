"""Breadth 实验：多子策略账户层组合的分散收益测算。

问题：单一月频 top10 子策略 IR 受限（IC≈0.077 × √12）。如果把多个
**低相关**子策略在账户层等权组合，组合 IR ≈ 单策略 IR × √(有效子策略数)。
本脚本实测：各子策略月超额收益相关性、等权组合后的年化/夏普/回撤改善。

子策略轴（同一份 pred 分数）：
  - top_n: 5 / 10 / 20
  - 频率: monthly / weekly

口径纪律（2026-11-28 定）：
  - 单策略与组合指标**统一月频采样**（periods_per_year=12）。
    日频采样的 active 夏普含每日跟踪噪音，会低估月频策略；
    混用两种采样会把"分散提升"虚报。
  - 相关性报两张：总收益相关（含共同 beta，虚高）与**超额收益相关**
    （组合 IR 提升的真实依据）。

用法：
  python scripts/breadth_combine_test.py --channel demo \
      --start 2024-07-01 --end 2026-11-24 --out artifacts/alphaagent/stacking/breadth_oos.csv
  python scripts/breadth_combine_test.py --channel long6y_nost \
      --start 2020-11-24 --end 2026-11-24 --out artifacts/alphaagent/stacking/breadth_6y.csv
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaagent.data.adapters import cnequity as cne  # noqa: E402
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame  # noqa: E402
from core.data.panel import load_pred_scores  # noqa: E402
from core.engine import run_backtest  # noqa: E402
from core.metrics import compute_metrics  # noqa: E402

REAL_COST = dict(spread_bps=22.0, slippage_bps=5.0, impact_coef=0.2)


def run_sub(panel_ef: pd.DataFrame, wide: pd.DataFrame, codes: list[str],
            start: str, end: str, capital: float,
            top_n: int, freq: str) -> tuple[pd.Series, pd.Series]:
    """跑一个子策略，返回 (nav, bench) 日序列。"""
    res = run_backtest(
        panel_ef, codes=codes, factor="pred", ascending=False,
        start=start, end=end, capital=capital,
        top_n=top_n, freq=freq, warmup_days=25,
        external_scores=wide, amount_q=0.0, max_participation=0.10,
        limit_flags=True, min_commission=5.0, **REAL_COST)
    return res["nav"], res["bench"]


def month_ret(nav: pd.Series) -> pd.Series:
    """日净值 → 月收益（每个自然月最后一个交易日净值环比）。"""
    return nav.resample("ME").last().pct_change()


def monthly_stats(nav: pd.Series, bench: pd.Series) -> dict:
    """月频采样指标：与组合口径一致（periods_per_year=12）。"""
    nav_m = nav.resample("ME").last().dropna()
    b_m = bench.resample("ME").last().reindex(nav_m.index)
    out = compute_metrics(nav_m, periods_per_year=12)
    active = compute_metrics((nav_m / b_m).dropna(), periods_per_year=12)
    out["超额年化"] = active["年化收益"]
    out["超额夏普"] = active["夏普"]
    return out


def combo_metrics(parts: dict[str, pd.Series], bench: pd.Series,
                  names: list[str]) -> dict:
    """等权组合（月度再平衡）若干子策略的月收益，算组合指标（月频采样）。"""
    mr = pd.DataFrame({k: month_ret(parts[k]) for k in names}).dropna()
    eq = mr.mean(axis=1)  # 等权、月度再平衡
    nav = (1.0 + eq).cumprod()
    b = bench.resample("ME").last().reindex(nav.index)
    out = monthly_stats(nav, b / b.iloc[0])
    out["组合"] = "+".join(names)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="demo")
    ap.add_argument("--start", default="2024-07-01")
    ap.add_argument("--end", default="2026-11-24")
    ap.add_argument("--capital", type=float, default=50000)
    ap.add_argument("--topns", default="5,10,20")
    ap.add_argument("--freqs", default="monthly,weekly")
    ap.add_argument("--out", default="artifacts/alphaagent/stacking/breadth_oos.csv")
    args = ap.parse_args()

    topns = [int(x) for x in args.topns.split(",")]
    freqs = [x.strip() for x in args.freqs.split(",")]
    configs = [(f, n) for f in freqs for n in topns]

    panel_start = (pd.Timestamp(args.start) - pd.Timedelta(days=420)).date().isoformat()
    panel = cne.load_panel_from_cne(start=panel_start, end=args.end,
                                    include_fundamentals=True)
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])

    wide = load_pred_scores(channel=args.channel)
    if wide is None:
        print("pred 通道 %s 读取失败" % args.channel)
        return 1
    codes = [str(c) for c in wide.columns]
    print("面板 %d 行，pred %s，窗口 %s~%s" % (
        len(ef), wide.shape, args.start, args.end), flush=True)

    parts: dict[str, pd.Series] = {}
    bench_ref: pd.Series | None = None
    single_rows = []
    for freq, top_n in configs:
        key = "%s%d" % (freq[:2], top_n)
        nav, bench = run_sub(ef, wide, codes, args.start, args.end,
                             args.capital, top_n, freq)
        parts[key] = nav
        if bench_ref is None:
            bench_ref = bench
        m = monthly_stats(nav, bench)
        m.update({"子策略": key, "频率": freq, "top_n": top_n})
        single_rows.append(m)
        print("  %-8s 年化=%7.2f%% 超额=%7.2f%% 夏普=%6.3f 回撤=%6.2f%%" % (
            key, m["年化收益"] * 100, m["超额年化"] * 100, m["夏普"],
            m["最大回撤"] * 100), flush=True)

    # 月收益相关性矩阵（总收益 + 超额收益两张）
    mr = pd.DataFrame({k: month_ret(v) for k, v in parts.items()}).dropna()
    b_m = bench_ref.resample("ME").last().reindex(mr.index)
    er = mr.sub(b_m.pct_change().reindex(mr.index), axis=0)  # 月超额收益
    corr_t = mr.corr().round(4)
    corr_e = er.corr().round(4)
    print("\n=== 子策略月收益相关性（总收益）===")
    print(corr_t.to_string())
    print("\n=== 子策略月超额收益相关性（组合 IR 的真实依据）===")
    print(corr_e.to_string())
    corr_t.to_csv(args.out.replace(".csv", "_corr.csv"), encoding="utf-8-sig")
    corr_e.to_csv(args.out.replace(".csv", "_corr_excess.csv"), encoding="utf-8-sig")
    er.to_csv(args.out.replace(".csv", "_monthly_excess.csv"), encoding="utf-8-sig")

    # 全部组合（2~N 个子策略等权）
    keys = list(parts)
    combo_rows = []
    for r in range(2, len(keys) + 1):
        for names in itertools.combinations(keys, r):
            combo_rows.append(combo_metrics(parts, bench_ref, list(names)))
    combo_df = pd.DataFrame(combo_rows).sort_values("超额夏普", ascending=False)
    print("\n=== 等权组合（按超额夏普降序，前 12）===")
    print(combo_df.head(12).to_string(index=False))

    single_df = pd.DataFrame(single_rows)
    single_df.to_csv(args.out.replace(".csv", "_single.csv"),
                     index=False, encoding="utf-8-sig")
    combo_df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("\n已保存:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
