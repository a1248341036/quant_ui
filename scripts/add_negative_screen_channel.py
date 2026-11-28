"""组合层负面筛选实验：高位崩塌风险剔除（华安研报口径，2026-11-28 网络检索）。

机制：top10 等权月频组合的 -19% 回撤来自集中持仓在"价格斜率 + 换手率增幅 +
成交额分位"三者都居前的票上（拉升末段接盘 → 崩塌）。在每个交易日把满足
三高的票分数置 NaN —— 引擎调仓时自然跳过、买名次靠后的次优票。

输入：pred 通道（默认 bag5）；输出：新通道 <channel>ns（negative screen）。
不改成本模型、不改引擎口径，对照组 = 原通道同参数回测。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.data.panel import load_pred_scores

# 对齐现有 180 列缓存（7b41：2024-12-13 ~ 2026-10-27）：只需覆盖回测选股日
# （2025-01 起）+ 20 日斜率回溯，宁可两端少 mask 也不触发全量面板重建
PANEL_START = "2024-12-13"
PANEL_END = "2026-10-27"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="bag5")
    ap.add_argument("--out-channel", default=None)
    ap.add_argument("--slope-days", type=int, default=20)
    ap.add_argument("--q", type=float, default=0.8, help="三高截面分位阈值")
    args = ap.parse_args()
    out_channel = args.out_channel or (args.channel + "ns")

    from alphaagent.data.adapters import cnequity as cne

    wide = load_pred_scores(channel=args.channel)
    if wide is None:
        print("pred 通道 %s 读取失败" % args.channel)
        return 1
    print("分数:", wide.shape, wide.index.min(), "~", wide.index.max())

    panel = cne.load_panel_from_cne(
        start=PANEL_START, end=PANEL_END,
        include_fundamentals=False,
        keep_columns=("close", "turnover_rate", "amount"),
    )
    panel = panel.reset_index()
    # pred 列名是 6 位代码，instrument 是 '000001.SZ' → 对齐后再 pivot
    panel["code6"] = panel["instrument"].astype(str).str.extract(r"(\d{6})", expand=False)
    panel = panel.dropna(subset=["code6"])
    print("panel:", panel.shape)

    def piv(col):
        return panel.pivot_table(index="datetime", columns="code6", values=col, aggfunc="last").sort_index()

    close = piv("close")
    to = piv("turnover_rate")
    amt = piv("amount")

    # 三高：价格斜率 / 换手率增幅 / 成交额分位（截面 pct rank ≥ q）
    slope = close / close.shift(args.slope_days) - 1.0
    to_chg = to / to.shift(args.slope_days) - 1.0

    def cs_rank_above(x, q):
        return x.gt(x.quantile(q, axis=1), axis=0).fillna(False)

    bad = cs_rank_above(slope, args.q) & cs_rank_above(to_chg, args.q) & cs_rank_above(amt, args.q)
    bad = bad.reindex(index=wide.index, columns=wide.columns).fillna(False).astype(bool)
    n_bad = bad.loc[bad.index >= pd.Timestamp(PANEL_START)]
    print("每日三高票数（%s 起）：中位 %.0f，p90 %.0f（全市场 ~%.0f）" % (
        PANEL_START, n_bad.sum(axis=1).median(), n_bad.sum(axis=1).quantile(0.9), wide.shape[1]))

    masked = wide.mask(bad)
    n_masked = int((wide.notna() & bad).to_numpy().sum())
    print("置 NaN 分数：", n_masked, "(%.1f%%)" % (100 * n_masked / max(int(wide.notna().to_numpy().sum()), 1)))

    out = masked.stack().reset_index()
    out.columns = ["date", "code", "score"]
    out["code"] = out["code"].astype(str)
    out_path = "data/stock/pred_%s.parquet" % out_channel
    out.to_parquet(out_path, index=False)
    print("已写入:", out_path, len(out), "行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
