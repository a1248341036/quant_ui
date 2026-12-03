# -*- coding: utf-8 -*-
"""ens9 组合内加权方式前沿：选股完全不变，只改 top10 内部的权重分配。

## 为什么测这个（本轮未碰的最后一个维度）

`Calmar = 夏普 × 波动 / 回撤`。要 40%/20%（Calmar 2.0），在 β 对冲最优态
（夏普 2.030、波动 23.40%、回撤 29.52%）下需要把回撤压到 23.75%，差的 5.8pp 是风格风险。
5 万本金没有任何工具能对冲它。

于是问题变成：**在不动选股、不动时机、不加杠杆的前提下，能否用"权重分配"提高夏普？**

此前 16 条证伪全部作用在"**买什么 / 什么时候买 / 买多少总仓位**"，
**"买到的 10 只票之间怎么分权重"从未测过**：
- `ens9_topn_frontier` 扫的 top_n 全是**等权**；
- `weight_mode_test.py` 测过逆波动/低波子集，但用的是 **`long6y_bag` + top20 +
  月频收益**（回撤按月度算，系统性低估），且**没有用仓库现成的优化器**。

## 本脚本做对的三件事

1. **标的换成 `ens9` + top10**（当前生产候选，不是 bag/top20）；
2. **日频重算 NAV**（月频会低估回撤 20~40%）；
3. **用 `core/portfolio.py` 的三个真优化器**（SLSQP），不是手写近似：
   - `risk_parity_weights`（风险贡献相等）
   - `max_diversification_weights`（最大化 Σw_iσ_i / √(w'Σw)）
   - `mean_variance_weights`（w'μ − γw'Σw）
   协方差用 `shrink_covariance`（Ledoit-Wolf 收缩）避免 10 只票的样本协方差不稳定。

## 口径（与引擎一致的部分与简化的部分都要说清）

- 信号：`data/stock/pred_ens9.parquet`，每月**最后信号日**按 score 取 top10；
- 成交：引擎是"信号日次日开盘"，这里用 **close-to-close**，起点晚一天（差异 < 1 天）；
- 权重：月内**固定不漂移**（引擎是市值权重自然漂移）。这是**近似**，
  用于**横向比较加权方式**，绝对值略低于引擎口径；
- 成本：`换手 × 单边 10bp`（集合竞价口径，与既有研究一致）；
- 回看窗口：60 个交易日（协方差与波动都用它，唯一参数）。

## 判据

- 等权必须能重现既有结论（年化 ~47%、回撤 ~−38.6%）的量级，否则近似不可信；
- 逐年胜率、最差年，绝不用单窗口最优点做结论。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from core.portfolio import weights_from_returns

ANN = 243.0
TOP_N = 10
VOL_WIN = 60
COST_ROUND = 0.0010
START, END = "2020-11-24", "2026-11-24"


def stats(r: pd.Series) -> dict:
    nav = (1.0 + r).cumprod()
    ann = nav.iloc[-1] ** (ANN / len(nav)) - 1.0
    vol = r.std() * np.sqrt(ANN)
    dd = float((nav / nav.cummax() - 1.0).min())
    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 60:
            yearly[int(y)] = (seg.iloc[-1] / seg.iloc[0] - 1.0) * 100
    return dict(nav=nav, 年化=ann * 100, 夏普=ann / vol if vol > 0 else np.nan,
                回撤=dd * 100, Calmar=ann / abs(dd) if dd < 0 else float("nan"),
                波动=vol * 100, 逐年=yearly)


def show(s: dict, label: str, base: dict | None = None) -> None:
    worst = min(s["逐年"].values()) if s["逐年"] else float("nan")
    extra = ""
    if base is not None:
        wins = sum(1 for y in s["逐年"]
                   if s["逐年"].get(y, -999) > base["逐年"].get(y, -999))
        extra = (f"  逐年胜 {wins}/{len(s['逐年'])}"
                 f"  ΔCalmar {s['Calmar'] - base['Calmar']:+.3f}")
    print(f"  {label:<14} 年化 {s['年化']:6.2f}%  夏普 {s['夏普']:5.3f}  回撤 {s['回撤']:7.2f}%  "
          f"Calmar {s['Calmar']:5.3f}  波动 {s['波动']:5.2f}%  最差年 {worst:+6.1f}%{extra}",
          flush=True)


def main() -> int:
    print("加载 panel（close/amount，命中 6 年缓存）...", flush=True)
    panel = cne.load_panel_from_cne(start="2019-10-01", end="2026-11-24",
                                    include_fundamentals=True,
                                    keep_columns=("close", "amount"))
    wide = panel["close"].unstack()
    wide.columns = (pd.Index(wide.columns).astype(str)
                    .str.extract(r"(\d{6})", expand=False))
    wide = wide.T.groupby(level=0).last().T.sort_index()
    wide = wide.loc[:, wide.notna().sum() > 500]
    print(f"价格矩阵 {wide.shape[0]} 日 × {wide.shape[1]} 只", flush=True)

    pred = pd.read_parquet("data/stock/pred_ens9.parquet")
    pred["date"] = pd.to_datetime(pred["date"]).dt.normalize()
    pred["code"] = pred["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    pred = pred.dropna(subset=["code", "score"])

    ret = wide.pct_change(fill_method=None)

    days = pred["date"].drop_duplicates().sort_values()
    days = days[(days >= START) & (days <= END)]
    rebal = days.groupby([days.dt.year, days.dt.month]).max()
    rebal_list = list(rebal.values)
    print(f"调仓日 {len(rebal_list)} 个：{pd.Timestamp(rebal_list[0]).date()} ~ "
          f"{pd.Timestamp(rebal_list[-1]).date()}", flush=True)

    methods = ["EQ", "risk_parity", "max_diversification", "mean_variance"]
    daily = {m: [] for m in methods}
    idx_all = []
    turnover = {m: 0.0 for m in methods}
    prev_w = {m: None for m in methods}
    failed = 0

    for i in range(len(rebal_list) - 1):
        d, nxt = pd.Timestamp(rebal_list[i]), pd.Timestamp(rebal_list[i + 1])
        g = pred[pred["date"] == d].sort_values("score", ascending=False)
        codes = [c for c in g["code"].head(TOP_N) if c in wide.columns]
        if len(codes) < 5:
            failed += 1
            continue
        hist = ret.loc[:d, codes].tail(VOL_WIN).dropna(how="all", axis=1)
        codes = [c for c in codes if c in hist.columns and hist[c].notna().sum() >= 20]
        if len(codes) < 5:
            failed += 1
            continue
        hist = hist[codes].fillna(0.0)

        w_rec = {"EQ": np.full(len(codes), 1.0 / len(codes))}
        for m in methods[1:]:
            try:
                wmap = weights_from_returns(hist, method=m, max_weight=0.25)
                w = np.array([wmap.get(c, 0.0) for c in codes], dtype=float)
                w = w / w.sum() if w.sum() > 1e-9 else np.full(len(codes), 1.0 / len(codes))
            except Exception:
                w = np.full(len(codes), 1.0 / len(codes))
            w_rec[m] = w

        seg = ret.loc[d:nxt, codes].iloc[1:]
        if len(seg) == 0:
            continue
        seg_f = seg.fillna(0.0)
        for m in methods:
            if prev_w[m] is not None and len(prev_w[m]) == len(w_rec[m]):
                turnover[m] += float(np.abs(w_rec[m] - prev_w[m]).sum())
            prev_w[m] = w_rec[m]
            daily[m].append(pd.Series(seg_f.values @ w_rec[m], index=seg_f.index))
        idx_all.append(seg_f.index)

    print(f"有效区间 {len(idx_all)} 段，跳过 {failed} 段", flush=True)

    print("\n########## 加权方式前沿（ens9 + top10，日频 NAV，月度调仓） ##########", flush=True)
    results = {}
    base = None
    for m in methods:
        if not daily[m]:
            continue
        r = pd.concat(daily[m]).sort_index()
        r = r[~r.index.duplicated(keep="first")]
        cost_drag = turnover[m] * COST_ROUND / (len(r) / ANN)
        r_net = r - turnover[m] * COST_ROUND / max(len(r), 1)
        s = stats(r_net)
        s["换手"] = turnover[m] / (len(r) / ANN)
        s["成本pp"] = cost_drag * 100
        results[m] = s
        if base is None:
            base = s
        show(s, m, None if m == "EQ" else base)

    print("\n########## 逐年对照（%） ##########", flush=True)
    years = sorted({y for s in results.values() for y in s["逐年"]})
    print("  " + "年份".ljust(8) + "".join(f"{m:>22}" for m in results), flush=True)
    for y in years:
        row = "  " + str(y).ljust(8)
        for m in results:
            v = results[m]["逐年"].get(y)
            row += f"{v:>21.1f}" if v is not None else f"{'-':>22}"
        print(row, flush=True)

    print("\n########## 结论 ##########", flush=True)
    if base is not None:
        best = max(results.items(), key=lambda kv: kv[1]["Calmar"])
        print(f"  EQ Calmar {base['Calmar']:.3f} → 最优 {best[0]} {best[1]['Calmar']:.3f} "
              f"（Δ{best[1]['Calmar'] - base['Calmar']:+.3f}）", flush=True)
        improved = [m for m, s in results.items()
                    if m != "EQ" and s["Calmar"] > base["Calmar"]]
        print(f"  Calmar 优于等权的方案：{improved or '无'}", flush=True)
        reach = [m for m, s in results.items() if s["Calmar"] >= 2.0]
        print(f"  Calmar >= 2.0：{reach or '无'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
