# -*- coding: utf-8 -*-
"""top_n 全扫描：5 万本金下的集中度-容量前沿。

## 为什么这条还没压榨过

`AGENTS.md` 只比过 top10 vs top20，并且结论是"提高分散度不是改进，是换押注"。
但那是**收益 vs 回撤**的视角。5 万本金下还有一个完全没算过的硬约束：

    5 万 / top10 = 每票 5000 元；很多小盘票一手就要 3000~8000 元
    5 万 / top5  = 每票 10000 元；容量约束大幅缓解
    5 万 / top3  = 每票 16667 元；基本买得满

已知 `top20 + scale=0.7` 实际仓位只有 64.6%（不开 reject_fallback 时），
开补位后 71.8% —— 说明**目标仓位与实际仓位之间有一个由"一手/容量"决定的缺口**。
集中度越高，这个缺口越小。所以 `top_n` 不只是"押爆发还是押结构"，
它同时是 **5 万账户实际的资金利用率旋钮**。

## 判据

- ① **容量**：top_n 越小，实际仓位应越接近目标（单调）；若 top10 已 ~100%，此路无空间；
- ② **夏普/Calmar** 不得随 top_n 出现断崖；
- ③ **逐年胜率** 对 top10 基准 ≥4/6，**最差年不恶化**；
- ④ 主结论取**形状**（单调/平台/尖点），不取单点最优。

实际仓位 = 1 - cash/nav，逐日算，报均值与最低。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.engine import run_backtest

FULL = ("2020-11-24", "2026-11-24")
HALF = "2023-11-24"
YEARS = 6.0
TOPNS = [3, 5, 8, 10, 15, 20]
SCALES = [0.8, 1.0]

BASE = dict(
    capital=50000.0, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def run_one(ef, wide, top_n: int, scale: float) -> dict:
    res = run_backtest(
        ef, codes=[str(c) for c in wide.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=wide,
        position_scale=scale, top_n=top_n, **BASE)
    m = res["metrics"]
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    cash = pd.Series(np.asarray(res["cash_history"], dtype=float), index=nav.index)
    # nav 是净值（起点 1.0），cash_history 是绝对金额 → 必须乘 capital 才同量纲
    total = nav * float(res["capital"])
    pos = (1.0 - cash / total).clip(lower=0.0)
    # 只看真正持仓的期间（warmup 期与空仓月份会把均值拉低）
    active = pos[pos > 0.05]
    pos_mean = float(active.mean()) if len(active) else 0.0
    pos_min = float(active.min()) if len(active) else 0.0
    tr = res.get("trades")
    turnover = np.nan
    if isinstance(tr, pd.DataFrame) and len(tr):
        turnover = float(pd.to_numeric(tr["turnover"], errors="coerce").sum()) / YEARS
    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100
    cut = pd.Timestamp(HALF)
    h1, h2 = nav[nav.index < cut], nav[nav.index >= cut]
    a1 = (h1.iloc[-1] / h1.iloc[0]) ** (YEARS / 2 / (len(h1) / 243.0)) - 1
    a2 = (h2.iloc[-1] / h2.iloc[0]) ** (YEARS / 2 / (len(h2) / 243.0)) - 1
    ann = float(m["年化收益"]) * 100
    dd = abs(float(m["最大回撤"]) * 100)
    label = f"top{top_n:<3d}s{scale}"
    print(f"    {label}: 年化 {ann:6.2f}%  夏普 {float(m['夏普']):.3f}  "
          f"回撤 -{dd:5.2f}%  Calmar {ann/dd:.3f}  换手 {turnover:5.2f}x  "
          f"仓位 {pos_mean*100:5.1f}%/最低{pos_min*100:5.1f}%  "
          f"每票 {50000.0*pos_mean/top_n:6.0f}元  半区差 {abs(a1-a2)*100:5.2f}pp", flush=True)
    return dict(top_n=top_n, scale=scale, 年化=ann, 夏普=float(m["夏普"]),
                回撤=-dd, Calmar=ann / dd, 换手=turnover,
                仓位均=pos_mean * 100, 仓位低=pos_min * 100,
                每票=50000.0 * pos_mean / top_n,
                逐年=yearly, 半区差=abs(a1 - a2) * 100)


def main() -> int:
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    d = d.dropna(subset=["code"])
    wide = d.pivot(index="date", columns="code", values="score").sort_index()

    rows = []
    for scale in SCALES:
        print(f"\n>>> scale={scale}", flush=True)
        for n in TOPNS:
            rows.append(run_one(ef, wide, n, scale))

    print("\n########## top_n 集中度-容量前沿（5 万本金，集合竞价） ##########", flush=True)
    print("  %-11s %9s %8s %9s %8s %8s %10s %8s %8s"
          % ("配置", "年化", "夏普", "回撤", "Calmar", "换手",
             "仓位均/低", "每票元", "半区差"), flush=True)
    for r in rows:
        print("  %-11s %8.2f%% %8.3f %8.2f%% %8.3f %7.2fx %5.1f%%/%4.1f%% %8.0f %7.2fpp"
              % (f"top{r['top_n']} s{r['scale']}", r["年化"], r["夏普"], r["回撤"],
                 r["Calmar"], r["换手"], r["仓位均"], r["仓位低"], r["每票"],
                 r["半区差"]), flush=True)

    print("\n########## 逐年 ##########", flush=True)
    years = sorted({y for r in rows for y in r["逐年"]})
    print("  %-11s %s" % ("配置", " ".join("%8d" % y for y in years)), flush=True)
    for r in rows:
        print("  %-11s %s" % (f"top{r['top_n']} s{r['scale']}",
              " ".join("%7.1f%%" % r["逐年"].get(y, float("nan")) for y in years)), flush=True)

    print("\n########## 逐档判据（对同 scale 的 top10 基准）##########", flush=True)
    for scale in SCALES:
        base = next(r for r in rows if r["top_n"] == 10 and r["scale"] == scale)
        print(f"  --- scale={scale} 基准 top10 {base['年化']:.2f}%/{base['夏普']:.3f}/"
              f"{base['回撤']:.2f}% 仓位 {base['仓位均']:.1f}% ---", flush=True)
        for n in TOPNS:
            if n == 10:
                continue
            r = next(x for x in rows if x["top_n"] == n and x["scale"] == scale)
            wins = sum(1 for y in years
                       if r["逐年"].get(y, -999) > base["逐年"].get(y, -999))
            wr = min(r["逐年"].values()) if r["逐年"] else float("nan")
            wb = min(base["逐年"].values()) if base["逐年"] else float("nan")
            print("    top%-3d Δ年化 %+6.2fpp  Δ夏普 %+.3f  Δ回撤 %+6.2fpp  "
                  "Δ仓位 %+5.1fpp  逐年胜 %d/%d  最差年 %+.1f%% vs %+.1f%%"
                  % (n, r["年化"] - base["年化"], r["夏普"] - base["夏普"],
                     r["回撤"] - base["回撤"], r["仓位均"] - base["仓位均"],
                     wins, len(years), wr, wb), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
