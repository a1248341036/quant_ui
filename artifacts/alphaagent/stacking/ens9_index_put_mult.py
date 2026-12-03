# -*- coding: utf-8 -*-
"""第 5b 轮：可执行合约上的期权保护——加杠杆式加保能不能补上基差缺口。

5a 的结论：把 put 从「中证1000（不存在的标的）」换到「真实可交易的中证500ETF 期权」后，
回撤只从 -37.26% 降到 -33.43%（3M 平值），Calmar 1.05 -> 1.21，离 2.0 很远。

5b 要回答：这个缺口是「合约粒度太小、保护量不够」，还是「标的不对、根本对冲不上」？
办法：把多买倍数 mult 从 1 拉到 6（用权利金换保护量），并同时打印
  ① 每期权利金占净值比例（现金可得性硬约束：s0.8 只有 14% 闲置现金）
  ② 中证1000（不可交易上界）与中证500（可交易）在同一窗口的对照
如果加保能把回撤压到 -20% 而年化仍 >=40%，说明是粒度问题；否则是标的问题。

判据（修正 5a 写反的方向）：年化(+2.4) >= 40% 且 |回撤| <= 20%。
"""
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ens9_index_put_real import NAV_CACHE, IDX, QVIX, UNCOUNTED, overlay
from ens9_option_protection import metrics

warnings.filterwarnings("ignore")

W = ("2022-09-19", "2026-11-24")     # 510500 期权上市起
OUT = Path("data/stock/ens9_index_put_mult.parquet")


def prem_cost(nav, px, iv_pct, k, mult, tenor):
    """重新算一遍每期权利金，返回 (总权利金/期初净值, 单期最大占比)。"""
    idx = nav.index
    p = px.reindex(idx).ffill()
    rv = (p.pct_change().rolling(250, min_periods=60).std() * math.sqrt(252)).clip(0.10, 1.50)
    iv = (iv_pct.reindex(idx) / 100.0).where(lambda s: s > 0.02).fillna(rv).bfill().fillna(0.25)
    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}
    tot, mx, n = 0.0, 0.0, 0
    for j, d0 in enumerate(roll):
        i0, i1 = pos[d0], (pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1)
        if i1 <= i0:
            continue
        P0, N = float(p.iloc[i0]), float(nav.iloc[i0])
        if not (np.isfinite(P0) and np.isfinite(N)) or P0 <= 0 or N <= 0:
            continue
        T = max((idx[i1] - idx[i0]).days or 30, 1) / 365.0
        from ens9_option_protection import bs_put
        cash = bs_put(1.0, k, T, float(iv.iloc[i0])) * P0 * (mult * N / P0)
        tot += cash / N
        mx = max(mx, cash / N)
        n += 1
    return (tot / max(n, 1)), mx


def main() -> int:
    df = pd.read_parquet(NAV_CACHE)
    nav_all = df["nav"]
    ix = pd.read_parquet(IDX).astype(float)
    qv = pd.read_parquet(QVIX)
    nav = nav_all.loc[W[0]:W[1]]

    m0 = metrics(nav)
    base_dd, base_ann = m0["回撤"], m0["年化"] + UNCOUNTED
    print("窗口 %s ~ %s  (%d 日)" % (W[0], W[1], len(nav)))
    print("基线: 年化 %.2f%% (+2.4=%.2f%%) 夏普 %.3f 回撤 %.2f%% Calmar %.3f"
          % (m0["年化"], base_ann, m0["夏普"], base_dd, m0["Calmar"]))

    rows = []
    arms = (("csi500[可交易]", ix["csi500"], qv["q500"]),
            ("csi1000[无合约,上界]", ix["csi1000"], qv["q500"]))
    for tag, px, ivs in arms:
        print("\n──── %s ────" % tag)
        for tenor in (3, 6):
            for k in (1.00, 0.95):
                for mult in (1.0, 2.0, 3.0, 4.0, 6.0):
                    p, gap = overlay(nav, px, ivs, k, mult, tenor, 1.0)
                    if (p <= 0).any():
                        print("  [skip] %dM put%3.0f mult=%.1f 净值归零" % (tenor, k * 100, mult))
                        continue
                    m = metrics(p)
                    pc, pmax = prem_cost(nav, px, ivs, k, mult, tenor)
                    ok = (m["年化"] + UNCOUNTED >= 40.0) and (abs(m["回撤"]) <= 20.0)
                    print("  %dM put%3.0f mult=%.1f | 年化 %6.2f%% (%6.2f%%) 夏普 %5.3f "
                          "回撤 %7.2f%% Calmar %5.3f 最差年 %6.2f%% | 权利金/期 %.2f%% 峰 %.2f%% %s"
                          % (tenor, k * 100, mult, m["年化"], m["年化"] + UNCOUNTED,
                             m["夏普"], m["回撤"], m["Calmar"], m["最差年"],
                             pc * 100, pmax * 100, "<<< 达标" if ok else ""), flush=True)
                    rows.append(dict(underlying=tag, tenor=tenor, strike=k * 100, mult=mult,
                                     prem_pct=pc * 100, prem_max_pct=pmax * 100,
                                     pass_=bool(ok), gap_iv=round(gap, 4),
                                     **{x: m[x] for x in ("年化", "夏普", "波动", "回撤",
                                                          "Calmar", "最差年", "正年", "总年")}))
    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    print("\n落盘 %s (%d 行)" % (OUT, len(out)))

    print("\n########## 判据：年化(+2.4)>=40% 且 |回撤|<=20% ##########")
    ok = out[out["pass_"]]
    if ok.empty:
        best = out.sort_values("Calmar", ascending=False).head(3)
        print("  无任何配置达标。Calmar 前三：")
        print(best[["underlying", "tenor", "strike", "mult", "年化", "回撤",
                    "Calmar", "prem_pct"]].to_string(index=False))
        print("\n  最好回撤 %.2f%% (基线 %.2f%%)，最好 Calmar %.3f (基线 %.3f)"
              % (out["回撤"].max(), base_dd, out["Calmar"].max(), m0["Calmar"]))
    else:
        print(ok[["underlying", "tenor", "strike", "mult", "年化", "回撤",
                  "Calmar", "prem_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
