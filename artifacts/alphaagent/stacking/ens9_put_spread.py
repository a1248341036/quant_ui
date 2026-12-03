# -*- coding: utf-8 -*-
"""第 5e 轮：① 收支会计核对（防骗）② put spread（买平值/卖虚值）。

① 5d 里 cyb/kcb 的 over-hedge 臂出现「mult 越大年化越高」，违反直觉，必须核对
   总权利金 vs 总赔付。若赔付 > 权利金，说明是真实凸性；否则是 carry 记账 bug。

② 结构动机：单腿 put 的问题是权利金全额沉没，mult>2 就得卖股票付账。put spread
   买平值 + 卖虚值，把**只在指数跌超 x% 才赔**的那部分卖回市场，权利金降到 40~60%。
   为什么对我们合用：组合的损失**不等于**指数的损失，指数只需跌 6~19% 组合就塌 37%
   （覆盖率 17~52%）——所以指数 20% 以下的深跌尾部对我们**本就没有信息**，卖掉它不亏。
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ens9_index_put_real import NAV_CACHE, UNCOUNTED
from ens9_option_protection import bs_put, metrics

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
IDX4 = ROOT / "data/stock/index_5.parquet"
QV4 = ROOT / "data/stock/qvix_growth.parquet"
IDX3 = ROOT / "data/stock/index_3.parquet"
QV3 = ROOT / "data/stock/qvix_multi.parquet"
W = ("2022-09-19", "2026-11-24")


def leg_overlay(nav, px, iv_pct, legs, mult, tenor, iv_bump=1.0):
    """legs = [(k, side)]，side=+1 买入 / -1 卖出（同一到期日）。返回 (nav2, acct)。

    acct = dict(prem=总权利金支出(占期初净值比例累计), pay=总赔付(正值), periods=期数)
    """
    import math
    idx = nav.index
    p = px.reindex(idx).ffill()
    ret = p.pct_change()
    rv = (ret.rolling(250, min_periods=60).std() * math.sqrt(252)).clip(0.10, 1.50)
    iv = (iv_pct.reindex(idx) / 100.0).where(lambda s: s > 0.02)
    iv = iv.fillna(rv).bfill().fillna(0.25).clip(0.08, 2.00) * iv_bump

    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}

    delta = np.zeros(len(idx))
    carry = 0.0
    prem_sum = 0.0
    pay_sum = 0.0
    for j, d0 in enumerate(roll):
        i0, i1 = pos[d0], (pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1)
        if i1 <= i0:
            continue
        P0, N = float(p.iloc[i0]), float(nav.iloc[i0])
        if not (np.isfinite(P0) and np.isfinite(N) and P0 > 0 and N > 0):
            continue
        units = mult * N / P0
        v_iv = float(iv.iloc[i0])
        T_full = max((idx[i1] - idx[i0]).days or 30, 1) / 365.0
        prem = sum(s * bs_put(1.0, k, T_full, v_iv) for k, s in legs) * P0 * units
        prem_sum += prem / N
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = float(p.iloc[i]) / P0
            if not np.isfinite(S):
                S = 1.0
            v = sum(s * bs_put(S, k, T_rem, v_iv) for k, s in legs) * P0 * units
            delta[i] = carry + (v - prem)
        pay_sum += float(delta[i1] - carry + prem) / N
        carry = delta[i1]
    acct = dict(prem=prem_sum, pay=pay_sum, periods=len(roll))
    return nav + pd.Series(delta, index=idx), acct


def main() -> int:
    nav_all = pd.read_parquet(NAV_CACHE)["nav"]
    ix5 = pd.read_parquet(IDX4).astype(float)
    qv5 = pd.read_parquet(QV4)
    ix3 = pd.read_parquet(IDX3).astype(float)
    qv3 = pd.read_parquet(QV3)
    nav = nav_all.loc[W[0]:W[1]]
    m0 = metrics(nav)
    print("窗口 %s ~ %s (%d 日) 基线: 年化 %.2f%% (+2.4=%.2f%%) 回撤 %.2f%% Calmar %.3f\n"
          % (W[0], W[1], len(nav), m0["年化"], m0["年化"] + UNCOUNTED, m0["回撤"], m0["Calmar"]))

    print("########## ① 收支会计核对（单腿，与 5d 同参）##########")
    print("  臂                                 权利金累计  赔付累计   净     年化    回撤")
    for und, ix, qv, k, tenor, mult in (
            ("cyb", ix5, qv5, 0.95, 6, 3.0), ("cyb", ix5, qv5, 1.00, 3, 1.0),
            ("cyb", ix5, qv5, 1.00, 3, 3.0), ("kcb", ix5, qv5, 1.00, 3, 1.0)):
        p2, a = leg_overlay(nav, ix[und], qv[und], [(k, 1)], mult, tenor)
        mm = metrics(p2)
        print("  %s %dM put%3.0f mult=%.0f %d期         %7.1f%%  %7.1f%%  %+7.1f%%  %6.2f%%  %7.2f%%"
              % (und, tenor, k * 100, mult, a["periods"], a["prem"] * 100,
                 a["pay"] * 100, (a["pay"] - a["prem"]) * 100, mm["年化"], mm["回撤"]))

    print("\n########## ② put spread（买平值 / 卖虚值）##########")
    best = []
    # (标的, 指数df, QVIX df, QVIX 列名, 标注)  —— 中证1000 无自身 QVIX，用中证500 代理
    arms = (("cyb", ix5, qv5, "cyb", "真可交易 2.5万/手"),
            ("kcb", ix5, qv5, "kcb", "真可交易 1.0万/手"),
            ("csi1000", ix3, qv3, "q500", "无ETF期权 62.8万/手 上界"),
            ("csi500", ix3, qv3, "q500", "真可交易 5.9万/手"))
    for und, ix, qv, col, tag in arms:
        print("\n--- %s [%s] ---" % (und, tag))
        for short_k in (0.90, 0.85, 0.80):
            for tenor in (3, 6):
                for mult in (2.0, 3.0, 4.0, 5.0):
                    p2, a = leg_overlay(nav, ix[und], qv[col],
                                        [(1.00, 1), (short_k, -1)], mult, tenor)
                    if (p2 <= 0).any():
                        continue
                    mm = metrics(p2)
                    if not mm:
                        continue
                    ok = (mm["年化"] + UNCOUNTED >= 40.0) and (abs(mm["回撤"]) <= 20.0)
                    print("  1.00/%.0f %dM m%.0f 年化 %6.2f%% (%6.2f%%) 夏普 %5.3f "
                          "波 %5.2f%% 回撤 %7.2f%% Calmar %5.3f 权利金 %5.1f%% %s"
                          % (short_k * 100, tenor, mult, mm["年化"],
                             mm["年化"] + UNCOUNTED, mm["夏普"], mm["波动"], mm["回撤"],
                             mm["Calmar"], a["prem"] * 100, "<<< 达标" if ok else ""))
                    best.append(dict(und=und, short_k=short_k, tenor=tenor, mult=mult,
                                     prem=a["prem"], **{x: mm[x] for x in
                                                        ("年化", "夏普", "波动", "回撤", "Calmar")}))
    if best:
        b = pd.DataFrame(best).sort_values("Calmar", ascending=False)
        b.to_parquet(ROOT / "data/stock/ens9_put_spread.parquet")
        print("\n#### Calmar 前十 ####")
        print(b.head(10).to_string(index=False,
                                   float_format=lambda v: "%.3f" % v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
