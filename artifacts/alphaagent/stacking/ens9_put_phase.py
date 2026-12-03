# -*- coding: utf-8 -*-
"""5h-4（收官）：日历相位的完整分布 —— 对期权保护这一整类策略的判决。

为什么必须做这个扫描：
put spread 的单期 payoff 上限 = (1.00-0.90) x mult x N = 30% 净值（mult=3），
而 **strike 钉在入场价 P0**。所以"入场落在崩盘前还是崩盘后"直接决定拿不拿得到这 30%。
5e 扫了 strike x tenor x mult 三轴，但三轴共用同一张日历（每月首日换月），
这一维被完全掩盖 —— 而它恰恰是最大的那一维。

本脚本扫「月内第 k 个交易日换月」，k=1..20，tenor=3，m2/m3。
k=1 即 5e 口径。输出完整分布 + 百分位，用来判断 55.26% 处于什么位置。

判读标准（严格）：
  中位数不达标 => 该策略没有 edge，55.26% 是分布右尾。
  中位数远超基线 => 策略真实，55.26% 只是保守估计。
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
from ens9_put_finance import W, IDX4, QV4, _prep, half_gap, by_year

warnings.filterwarnings("ignore")


def leg_delta_phase(nav, p, iv, legs, mult, tenor, roll_nth=0):
    """roll_nth = 每期在组内取第几个交易日换月（0 = 组内首日，即 5e 口径）。"""
    idx = nav.index
    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    g = pd.Series(idx, index=idx).groupby(key)
    roll = [s.iloc[min(roll_nth, len(s) - 1)] for _, s in g]
    pos = {d: i for i, d in enumerate(idx)}
    delta = np.zeros(len(idx))
    carry = 0.0
    prem_sum = pay_sum = 0.0
    periods = 0
    for j, d0 in enumerate(roll):
        i0 = pos[d0]
        i1 = pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1
        if i1 <= i0:
            continue
        P0, N = float(p.iloc[i0]), float(nav.iloc[i0])
        if not (np.isfinite(P0) and np.isfinite(N) and P0 > 0 and N > 0):
            continue
        v_iv = float(iv.iloc[i0])
        T_full = max((idx[i1] - idx[i0]).days or 30, 1) / 365.0
        unit = sum(s * bs_put(1.0, k, T_full, v_iv) for k, s in legs) * N
        prem = unit * mult
        prem_sum += prem / N
        periods += 1
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = float(p.iloc[i]) / P0
            if not np.isfinite(S):
                S = 1.0
            v = sum(s * bs_put(S, k, T_rem, v_iv) for k, s in legs) * N * mult
            delta[i] = carry + (v - prem)
        pay_sum += (delta[i1] - carry + prem) / N
        carry = delta[i1]
    acct = dict(prem=prem_sum, pay=pay_sum, periods=periods)
    return pd.Series(delta, index=idx), acct


def main() -> int:
    nav = pd.read_parquet(NAV_CACHE)["nav"].loc[W[0]:W[1]]
    ix5 = pd.read_parquet(IDX4).astype(float)
    qv5 = pd.read_parquet(QV4)
    p, iv = _prep(nav, ix5["kcb"], qv5["kcb"])
    m0 = metrics(nav)
    print("基线: 年化 %.2f%% (+%.1f=%.2f%%) 回撤 %.2f%% Calmar %.3f 半区差 %.2fpp\n"
          % (m0["年化"], UNCOUNTED, m0["年化"] + UNCOUNTED, m0["回撤"],
             m0["Calmar"], half_gap(nav)))

    for mult in (2.0, 3.0):
        print("########## §G tenor=3M, 1.00/0.90, mult=%.0f：月内第 k 个交易日换月 ##########"
              % mult)
        print("   k  换月起      期数  年化     (+2.4)   回撤      Calmar  净")
        rows = []
        for k in range(20):
            d, a = leg_delta_phase(nav, p, iv, [(1.00, 1), (0.90, -1)], mult, 3, k)
            nav2 = nav + d
            if (nav2 <= 0).any():
                continue
            mm = metrics(nav2)
            if not mm:
                continue
            key = nav.index.year * 100 + ((nav.index.month - 1) // 3 + 1)
            first = next(iter(pd.Series(nav.index, index=nav.index).groupby(key)))
            rows.append(dict(k=k + 1, 年化=mm["年化"], 回撤=mm["回撤"],
                             Calmar=mm["Calmar"], net=(a["pay"] - a["prem"]) * 100,
                             gap=half_gap(nav2)))
            print("  %2d  %s  %3d  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %+6.1f%%"
                  % (k + 1, str(first[1].iloc[min(k, len(first[1]) - 1)].date()),
                     a["periods"], mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"],
                     mm["Calmar"], (a["pay"] - a["prem"]) * 100))

        df = pd.DataFrame(rows)
        print("\n  分布（%d 张日历）:" % len(df))
        for col, fmt in (("年化", "%.2f%%"), ("回撤", "%.2f%%"), ("Calmar", "%.3f"),
                         ("net", "%+.1f%%")):
            q = df[col].quantile([0, 0.25, 0.5, 0.75, 1.0])
            print("    %-7s min %s  p25 %s  中位 %s  p75 %s  max %s"
                  % (col, fmt % q.iloc[0], fmt % q.iloc[1], fmt % q.iloc[2],
                     fmt % q.iloc[3], fmt % q.iloc[4]))
        n_ok = int(((df["年化"] + UNCOUNTED >= 40.0) & (df["回撤"].abs() <= 20.0)).sum())
        n_beat = int((df["年化"] > m0["年化"]).sum())
        n_pos = int((df["net"] > 0).sum())
        print("    达两条判据: %d/%d   年化超基线: %d/%d   净收益为正: %d/%d"
              % (n_ok, len(df), n_beat, len(df), n_pos, len(df)))
        print("  => 5e 报的 55.26%% 在分布中的位置 = %.0f 百分位\n"
              % (df["年化"].rank(pct=True).iloc[0] * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
