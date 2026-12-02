# -*- coding: utf-8 -*-
"""第 5h 轮：把第 21 条的两个未量化边界做实。

边界 ④（自融资）：11.6%/期 的权利金 vs 20% 现金桶，最多连亏几期？此前只有定性结论。
边界 ③（半区差 13.5pp 年化，基线 3.7pp）：此前只有观测，没试过结构改进。

§A 静态可行性：每期权利金占净值比例 -> 单一现金桶能撑多少倍 mult（不回收赔付）。
§B 动态自融资：桶被赔付回收，支出不得超过桶余额；付不起就缩 mult，缩到 0 就是裸奔。
§C 分档滚动（laddered tranches）：3 张 3M 合约错开 1 个月，各 mult/3，
   把"入场时点"从一个点摊成一条线 —— 这是针对半区差的结构性改进，此前未试。
§D 推荐配置的逐年 + 前后半区。

口径与 5e 完全一致：leg 逐一 BSM 重估、到期结算、叠加取**水平** v[i]-premium。
"""
import getpass
import sys
import warnings
import math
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
W = ("2022-09-19", "2026-11-24")


def _prep(nav, px, iv_pct, iv_bump=1.0):
    idx = nav.index
    p = px.reindex(idx).ffill()
    ret = p.pct_change()
    rv = (ret.rolling(250, min_periods=60).std() * math.sqrt(252)).clip(0.10, 1.50)
    iv = (iv_pct.reindex(idx) / 100.0).where(lambda s: s > 0.02)
    iv = iv.fillna(rv).bfill().fillna(0.25).clip(0.08, 2.00) * iv_bump
    return p, iv


def leg_delta(nav, p, iv, legs, mult, tenor, month_off=0, bucket_frac=None):
    """返回 (delta, acct)。acct 里 b0/bmin 为桶的期初/期末余额（净值单位）。"""
    idx = nav.index
    key = idx.year * 100 + ((idx.month - 1 - month_off) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}
    delta = np.zeros(len(idx))
    carry = 0.0
    prem_sum = pay_sum = 0.0
    bucket = bucket_frac * float(nav.iloc[0]) if bucket_frac else None
    b0 = bucket
    effs, unpaid, periods = [], 0, 0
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
        m = float(mult)
        if bucket is not None:
            want = unit * m
            if want > bucket:
                m = bucket / unit if unit > 0 else 0.0
            if m <= 0.02:
                unpaid += 1
                periods += 1
                effs.append(0.0)
                delta[i0:i1 + 1] = carry
                continue
            bucket -= unit * m
        prem = unit * m
        prem_sum += prem / N
        periods += 1
        effs.append(m)
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = float(p.iloc[i]) / P0
            if not np.isfinite(S):
                S = 1.0
            v = sum(s * bs_put(S, k, T_rem, v_iv) for k, s in legs) * N * m
            delta[i] = carry + (v - prem)
        payoff = delta[i1] - carry + prem
        pay_sum += payoff / N
        carry = delta[i1]
        if bucket is not None:
            bucket += payoff
    acct = dict(prem=prem_sum, pay=pay_sum, periods=periods, unpaid=unpaid,
                eff=float(np.mean(effs)) if effs else 0.0,
                b0=b0 if bucket is not None else float("nan"),
                bmin=bucket if bucket is not None else float("nan"))
    return pd.Series(delta, index=idx), acct


def half_gap(series):
    """|前半段总收益 - 后半段总收益| x100（与仓库口径一致，非年化）。"""
    n = len(series)
    h = n // 2
    a = float(series.iloc[h] / series.iloc[0]) - 1.0
    b = float(series.iloc[-1] / series.iloc[h]) - 1.0
    return abs(a - b) * 100.0


def by_year(nav2):
    return {y: (float(g.iloc[-1] / g.iloc[0]) - 1.0) * 100.0
            for y, g in nav2.groupby(nav2.index.year)}


def main() -> int:
    nav_all = pd.read_parquet(NAV_CACHE)["nav"]
    ix5 = pd.read_parquet(IDX4).astype(float)
    qv5 = pd.read_parquet(QV4)
    nav = nav_all.loc[W[0]:W[1]]
    m0 = metrics(nav)
    print("窗口 %s ~ %s (%d 日)" % (W[0], W[1], len(nav)))
    print("基线: 年化 %.2f%% (+%.1f=%.2f%%) 回撤 %.2f%% Calmar %.3f 半区差 %.2fpp\n"
          % (m0["年化"], UNCOUNTED, m0["年化"] + UNCOUNTED, m0["回撤"],
             m0["Calmar"], half_gap(nav)))

    p, iv = _prep(nav, ix5["kcb"], qv5["kcb"])
    SHORT = 0.90
    LEGS = [(1.00, 1), (SHORT, -1)]

    # ---------- §A 静态可行性 ----------
    print("########## §A 静态可行性：单一现金桶（不回收赔付）能撑多高 mult ##########")
    d1, a1 = leg_delta(nav, p, iv, LEGS, 1.0, 3)
    per = a1["prem"] / a1["periods"]
    print("  mult=1 时每期权利金 = %.2f%% 净值（%d 期）" % (per * 100, a1["periods"]))
    print("  现金桶占比 -> 静态可持续 mult = 桶 / 单期权利金")
    for cf in (0.10, 0.15, 0.20, 0.30, 0.50):
        print("    %.0f%%  ->  mult <= %.2f  （做成整手 = %.0f）"
              % (cf * 100, cf / per, math.floor(cf / per)))
    print("  注：mult=3 需 %.1f%% 净值/期，静态下 20%% 桶只能撑 %.1f 期。"
          % (per * 3 * 100, 0.20 / (per * 3)))

    # ---------- §B 动态自融资 ----------
    print("\n########## §B 动态自融资（桶被赔付回收；付不起就缩 mult，<=0.02 视为裸奔）##########")
    print("  桶    mult  年化     (+2.4)   回撤      Calmar  实际平均m 裸奔期 期末桶")
    best_b = []
    for cf in (0.15, 0.20, 0.30):
        for mult in (2.0, 3.0, 4.0, 5.0):
            d, a = leg_delta(nav, p, iv, LEGS, mult, 3, bucket_frac=cf)
            nav2 = nav + d
            if (nav2 <= 0).any():
                continue
            mm = metrics(nav2)
            if not mm:
                continue
            print("  %.0f%%   m%.0f  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f    %5.2f     %2d    %5.1f%%"
                  % (cf * 100, mult, mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"],
                     mm["Calmar"], a["eff"], a["unpaid"], a["bmin"] / nav.iloc[0] * 100))
            best_b.append(dict(cf=cf, mult=mult, 年化=mm["年化"] + UNCOUNTED,
                               回撤=mm["回撤"], Calmar=mm["Calmar"],
                               eff=a["eff"], unpaid=a["unpaid"],
                               gap=half_gap(nav2)))

    # ---------- §C 分档滚动 ----------
    print("\n########## §C 分档滚动：3 张 3M 合约错开 1 个月，各 mult/3 ##########")
    print("  （对账单腿 = 单一入场时点；分档把入场摊成 3 个月，专治半区差）")
    print("  mult  年化     (+2.4)   回撤      Calmar  半区差   逐年")
    for mult in (2.0, 3.0, 4.0, 5.0):
        dtot = pd.Series(0.0, index=nav.index)
        for k in (0, 1, 2):
            dk, _ = leg_delta(nav, p, iv, LEGS, mult / 3.0, 3, month_off=k)
            dtot = dtot + dk
        nav2 = nav + dtot
        if (nav2 <= 0).any():
            continue
        mm = metrics(nav2)
        if not mm:
            continue
        yr = by_year(nav2)
        print("  m%.0f  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %6.2fpp  %s"
              % (mult, mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"], mm["Calmar"],
                 half_gap(nav2), "/".join("%+.0f" % yr[y] for y in sorted(yr))))

    # 对照：同一 mult 的单腿（不分档）
    print("\n  对照（单腿，不分档，取自 5e 同参）：")
    for mult in (2.0, 3.0, 4.0, 5.0):
        d, _ = leg_delta(nav, p, iv, LEGS, mult, 3)
        nav2 = nav + d
        if (nav2 <= 0).any():
            continue
        mm = metrics(nav2)
        if not mm:
            continue
        yr = by_year(nav2)
        print("  m%.0f  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %6.2fpp  %s"
              % (mult, mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"], mm["Calmar"],
                 half_gap(nav2), "/".join("%+.0f" % yr[y] for y in sorted(yr))))

    # ---------- §D 推荐配置逐年 ----------
    print("\n########## §D 候选配置逐年（含无保护基线）##########")
    cands = []
    for mult in (3.0, 4.0):
        dtot = pd.Series(0.0, index=nav.index)
        for k in (0, 1, 2):
            dk, _ = leg_delta(nav, p, iv, LEGS, mult / 3.0, 3, month_off=k)
            dtot = dtot + dk
        cands.append(("分档 m%.0f" % mult, nav + dtot))
    d, _ = leg_delta(nav, p, iv, LEGS, 3.0, 3)
    cands.append(("单腿 m3", nav + d))
    cands.append(("基线", nav))
    years = sorted({y for _, s in cands for y in by_year(s)})
    print("  配置        " + "  ".join("%d" % y for y in years) + "   最差年")
    for name, s in cands:
        yr = by_year(s)
        print("  %-9s  " % name + "  ".join("%+5.0f" % yr.get(y, float("nan")) for y in years)
              + "   %+5.1f%%" % min(yr.values()))

    if best_b:
        b = pd.DataFrame(best_b).sort_values("Calmar", ascending=False)
        b.to_parquet(ROOT / "data/stock/ens9_put_finance.parquet")
        print("\n#### §B 按 Calmar 排序前五 ####")
        print(b.head(5).to_string(index=False, float_format=lambda v: "%.3f" % v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
