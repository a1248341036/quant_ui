# -*- coding: utf-8 -*-
"""5h-3：用**真实期权到期日历**判决第 21 条。

5e/5h 的所有臂都用"月首换月"（groupby(month).first()），但这在实盘不可实现：
588000 期权是**每月第四个周三**到期，到期日被交易所钉死。
真实做法只有两种：
  (a) 买 3 个月后到期的合约，**持有到到期日在到期日当天滚**（期初=上一期到期日）；
  (b) 一直持有到到期，中途不换。
两种日历的换月日 = 每月第四个周三，而不是月初。

若真实到期日历给出的年化远低于 55.26%（月首口径），第 21 条就是日历运气。

§F-1 真实到期日历（第四个周三）下的 strike x mult 扫描。
§F-2 与月首口径逐项对照，并给出"日历偏移"这一维的完整分布。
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


def monthly_expiries(idx):
    """每月第四个周三（非交易日退到之前最近的交易日）。返回该月对应的结算日。"""
    out = {}
    for ym, g in pd.Series(idx, index=idx).groupby([idx.year, idx.month]):
        wed = [d for d in g.values if pd.Timestamp(d).weekday() == 2]
        if len(wed) < 4:
            continue
        target = pd.Timestamp(wed[3])
        # 退到 <= target 的最后一个交易日
        cand = g.values[g.values <= np.datetime64(target)]
        if len(cand) == 0:
            continue
        out[ym] = pd.Timestamp(cand[-1])
    return out


def leg_delta_expiry(nav, p, iv, legs, mult, tenor, iv_bump=1.0):
    """与 leg_delta 同会计口径，但换月日 = 真实期权到期日（第四个周三）。"""
    import math
    idx = nav.index
    exp_map = monthly_expiries(idx)
    yms = sorted(exp_map)
    # 每 tenor 个月取一个到期日作为结算点
    picks = [exp_map[ym] for k, ym in enumerate(yms) if (ym[1] - yms[0][1]) % tenor == 0]
    picks = sorted(set(picks))
    pos = {d: i for i, d in enumerate(idx)}

    delta = np.zeros(len(idx))
    carry = 0.0
    prem_sum = pay_sum = 0.0
    periods = 0
    prev_end_i = 0
    for ex in picks:
        if ex not in pos:
            continue
        i1 = pos[ex]
        i0 = prev_end_i
        prev_end_i = i1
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
    # 尾部剩余期
    if prev_end_i < len(idx) - 1:
        delta[prev_end_i:] = carry
    acct = dict(prem=prem_sum, pay=pay_sum, periods=periods)
    return pd.Series(delta, index=idx), acct


def main() -> int:
    nav = pd.read_parquet(NAV_CACHE)["nav"].loc[W[0]:W[1]]
    ix5 = pd.read_parquet(IDX4).astype(float)
    qv5 = pd.read_parquet(QV4)
    p, iv = _prep(nav, ix5["kcb"], qv5["kcb"])
    m0 = metrics(nav)
    print("基线: 年化 %.2f%% (+%.1f=%.2f%%) 回撤 %.2f%% Calmar %.3f"
          % (m0["年化"], UNCOUNTED, m0["年化"] + UNCOUNTED, m0["回撤"], m0["Calmar"]))

    exp = monthly_expiries(nav.index)
    yms = sorted(exp)
    print("\n识别到 %d 个「第四个周三」交易日，首 %s 末 %s"
          % (len(exp), exp[yms[0]].date(), exp[yms[-1]].date()))
    print("3M 结算点（每 3 个月）：%s ..."
          % ", ".join(str(exp[ym].date()) for ym in yms[::3][:6]))

    print("\n########## §F-1 真实到期日历（第四个周三滚）##########")
    print("  short_k  tenor  mult  期数  年化     (+2.4)   回撤      Calmar  净      逐年")
    for tenor in (3, 6):
        for sk in (0.90, 0.85):
            for mult in (2.0, 3.0, 4.0):
                d, a = leg_delta_expiry(nav, p, iv, [(1.00, 1), (sk, -1)], mult, tenor)
                nav2 = nav + d
                if (nav2 <= 0).any():
                    print("  %.2f     %dM    m%.0f  净值穿零，跳过" % (sk, tenor, mult))
                    continue
                mm = metrics(nav2)
                if not mm:
                    continue
                yr = by_year(nav2)
                ok = (mm["年化"] + UNCOUNTED >= 40.0) and (abs(mm["回撤"]) <= 20.0)
                print("  %.2f     %dM    m%.0f  %3d  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %+6.1f%%  %s%s"
                      % (sk, tenor, mult, a["periods"], mm["年化"],
                         mm["年化"] + UNCOUNTED, mm["回撤"], mm["Calmar"],
                         (a["pay"] - a["prem"]) * 100,
                         "/".join("%+.0f" % yr[y] for y in sorted(yr)),
                         "  <<< 达标" if ok else ""))

    print("\n########## §F-2 三种日历的口径对照（1.00/0.90, 3M, m3）##########")
    print("  日历                   年化     (+2.4)   回撤      Calmar  净")
    from ens9_put_finance import leg_delta
    for off in (0, 1, 2):
        d, a = leg_delta(nav, p, iv, [(1.00, 1), (0.90, -1)], 3.0, 3, month_off=off)
        nav2 = nav + d
        if (nav2 <= 0).any():
            continue
        mm = metrics(nav2)
        print("  月首 off=%d（%d 期）        %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %+6.1f%%"
              % (off, a["periods"], mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"],
                 mm["Calmar"], (a["pay"] - a["prem"]) * 100))
    d, a = leg_delta_expiry(nav, p, iv, [(1.00, 1), (0.90, -1)], 3.0, 3)
    nav2 = nav + d
    if not (nav2 <= 0).any():
        mm = metrics(nav2)
        print("  真实到期（第四个周三，%d 期）  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %+6.1f%%"
              % (a["periods"], mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"],
                 mm["Calmar"], (a["pay"] - a["prem"]) * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
