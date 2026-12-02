# -*- coding: utf-8 -*-
"""第 5g 轮：kcb put spread 的机制检验（决定它是真 edge 还是运气）。

前面实测：科创50ETF期权 put spread 1.00/0.90 3M mult=3 → 55.26%(含+2.4) / -19.76% / Calmar 2.674。
买期权长期是负期望（方差风险溢价 VRP 为负，期权贵于实现波动），所以「长波动赚钱」必须
有机制解释，否则就是运气。三种可能的机制，逐个检验：

H1【VRP 反号】科创50 的实现波动长期高于 QVIX 隐含 → 期权被系统性低估。
   检验：分窗口算 mean(RV20)/mean(QVIX)，<1 说明期权贵（长波动该亏），>1 说明便宜。
H2【IV 数据伪影】2022-09~2023-06 用 rv250 回填，若那段回填值偏低 → 权利金被低估。
   检验：只用 2023-06-05+ 纯 QVIX 窗口重跑。
H3【自融资不可行】每期 11.62% 净值权利金只能靠卖股票付。
   检验：给现金桶，权利金只能从现金付，现金不足就按比例缩小仓位（真实约束）。

另外做逐期明细：每期的权利金 / 到期赔付 / 科创50区间涨跌，看赚钱是不是集中在少数几期。
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math

import numpy as np
import pandas as pd

from ens9_index_put_real import NAV_CACHE, UNCOUNTED
from ens9_option_protection import bs_put, metrics
from ens9_put_spread import leg_overlay

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
ix5 = pd.read_parquet(ROOT / "data/stock/index_5.parquet").astype(float)
qv5 = pd.read_parquet(ROOT / "data/stock/qvix_growth.parquet")
nav_all = pd.read_parquet(NAV_CACHE)["nav"]
LEGS = [(1.00, 1), (0.90, -1)]


def hdr(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def main() -> int:
    # ---------- H1：VRP 方向 ----------
    hdr("H1  VRP 方向：实现波动 vs QVIX 隐含（>1 = 期权被低估，长波动有理）")
    q = qv5["kcb"].dropna()
    px = ix5["kcb"]
    lr = np.log(px).diff()
    print("  %-12s %8s %8s %8s %8s" % ("窗口", "meanRV20", "meanQVIX", "RV/IV", "RV20/IV 中位"))
    for tag, rv_w in (("全样本", 20), ("全样本", 60), ("2023-06+", 20), ("2024-10+", 20),
                      ("2025+", 20)):
        start = {"全样本": "2022-09-19", "2023-06+": "2023-06-05",
                 "2024-10+": "2024-10-08", "2025+": "2025-01-01"}[tag]
        rv = (lr.rolling(rv_w, min_periods=max(10, rv_w // 2)).std() * math.sqrt(252) * 100)
        df = pd.concat([rv.rename("rv"), q.rename("iv")], axis=1).dropna().loc[start:]
        if len(df) < 50:
            print("  %-12s  样本不足 %d" % (tag + "/%dd" % rv_w, len(df)))
            continue
        a, b = df["rv"], df["iv"]
        ratio = a / b
        print("  %-12s %7.2f%% %7.2f%% %8.3f %8.3f  n=%d"
              % (tag + "/%dd" % rv_w, a.mean(), b.mean(), a.mean() / b.mean(),
                 ratio.median(), len(df)))

    # ---------- H2：只用纯 QVIX 窗口 ----------
    hdr("H2  只用 2023-06-05 起的纯 QVIX 窗口（剔除回填期）")
    for w0 in ("2022-09-19", "2023-06-05", "2024-01-01"):
        nv = nav_all.loc[w0:"2026-11-24"]
        mb = metrics(nv)
        print("  窗口 %s (%d 日) 基线 年化 %5.2f%% 回撤 %7.2f%% Calmar %5.3f"
              % (w0, len(nv), mb["年化"], mb["回撤"], mb["Calmar"]))
        for mult in (1.0, 2.0, 3.0, 4.0):
            p, a = leg_overlay(nv, ix5["kcb"], qv5["kcb"], LEGS, mult, 3)
            mm = metrics(p)
            if not mm:
                continue
            ok = (mm["年化"] + UNCOUNTED >= 40.0) and (abs(mm["回撤"]) <= 20.0)
            print("    m%.0f  年化 %6.2f%% (%6.2f%%) 夏普 %5.3f 回撤 %7.2f%% Calmar %5.3f "
                  "权利金 %6.1f%%/%d期=%.2f%% %s"
                  % (mult, mm["年化"], mm["年化"] + UNCOUNTED, mm["夏普"], mm["回撤"],
                     mm["Calmar"], a["prem"] * 100, a["periods"],
                     a["prem"] * 100 / a["periods"], "<<< 达标" if ok else ""))
        print()

    # ---------- H3：自融资（权利金只能从现金付）----------
    hdr("H3  自融资约束：权利金只能从 14% 现金桶出，不足则按比例缩减")
    nv = nav_all.loc["2022-09-19":"2026-11-24"]
    idx = nv.index
    p_ = ix5["kcb"].reindex(idx).ffill()
    rv250 = (p_.pct_change().rolling(250, min_periods=60).std() * math.sqrt(252)).clip(.10, 1.5)
    iv = (qv5["kcb"].reindex(idx) / 100.0).where(lambda s: s > 0.02).fillna(rv250).bfill().fillna(.3)
    key = idx.year * 100 + ((idx.month - 1) // 3 + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}

    # 重建：账户 = 股票(eq) + 现金(cash) + 期权持仓市值(opt)。
    # scale=0.8 => 股票 80% / 现金 20%；股票日收益 = 净值日收益 / 0.80（现金约零收益）。
    nav_ret = nv.pct_change().fillna(0.0)
    eq_ret = nav_ret / 0.80
    for mult in (1.0, 2.0, 3.0, 4.0):
        N0 = float(nv.iloc[0])
        eq, cash, opt = 0.80 * N0, 0.20 * N0, 0.0
        total = np.zeros(len(idx))
        paid_cum = 0.0
        short_list = []
        for i in range(len(idx)):
            v = 0.0
            for j2 in range(len(roll)):          # 找该日所属期
                j0 = pos[roll[j2]]
                j1 = pos[roll[j2 + 1]] if j2 + 1 < len(roll) else len(idx) - 1
                if j0 <= i <= j1:
                    P0 = float(p_.iloc[j0])
                    T_rem = max((idx[j1] - idx[i]).days, 0) / 365.0
                    S = float(p_.iloc[i]) / P0
                    units = cur_units if i > j0 else 0.0
                    v = sum(s * bs_put(S, k, T_rem, float(iv.iloc[j0]))
                            for k, s in LEGS) * P0 * units
                    if i == j0:                       # 调仓日：付权利金
                        T = max((idx[j1] - idx[j0]).days or 30, 1) / 365.0
                        unit_cost = sum(s * bs_put(1.0, k, T, float(iv.iloc[j0]))
                                        for k, s in LEGS) * P0
                        want = unit_cost * mult * (eq + cash) / P0
                        use = min(want, cash * 0.98)
                        if use < want * 0.999:
                            short_list.append((idx[i].date(), round(use / want, 2)))
                        cash -= use
                        paid_cum += use
                        cur_units = use / max(unit_cost, 1e-12)
                        v = sum(s * bs_put(S, k, T_rem, float(iv.iloc[j0]))
                                for k, s in LEGS) * P0 * cur_units
                    if i == j1:                       # 到期结算
                        cash += v
                        v = 0.0
                    break
            if i > 0:
                eq *= (1 + float(eq_ret.iloc[i]))
            total[i] = eq + cash + v
        s2 = pd.Series(total, index=idx)
        m = metrics(s2)
        if m:
            ok = (m["年化"] + UNCOUNTED >= 40.0) and (abs(m["回撤"]) <= 20.0)
            print("  m%.0f 自融资  年化 %6.2f%% (%6.2f%%) 夏普 %5.3f 回撤 %7.2f%% Calmar %5.3f "
                  "累计权利金 %.1f%% 现金不足期数 %d %s"
                  % (mult, m["年化"], m["年化"] + UNCOUNTED, m["夏普"], m["回撤"],
                     m["Calmar"], paid_cum / N0 * 100, len(short_list),
                     "<<< 达标" if ok else ""))
        if short_list:
            print("       缩仓期: %s" % short_list[:6])

    # ---------- 逐期明细 ----------
    hdr("逐期明细（mult=3）：权利金 / 到期赔付 / 科创50区间涨跌")
    p3, a3 = leg_overlay(nv, ix5["kcb"], qv5["kcb"], LEGS, 3.0, 3)
    d = p3 - nv
    rows = []
    for j, d0 in enumerate(roll):
        i0, i1 = pos[d0], (pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1)
        if i1 <= i0:
            continue
        rows.append(dict(开=d0.date(), 收=idx[i1].date(),
                         kcb涨跌=(float(p_.iloc[i1]) / float(p_.iloc[i0]) - 1) * 100,
                         期权损益=(float(d.iloc[i1]) - float(d.iloc[i0])) / float(nv.iloc[i0]) * 100))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: "%7.2f" % v))
    print("\n  赚钱期数 %d / %d，其中科创50跌超 8%% 的期数 %d"
          % ((t["期权损益"] > 0).sum(), len(t), (t["kcb涨跌"] < -8).sum()))
    print("  期权损益均值 %+.2f%% 中位 %+.2f%% 最差 %+.2f%% 最好 %+.2f%%"
          % (t["期权损益"].mean(), t["期权损益"].median(),
             t["期权损益"].min(), t["期权损益"].max()))
    print("  剔除最好 1 期后累计 %+.1f%%（原累计 %+.1f%%）"
          % (t["期权损益"].sum() - t["期权损益"].max(), t["期权损益"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
