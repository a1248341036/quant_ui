# -*- coding: utf-8 -*-
"""5h-2：日历平移稳健性 —— 第 21 条的 55.26% 有多少是"季度边界"这个巧合？

5e 扫过 strike x tenor x mult，但**所有臂共用同一张季度日历（off=0）**，
从未做过入场月历的平移检验。分档实验暴露了这个缺口：把 3 张 3M 摊到 off=0/1/2，
净收益从 +77.1% 掉到 -3.8%。

本脚本：单腿 m3 在 off=0/1/2/3/4/5 六个平移下的年化/回撤/Calmar/逐年。
若只有 off=0 好 -> 55.26% 是日历运气，不可作为预期。
若六档普遍好 -> 分档变差另有原因（每日 BSM 重估路径差异）。
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ens9_index_put_real import NAV_CACHE, UNCOUNTED
from ens9_option_protection import metrics
from ens9_put_finance import W, IDX4, QV4, _prep, leg_delta, half_gap, by_year

warnings.filterwarnings("ignore")

nav = pd.read_parquet(NAV_CACHE)["nav"].loc[W[0]:W[1]]
ix5 = pd.read_parquet(IDX4).astype(float)
qv5 = pd.read_parquet(QV4)
p, iv = _prep(nav, ix5["kcb"], qv5["kcb"])
LEGS = [(1.00, 1), (0.90, -1)]

m0 = metrics(nav)
print("基线: 年化 %.2f%% (+%.1f=%.2f%%) 回撤 %.2f%% Calmar %.3f 半区差 %.2fpp"
      % (m0["年化"], UNCOUNTED, m0["年化"] + UNCOUNTED, m0["回撤"], m0["Calmar"],
         half_gap(nav)))

print("\n########## §E-1 单腿 m3 的入场月历平移（1.00/0.90，3M）##########")
print("  off  期数  年化     (+2.4)   回撤      Calmar  半区差   净     逐年")
rows = []
for off in range(6):
    d, a = leg_delta(nav, p, iv, LEGS, 3.0, 3, month_off=off)
    nav2 = nav + d
    if (nav2 <= 0).any():
        print("  %d  ---- 净值穿零，跳过" % off)
        continue
    mm = metrics(nav2)
    if not mm:
        continue
    yr = by_year(nav2)
    rows.append(dict(off=off, 年化=mm["年化"], 回撤=mm["回撤"], Calmar=mm["Calmar"],
                     gap=half_gap(nav2), net=(a["pay"] - a["prem"]) * 100,
                     prem=a["prem"] * 100, worst=min(yr.values())))
    print("  %d   %3d  %6.2f%%  %6.2f%%  %7.2f%%  %5.3f  %6.2fpp  %+6.1f%%  %s"
          % (off, a["periods"], mm["年化"], mm["年化"] + UNCOUNTED, mm["回撤"],
             mm["Calmar"], half_gap(nav2), (a["pay"] - a["prem"]) * 100,
             "/".join("%+.0f" % yr[y] for y in sorted(yr))))

if rows:
    df = pd.DataFrame(rows)
    print("\n  六档分布: 年化 %.2f%% ~ %.2f%% (中位 %.2f%%)  Calmar %.3f ~ %.3f (中位 %.3f)"
          % (df["年化"].min(), df["年化"].max(), df["年化"].median(),
             df["Calmar"].min(), df["Calmar"].max(), df["Calmar"].median()))
    print("  净收益分布: %+.1f%% ~ %+.1f%% (中位 %+.1f%%)   基线年化 %.2f%%"
          % (df["net"].min(), df["net"].max(), df["net"].median(), m0["年化"]))
    n_beat = int((df["年化"] + UNCOUNTED >= 40.0).sum())
    n_dd = int((df["回撤"].abs() <= 20.0).sum())
    print("  六档中 年化(+2.4)>=40%% 的有 %d/6，回撤<=20%% 的有 %d/6，两者同时 %d/6"
          % (n_beat, n_dd, int(((df["年化"] + UNCOUNTED >= 40.0)
                                & (df["回撤"].abs() <= 20.0)).sum())))

print("\n########## §E-2 同一平移下的 strike 宽度（看宽度结论是否也被日历污染）##########")
print("  off  short_k  年化(+2.4)  回撤     Calmar")
for off in (0, 1, 2):
    for sk in (0.90, 0.85, 0.80):
        d, _ = leg_delta(nav, p, iv, [(1.00, 1), (sk, -1)], 3.0, 3, month_off=off)
        nav2 = nav + d
        if (nav2 <= 0).any():
            continue
        mm = metrics(nav2)
        if not mm:
            continue
        print("  %d   %.2f     %6.2f%%   %7.2f%%  %5.3f"
              % (off, sk, mm["年化"] + UNCOUNTED, mm["回撤"], mm["Calmar"]))

print("\n########## §E-3 off 之外再加 tenor 平移（6M 是否同样脆）##########")
print("  off  tenor  年化(+2.4)  回撤     Calmar")
for off in (0, 1, 2):
    for tn in (3, 6):
        d, _ = leg_delta(nav, p, iv, LEGS, 3.0, tn, month_off=off)
        nav2 = nav + d
        if (nav2 <= 0).any():
            continue
        mm = metrics(nav2)
        if not mm:
            continue
        print("  %d   %dM     %6.2f%%   %7.2f%%  %5.3f"
              % (off, tn, mm["年化"] + UNCOUNTED, mm["回撤"], mm["Calmar"]))
