# -*- coding: utf-8 -*-
"""5h 附：§C 分档滚动的会计核对 —— 权利金/赔付是否与单腿可比。
若 prem 一致而 pay 差异大 -> 是赔付落点差异（真结论）；否则是分档实现 bug。"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from ens9_index_put_real import NAV_CACHE
from ens9_put_finance import W, IDX4, QV4, _prep, leg_delta

warnings.filterwarnings("ignore")

nav = pd.read_parquet(NAV_CACHE)["nav"].loc[W[0]:W[1]]
ix5 = pd.read_parquet(IDX4).astype(float)
qv5 = pd.read_parquet(QV4)
p, iv = _prep(nav, ix5["kcb"], qv5["kcb"])
LEGS = [(1.00, 1), (0.90, -1)]

print("mult=3，3M，1.00/0.90   权利金累计  赔付累计   净      期数")
d, a = leg_delta(nav, p, iv, LEGS, 3.0, 3)
print("单腿 m3                %8.1f%% %9.1f%% %+7.1f%%  %3d"
      % (a["prem"] * 100, a["pay"] * 100, (a["pay"] - a["prem"]) * 100, a["periods"]))

tp = tpay = 0.0
tk = 0
for k in (0, 1, 2):
    dk, ak = leg_delta(nav, p, iv, LEGS, 1.0, 3, month_off=k)
    tp += ak["prem"]
    tpay += ak["pay"]
    tk += ak["periods"]
    print("  档%d (off=%d) m1        %8.1f%% %9.1f%% %+7.1f%%  %3d"
          % (k, k, ak["prem"] * 100, ak["pay"] * 100, (ak["pay"] - ak["prem"]) * 100,
             ak["periods"]))
print("分档合计 (=m3)         %8.1f%% %9.1f%% %+7.1f%%  %3d"
      % (tp * 100, tpay * 100, (tpay - tp) * 100, tk))

print("\n判读：权利金应约等于单腿（209%%），期数应约等于 3x18=54。")
print("若权利金明显偏高 -> 分档重复收费（bug）；若一致而赔付偏低 -> 赔付落点差异（真结论）。")

# 逐期明细：单腿 vs 三档合计（按到期结算的现金流）
print("\n单腿逐期净现金流（占当期净值，pp）：")
idx = nav.index
postot = {}
pos = {v: i for i, v in enumerate(idx)}
key = idx.year * 100 + ((idx.month - 1) // 3 + 1)
roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
print("  期起        期终        权利金  赔付    净")
for j, d0 in enumerate(roll):
    i0 = pos[d0]
    i1 = pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1
    if i1 <= i0:
        continue
    seg = d.iloc[i0:i1 + 1]
    # 净变化 = delta 期末 - 期初
    print("  %s  %s  %s" % (d0.date(), idx[i1].date(),
                            "%+7.2f" % ((seg.iloc[-1] - seg.iloc[0]) / nav.iloc[i0] * 100)))
