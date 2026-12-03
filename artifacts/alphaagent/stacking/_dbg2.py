# -*- coding: utf-8 -*-
"""逐行复现 protect 内部，找出归零原因。"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd

def ncdf(x): return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
def bs_put(S, K, T, sig):
    if T <= 0 or sig <= 0: return max(K - S, 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return K * ncdf(-(d1 - sq)) - S * ncdf(-d1)

idx = pd.bdate_range("2024-01-02", "2024-12-31")
nav = pd.Series(1.0, index=idx)
crash = (idx >= "2024-07-01") & (idx <= "2024-07-31")
nav[crash] = np.linspace(1.0, 0.60, int(crash.sum()))
nav[nav.index > "2024-07-31"] = 0.60
nav = nav * (1 + np.linspace(0, 0.05, len(nav)))

print("nav head/tail:", nav.iloc[0], nav.iloc[-1], "min", nav.min())
sig = (nav.pct_change().rolling(250, min_periods=60).std()
       * math.sqrt(252)).bfill().fillna(0.25).clip(0.10, 1.20)
print("sig first/last:", sig.iloc[0], sig.iloc[-1])

tenor = 12
key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
print("key uniq:", np.unique(key))
roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
print("roll:", roll)
pos = {d: i for i, d in enumerate(idx)}
i0, i1 = pos[roll[0]], len(idx) - 1
N = nav.iloc[i0]; iv = float(sig.iloc[i0]) * 1.10
T_full = (idx[i1] - idx[i0]).days / 365.0
prem = bs_put(1.0, 1.0, T_full, iv)
print("i0=%d i1=%d N=%.4f iv=%.4f T_full=%.4f prem=%.4f" % (i0, i1, N, iv, T_full, prem))
for d in (idx[i1 - 3], idx[i1 - 1], idx[i1]):
    i = pos[d]
    T_rem = max((idx[i1] - d).days, 0) / 365.0
    S = nav.iloc[i] / N
    v = bs_put(S, 1.0, T_rem, iv)
    print("  %s S=%.4f T_rem=%.4f v=%.4f  net=%.4f" % (d.date(), S, T_rem, v, v - prem))
