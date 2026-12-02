# -*- coding: utf-8 -*-
"""把 protect 的 delta 打出来。"""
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
def bs_call(S, K, T, sig):
    if T <= 0 or sig <= 0: return max(S - K, 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return S * ncdf(d1) - K * ncdf(d1 - sq)

idx = pd.bdate_range("2024-01-02", "2024-12-31")
nav = pd.Series(1.0, index=idx)
crash = (idx >= "2024-07-01") & (idx <= "2024-07-31")
nav[crash] = np.linspace(1.0, 0.60, int(crash.sum()))
nav[nav.index > "2024-07-31"] = 0.60
nav = nav * (1 + np.linspace(0, 0.05, len(nav)))

k_put, iv_mult, k_call, tenor = 1.00, 1.10, None, 12
ret = nav.pct_change()
sig = (ret.rolling(250, min_periods=60).std() * math.sqrt(252))
sig = sig.bfill().fillna(0.25).clip(0.10, 1.20)
key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
delta = np.zeros(len(idx))
pos = {d: i for i, d in enumerate(idx)}
for j, d0 in enumerate(roll):
    i0 = pos[d0]
    i1 = pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1
    if i1 <= i0:
        continue
    N = nav.iloc[i0]
    s = float(sig.iloc[i0]); iv = s * iv_mult
    days = (idx[i1] - idx[i0]).days or 30
    T_full = days / 365.0
    prem = bs_put(1.0, k_put, T_full, iv) * N
    prev_val = prem
    print("period i0=%d..%d N=%.4f iv=%.4f prem=%.4f" % (i0, i1, N, iv, prem))
    for i in range(i0, i1 + 1):
        T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
        S = nav.iloc[i] / N
        v = bs_put(S, k_put, T_rem, iv) * N
        delta[i] += v - prev_val
        prev_val = v
print("delta[0]=%.6f delta[130]=%.4f delta[-1]=%.4f" % (delta[0], delta[130], delta[-1]))
out = nav + pd.Series(delta, index=idx)
print("out[-1]=%.4f  nav[-1]=%.4f" % (out.iloc[-1], nav.iloc[-1]))
