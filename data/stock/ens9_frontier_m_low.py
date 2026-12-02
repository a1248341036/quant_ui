# -*- coding: utf-8 -*-
"""§BO 低回撤档 × 杠杆：月度日程下重测「40%/20% 只差资金」这个结论

§㉖ 的结论是「2.05 倍杠杆即 40.79%/−19.81% 双过，但 5 万拿不到」。
那是在**每日归位**口径下算的。§22 证明日频把回撤放大了 1.0~2.4pp，
而**回撤被放大 = 杠杆倍数被低估**。所以月度口径下低档解的回撤更薄
=> 可加杠杆更高 => 或许能突破 40%。

杠杆下的换算（严格）：
  设基础解年化 a、回撤 d、融资成本 c（国债 ETF 质押回购 2.3%/年）。
  k 倍杠杆岁: 年化 = k·a − (k−1)·c，回撤 ≈ k·|d|（忽略融资成本对回撤的二阶影响）。
  锁 |DD| ≤ 20% => k_max = 20/|d|，年化 = k_max·a − (k_max−1)·c。
  同时也报 k=1.14（5 万可执行的质押回购上限）下的数字。
"""
import pandas as pd, numpy as np, sys, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

TD = 252.0
CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index
REPO = 0.023


def rd(p):
    d = pd.read_parquet(p)
    if 'date' in d.columns:
        d['date'] = pd.to_datetime(d['date'])
    return d


fs = [rd(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                     'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                     'data/etf/_leg_cand5w2.parquet']]
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])
LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb',
        'oil', 'oil2', 'oil3', 'oil4', 'ind', 'oil5', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'oil': 'sz162411',
        'oil2': 'sz161129', 'oil3': 'sz162719', 'oil4': 'sh501018',
        'ind': 'sz164824', 'oil5': 'sz160416', 'gz': 'sh511020'}


def legmat(code):
    g = pool[pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values


N = len(LEGS)
DF = np.column_stack([pd.Series(R['eq'].values, index=idx).values,
                      pd.Series(R['cmd'].values, index=idx).values] +
                     [legmat(CODE[k]) for k in LEGS[2:]])
MU = DF.mean(0)
I = {k: i for i, k in enumerate(LEGS)}
oils = [I[k] for k in LEGS if k.startswith('oil')]
SH = np.zeros(N)
for i in oils:
    SH[i] = 0.05 / TD - MU[i]
SH[I['nq']] = 0.06 / TD - MU[I['nq']]
SH[I['gold']] = 0.03 / TD - MU[I['gold']]
SH[I['ind']] = 0.06 / TD - MU[I['ind']]

YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
N1 = len(idx) // 2
INC = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
       for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC[lo] if lo == hi else INC[lo] + (e - lo) / (hi - lo) * (INC[hi] - INC[lo])


per = pd.Series(idx).dt.to_period('M').values
WM = np.zeros_like(DF)
W = np.ones((len(idx), N))
for t in range(len(idx)):
    W[t] = (1.0 + DF[t]) if (t == 0 or per[t] != per[t - 1]) else W[t - 1] * (1.0 + DF[t])
    WM[t] = W[t] - 1.0
SEGS = []
t = 0
while t < len(idx):
    u = t
    while u + 1 < len(idx) and per[u + 1] == per[t]:
        u += 1
    SEGS.append((t, u))
    t = u + 1


def ev(w):
    C = incL(w[I['eq']]) + float(w @ SH)
    nv = np.ones(len(idx))
    cur = 1.0
    for a, b in SEGS:
        sg = WM[a:b + 1] @ w
        k = np.arange(1, b - a + 2)
        nv[a:b + 1] = cur * (1.0 + sg) * (1.0 + C) ** k
        cur = nv[b]
    prv = np.concatenate([[1.0], nv])[:-1]
    pr = nv / prv - 1.0
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    wy = min(float(nv[YM[i]][-1] / (nv[YM[i]][0] / (1 + pr[YM[i]][0])) - 1) * 100
             for i in range(len(YU)))
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    return ann, dd, wy, abs(a1 - a2)


def climb(w0, cap):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wy, hd = ev(w)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(90):
            imp = False
            for i in range(N):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c[i] > 1 or c.sum() <= 0:
                        continue
                    c /= c.sum()
                    a2, d2, wy2, hd2 = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


rng = np.random.default_rng(20261206)
START = [rng.dirichlet(np.ones(N)) for _ in range(200)]
pref = {'cls': 0}
print('§BO 月度日程 · 低回撤档 × 杠杆（fwd 折价，融资成本 %.1f%%/年）' % (REPO * 100))
print('%5s %8s %8s %8s %6s %5s | %6s %8s | %6s %8s' % (
    'DD档', '年化', '回撤', '年化差', '最差年', '腿数', 'k@20', '杠杆年化', 'k1.14', '年化'))
keep = {}
for cap in (6, 8, 10, 12, 14, 16, 20):
    best = None
    bestw = None
    nf = 0
    for w0 in START:
        w, a, d, wy, hd = climb(w0, float(cap))
        if d >= -cap - 1e-9 and wy > 0:
            nf += 1
            if best is None or a > best:
                best, bestw = a, w
    if bestw is None:
        print('%5d  无可行解（%d/%d）' % (cap, nf, len(START)))
        continue
    ann, dd, wy, hd = ev(bestw)
    kmax = 20.0 / abs(dd)
    annlev = kmax * ann - (kmax - 1) * REPO * 100
    ann114 = 1.14 * ann - 0.14 * REPO * 100
    print('%5d %8.2f %8.2f %8.2f %6.2f %5d | %6.2f %8.2f | %6.2f %8.2f   (可行 %d/%d)' % (
        cap, ann, dd, hd, wy, int((bestw > 0.005).sum()), kmax, annlev, 1.14, ann114, nf, len(START)))
    print('      ' + ' '.join('%s%.4f' % (LEGS[i], bestw[i]) for i in range(N) if bestw[i] > 0.005))
    keep['cap%d' % cap] = bestw
np.savez('data/stock/_frontier_m_low.npz', legs=np.array(LEGS), period=np.array(['M']), **keep)
print()
print('注：k@20 = 20/|DD| 是「锁死 20%% 回撤」所需杠杆；k=1.14 是 5 万质押回购的实际上限。')
print('§BO done')
