# -*- coding: utf-8 -*-
"""§BQ 对 `ind`（印度基金 164824，权重 27.06%）做五档前瞻折价敏感性

判据 #38/#52 要求：任何"某腿抬高了前沿"的结论，必须在 0/2/4/6/8%/年
五档前瞻折价下都能站住。`ind` 历史年化远高于 6%，本轮全部 headline 都在
6%/年折价下取得——但 6% 是不是够保守，必须扫出来看拐点在哪。
"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

TD = 252.0
CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index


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
print('腿的历史年化：')
for k in ('eq', 'ind', 'nq', 'dlv', 'soy', 'cmd', 'gold'):
    print('  %-5s %7.2f%%   r_fwd@6%% = %+7.2f%%' % (k, MU[I[k]] * TD * 100, (0.06 / TD - MU[I[k]]) * TD * 100))
print()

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


def make_sh(d_ind, d_nq=0.06, d_gold=0.03, d_oil=0.05):
    SH = np.zeros(N)
    for k in LEGS:
        if k.startswith('oil'):
            SH[I[k]] = d_oil / TD - MU[I[k]]
    SH[I['nq']] = d_nq / TD - MU[I['nq']]
    SH[I['gold']] = d_gold / TD - MU[I['gold']]
    SH[I['ind']] = d_ind / TD - MU[I['ind']]
    return SH


def ev(w, SH):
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


def climb(w0, cap, SH):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wy, hd = ev(w, SH)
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
                    a2, d2, wy2, hd2 = ev(c, SH)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


rng = np.random.default_rng(20261207)
START = [rng.dirichlet(np.ones(N)) for _ in range(160)]
print('§BQ `ind` 五档前瞻折价 · 月度归位 · cap20（fwd 其余腿固定：nq 6% / gold 3% / 油 5%）')
print('%8s %8s %8s %7s %8s %6s %6s   %s' % ('ind折价', '年化', '回撤', '年化差', '最差年', 'ind权重', '可行', '腿'))
keep = {}
for d in (0.08, 0.06, 0.04, 0.02, 0.00):
    SH = make_sh(d)
    best = None
    bestw = None
    nf = 0
    for w0 in START:
        w, a, dd_, wy, hd = climb(w0, 20.0, SH)
        if dd_ >= -20.0 - 1e-9 and wy > 0:
            nf += 1
            if best is None or a > best:
                best, bestw = a, w
    if bestw is None:
        print('%7.0f%% 无可行解（%d/%d）' % (d * 100, nf, len(START)))
        continue
    ann, dd_, wy, hd = ev(bestw, SH)
    print('%7.0f%% %8.2f %8.2f %7.2f %8.3f %6.4f %4d/%d   %s' % (
        d * 100, ann, dd_, hd, wy, bestw[I['ind']], nf, len(START),
        ' '.join('%s%.3f' % (LEGS[i], bestw[i]) for i in range(N) if bestw[i] > 0.02)))
    keep['ind%d' % int(d * 100)] = bestw
print()
print('§BQ done')
