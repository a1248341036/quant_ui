# -*- coding: utf-8 -*-
"""§BL 4x4 交叉矩阵：把每种归位日程搜出的 cap20 权重，放到每一种日程下评估。

判据：
  - 若"对角线最优"（每套权重只在它自己的日程下最好）=> 那是**路径拟合**，
    年化随归位次数减少而单调上升（26.91/28.06/29.26/29.86）就是自由度，不是改进。
  - 若月度权重在**所有**日程下都不差于每日权重 => 权重本身更好，
    每日归位是在毁灭价值（每天把涨的腿卖出去买跌的腿）。

同时给出 hist / fwd 两套折价口径，与已发布的 27.04 对齐。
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
oils = [I[k] for k in LEGS if k.startswith('oil')]
SHh = np.zeros(N)
SHf = np.zeros(N)
for i in oils:
    SHh[i] = 0.05 / TD - MU[i]
    SHf[i] = 0.05 / TD - MU[i]
for sh, extra in ((SHh, ()), (SHf, ('ind',))):
    for k in ('nq',):
        sh[I[k]] = 0.06 / TD - MU[I[k]]
    sh[I['gold']] = 0.03 / TD - MU[I['gold']]
    for k in extra:
        sh[I[k]] = 0.06 / TD - MU[I[k]]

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


def build_wm(period):
    per = pd.Series(idx).dt.to_period(period).values
    WM = np.zeros_like(DF)
    W = np.ones((len(idx), N))
    for t in range(len(idx)):
        W[t] = (1.0 + DF[t]) if (t == 0 or per[t] != per[t - 1]) else W[t - 1] * (1.0 + DF[t])
        WM[t] = W[t] - 1.0
    return WM


WM = {'D': DF, 'M': build_wm('M'), 'Q': build_wm('Q'), 'Y': build_wm('Y')}


def navpath(w, key, sh):
    C = incL(w[I['eq']]) + float(w @ sh)
    if key == 'D':
        return np.cumprod(1.0 + DF @ w + C)
    per = pd.Series(idx).dt.to_period(key).values
    nv = np.ones(len(idx))
    cur = 1.0
    t = 0
    n = len(idx)
    while t < n:
        u = t
        while u + 1 < n and per[u + 1] == per[t]:
            u += 1
        seg = WM[key][t:u + 1] @ w
        k = np.arange(1, u - t + 2)
        nv[t:u + 1] = cur * (1.0 + seg) * (1.0 + C) ** k
        cur = nv[u]
        t = u + 1
    return nv


def ev(w, key, sh):
    nv = navpath(w, key, sh)
    prv = np.concatenate([[1.0], nv])[:-1]
    pr = nv / prv - 1.0
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    wy = min(float(nv[YM[i]][-1] / (nv[YM[i]][0] / (1 + pr[YM[i]][0])) - 1) * 100
             for i in range(len(YU)))
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    return ann, dd, abs(a1 - a2), wy


W = {}
for key in ('d', 'm', 'q', 'y'):
    z = np.load('data/stock/_frontier_rebal_%s.npz' % key)
    W[key.upper()] = z['cap20']
W['DAILY_OLD'] = np.load('data/stock/_frontier_dd20.npz')['cap20']

print('§BL 4x4 交叉矩阵（cap20 档，fwd 折价口径）')
print('行 = 权重从哪个日程搜出来；列 = 用哪个日程执行')
print('%-12s %18s %18s %18s %18s' % ('', '每日执行', '月度执行', '季度执行', '年度执行'))
for rk in ('DAILY_OLD', 'D', 'M', 'Q', 'Y'):
    w = W[rk] / np.asarray(W[rk], float).sum()
    cells = []
    for ck in ('D', 'M', 'Q', 'Y'):
        ann, dd, hd, wy = ev(w, ck, SHf)
        cells.append('%6.2f/%6.2f' % (ann, dd))
    print('%-12s %18s %18s %18s %18s' % (rk, *cells))

print()
print('同一个矩阵，hist 折价口径（与已发布 27.04 对齐）')
print('%-12s %18s %18s %18s %18s' % ('', '每日执行', '月度执行', '季度执行', '年度执行'))
for rk in ('DAILY_OLD', 'D', 'M', 'Q', 'Y'):
    w = W[rk] / np.asarray(W[rk], float).sum()
    cells = []
    for ck in ('D', 'M', 'Q', 'Y'):
        ann, dd, hd, wy = ev(w, ck, SHh)
        cells.append('%6.2f/%6.2f' % (ann, dd))
    print('%-12s %18s %18s %18s %18s' % (rk, *cells))

print()
print('月度解 cap20 的所有四日程细节（fwd）')
w = W['M'] / np.asarray(W['M'], float).sum()
print('  权重: ' + ' '.join('%s%.4f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.005))
for ck in ('D', 'M', 'Q', 'Y'):
    ann, dd, hd, wy = ev(w, ck, SHf)
    ann2, dd2, hd2, wy2 = ev(w, ck, SHh)
    print('  %s执行: fwd %6.2f / %7.2f / 年化差 %5.2f / 最差年 %+7.3f   |  hist %6.2f / %7.2f' % (
        ck, ann, dd, hd, wy, ann2, dd2))
print()
print('§BL done')
