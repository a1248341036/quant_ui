# -*- coding: utf-8 -*-
"""§BM 月度定稿解的完整画像：逐年收益、后半段 DD、5 万下单表、`ind` 折价两档。"""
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
NAME = {'eq': 'ens9 top10 等权（A股）', 'cmd': '159980有色+159981能化', 'gold': '518880 黄金',
        'b5': '511010 国债5年', 'nq': '513100 纳指', 'dlv': '512890 红利低波',
        'soy': '159985 豆粕', 'bond': '511260 十年国债', 'sb': '511360 短融',
        'oil': '162411 华宝油气', 'oil2': '161129 国泰商品', 'oil3': '162719 广发石油',
        'oil4': '501018 南方原油', 'ind': '164824 印度基金', 'oil5': '160416 华安石油',
        'gz': '511020 活跃国债'}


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
for sh in (SHh, SHf):
    sh[I['nq']] = 0.06 / TD - MU[I['nq']]
    sh[I['gold']] = 0.03 / TD - MU[I['gold']]
SHf[I['ind']] = 0.06 / TD - MU[I['ind']]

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


WMM = build_wm('M')
WMQ = build_wm('Q')


def navpath(w, WM, key, sh):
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
        seg = WM[t:u + 1] @ w
        k = np.arange(1, u - t + 2)
        nv[t:u + 1] = cur * (1.0 + seg) * (1.0 + C) ** k
        cur = nv[u]
        t = u + 1
    return nv


def detail(w, WM, key, sh, tag):
    nv = navpath(w, WM, key, sh)
    prv = np.concatenate([[1.0], nv])[:-1]
    pr = nv / prv - 1.0
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    nv2 = nv[N1:]
    dd2 = float((nv2 / np.maximum.accumulate(nv2) - 1).min() * 100)
    ys = []
    for i in range(len(YU)):
        seg = nv[YM[i]]
        ys.append((YU[i], (seg[-1] / (seg[0] / (1 + pr[YM[i]][0])) - 1) * 100, int(YM[i].sum())))
    print('--- %s ---' % tag)
    print('  年化 %.2f%%  回撤 %.2f%%  前半年化 %.2f%%  后半年化 %.2f%%  年化差 %.2f  后半段DD %.2f%%' % (
        ann, dd, a1, a2, abs(a1 - a2), dd2))
    print('  逐年: ' + ' | '.join('%d %+7.2f%%(%d日)' % (y, v, n) for y, v, n in ys))
    return ann, dd, abs(a1 - a2), min(v for _, v, _ in ys)


wM = np.load('data/stock/_frontier_rebal_m.npz')['cap20']
wM = wM / wM.sum()
wQ = np.load('data/stock/_frontier_rebal_q.npz')['cap20']
wQ = wQ / wQ.sum()
print('§BM 月度定稿解（cap20，fwd 折价）画像')
print('权重: ' + ' '.join('%s %.4f' % (LEGS[i], wM[i]) for i in range(N) if wM[i] > 0.005))
print()
detail(wM, WMM, 'M', SHf, '月度归位 · fwd 折价（定稿）')
detail(wM, WMM, 'M', SHh, '月度归位 · hist 折价（对齐旧 27.04 口径）')
detail(wQ, WMQ, 'Q', SHf, '季度归位 · fwd 折价（备选）')
print()
print('5 万下单表（月度定稿，TARGET=50000）')
tot = 0
rows = []
for i in range(N):
    if wM[i] > 0.005:
        rows.append((LEGS[i], wM[i], wM[i] * CAP))
rows.sort(key=lambda x: -x[2])
for k, wt, amt in rows:
    print('  %-6s %-28s %6.2f%%  %9.0f 元' % (k, NAME[k], wt * 100, amt))
    tot += amt
print('  剩余现金 %.0f 元（%.2f%%，放 511360 或逆回购）' % (CAP - tot, (CAP - tot) / CAP * 100))
print()
print('§BM done')
