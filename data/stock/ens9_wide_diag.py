# -*- coding: utf-8 -*-
"""§BC 定位 26.16 vs 27.04 的不一致：逐腿对比两种构造方式"""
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
    d['date'] = pd.to_datetime(d['date'])
    return d


x = rd('data/etf/_cross_etf_sina.parquet')
et = rd('data/etf/_bond_gold_sina.parquet')
cd = rd('data/etf/_leg_cand_sina.parquet')
c5 = rd('data/etf/_leg_cand5w.parquet')
c6 = rd('data/etf/_leg_cand5w2.parquet')
fs = [x, et, cd, c5, c6]
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])

LEGS16 = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb',
          'oil', 'oil2', 'oil3', 'oil4', 'oil5', 'ind', 'gz']
A = {'eq': (R, 'eq'), 'cmd': (R, 'cmd'), 'gold': (et, 'sh518880'), 'b5': (et, 'sh511010'),
     'bond': (et, 'sh511260'), 'nq': (x, 'sh513100'), 'soy': (cd, 'sz159985'),
     'dlv': (cd, 'sh512890'), 'sb': (cd, 'sh511360'), 'oil': (c5, 'sz162411'),
     'ind': (c5, 'sz164824'), 'gz': (c5, 'sh511020'), 'oil2': (c6, 'sz161129'),
     'oil3': (c6, 'sz162719'), 'oil4': (c6, 'sh501018'), 'oil5': (c6, 'sz160416')}


def sA(k):
    f, c = A[k]
    if c in ('eq', 'cmd'):
        return pd.Series(f[c].values, index=idx)
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[s.index.duplicated() == False].astype(float)
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)


CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'bond': 'sh511260', 'nq': 'sh513100',
        'soy': 'sz159985', 'dlv': 'sh512890', 'sb': 'sh511360', 'oil': 'sz162411',
        'ind': 'sz164824', 'gz': 'sh511020', 'oil2': 'sz161129', 'oil3': 'sz162719',
        'oil4': 'sh501018', 'oil5': 'sz160416'}


def sB(k):
    if k in ('eq', 'cmd'):
        return pd.Series(R[k].values, index=idx)
    g = pool[pool['code'] == CODE[k]].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)


print('§BC 逐腿对比（A=按指定 parquet 取，B=按合并 pool 首行取）')
print('%6s %10s %10s %12s %10s' % ('腿', 'A末值', 'B末值', '最大绝对差', '非零日差'))
bad = []
for k in LEGS16:
    a, b = sA(k), sB(k)
    d = (a - b).abs()
    print('%6s %10.6f %10.6f %12.3e %10d' % (k, (1 + a).prod(), (1 + b).prod(),
                                             d.max(), int((d > 1e-12).sum())))
    if d.max() > 1e-12:
        bad.append(k)
print()
print('不一致腿:', bad if bad else '无')
w = {'eq': 0.4225, 'cmd': 0.0873, 'dlv': 0.1977, 'soy': 0.0473, 'ind': 0.2344}
for tag, fn in (('A口径', sA), ('B口径', sB)):
    r = pd.Series(0.0, index=idx)
    for k, v in w.items():
        r = r + fn(k) * v
    inc = (1 + (ipo_pp(CAP, w['eq'], 'main') + div_pp(w['eq'])) / 100) ** (1 / TD) - 1
    MU = {k: fn(k).mean() for k in LEGS16}
    oils = [k for k in LEGS16 if k.startswith('oil')]
    OM = float(np.mean([MU[k] for k in oils]))
    sh = sum(w[k] * (0.05 / TD - OM) for k in oils if k in w)
    sh += w['nq'] * (0.06 / TD - MU['nq']) if 'nq' in w else 0.0
    r2 = r + inc + sh
    nv = (1 + r2).cumprod()
    print('%s  年化 %.2f%%  DD %.2f%%' % (tag, (nv.iloc[-1] ** (TD / len(r2)) - 1) * 100,
                                          (nv / nv.cummax() - 1).min() * 100))
print()
print('§BC done')
