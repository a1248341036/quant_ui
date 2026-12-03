# -*- coding: utf-8 -*-
"""§BD 修正腿顺序后的 apples-to-apples 全表

§BC 发现：所有旧 npz 的 16 维权重向量里，`ind` 在索引 13、`oil5` 在 14
（与"文档里的规范顺序"相反）。新脚本按 14 索引解包 → 23.44% 权重被误配到 oil5，
导致 27.04 被算成 26.16。本脚本用正确顺序重算，并对 29 腿解做同一口径对比。

两套口径：
  hist : 只有 oils/nq/gold 做前瞻折价（= 旧 headline 口径）
  fwd  : + spx/de/nky/hst/china/ind 折 6%/年、cu/silver 折 5%/年、固收腿不做久期外推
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
    d['date'] = pd.to_datetime(d['date'])
    return d


fs = [rd(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                     'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                     'data/etf/_leg_cand5w2.parquet']]
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])

# 旧 16 腿，按 npz 里的真实索引顺序（ind 在 13）
OLD = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb',
       'oil', 'oil2', 'oil3', 'oil4', 'ind', 'oil5', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'oil': 'sz162411',
        'oil2': 'sz161129', 'oil3': 'sz162719', 'oil4': 'sh501018',
        'ind': 'sz164824', 'oil5': 'sz160416', 'gz': 'sh511020'}
NEW = {'csi500': 'sh510500', 'bond3': 'sh511220', 'cb': 'sh511380', 'cu': 'sh512400',
       'china': 'sh513050', 'nky': 'sh513520', 'kc50': 'sh588000', 'hst': 'sz159920',
       'csi1000': 'sh512100', 'de': 'sh513030', 'spx': 'sh513500', 'cyb': 'sz159915',
       'silver': 'sz161226'}
LEGS = OLD + list(NEW)
N = len(LEGS)
I = {k: i for i, k in enumerate(LEGS)}


def legmat(code):
    g = pool[pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values


C = {'eq': R['eq'].values, 'cmd': R['cmd'].values}
for k, code in CODE.items():
    C[k] = legmat(code)
for k, code in NEW.items():
    C[k] = legmat(code)
DF = np.column_stack([C[k] for k in LEGS])
MU = DF.mean(0)
oils = [I[k] for k in LEGS if k.startswith('oil')]
OILMU = float(MU[oils].mean())
EQ = I['eq']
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


def SH(mode):
    v = np.zeros(N)
    for i in oils:
        v[i] = 0.05 / TD - MU[i]
    v[I['nq']] = 0.06 / TD - MU[I['nq']]
    v[I['gold']] = 0.03 / TD - MU[I['gold']]
    if mode == 'fwd':
        for k in ('spx', 'de', 'nky', 'hst', 'china', 'ind'):
            v[I[k]] = 0.06 / TD - MU[I[k]]
        for k in ('cu', 'silver'):
            v[I[k]] = 0.05 / TD - MU[I[k]]
        for k in ('bond3', 'cb', 'b5', 'bond', 'gz', 'sb'):
            v[I[k]] = 0.0
    return v


def rep(name, w, sh):
    w = np.asarray(w, float)
    w = w / w.sum()
    pr = DF @ w + incL(w[EQ]) + float(w @ sh)
    nv = np.cumprod(1 + pr)
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(pr)) - 1) * 100)
    wy = min(float(nv[YM[i]][-1] / (nv[YM[i]][0] / (1 + pr[YM[i]][0])) - 1) * 100 for i in range(len(YU)))
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(pr) - N1)) - 1) * 100
    ys = np.array([np.prod(1 + pr[YM[i]]) - 1 for i in range(len(YU))])
    print('%-26s %7.2f %8.2f %8.2f %6.2f %8.3f %5d/%d %4d' % (
        name, ann, dd, a1, abs(a1 - a2), wy, (ys > 0).sum(), len(ys), int((w > 0.0005).sum())))
    return ann, dd


def pad(z):
    o = np.zeros(N)
    o[:16] = z
    return o


print('§BD 修正腿顺序（ind@13, oil5@14）  样本 %d 日 %s~%s' % (len(idx), idx[0].date(), idx[-1].date()))
print('%-26s %7s %8s %8s %6s %8s %6s %4s' % ('', '年化', '回撤', '前半年化', '年化差', '最差年', '正年', '腿'))
oldsrc = {}
for p in ('_frontier_dd20.npz', '_frontier_glob.npz', '_frontier_glob2.npz'):
    fp = Path('data/stock') / p
    if not fp.exists():
        continue
    z = np.load(fp)
    for k in z.files:
        if k.startswith('cap') and len(z[k]) == 16:
            oldsrc.setdefault(k, z[k])
zh = np.load('data/stock/_frontier_wide_hist.npz')
zf = np.load('data/stock/_frontier_wide_fwd.npz')

for mode in ('hist', 'fwd'):
    sh = SH(mode)
    print()
    print('===== 折价口径 %s =====' % mode)
    for cap in (18, 20, 22, 25, 28, 32, 34, 36):
        k = 'cap%d' % cap
        if k in oldsrc:
            rep('旧16腿 %s' % k, pad(oldsrc[k]), sh)
        if k in zh.files:
            rep('新29腿 hist搜 %s' % k, zh[k], sh)
        if k in zf.files:
            rep('新29腿 fwd搜 %s' % k, zf[k], sh)
print()
print('§BD done')
