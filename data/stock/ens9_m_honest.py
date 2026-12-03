# -*- coding: utf-8 -*-
"""§BS 全腿诚实折价：把 `dlv`（512890 红利低波）等风格腿也按 6%/年折价

§BR 的新解把 `ind` 换成了 `dlv` 39.23%。但 `dlv` 是**红利低波风格 ETF**，
2023-2025 经历大幅重估，此前从未做过前瞻折价——这与第 33 方向（风格腿）
被证伪时暴露的是同一个漏洞（判据 #52：境内行业/风格 ETF 必须 6%/年折价）。

本脚本给出两档口径：
  宽松（旧）：只折 ind/nq/gold/油族
  诚实（新）：再折 dlv 6%/yr、soy 5%/yr（豆粕是商品，判据 #37 商品 5%）
并同时扫 dlv 的 0/2/4/6/8% 五档看拐点。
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
print('历史年化：' + '  '.join('%s %.1f%%' % (k, MU[I[k]] * TD * 100) for k in LEGS))
print()

YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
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

BASE = {'nq': 0.06, 'ind': 0.06, 'gold': 0.03, 'oil': 0.05, 'oil2': 0.05, 'oil3': 0.05,
        'oil4': 0.05, 'oil5': 0.05}


def make_sh(dlv=0.0, soy=0.0):
    SH = np.zeros(N)
    for k, d in BASE.items():
        SH[I[k]] = d / TD - MU[I[k]]
    SH[I['dlv']] = dlv / TD - MU[I['dlv']]
    SH[I['soy']] = soy / TD - MU[I['soy']]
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
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    yrs = []
    for i in range(len(YU)):
        ix = np.flatnonzero(YM[i])
        prev = nv[ix[0] - 1] if ix[0] > 0 else 1.0
        yrs.append((nv[ix[-1]] / prev - 1) * 100)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2), yrs


def climb(w0, cap, SH):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wy, hd, _ = ev(w, SH)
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
                    a2, d2, wy2, hd2, _ = ev(c, SH)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


rng = np.random.default_rng(20261209)
START = [rng.dirichlet(np.ones(N)) for _ in range(300)]
nw = 0
for fp in ('_frontier_m_v2.npz', '_frontier_m_old.npz', '_frontier_rebal_m.npz',
           '_frontier_m_low.npz', '_frontier_m_style.npz'):
    p = Path('data/stock') / fp
    if not p.exists():
        continue
    z = np.load(p)
    zl = list(z['legs']) if 'legs' in z.files else LEGS
    for k in z.files:
        if not k.startswith('cap'):
            continue
        v = np.asarray(z[k], float)
        if len(v) != len(zl):
            continue
        w0 = np.zeros(N)
        for j, nm in enumerate(zl):
            if nm in I:
                w0[I[nm]] += v[j]
        if w0.sum() > 0:
            START.append(w0 / w0.sum())
            nw += 1
print('起点 %d（300 dirichlet + %d 暖启动）' % (len(START), nw))
print()
print('§BS cap20 · 月度 · 最差完整年>0 · 扫 dlv 折价（soy 同步 5%）')
print('%7s %7s %8s %8s %9s %8s %6s %6s %6s   %s' % (
    'dlv折', 'soy折', '年化', '回撤', '最差完整年', '年化差', '腿数', '可行', 'dlv权', '主要腿'))
keep = {}
for dlv_d, soy_d in ((0.00, 0.00), (0.02, 0.05), (0.04, 0.05), (0.06, 0.05), (0.08, 0.05)):
    SH = make_sh(dlv_d, soy_d)
    sols = []
    for w0 in START:
        w, a, d, wy, hd = climb(w0, 20.0, SH)
        if d >= -20.0 - 1e-9 and wy > 0:
            sols.append((a, d, wy, hd, w))
    if not sols:
        print('%6.0f%% %6.0f%%  无可行解' % (dlv_d * 100, soy_d * 100))
        continue
    sols.sort(key=lambda x: -x[0])
    a, d, wy, hd, w = sols[0]
    print('%6.0f%% %6.0f%% %8.2f %8.2f %8.2f%s %8.2f %6d %6d %6.4f   %s' % (
        dlv_d * 100, soy_d * 100, a, d, wy, '%', hd, int((w > 0.01).sum()), len(sols),
        w[I['dlv']], ' '.join('%s%.3f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.01)))
    keep['dlv%d' % int(dlv_d * 100)] = w
    _, _, _, _, yrs = ev(w, SH)
    print('        逐年: ' + ' '.join('%d %+6.2f%%' % (YU[i], yrs[i]) for i in range(len(YU))))
np.savez('data/stock/_frontier_m_honest.npz', legs=np.array(LEGS), period=np.array(['M']), **keep)
print()
print('§BS done')
