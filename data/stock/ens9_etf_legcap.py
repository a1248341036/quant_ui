# -*- coding: utf-8 -*-
"""§BW 单腿权重上限：定稿把 92% 放在两条腿（eq 46% + dlv 46%），代价是多少

§BV 的纯 ETF 定稿是 eq .4633 + dlv .4560，两条腿占 92%。这不是"分散组合"，
是"两个 beta 的二选一加权"。本脚本扫单腿上限 30/35/40/45/50/无上限，
看强制分散要付多少年化——这是唯一还没量化的执行风险维度。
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

LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}
NAME = {'eq': 'ens9 top10', 'cmd': '159980/159981 商品', 'gold': '518880 黄金',
        'b5': '511010 国债5年', 'nq': '513100 纳指', 'dlv': '512890 红利低波',
        'soy': '159985 豆粕', 'bond': '511260 十年国债', 'sb': '511360 短融',
        'gz': '511020 活跃国债'}
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}
NO_DISC = ('eq',)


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
SH = np.array([0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])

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


def ev(w):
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
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2), yrs, nv


def climb(w0, cap, legcap):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    if legcap is not None:
        w = np.minimum(w, legcap)
        w /= w.sum()
    a, d, wy, hd, _, _ = ev(w)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(90):
            imp = False
            for i in range(N):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c.sum() <= 0:
                        continue
                    if legcap is not None and c[i] > legcap + 1e-12:
                        continue
                    c /= c.sum()
                    if legcap is not None and c.max() > legcap + 1e-9:
                        continue
                    a2, d2, wy2, hd2, _, _ = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


rng = np.random.default_rng(20261212)
START = [rng.dirichlet(np.ones(N)) for _ in range(300)]
z = np.load('data/stock/_frontier_m_etf.npz')
zl = list(z['legs'])
for k in z.files:
    if not k.startswith('cap'):
        continue
    v = np.asarray(z[k], float)
    w0 = np.zeros(N)
    for j, nm in enumerate(zl):
        if nm in I:
            w0[I[nm]] += v[j]
    if w0.sum() > 0:
        START.append(w0 / w0.sum())
print('起点 %d' % len(START))
print()
print('§BW 纯 ETF · cap20 · 月度 · 单腿权重上限扫描')
print('%8s %8s %8s %9s %8s %7s %8s %6s   %s' % (
    '单腿上', '年化', '回撤', '最差完整年', '年化差', 'Calmar', '最大腿权', '可行', '主要腿'))
keep = {}
for lc in (None, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25):
    sols = []
    for w0 in START:
        w, a, d, wy, hd = climb(w0, 20.0, lc)
        if d >= -20.0 - 1e-9 and wy > 0 and (lc is None or w.max() <= lc + 1e-9):
            sols.append((a, d, wy, hd, w))
    if not sols:
        print('%8s 无可行解' % ('无' if lc is None else '%.0f%%' % (lc * 100)))
        continue
    sols.sort(key=lambda x: -x[0])
    a, d, wy, hd, w = sols[0]
    print('%8s %8.2f %8.2f %8.2f%s %8.2f %7.3f %7.3f %6d   %s' % (
        '无' if lc is None else '%.0f%%' % (lc * 100), a, d, wy, '%', hd, a / abs(d),
        w.max(), len(sols),
        ' '.join('%s%.3f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.01)))
    keep['lc%s' % ('none' if lc is None else int(lc * 100))] = w
np.savez('data/stock/_frontier_etf_legcap.npz', legs=np.array(LEGS), period=np.array(['M']), **keep)

best = keep.get('lc40')
if best is not None:
    ann, dd, wy, hd, yrs, nv = ev(best)
    rt = np.diff(nv) / nv[:-1]
    print()
    print('=== 单腿≤40%% 版 5 万下单表 ===')
    print('年化 %.2f%%  回撤 %.2f%%  夏普 %.3f  年化差 %.2f  最差完整年 %+.2f%%' % (
        ann, dd, float(rt.mean() / rt.std() * np.sqrt(TD)), hd, wy))
    print('逐年: ' + ' '.join('%d %+7.2f%%' % (YU[i], yrs[i]) for i in range(len(YU))))
    rows = sorted([(LEGS[i], best[i], best[i] * CAP) for i in range(N) if best[i] > 0.005],
                  key=lambda x: -x[2])
    tot = 0
    for k, wt, amt in rows:
        print('  %-5s %-20s %6.2f%%  %8.0f 元' % (k, NAME[k], wt * 100, amt))
        tot += amt
    print('  %-5s %-20s %6.2f%%  %8.0f 元' % ('现金', '—', (CAP - tot) / CAP * 100, CAP - tot))
print()
print('§BW done')
