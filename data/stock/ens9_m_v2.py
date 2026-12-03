# -*- coding: utf-8 -*-
"""§BR 合并重搜 + 分布统计（判据 #49 的正确报法）

上一轮暴露两个问题：
 A. 「最差年 > 0」这条硬约束一直在比 2020 年 27 天残段（~+0.03%），近乎空转。
    改为：约束用**最差完整年**（剔除首个不足 60 日的残年），并单独报残年值。
 B. 搜索不稳定性 1.8pp（160 冷启动 26.34 vs 212 含暖启动 28.15）> 大多数被测效应。
    改为：400 起点（300 dirichlet + 全部暖启动），并**报可行起点的解分布**
    （中位/90 分位/打败 incumbent 的数量），不再只报单点。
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
SH = np.zeros(N)
for k in LEGS:
    if k.startswith('oil'):
        SH[I[k]] = 0.05 / TD - MU[I[k]]
SH[I['nq']] = 0.06 / TD - MU[I['nq']]
SH[I['gold']] = 0.03 / TD - MU[I['gold']]
SH[I['ind']] = 0.06 / TD - MU[I['ind']]

YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
# 只把天数 >= 60 的完整年纳入「最差完整年」
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
print('年度天数: ' + ' '.join('%d:%d' % (YU[i], NDAY[i]) for i in range(len(YU))))
print('完整年（>=60日）: %s' % [int(YU[i]) for i in FULL])
print()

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
    wy_full = min(yrs[i] for i in FULL)
    wy_stub = min(yrs[i] for i in range(len(YU)) if NDAY[i] < 60) if len(FULL) < len(YU) else None
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    return ann, dd, wy_full, wy_stub, abs(a1 - a2), yrs


def climb(w0, cap):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wyf, wys, hd, _ = ev(w)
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
                    a2, d2, wyf2, wys2, hd2, _ = ev(c)
                    if d2 >= -cap - 1e-9 and wyf2 > 0 and a2 > a + 1e-10:
                        w, a, d, wyf, wys, hd = c, a2, d2, wyf2, wys2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wyf, wys, hd


rng = np.random.default_rng(20261208)
START = [rng.dirichlet(np.ones(N)) for _ in range(300)]
nwarm = 0
for fp in ('_frontier_rebal_m.npz', '_frontier_m_old.npz', '_frontier_m_style.npz',
           '_frontier_m_low.npz', '_frontier_dd20.npz', '_frontier_glob2.npz',
           '_frontier_hd3_old.npz'):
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
            nwarm += 1
print('起点总数 %d（300 dirichlet + %d 暖启动）' % (len(START), nwarm))
print()
INCUMB = np.load('data/stock/_frontier_m_old.npz')['cap20']
INCUMB = INCUMB / INCUMB.sum()
ia, idd, iwyf, iwys, ihd, _ = ev(INCUMB)
print('incumbent（§23 定稿）: %.2f / %.2f / 完整最差年 %+.2f%% / 年化差 %.2f' % (ia, idd, iwyf, ihd))
print()
print('§BR cap20 · 月度归位 · fwd(6%) · 约束改为「最差完整年 > 0」')
print('%5s %8s %8s %9s %8s %7s %6s %6s %6s' % (
    'cap', '年化', '回撤', '最差完整年', '残年2020', '年化差', '腿数', '可行', '打败inc'))
keep = {}
for cap in (18, 20, 22):
    t0 = time.time()
    sols = []
    for w0 in START:
        w, a, d, wyf, wys, hd = climb(w0, float(cap))
        if d >= -cap - 1e-9 and wyf > 0:
            sols.append((a, d, wyf, wys, hd, w))
    if not sols:
        print('%5d 无可行解' % cap)
        continue
    sols.sort(key=lambda x: -x[0])
    a, d, wyf, wys, hd, w = sols[0]
    aa = np.array([s[0] for s in sols])
    print('%5d %8.2f %8.2f %8.2f%s %8.2f %7.2f %6d %6d %6d  (%.0fs)' % (
        cap, a, d, wyf, '%', wys, hd, int((w > 0.005).sum()), len(sols),
        int((aa > ia + 1e-9).sum()), time.time() - t0))
    print('      解分布: 中位 %.2f / 90分位 %.2f / 最高 %.2f / 最低 %.2f（跨度 %.2f）' % (
        np.median(aa), np.percentile(aa, 90), aa.max(), aa.min(), aa.max() - aa.min()))
    print('      ' + ' '.join('%s%.4f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.005))
    _, _, _, _, _, yrs = ev(w)
    print('      逐年: ' + ' '.join('%d %+7.2f%%' % (YU[i], yrs[i]) for i in range(len(YU))))
    keep['cap%d' % cap] = w
np.savez('data/stock/_frontier_m_v2.npz', legs=np.array(LEGS), period=np.array(['M']), **keep)
print()
print('§BR done')
