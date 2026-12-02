# -*- coding: utf-8 -*-
"""§BF 风格/行业 ETF 腿能不能把 DD20 前沿推过 27.04？

预声明规则（先定规则再看结果，判据 #48 的反面用法）：
  ① 候选 = §BE 筛选里 cov>=99.8% & ann>5% & dd>-40% & px<=100 & |corr(eq)|<0.25
  ② 去重：按 |corr(eq)| 升序，只接受与已接受腿 |corr| < 0.85 的（避免同一押注买 5 遍）
  ③ 折价口径沿用 fwd（境外 6%、商品 5%、固收不做久期外推）
  ④ 前沿搜索 800 起点 + 旧解预热，判据 #49

对照组：同一搜索、同一口径、不含新腿（复算旧 16 腿前沿）。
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
                     'data/etf/_leg_cand5w2.parquet', 'data/etf/_style_legs.parquet']]
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])
OLD = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb',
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
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)


C = {'eq': pd.Series(R['eq'].values, index=idx), 'cmd': pd.Series(R['cmd'].values, index=idx)}
for k, code in CODE.items():
    C[k] = legmat(code)

S = pd.read_parquet('data/stock/_leg_screen.parquet')
cand = S[(S['cov'] >= 99.8) & (S['ann'] > 5) & (S['dd'] > -40) & (S['px'] <= 100) &
         (S['corr'].abs() < 0.25)].copy()
cand = cand.reindex(cand['corr'].abs().sort_values().index)
print('§BF 候选 %d 只（规则 ①）' % len(cand))
sel = []
for _, r in cand.iterrows():
    c = r['code']
    if c in C:
        continue
    s = legmat(c)
    if s.abs().sum() == 0:
        continue
    ok = True
    for p in sel:
        if abs(s.corr(C[p])) > 0.85:
            ok = False
            break
    if ok:
        sel.append(c)
        C[c] = s
print('去重后保留 %d 只（规则 ②）: %s' % (len(sel), ' '.join(sel)))
for c in sel:
    r = cand[cand['code'] == c].iloc[0]
    print('   %s 年化%.2f 回撤%.2f corr(eq)%+.3f' % (c, r['ann'], r['dd'], r['corr']))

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


def run(legs, tag, caps=(18, 20, 22, 25, 28), starts=800):
    N = len(legs)
    DF = np.column_stack([C[k].values for k in legs])
    MU = DF.mean(0)
    I = {k: i for i, k in enumerate(legs)}
    oils = [I[k] for k in legs if k.startswith('oil')]
    OM = float(MU[oils].mean()) if oils else 0.0
    v = np.zeros(N)
    for i in oils:
        v[i] = 0.05 / TD - MU[i]
    for k in ('nq', 'spx', 'de', 'nky', 'hst', 'china', 'ind'):
        if k in I:
            v[I[k]] = 0.06 / TD - MU[I[k]]
    if 'gold' in I:
        v[I['gold']] = 0.03 / TD - MU[I['gold']]
    for k in ('cu', 'silver'):
        if k in I:
            v[I[k]] = 0.05 / TD - MU[I[k]]
    EQ = I['eq']

    def ev(w):
        pr = DF @ w + incL(w[EQ]) + float(w @ v)
        nv = np.cumprod(1 + pr)
        dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
        ann = float((nv[-1] ** (TD / len(pr)) - 1) * 100)
        wy = min(float(nv[YM[i]][-1] / (nv[YM[i]][0] / (1 + pr[YM[i]][0])) - 1) * 100
                 for i in range(len(YU)))
        a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
        a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(pr) - N1)) - 1) * 100
        return ann, dd, wy, a1, abs(a1 - a2)

    def climb(w0, cap):
        w = np.asarray(w0, float).copy()
        w /= w.sum()
        a, d, wy, _, _ = ev(w)
        for s in (0.030, 0.015, 0.006, 0.002):
            for _ in range(80):
                imp = False
                for i in range(N):
                    for sg in (1.0, -1.0):
                        c = w.copy()
                        c[i] += sg * s
                        if c[i] < 0 or c[i] > 1:
                            continue
                        sm = c.sum()
                        if sm <= 0:
                            continue
                        c /= sm
                        a2, d2, wy2, _, _ = ev(c)
                        if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                            w, a, d, wy = c, a2, d2, wy2
                            imp = True
                if not imp:
                    break
        return w, a, d, wy

    seeds = []
    for p in ('_frontier_dd20.npz', '_frontier_glob.npz', '_frontier_glob2.npz'):
        fp = Path('data/stock') / p
        if not fp.exists():
            continue
        z = np.load(fp)
        for k in z.files:
            if k.startswith('cap') and len(z[k]) == 16:
                zz = np.zeros(N)
                zz[:16] = z[k]
                if zz.sum() > 0:
                    seeds.append(zz / zz.sum())
    rng = np.random.default_rng(20261203)
    print()
    print('--- %s（%d 腿）---' % (tag, N))
    print('%5s %8s %8s %8s %6s %8s %6s' % ('cap', '年化', '回撤', '前半年化', '年化差', '最差年', '腿数'))
    keep = {}
    for cap in caps:
        t0 = time.time()
        best = None
        bestc = None
        for w0 in seeds + [rng.dirichlet(np.ones(N)) for _ in range(starts)]:
            w, a, d, wy = climb(w0, float(cap))
            if d >= -cap - 1e-9 and wy > 0 and (best is None or a > best):
                best, bestc = a, w
        if bestc is None:
            print('%5d  无可行解' % cap)
            continue
        ann, dd, wy, a1, hd = ev(bestc)
        print('%5d %8.2f %8.2f %8.2f %6.2f %8.3f %4d  (%.0fs)' % (
            cap, ann, dd, a1, hd, wy, int((bestc > 0.0005).sum()), time.time() - t0))
        print('      ' + ' '.join('%s%.4f' % (legs[i], bestc[i]) for i in range(N) if bestc[i] > 0.0005))
        keep['cap%d' % cap] = bestc
    np.savez('data/stock/_frontier_style.npz', legs=np.array(legs), **keep)
    return keep


run(OLD, '对照组 旧16腿')
run(OLD + sel, '实验组 16+风格腿')
print()
print('§BF done')
