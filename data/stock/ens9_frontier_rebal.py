# -*- coding: utf-8 -*-
"""§BK 月度/季度归位的精确前沿搜索（对 §BJ 的直接应用）

§BJ 发现：历史全部前沿都用 `DF @ w` = **每日归位到 w**，而真实引擎只有固定日程
（月度）。改成月度归位后，同一条权重从 26.63/−20.04 变成 26.66/−19.04 ——
年化不变、回撤改善 1.0pp。**日频归位在惩罚这个组合**（每天把涨的腿卖出去买跌的腿）。

正确评估器（精确、不是近似）：
  段内买入持有 ⇒ 组合在段内的累计净值 = Σ_i w_i · (腿 i 自段初的累计净值)
   ⇒ nav_t = nav_段初 × (1 + WM_t · w) × 收入因子
其中 WM_t,i = (腿 i 自段初的累计净值 − 1)，按段（月/季/年）预先算好。

这样"月度归位"的评估成本与"每日归位"完全相同（一次 (T×N)@(N,) 矩阵乘），
可以直接进爬山循环。

本脚本在 段=月/季/年 三种归位频率下各搜一遍 16 腿前沿，与每日归位对照。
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


# ---- 段内买入持有矩阵：WM_t,i = 腿 i 自本段初的累计净值 - 1 ----
def build_wm(period):
    per = pd.Series(idx).dt.to_period(period).values
    WM = np.zeros_like(DF)
    W = np.ones((len(idx), N))
    start = True
    for t in range(len(idx)):
        if t == 0 or per[t] != per[t - 1]:
            W[t] = 1.0 + DF[t]
        else:
            W[t] = W[t - 1] * (1.0 + DF[t])
        WM[t] = W[t] - 1.0
    return WM


WMD = DF.copy()                      # 每日归位 == 用当日收益
WMM = build_wm('M')
WMQ = build_wm('Q')
WMY = build_wm('Y')
MODES = [('每日', WMD, 'D'), ('月度', WMM, 'M'), ('季度', WMQ, 'Q'), ('年度', WMY, 'Y')]
PERIOD = {'D': None, 'M': 'M', 'Q': 'Q', 'Y': 'Y'}


def navpath(w, WM, key):
    """key='D' 时 WM 是日收益矩阵（逐日复利）；否则按段做买入持有。"""
    C = incL(w[I['eq']]) + float(w @ SH)
    if key == 'D':
        return np.cumprod(1.0 + WM @ w + C)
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


def ev(w, WM, key):
    nv = navpath(w, WM, key)
    pr = np.diff(np.concatenate([[1.0], nv])) / np.concatenate([[1.0], nv])[:-1]
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    wy = min(float(nv[YM[i]][-1] / (nv[YM[i]][0] / (1 + pr[YM[i]][0])) - 1) * 100
             for i in range(len(YU)))
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    return ann, dd, wy, a1, abs(a1 - a2)


def climb(w0, cap, WM, key):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wy, _, hd = ev(w, WM, key)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(90):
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
                    a2, d2, wy2, _, hd2 = ev(c, WM, key)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


seeds = []
for p in ('_frontier_dd20.npz', '_frontier_glob.npz', '_frontier_glob2.npz'):
    fp = Path('data/stock') / p
    if not fp.exists():
        continue
    z = np.load(fp)
    for k in z.files:
        if k.startswith('cap') and len(z[k]) == 16:
            zz = z[k] / z[k].sum()
            seeds.append(zz)
rng = np.random.default_rng(20261204)
CASES = []
for cap in (18, 20, 22, 25):
    CASES.append((cap, [s / s.sum() for s in seeds] + [rng.dirichlet(np.ones(N)) for _ in range(220)]))

for label, WM, key in MODES:
    print()
    print('=== 归位频率：%s ===' % label)
    print('%5s %8s %8s %8s %6s %8s %5s' % ('cap', '年化', '回撤', '前半年化', '年化差', '最差年', '腿数'))
    keep = {}
    for cap, starts in CASES:
        t0 = time.time()
        best = None
        bestw = None
        nfeas = 0
        for w0 in starts:
            w, a, d, wy, hd = climb(w0, float(cap), WM, key)
            if d >= -cap - 1e-9 and wy > 0:
                nfeas += 1
                if best is None or a > best:
                    best, bestw = a, w
        if bestw is None:
            print('%5d  无可行解' % cap)
            continue
        ann, dd, wy, a1, hd = ev(bestw, WM, key)
        print('%5d %8.2f %8.2f %8.2f %6.2f %8.3f %5d  (%d/%d 可行, %.0fs)' % (
            cap, ann, dd, a1, hd, wy, int((bestw > 0.005).sum()), nfeas, len(starts), time.time() - t0))
        print('      ' + ' '.join('%s%.4f' % (LEGS[i], bestw[i]) for i in range(N) if bestw[i] > 0.005))
        keep['cap%d' % cap] = bestw
    np.savez('data/stock/_frontier_rebal_%s.npz' % key.lower(), legs=np.array(LEGS), **keep)

print()
print('§BK done')
