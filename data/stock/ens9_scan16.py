# -*- coding: utf-8 -*-
"""§39 16 腿空间的 20 万点盲扫（D18 锚点）——腿宇宙是否还有没被利用的边际

10 腿空间的 20 万点上包络 26.21%，未击穿 incumbent 26.35%（§37）。
但 §29 的"腿发现 0/24"是**单腿边际**测试（往 incumbent 里加一条腿），
不是**联合重搜**。16 腿（含 oil/oil2-5 四条原油 LOF 与 ind 印度基金，
历史年化 21~29%）的联合可行域从未被扫过。
"""
import pandas as pd, numpy as np, sys, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

TD = 252.0
CAP = 50000.0
LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'oil', 'oil2',
        'oil3', 'oil4', 'oil5', 'ind', 'gz', 'sb']
NAME = {'oil': '162411 华宝油气', 'oil2': '161129 易方达原油', 'oil3': '162719 广发石油',
        'oil4': '501018 南方原油', 'oil5': '160416 华安石油', 'ind': '164824 印度基金'}
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index


def rd(p):
    d = pd.read_parquet(p)
    if 'date' in d.columns:
        d['date'] = pd.to_datetime(d['date'])
    return d


x, et, cd, c5, c6 = [rd(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                                     'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                                     'data/etf/_leg_cand5w2.parquet']]


def leg(f, c):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[s.index.duplicated() == False].astype(float)
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)


L = {'eq': R['eq'], 'cmd': R['cmd']}
L['gold'] = leg(et, 'sh518880'); L['b5'] = leg(et, 'sh511010'); L['bond'] = leg(et, 'sh511260')
L['nq'] = leg(x, 'sh513100'); L['soy'] = leg(cd, 'sz159985'); L['dlv'] = leg(cd, 'sh512890')
L['sb'] = leg(cd, 'sh511360'); L['oil'] = leg(c5, 'sz162411'); L['ind'] = leg(c5, 'sz164824')
L['gz'] = leg(c5, 'sh511020')
for k, c in (('oil2', 'sz161129'), ('oil3', 'sz162719'), ('oil4', 'sh501018'), ('oil5', 'sz160416')):
    L[k] = leg(c6, c)

N = len(LEGS)
I = {k: i for i, k in enumerate(LEGS)}
DF = np.column_stack([L[k].values for k in LEGS])
MU = DF.mean(0)
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05, 'ind': 0.06,
        'oil': 0.05, 'oil2': 0.05, 'oil3': 0.05, 'oil4': 0.05, 'oil5': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}
NO_DISC = ('eq',)
CASH_R = 0.01449
DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
N2 = DF2.shape[1]
MU2 = DF2.mean(0)
SH2 = np.concatenate([[0.0 if k in NO_DISC else DISC[k] / TD - MU[I[k]] for k in LEGS],
                      [CASH_R / TD - MU2[-1]]])
INC0 = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
        for e in np.arange(0.0, 1.0001, 0.05)}
KS = np.array(sorted(INC0))
KV = np.array([INC0[k] for k in KS])
YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
FULL = [i for i in range(len(YU)) if int(YM[i].sum()) >= 60]
N1 = len(idx) // 2
per = pd.Series(idx).dt.to_period('M').values
mo = np.zeros(len(idx), int)
c = 0
for t in range(len(idx)):
    if t == 0 or per[t] != per[t - 1]:
        c = 0
    mo[t] = c
    c += 1


def anchors(kind):
    a = np.zeros(len(idx), bool)
    if kind == 'D1':
        for t in range(len(idx)):
            a[t] = (t == 0) or (per[t] != per[t - 1])
    else:
        k = int(kind[1:])
        for t in range(len(idx)):
            a[t] = (mo[t] >= k) and (mo[t - 1] < k if t > 0 else True)
    return a


def build(anc):
    W = np.ones((len(idx), N2))
    WM = np.zeros_like(DF2)
    for t in range(len(idx)):
        W[t] = (1.0 + DF2[t]) if (t == 0 or anc[t]) else W[t - 1] * (1.0 + DF2[t])
        WM[t] = W[t] - 1.0
    return WM


def seg_index(anc):
    starts, ends = [], []
    st = 0
    for t in range(1, len(idx)):
        if anc[t]:
            starts.append(st); ends.append(t - 1); st = t
    starts.append(st); ends.append(len(idx) - 1)
    segid = np.zeros(len(idx), int)
    for s, (a, b) in enumerate(zip(starts, ends)):
        segid[a:b + 1] = s
    return segid, np.array(starts), np.array(ends)


YEND = [(int(np.flatnonzero(YM[i])[0]) - 1, int(np.flatnonzero(YM[i])[-1])) for i in range(len(YU))]


def batch_eval(WM, Wm, SEGI):
    segid, starts, ends = SEGI
    S = WM @ Wm
    M = Wm.shape[1]
    LEN = (ends - starts + 1).astype(float)
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2
    lC = np.log1p(C)
    E = S[ends]
    CL = np.vstack([np.zeros((1, M)), np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    nv = np.exp(CL[segid] + np.log1p(S) + k[:, None] * lC[None, :])
    T_ = nv.shape[0]
    ann = (nv[-1] ** (TD / T_) - 1) * 100
    dd = (nv / np.maximum.accumulate(nv, axis=0) - 1).min(axis=0) * 100
    yrs = np.zeros((len(YU), M))
    for i, (p0, p1) in enumerate(YEND):
        bs = nv[p0] if p0 >= 0 else 1.0
        yrs[i] = (nv[p1] / bs - 1) * 100
    wy = yrs[FULL].min(axis=0)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (T_ - N1)) - 1) * 100
    return ann, dd, wy, np.abs(a1 - a2), yrs, nv


ANC = anchors('D18')
WM = build(ANC)
SG = seg_index(ANC)
rng = np.random.default_rng(20261203)
Wm = np.hstack([rng.dirichlet(np.full(N2, a), size=n_).T for a, n_ in [(1.0, 60000), (0.35, 140000)]])
T0 = time.time()
ann, dd, wy, hf, yrs, nv = batch_eval(WM, Wm, SG)
feas = (dd >= -20.0) & (wy > 0)
print('### 39.1 16 腿 + 现金，20 万点盲扫（D18）')
print('  可行率 %d/%d = %.2f%%   上包络 %.2f%%   中位 %.2f%%   跨度 %.2fpp' % (
    feas.sum(), len(ann), feas.sum() / len(ann) * 100, ann[feas].max(),
    np.median(ann[feas]), ann[feas].max() - ann[feas].min()))
print('  可行解中年化 > 26.35%%（10 腿 incumbent）的：%d 个' % int((ann[feas] > 26.35).sum()))
print('  可行解中年化 > 26.21%%（10 腿上包络）的：%d 个' % int((ann[feas] > 26.21).sum()))
o = np.argsort(-np.where(feas, ann, -9e9))[:6]
print('  可行解前 6：')
for j in o:
    ws = ' '.join('%s%.3f' % (k, Wm[I[k], j]) for k in LEGS if Wm[I[k], j] > 0.004)
    print('    %6.2f %7.2f %+7.2f %6.2f  cash%.3f | %s' % (
        ann[j], dd[j], wy[j], hf[j], Wm[N2 - 1, j], ws))
print('  耗时 %.1fs' % (time.time() - T0))

print()
print('### 39.2 单腿<=40% 的可行域')
cap = Wm[:N].max(axis=0) <= 0.40 + 1e-9
f2 = feas & cap
print('  可行且单腿<=40%%：%d 个  上包络 %.2f%%  中位 %.2f%%' % (
    f2.sum(), ann[f2].max(), np.median(ann[f2])))
o2 = np.argsort(-np.where(f2, ann, -9e9))[:4]
for j in o2:
    ws = ' '.join('%s%.3f' % (k, Wm[I[k], j]) for k in LEGS if Wm[I[k], j] > 0.004)
    print('    %6.2f %7.2f %+7.2f %6.2f | %s' % (ann[j], dd[j], wy[j], hf[j], ws))
print('  对照 lc40@D18 = 23.39 / -17.64 / +7.20 / 1.53')
print('  超出 lc40 年化的：%d 个；同时年化差<1.53 且最差年>7.20 的：%d 个' % (
    int((ann[f2] > 23.39).sum()), int(((ann[f2] > 23.39) & (hf[f2] < 1.53) & (wy[f2] > 7.20)).sum())))

print()
print('### 39.3 逐条腿的边际：盲扫可行域里每条腿的平均权重 vs 10 腿 baseline')
b10 = np.zeros(N2)
for k, v in {'eq': .3999, 'dlv': .3789, 'cmd': .1242, 'gold': .0262, 'soy': .0195,
             'bond': .0184, 'nq': .0178, 'b5': .0101}.items():
    b10[I[k]] = v
print('  %-6s %9s %9s %9s' % ('腿', '可行解均值', '前 1% 均值', 'lc40'))
thr = np.quantile(ann[feas], 0.99)
sel1 = feas & (ann >= thr)
for k in LEGS + ['cash']:
    jj = I[k] if k != 'cash' else N2 - 1
    print('  %-6s %9.3f %9.3f %9.3f' % (k, Wm[jj, feas].mean(), Wm[jj, sel1].mean(), b10[jj]))

print()
print('### 39.4 最优解逐年（D18）')
j = o[0]
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  %s' % ' '.join('%+6.1f' % v for v in yrs[:, j]))
np.savez('data/stock/_scan200k16_D18.npz', legs=np.array(LEGS + ['cash']),
         top=Wm[:, o], ann=ann[o], dd=dd[o], wy=wy[o], hf=hf[o], yrs=yrs[:, o])
print()
print('§39 全部完成')
