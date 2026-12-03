# -*- coding: utf-8 -*-
"""§37 D18 锚点下 20 万点盲扫重搜前沿（判据 #49 的加强版：全向量化）

关键实现：nav_t = ∏_{u<=t} (1 + WM_u·w)(1 + C_w)
  —— 因为段内漂移权重收益 g_u = (W_{u-1}·w)·DF_u = WM_u·w，
  而调仓只改变未来 W 的演化，不制造净值跳变 ⇒ 全程累乘，无需逐段循环。
  这让 30 万个组合在几十秒内跑完（逐点 0.03ms）。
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

LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}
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
DF = np.column_stack([R['eq'].values, R['cmd'].values] + [legmat(CODE[k]) for k in LEGS[2:]])
MU = DF.mean(0)
I = {k: i for i, k in enumerate(LEGS)}
YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
N1 = len(idx) // 2
CASH_R = 0.01449
DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
N2 = DF2.shape[1]
MU2 = DF2.mean(0)
SH2 = np.concatenate([[0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS],
                      [CASH_R / TD - MU2[-1]]])
INC0 = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
        for e in np.arange(0.0, 1.0001, 0.05)}
KS = np.array(sorted(INC0))
KV = np.array([INC0[k] for k in KS])


def per_of_month():
    return pd.Series(idx).dt.to_period('M').values


per = per_of_month()
month_order = np.zeros(len(idx), int)
c = 0
for t in range(len(idx)):
    if t == 0 or per[t] != per[t - 1]:
        c = 0
    month_order[t] = c
    c += 1


def anchors(kind):
    a = np.zeros(len(idx), bool)
    if kind == 'D1':
        for t in range(len(idx)):
            a[t] = (t == 0) or (per[t] != per[t - 1])
    elif kind == 'DL':
        for t in range(len(idx)):
            a[t] = (t == len(idx) - 1) or (per[t + 1] != per[t])
    else:
        k = int(kind[1:])
        for t in range(len(idx)):
            a[t] = (month_order[t] >= k) and (month_order[t - 1] < k if t > 0 else True)
    return a


def build(anc):
    W = np.ones((len(idx), N2))
    WM = np.zeros_like(DF2)
    for t in range(len(idx)):
        if t == 0 or anc[t]:
            W[t] = 1.0 + DF2[t]
        else:
            W[t] = W[t - 1] * (1.0 + DF2[t])
        WM[t] = W[t] - 1.0
    return WM


YEND = []
for i in range(len(YU)):
    ix = np.flatnonzero(YM[i])
    YEND.append((int(ix[0]) - 1, int(ix[-1])))


SEG = None


def seg_index(anc):
    """返回 (segid_per_day, starts, ends)"""
    starts, ends = [], []
    st = 0
    for t in range(1, len(idx)):
        if anc[t]:
            starts.append(st)
            ends.append(t - 1)
            st = t
    starts.append(st)
    ends.append(len(idx) - 1)
    segid = np.zeros(len(idx), int)
    for s, (a, b) in enumerate(zip(starts, ends)):
        segid[a:b + 1] = s
    return segid, np.array(starts), np.array(ends)


def batch_eval(WM, Wm, SEGI):
    """段内漂移净值：nv_t = 已完成段累乘 × (1 + WM_t·w) × (1+C)^k_t"""
    segid, starts, ends = SEGI
    S = WM @ Wm                                   # (T, M) 段内累计收益
    M = Wm.shape[1]
    LEN = (ends - starts + 1).astype(float)
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2          # 每日收入
    lC = np.log1p(C)
    E = S[ends]                                     # (nseg, M) 每段末累计
    # CL[s] = 前 s 段的（交易 + 收入）累乘对数，收入按段长逐日复利
    CL = np.vstack([np.zeros((1, M)),
                    np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    lnv = CL[segid] + np.log1p(S) + k[:, None] * lC[None, :]
    nv = np.exp(lnv)
    T_ = nv.shape[0]
    ann = (nv[-1] ** (TD / T_) - 1) * 100
    run = np.maximum.accumulate(nv, axis=0)
    dd = (nv / run - 1).min(axis=0) * 100
    yrs = np.zeros((len(YU), M))
    for i, (p0, p1) in enumerate(YEND):
        base = nv[p0] if p0 >= 0 else 1.0
        yrs[i] = (nv[p1] / base - 1) * 100
    wy = yrs[FULL].min(axis=0)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (T_ - N1)) - 1) * 100
    return ann, dd, wy, np.abs(a1 - a2), yrs, nv




# ---------- §40 全腿归零 / 半衰 的联合下界（对数空间精确平移） ----------
SEGI0 = seg_index(anchors('D18'))
BASE = SH2.copy()
N_EQ, N_CASH = I['eq'], N2 - 1
LOG = np.log1p(DF2)
MLOG = LOG.mean(0)                      # 每腿的日均对数收益
GEO = np.expm1(MLOG * TD)               # 每腿的几何年化
print('### 40.0 各腿几何年化（用于反解平移量）')
print('  ' + ' '.join('%s%.1f%%' % (k, GEO[I[k]] * 100) for k in LEGS))
print('  cash %.2f%%   eq 腿几何 %.2f%%（算术 %.2f%%）' % (
    GEO[N_CASH] * 100, GEO[N_EQ] * 100, MU[N_EQ] * TD * 100))


def shift_legs(mult, eq_ann, cash_ann=None):
    """返回平移后的 WM：非 eq 腿几何年化 ×mult，eq 几何年化 = eq_ann。"""
    c = np.zeros(N2)
    for k in LEGS:
        if k == 'eq':
            tgt = np.log1p(eq_ann) / TD
            c[I[k]] = tgt - MLOG[I[k]]
        else:
            c[I[k]] = (mult - 1.0) * MLOG[I[k]]
    if cash_ann is not None:
        c[N_CASH] = np.log1p(cash_ann) / TD - MLOG[N_CASH]
    D2 = np.expm1(LOG + c[None, :])
    W = np.ones((len(idx), N2))
    WM = np.zeros_like(D2)
    anc = anchors('D18')
    for t in range(len(idx)):
        W[t] = (1.0 + D2[t]) if (t == 0 or anc[t]) else W[t - 1] * (1.0 + D2[t])
        WM[t] = W[t] - 1.0
    return WM


def wof(fn, key):
    zz = np.load(fn)
    lg = [str(x) for x in zz['legs']]
    v = np.asarray(zz[key], float).ravel()
    w = np.zeros((N2, 1))
    for j, nm in enumerate(lg):
        if nm in I:
            w[I[nm], 0] += v[j]
    w[N_CASH, 0] = max(0.0, 1.0 - w[:N, 0].sum())
    return w


SETS = [('cap20 效率档', wof('data/stock/_frontier_m_etf.npz', 'cap20')),
        ('lc40 推荐档', wof('data/stock/_frontier_etf_legcap.npz', 'lc40')),
        ('lc35 路径最稳', wof('data/stock/_frontier_etf_legcap.npz', 'lc35'))]
SCEN = [('A 全部腿维持历史（定稿）', 1.0, GEO[N_EQ]),
        ('B 非 eq 腿几何打五折', 0.5, GEO[N_EQ]),
        ('C 非 eq 腿前瞻归零', 0.0, GEO[N_EQ]),
        ('D 非 eq 归零 + eq×0.9', 0.0, GEO[N_EQ] * 0.9),
        ('E 非 eq 归零 + eq×0.8', 0.0, GEO[N_EQ] * 0.8),
        ('F 非 eq 归零 + eq×0.7', 0.0, GEO[N_EQ] * 0.7)]

print()
print('### 40.1 场景矩阵（D18）  年化 / 回撤 / 最差完整年 / 年化差')
out = {}
for nm, w in SETS:
    print('  --- %s ---' % nm)
    for tag, lm, ea in SCEN:
        WMx = shift_legs(lm, ea)
        a, d_, y, h, yy, nv = batch_eval(WMx, w, SEGI0)
        out[(nm, tag)] = (a[0], d_[0], y[0], h[0], yy[:, 0])
        print('    %-24s %6.2f%% %8.2f%% %+7.2f %6.2f | %s' % (
            tag, a[0], d_[0], y[0], h[0], ' '.join('%+.1f' % v for v in yy[:, 0])))

print()
print('### 40.2 lc40 在 E 档（eq×0.8 且所有 ETF 腿前瞻零收益）的逐年')
a, d_, y, h, yy = out[('lc40 推荐档', 'E 非 eq 归零 + eq×0.8')]
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  %s' % ' '.join('%+6.1f' % v for v in yy))
print('  年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (a, d_, y, h))
print()
print('§40 全部完成')
