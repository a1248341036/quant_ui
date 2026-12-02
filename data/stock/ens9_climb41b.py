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




# ---------- §41b 约束域内爬山 ----------
WM = build(anchors('D18'))
SEG18 = seg_index(anchors('D18'))
CAP_EQ, CAP_OTH, DDLIM, WYMIN = 0.425, 0.40, -20.0, 0.0
N_CASH = N2 - 1
EQJ = I['eq']
OTHJ = [I[k] for k in LEGS if k != 'eq']


def project(w):
    """把 (N2,1) 或 (N2,k) 投影到约束：非负、sum=1、eq<=CAP_EQ、非 eq 腿<=CAP_OTH。"""
    W = np.array(w, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(40):
        # 上限截断
        W[EQJ] = np.minimum(W[EQJ], CAP_EQ)
        for j in OTHJ:
            W[j] = np.minimum(W[j], CAP_OTH)
        s = W.sum(0)
        deficit = 1.0 - s
        # 把缺口分给还有余量的位置（按余量比例）
        room = np.zeros_like(W)
        room[EQJ] = CAP_EQ - W[EQJ]
        for j in OTHJ:
            room[j] = CAP_OTH - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * (deficit / rs)[None, :]
        W = np.maximum(W, 0.0)
        W[EQJ] = np.minimum(W[EQJ], CAP_EQ + 1e-12)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    W = W / W.sum(0, keepdims=True)
    return W


def score(Wm, filt=True):
    a, d_, y, h, yy, nv = batch_eval(WM, Wm, SEG18)
    ok = (d_ >= DDLIM) & (y > WYMIN)
    return a, d_, y, h, yy, ok


rng = np.random.default_rng(20261204)
# 起点：eq<=42.5 盲扫前若干解 + 随机
seed = np.zeros((N2, 1))
for k, v in {'eq': .419, 'cmd': .376, 'b5': .019, 'nq': .024, 'dlv': .126,
             'soy': .005, 'bond': .012, 'sb': .006, 'gz': .013}.items():
    seed[I[k], 0] = v
seed[N_CASH, 0] = 1 - seed[:N, 0].sum()
cur = project(seed)
a0, d0, y0, h0, yy0, ok0 = score(cur)
print('### 41b.0 起点（盲扫 24.31 解投影后）：%.2f%% / %.2f%% / %+.2f / %.2f  ok=%s'
      % (a0[0], d0[0], y0[0], h0[0], ok0[0]))

FREEZE = np.zeros((N2, 1))
NF, SIG = 240, 0.055
for it in range(260):
    C = np.repeat(cur, NF, axis=1)
    noise = rng.dirichlet(np.full(N2, 0.6), size=NF).T
    C = project(C * (1.0 - SIG) + noise * SIG)
    a, d_, y, h, yy, ok = score(C)
    if ok.any():
        j = int(np.argmax(np.where(ok, a, -9e9)))
        if a[j] > a0[0] + 1e-9:
            cur = C[:, [j]]
            a0, d0, y0, h0, yy0, ok0 = a[[j]], d_[[j]], y[[j]], h[[j]], yy[:, [j]], ok[[j]]
    if it % 40 == 0 or it == 259:
        print('  it%3d  %6.2f%% %7.2f%% %+6.2f %5.2f  SIG=%.3f' % (it, a0[0], d0[0], y0[0], h0[0], SIG))
    if it in (120, 200):
        SIG *= 0.5

w = cur[:, 0]
print()
print('### 41b.1 eq<=42.5 / 其他<=40 域内爬山最优解（D18）')
print('  ' + ' '.join('%s%.4f' % (k, w[I[k]]) for k in LEGS) + ' cash%.4f' % w[N_CASH])
print('  年化 %.2f%%  回撤 %.2f%%  最差完整年 %+.2f%%  年化差 %.2f' % (a0[0], d0[0], y0[0], h0[0]))
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  %s' % ' '.join('%+6.2f' % v for v in yy0[:, 0]))
WM1 = build(anchors('D1'))
a1, d1, y1, h1, yy1, _ = batch_eval(WM1, cur, seg_index(anchors('D1')))
print('  D1 同权重：年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (a1[0], d1[0], y1[0], h1[0]))
print('  D1 逐年 %s' % ' '.join('%+6.2f' % v for v in yy1[:, 0]))

# 邻域平台检查（判据 #59）：eq 与 cmd 各 ±0.02, ±0.04 的 Calmar
print()
print('### 41b.2 邻域平台检查（判据 #59）：单腿权重 ±2%/±4% 后的年化/回撤')
bcal = a0[0] / abs(d0[0])
for k in ['eq', 'cmd', 'dlv', 'nq']:
    row = []
    for dv in (-0.04, -0.02, 0.0, 0.02, 0.04):
        t = w.copy()
        t[I[k]] = max(0.0, t[I[k]] + dv)
        t[N_CASH] = max(0.0, 1.0 - t[:N].sum())
        aa, ddd, yy_, hh, _, okk = score(t[:, None])
        row.append('%+.0f%%:%5.2f/%5.2f' % (dv * 100, aa[0], ddd[0]))
    print('  %-5s %s' % (k, '  '.join(row)))
print()
print('§41b 全部完成')
