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




# ---------- §43 联合域：eq<=0.415 且 dlv 放开到 0.40，做多起点爬山 + 23 锚点稳健选优 ----------
WM18 = build(anchors("D18"))
SG18 = seg_index(anchors("D18"))
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
CAP_EQ, DDLIM = 0.415, -20.0


def project(W):
    W = np.array(W, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(40):
        W[EQJ] = np.minimum(W[EQJ], CAP_EQ)
        for j in OTHJ:
            W[j] = np.minimum(W[j], 0.40)
        s = W.sum(0)
        room = np.zeros_like(W)
        room[EQJ] = CAP_EQ - W[EQJ]
        for j in OTHJ:
            room[j] = 0.40 - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * ((1.0 - s) / rs)[None, :]
        W = np.maximum(W, 0.0)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    return W / W.sum(0, keepdims=True)


def sc(Wm):
    a, d_, y, h, yy, nv = batch_eval(WM18, Wm, SG18)
    return a, d_, y, h, yy, (d_ >= DDLIM) & (y > 0)


CANDS = []
rng = np.random.default_rng(20261205)
for restart in range(3):
    # 起点：lc40 / 42.5档 / 随机可行
    if restart == 0:
        s0 = np.zeros((N2, 1))
        for k, v in {"eq": .3999, "dlv": .3789, "cmd": .1242, "gold": .0262, "soy": .0195,
                     "bond": .0184, "nq": .0178, "b5": .0101}.items():
            s0[I[k], 0] = v
    elif restart == 1:
        s0 = np.zeros((N2, 1))
        for k, v in {"eq": .415, "cmd": .304, "dlv": .1328, "nq": .0344, "b5": .0232,
                     "sb": .0167, "bond": .0163, "gz": .0148, "gold": .0095, "soy": .0072}.items():
            s0[I[k], 0] = v
    else:
        s0 = rng.dirichlet(np.full(N2, 0.5), size=1).T
    s0[N_CASH, 0] = max(0.0, 1.0 - s0[:N, 0].sum())
    cur = project(s0)
    a0, d0, y0, h0, yy0, ok0 = sc(cur)
    if not ok0[0]:
        continue
    SIG = 0.06
    for it in range(240):
        C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
        a, d_, y, h, yy, ok = sc(C)
        if ok.any():
            j = int(np.argmax(np.where(ok, a, -9e9)))
            if a[j] > a0[0] + 1e-9:
                cur = C[:, [j]]
                a0, d0, y0, h0 = a[[j]], d_[[j]], y[[j]], h[[j]]
        if it in (100, 170):
            SIG *= 0.5
    CANDS.append((a0[0], d0[0], y0[0], h0[0], cur[:, 0].copy()))
    print("  restart %d 收敛 %.2f%% / %.2f%% / %+.2f / %.2f" % (restart, a0[0], d0[0], y0[0], h0[0]))

CANDS.sort(key=lambda z: -z[0])
print()
print("### 43.1 联合域（eq<=0.415 且单腿<=0.40）在 D18 上的前 3 名")
for r in CANDS[:3]:
    w = r[4]
    print("  %.2f%% %7.2f%% %+6.2f %5.2f  %s cash%.3f" % (
        r[0], r[1], r[2], r[3],
        " ".join("%s%.3f" % (k, w[I[k]]) for k in LEGS if w[I[k]] > 0.004), w[N_CASH]))

KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(kd, build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]
print()
print("### 43.2 前 3 名在 23 个有效锚点上的稳健性")
for r in CANDS[:3]:
    w = r[4][:, None]
    As, Ds, Ys, Hs = [], [], [], []
    for kd, WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, w, Sgk)
        As.append(a[0]); Ds.append(d[0]); Ys.append(y[0]); Hs.append(h[0])
    As, Ds, Ys, Hs = map(np.array, (As, Ds, Ys, Hs))
    print("  D18 %.2f%%  -> 年化 min %.2f / 中位 %.2f / max %.2f ; DD 最差 %.2f ; 破20 %d/%d ; 最差年 min %+.2f ; 年化差 max %.2f" % (
        r[0], As.min(), np.median(As), As.max(), Ds.min(), int((Ds < -20).sum()), len(Ds), Ys.min(), Hs.max()))
    print("     权重 %s cash%.4f" % (" ".join("%s%.4f" % (k, r[4][I[k]]) for k in LEGS), r[4][N_CASH]))
print()
print("§43 全部完成")
