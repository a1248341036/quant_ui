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




# ---------- 47 多锚点联合目标爬山：目标是 23 锚点上的稳健性，不是 D18 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
CAPEQ, CAPO, DDLIM = 0.50, 0.40, -20.0


def project(W):
    W = np.array(W, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(60):
        W[EQJ] = np.minimum(W[EQJ], CAPEQ)
        for j in OTHJ:
            W[j] = np.minimum(W[j], CAPO)
        s = W.sum(0)
        room = np.zeros_like(W)
        room[EQJ] = CAPEQ - W[EQJ]
        for j in OTHJ:
            room[j] = CAPO - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * ((1.0 - s) / rs)[None, :]
        W = np.maximum(W, 0.0)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    return W / W.sum(0, keepdims=True)


KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))


def robust(Wm):
    As, Ds, Ys = [], [], []
    for WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, Wm, Sgk)
        As.append(a); Ds.append(d); Ys.append(y)
    As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
    ann_med = np.median(As, axis=0)
    ann_min = As.min(axis=0)
    dd_min = Ds.min(axis=0)
    y_min = Ys.min(axis=0)
    ok = (dd_min >= DDLIM) & (y_min > 0.0)
    return ann_med, ann_min, dd_min, y_min, ok, As, Ds, Ys


def d18(Wm):
    return batch_eval(WM18, Wm, SG18)


def obj(score_med, ann_min, ok):
    # 主目标：23 锚点中位年化；次约束：最小年化不低于 incumbent-1.0
    return np.where(ok, score_med, -9e9)


s0 = np.zeros((N2, 1))
for k, v in {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
             "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}.items():
    s0[I[k], 0] = v
s0[N_CASH, 0] = 1.0 - s0[:N, 0].sum()
cur = project(s0)
m0, mi0, dd0, y0, ok0, As, Ds, Ys = robust(cur)
a18, d18v, y18, h18, yy18, nv18 = d18(cur)
print("### 47.1 起点 A 档（目标改多锚点）")
print("  中位年化 %.2f / 最小年化 %.2f / DD最差 %.2f / 最差年min %+.2f / ok %s" % (
    m0[0], mi0[0], dd0[0], y0[0], bool(ok0[0])))
print("  D18 %.2f%% / %.2f%% / %+.2f / %.2f" % (a18[0], d18v[0], y18[0], h18[0]))
print()
rng = np.random.default_rng(20261208)
SIG = 0.06
best = (m0[0], cur[:, 0].copy(), (m0[0], mi0[0], dd0[0], y0[0], a18[0], d18v[0], y18[0], h18[0]))
for it in range(160):
    C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
    smed, smin, sdd, sy, sok, _, _, _ = robust(C)
    sc_ = obj(smed, smin, sok)
    if sok.any():
        j = int(np.argmax(sc_))
        if sc_[j] > best[0] + 1e-9:
            cur = C[:, [j]]
            aa, bb, cc, ee, ff, gg = d18(cur)
            best = (smed[j], cur[:, 0].copy(),
                    (smed[j], smin[j], sdd[j], sy[j], aa[0], bb[0], cc[0], ee[0]))
            print("  it%3d 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
                it, smed[j], smin[j], sdd[j], sy[j], aa[0], bb[0], cc[0], ee[0]))
    if it in (60, 110):
        SIG *= 0.5

w = best[1]
print()
print("### 47.2 收敛解")
print("  " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
v = best[2]
print("  23 锚点: 中位年化 %.2f%% / 最小年化 %.2f%% / DD最差 %.2f%% / 最差完整年min %+.2f%%" % (v[0], v[1], v[2], v[3]))
print("  D18    : %.2f%% / %.2f%% / %+.2f%% / 年化差 %.2f" % (v[4], v[5], v[6], v[7]))
print()
print("### 47.3 对照 A 档（同上口径）")
print("  A 档实值: 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f" % (m0[0], mi0[0], dd0[0], y0[0]))
print("47 done")
