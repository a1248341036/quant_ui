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

LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz', 'cb']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020', 'cb': 'sh511380'}
DISC = {'cb': 0.06, 'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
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




# ---------- 45 第 11 腿 cb（511380 转债ETF）：11 腿 20 万点盲扫 ----------
print("LEGS=", LEGS, " N=", N)
ANCS = {k: build(anchors(k)) for k in ("D18", "D1", "DL")}
SGI = {k: seg_index(anchors(k)) for k in ANCS}
rng = np.random.default_rng(20261206)
M = 200000
EQJ = I["eq"]
REQ = np.random.default_rng(77001).random(M)
WS = rng.dirichlet(np.full(N2, 0.45), size=M).T
WS[:N, :] = WS[:N, :] * 0.0 + WS[:N, :]
# 直接构造：先定 eq 比例，其余按同分布填
WS = rng.dirichlet(np.full(N2, 0.45), size=M).T
eqfrac = rng.uniform(0.02, 0.50, M)
rest = WS[:N, :].sum(0)
WS[:N, :] = WS[:N, :] / np.maximum(rest, 1e-9)[None, :] * (1.0 - eqfrac)[None, :]
WS[EQJ, :] = eqfrac
WS = np.minimum(WS, 0.40)
WS[EQJ, :] = np.minimum(WS[EQJ, :], 0.50)
WS[N2 - 1, :] = 0.0
WS = WS / WS.sum(0, keepdims=True)

print("### 45.1 11 腿 / eq<=0.50 / 单腿<=0.40 / DD>=-20 / 最差完整年>0   (D18)")
a, d, y, h, yy, nv = batch_eval(ANCS["D18"], WS, SGI["D18"])
ok = (d >= -20.0) & (y > 0.0)
print("  可行 %d / %d = %.2f%%" % (int(ok.sum()), M, 100.0 * ok.sum() / M))
if ok.any():
    av = a[ok]
    print("  上包络 %.2f%%   中位 %.2f%%   跨度 %.2fpp" % (av.max(), np.median(av), av.max() - av.min()))
    j = int(np.flatnonzero(ok)[int(np.argmax(av))])
    w = WS[:, j:j + 1]
    print("  上包络解 %.2f%% / %.2f%% / %+.2f / %.2f" % (a[j], d[j], y[j], h[j]))
    print("    " + " ".join("%s%.4f" % (k, WS[I[k], j]) for k in LEGS) + " cash%.4f" % WS[N2 - 1, j])
    for kd in ("D1", "DL"):
        a2, d2, y2, h2, yy2, ok2 = batch_eval(ANCS[kd], w, SGI[kd])
        print("    %s: %.2f%% / %.2f%% / %+.2f" % (kd, a2[0], d2[0], y2[0]))
print()
print("### 45.2 11 腿 / eq<=0.415 / 单腿<=0.40 / DD>=-20")
m2 = (WS[EQJ] <= 0.415) & ok
print("  可行 %d / %d ; 上包络 %.2f%% 中位 %.2f%%" % (
    m2.sum(), M, a[m2].max() if m2.any() else float('nan'),
    np.median(a[m2]) if m2.any() else float('nan')))
if m2.any():
    j2 = int(np.flatnonzero(m2)[int(np.argmax(a[m2]))])
    print("  解 %.2f%% / %.2f%% / %+.2f / %.2f  %s cash%.4f" % (
        a[j2], d[j2], y[j2], h[j2],
        " ".join("%s%.3f" % (k, WS[I[k], j2]) for k in LEGS if WS[I[k], j2] > 0.01),
        WS[N2 - 1, j2]))
    w2 = WS[:, j2:j2 + 1]
    for kd in ("D1", "DL"):
        a2, d2, y2, h2, yy2, ok2 = batch_eval(ANCS[kd], w2, SGI[kd])
        print("    %s: %.2f%% / %.2f%% / %+.2f" % (kd, a2[0], d2[0], y2[0]))
print()
print("### 45.3 对照（10 腿同域历史）: eq<=0.50 = 26.21 / eq<=0.45 = 25.43 / eq<=0.40 = 23.06")
print("45 done")
