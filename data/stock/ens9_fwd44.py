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




# ---------- 44 A 档的前瞻折价敏感性（判据 #52）+ 23 锚点 ----------
N_CASH = N2 - 1
WA = np.zeros((N2, 1))
for k, v in {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
             "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}.items():
    WA[I[k], 0] = v
WA[N_CASH, 0] = 1.0 - WA[:N, 0].sum()
KINDS = ["D18"] + ["D%d" % i for i in range(1, 23) if i != 18] + ["DL"]
ANC_ALL = [(kd, anchors(kd)) for kd in KINDS]


def shifted(eq_k, oth_k):
    # 按判据 #68 在对数空间缩放日收益到目标几何水平
    D = DF.copy()
    for j, k in enumerate(LEGS):
        tgt = eq_k if k == "eq" else oth_k
        if tgt == 1.0:
            continue
        c = np.clip(1 + D[:, j], 1e-6, None)
        D[:, j] = np.expm1(np.log(c) * tgt)
    return np.column_stack([D, np.full(len(idx), CASH_R / TD)])


def run(D2):
    MU2b = D2.mean(0)
    SH2b = np.concatenate([[0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS],
                           [CASH_R / TD - MU2b[-1]]])
    out = {}
    for kd, anc in ANC_ALL:
        Wb = np.ones((len(idx), N2))
        for t in range(len(idx)):
            if t == 0 or anc[t]:
                Wb[t] = 1.0 + D2[t]
            else:
                Wb[t] = Wb[t - 1] * (1.0 + D2[t])
        WMb = Wb - 1.0
        starts, ends = [], []
        st = 0
        for t in range(1, len(idx)):
            if anc[t]:
                starts.append(st); ends.append(t - 1); st = t
        starts.append(st); ends.append(len(idx) - 1)
        starts = np.array(starts); ends = np.array(ends)
        segid = np.zeros(len(idx), int)
        for s_, (a_, b_) in enumerate(zip(starts, ends)):
            segid[a_:b_ + 1] = s_
        S = (WMb @ WA).ravel()
        LEN = ends - starts + 1
        Cv = np.interp(WA[:N, 0].sum(), KS, KV) + float(WA[:, 0] @ SH2b)
        lC = np.log1p(Cv)
        E = S[ends]
        CL = np.concatenate([[0.0], np.cumsum(np.log1p(E) + LEN * lC)])
        k_ = np.arange(len(idx)) - starts[segid] + 1
        lnv = CL[segid] + np.log1p(S) + k_ * lC
        nv = np.expm1(np.asarray(lnv).ravel())
        ann = (nv[-1] + 1) ** (TD / len(idx)) - 1
        pk = np.maximum.accumulate(nv + 1)
        dd = float(((nv + 1) / pk - 1).min())
        yr = []
        for i in range(len(YU)):
            if NDAY[i] < 60:
                continue
            mm = np.flatnonzero(YM[i])
            base = (nv[mm[0] - 1] + 1) if mm[0] > 0 else 1.0
            yr.append(nv[mm[-1]] / base)
        out[kd] = (ann * 100, dd * 100, min(yr) * 100)
    return out


SC = [("A 全部维持历史", 1.0, 1.0),
      ("B eq 打八折", 0.8, 1.0),
      ("C 非eq腿几何打五折", 1.0, 0.5),
      ("D 非eq腿前瞻归零", 1.0, 0.0),
      ("E eq-.2 + 非eq归零", 0.8, 0.0)]
RES = {}
print("### 44.1 A 档前瞻折价敏感性（D18 口径 + 23 锚点分布）")
print("  %-20s %8s %8s %9s %8s %8s %8s" % ("场景", "D18年化", "D18回撤", "D18最差年", "年化中位", "年化min", "DD最差"))
for nm, aq, ao in SC:
    r = run(shifted(aq, ao))
    RES[nm] = r
    A_ = np.array([r[k][0] for k in KINDS]); D_ = np.array([r[k][1] for k in KINDS])
    print("  %-20s %7.2f%% %7.2f%% %+8.2f%% %7.2f%% %7.2f%% %7.2f%%" % (
        nm, r["D18"][0], r["D18"][1], r["D18"][2], np.median(A_), A_.min(), D_.min()))
print()
print("### 44.2 各场景的破 -20 数量与最差完整年")
for nm, aq, ao in SC:
    r = RES[nm]
    D_ = np.array([r[k][1] for k in KINDS]); Y_ = np.array([r[k][2] for k in KINDS])
    print("  %-20s 破-20 %2d/%d   最差完整年 min %+.2f%%   负年份锚点 %d/%d" % (
        nm, int((D_ < -20).sum()), len(D_), Y_.min(), int((Y_ <= 0).sum()), len(Y_)))
print()
print("44 done")
