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




# ---------- 51 逐年数组驱动的跨年窗口（权威口径，不做日度净值切窗） ----------
N_CASH = N2 - 1
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))
KD = {"eq": .4374, "dlv": .2831, "cmd": .0963, "gold": .0494, "nq": .0392,
      "bond": .0204, "soy": .0190, "gz": .0164, "b5": .0140, "sb": .0071}
KE = {"eq": .4341, "cmd": .1106, "dlv": .2550, "nq": .0524, "bond": .0306,
      "gold": .0282, "soy": .0246, "b5": .0213, "gz": .0097, "sb": .0080}
KA = {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
      "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}
KL = {"eq": .4000, "dlv": .3789, "cmd": .1242, "gold": .0262, "soy": .0195,
      "bond": .0184, "nq": .0178, "b5": .0101}


def mk(d):
    w = np.zeros((N2, 1))
    for k, v in d.items():
        w[I[k], 0] = v
    w[N_CASH, 0] = 1.0 - w[:N, 0].sum()
    return w


NAMES = [("D 档", mk(KD)), ("E 档", mk(KE)), ("A 档", mk(KA)), ("lc40", mk(KL))]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 200]
print("### 51.0 完整年 = ", [int(YU[i]) for i in FULL], " (NDAY>=200)")
print()
res = {}
print("### 51.1 逐年（batch_eval 权威数组，与净值乘积严格一致）")
print("  %-8s %s   | 最差  正年  复合年化" % ("档位", "  ".join("%7d" % YU[i] for i in FULL)))
for nm, w in NAMES:
    a, d, y, h, yy, nv = batch_eval(WM18, w, SG18)
    yy = np.asarray(yy).ravel()
    v = [yy[i] for i in FULL]
    cum = np.prod([1.0 + x / 100.0 for x in v])
    yrs = sum(NDAY[i] for i in FULL) / 242.0
    res[nm] = (yy, v, cum, yrs, a[0], d[0], h[0])
    print("  %-8s %s   | %+6.2f%% %d/%d  %6.2f%%(年数%.2f)" % (
        nm, "  ".join("%+6.2f" % x for x in v), min(v),
        sum(1 for x in v if x > 0), len(v), (cum ** (1 / yrs) - 1) * 100, yrs))
print()
print("### 51.2 不重叠跨年窗口年化（这是'是不是靠一两年撑起来的'的直接答案）")
for WL in (2, 3):
    print("  --- %d 年窗口 ---" % WL)
    for nm, w in NAMES:
        yy, v, *_ = res[nm]
        outs = []
        for s in range(0, len(v) - WL + 1):
            c = np.prod([1.0 + x / 100.0 for x in v[s:s + WL]])
            outs.append((c ** (1.0 / WL) - 1) * 100)
        outs = np.array(outs)
        print("    %-8s n=%d  min %.2f%%  中位 %.2f%%  max %.2f%%  全 >=20%%: %s" % (
            nm, len(outs), outs.min(), np.median(outs), outs.max(),
            "是" if (outs >= 20).all() else "否"))
print()
print("### 51.3 剔除最好一年后的复合年化（压力测试）")
for nm, w in NAMES:
    yy, v, cum, yrs, a0, d0, h0 = res[nm]
    k = int(np.argmax(v))
    rest = np.prod([1.0 + x / 100.0 for j, x in enumerate(v) if j != k])
    print("  %-8s 全期 %.2f%%  ->  剔除 %d 年(%+.2f%%)后 %.2f%%（剩余 %.2f 年）" % (
        nm, a0, YU[FULL[k]], v[k], (rest ** (1 / (yrs - 1)) - 1) * 100, yrs - 1))
print()
print("51 done")
