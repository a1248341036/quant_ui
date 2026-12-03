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




# ---------- 52 稳健目标盲扫：6 万随机点 x 23 锚点 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))


def project(W, capeq=0.50, capo=0.40):
    W = np.array(W, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(60):
        W[EQJ] = np.minimum(W[EQJ], capeq)
        for j in OTHJ:
            W[j] = np.minimum(W[j], capo)
        s = W.sum(0)
        room = np.zeros_like(W)
        room[EQJ] = capeq - W[EQJ]
        for j in OTHJ:
            room[j] = capo - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * ((1.0 - s) / rs)[None, :]
        W = np.maximum(W, 0.0)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    return W / W.sum(0, keepdims=True)


KD = {"eq": .4374, "dlv": .2831, "cmd": .0963, "gold": .0494, "nq": .0392,
      "bond": .0204, "soy": .0190, "gz": .0164, "b5": .0140, "sb": .0071}
wD = np.zeros((N2, 1))
for k, v in KD.items():
    wD[I[k], 0] = v
wD[N_CASH, 0] = 1.0 - wD[:N, 0].sum()


def robust(Wm):
    As, Ds, Ys = [], [], []
    for WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, Wm, Sgk)
        As.append(a); Ds.append(d); Ys.append(y)
    As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
    return np.median(As, 0), As.min(0), Ds.min(0), Ys.min(0)

def mk(d):
    w = np.zeros((N2, 1))
    for k, v in d.items(): w[I[k], 0] = v
    w[N_CASH, 0] = max(0.0, 1.0 - w[:N, 0].sum())
    return project(w)

SEEDS = {
 "D": {"eq":.4374,"dlv":.2831,"cmd":.0963,"gold":.0494,"nq":.0392,"bond":.0204,"soy":.0190,"gz":.0164,"b5":.0140,"sb":.0071},
 "F": {"eq":.4280,"cmd":.1840,"nq":.1319,"dlv":.1173,"b5":.0493,"bond":.0267,"soy":.0141,"gold":.0144,"sb":.0135,"gz":.0065},
 "DF": {"eq":.4327,"dlv":.2002,"cmd":.1402,"nq":.0856,"gold":.0319,"b5":.0317,"bond":.0236,"soy":.0166,"gz":.0115,"sb":.0103},
 "4腿哑铃": {"eq":.2500,"dlv":.2500,"cmd":.2000,"nq":.1500,"gold":.0400,"b5":.0300,"bond":.0300,"soy":.0250,"gz":.0100,"sb":.0080},
}
# 目标：年化不低于 D-0.15pp 的前提下，最大化 最差完整年(23锚点最小)
print("=== 54 双目标：年化 >= D档中位-0.15 时最大最差完整年 ===")
resD = None
for nm, d in SEEDS.items():
    w = mk(d)
    m, mi, dd, ym = robust(w)
    a18, d18, y18, h18, yy18, nv18 = batch_eval(WM18, w, SG18)
    print("  %-8s 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
        nm, m[0], mi[0], dd[0], ym[0], a18[0], d18[0], y18[0], h18[0]))
    if nm == "D": resD = (m[0], ym[0])
print()
AMIN = resD[0] - 0.30
print("=== 54.1 从每个 seed 爬：约束 DD>=-20 且 中位>=%.2f，目标 = 23锚点最小最差完整年 ===" % AMIN)
best = None
for si, (nm, d) in enumerate(SEEDS.items()):
    cur = mk(d)
    rng = np.random.default_rng(3100 + si)
    SIG = 0.06
    m, mi, dd, ym = robust(cur)
    ok0 = (dd >= -20.0) & (m >= AMIN)
    if not ok0[0]:
        print("  %-8s 起点不满足约束，跳过" % nm); continue
    cb = ym[0]
    for it in range(140):
        C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
        sm, smi, sdd, sym = robust(C)
        ok = (sdd >= -20.0) & (sm >= AMIN) & (sym > 0)
        if ok.any():
            j = int(np.argmax(np.where(ok, sym, -9e9)))
            if sym[j] > cb + 1e-9:
                cur = C[:, [j]]; cb = sym[j]
        if it in (45, 90): SIG *= 0.5
    m, mi, dd, ym = robust(cur)
    a18, d18, y18, h18, yy18, nv18 = batch_eval(WM18, cur, SG18)
    yy = np.asarray(yy18).ravel(); FULL=[i for i in range(len(YU)) if NDAY[i]>=200]
    print("  %-8s 收敛: 中位 %.2f%% 最小 %.2f%% DD %.2f%% 年min %+.2f%% | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
        nm, m[0], mi[0], dd[0], ym[0], a18[0], d18[0], y18[0], h18[0]))
    print("     " + " ".join("%s%.4f" % (k, cur[I[k],0]) for k in LEGS) + " cash%.4f" % cur[N_CASH,0])
    print("     逐年 " + " ".join("%d:%+.2f" % (YU[i], yy[i]) for i in FULL))
    if best is None or ym[0] > best[0]:
        best = (ym[0], m[0], mi[0], dd[0], a18[0], d18[0], y18[0], h18[0], cur.copy())
print()
print("=== 54.2 最优 ===")
if best:
    ym_, m_, mi_, dd_, a_, d_, y_, h_, w_ = best
    print("  中位年化 %.2f%% / 最小年化 %.2f%% / DD %.2f%% / 最差年min %+.2f%% | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
        m_, mi_, dd_, ym_, a_, d_, y_, h_))
    print("  " + " ".join("%s%.4f" % (k, w_[I[k],0]) for k in LEGS) + " cash%.4f" % w_[N_CASH,0])
print("54 done")
