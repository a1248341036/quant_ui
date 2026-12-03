# -*- coding: utf-8 -*-
"""§58-B 把 LOF 商品腿加入完整 10 腿框架，DD<=-20% 重优化
对照基线：10 腿 D 档 24.84% / -20.00% / Calmar 1.242（§52 定点，8 万候选零改进）
本测试：加入 161128 标普信息科技LOF / 501018 南方原油LOF / 162719 石油LOF / 160723 嘉实原油LOF
判据：DD>=-20 且 最差完整年>0 下，中位年化与 Calmar 能否超过 24.84 / 1.242
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
TD = 252.0
CAP = 50000.0
CASH_R = 0.01449

R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index

fs = [pd.read_parquet(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                                   'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                                   'data/etf/_leg_cand5w2.parquet']]
for f in fs:
    f['date'] = pd.to_datetime(f['date'])
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])

LOF = pd.read_parquet('data/etf/_lof_px.parquet')
LOF['date'] = pd.to_datetime(LOF['date'])

BASE = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}
NEWC = {'lof_info': 'sz161128', 'lof_oil1': 'sh501018',
        'lof_oil2': 'sz162719', 'lof_oil3': 'sz160723'}
LEGS = BASE + list(NEWC)
CODE.update(NEWC)
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0,
        'lof_info': 0.06, 'lof_oil1': 0.05, 'lof_oil2': 0.05, 'lof_oil3': 0.05}
NO_DISC = ('eq',)


def series(code):
    if code in NEWC.values():
        g = LOF[LOF['code'] == code].sort_values('date')
    else:
        g = pool[pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values


N = len(LEGS)
DF = np.column_stack([R['eq'].values, R['cmd'].values] + [series(CODE[k]) for k in LEGS[2:]])
MU = DF.mean(0)
I = {k: i for i, k in enumerate(LEGS)}
YC = idx.year.to_numpy(); YU = np.unique(YC); YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
N1 = len(idx) // 2
DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
N2 = DF2.shape[1]
MU2 = DF2.mean(0)
SH2 = np.concatenate([[0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS],
                      [CASH_R / TD - MU2[-1]]])
try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
    from ens9_income import ipo_pp, div_pp
    INC0 = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
            for e in np.arange(0.0, 1.0001, 0.05)}
except Exception:
    INC0 = {round(float(e), 3): 0.0 for e in np.arange(0.0, 1.0001, 0.05)}
KS = np.array(sorted(INC0)); KV = np.array([INC0[k] for k in KS])

per = pd.Series(idx).dt.to_period('M').values
month_order = np.zeros(len(idx), int)
c = 0
for t in range(len(idx)):
    if t == 0 or per[t] != per[t - 1]:
        c = 0
    month_order[t] = c; c += 1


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
    W = np.ones((len(idx), N2)); WM = np.zeros_like(DF2)
    for t in range(len(idx)):
        W[t] = (1.0 + DF2[t]) if (t == 0 or anc[t]) else W[t - 1] * (1.0 + DF2[t])
        WM[t] = W[t] - 1.0
    return WM


YEND = []
for i in range(len(YU)):
    ix = np.flatnonzero(YM[i]); YEND.append((int(ix[0]) - 1, int(ix[-1])))


def seg_index(anc):
    starts, ends = [], []; st = 0
    for t in range(1, len(idx)):
        if anc[t]:
            starts.append(st); ends.append(t - 1); st = t
    starts.append(st); ends.append(len(idx) - 1)
    segid = np.zeros(len(idx), int)
    for s, (a, b) in enumerate(zip(starts, ends)):
        segid[a:b + 1] = s
    return segid, np.array(starts), np.array(ends)


def batch_eval(WM, Wm, SEGI):
    segid, starts, ends = SEGI
    S = WM @ Wm; M = Wm.shape[1]
    LEN = (ends - starts + 1).astype(float)
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2
    lC = np.log1p(C)
    E = S[ends]
    CL = np.vstack([np.zeros((1, M)),
                    np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    nv = np.exp(CL[segid] + np.log1p(S) + k[:, None] * lC[None, :])
    T_ = nv.shape[0]
    ann = (nv[-1] ** (TD / T_) - 1) * 100
    dd = (nv / np.maximum.accumulate(nv, axis=0) - 1).min(axis=0) * 100
    yrs = np.zeros((len(YU), M))
    for i, (p0, p1) in enumerate(YEND):
        base = nv[p0] if p0 >= 0 else 1.0
        yrs[i] = (nv[p1] / base - 1) * 100
    wy = yrs[FULL].min(axis=0)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (T_ - N1)) - 1) * 100
    return ann, dd, wy, np.abs(a1 - a2), yrs, nv


N_CASH = N2 - 1
EQJ = I['eq']
OTHJ = [I[k] for k in LEGS if k != 'eq']
KINDS = ['D1'] + ['D%d' % i for i in range(2, 23)] + ['DL']
ANCV = [(build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]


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
        rs = room.sum(0); rs[rs <= 1e-12] = 1.0
        W = W + room * ((1.0 - s) / rs)[None, :]
        W = np.maximum(W, 0.0)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    return W / W.sum(0, keepdims=True)


# 各腿单独描述
print("=== 加入的 4 条 LOF 腿（窗口内）===")
for k in NEWC:
    r = DF[:, I[k]]
    nv = np.cumprod(1 + r)
    a = (nv[-1] ** (TD / len(r)) - 1) * 100
    d = ((nv / np.maximum.accumulate(nv)) - 1).min() * 100
    print("  %-9s %s  年化 %6.2f%%  回撤 %7.2f%%  Calmar %.3f  corr(eq) %+0.3f" % (
        k, CODE[k], a, d, a / abs(d), np.corrcoef(DF[:, EQJ], r)[0, 1]))

print("\n=== 盲扫：%d 腿 %d 维，DD>=-20 且 最差完整年>0 ===" % (N, N2))
rng = np.random.default_rng(20261203)
BATCH = 2000
N_RAND = 60000
best = []
tot = 0
t0 = pd.Timestamp.now()
for b0 in range(0, N_RAND, BATCH):
    Wb = project(rng.dirichlet(np.ones(N2), BATCH).T)
    for WMk, Sgk in ANCV:
        a, d, wy, hd, yy, nv = batch_eval(WMk, Wb, Sgk)
        ok = (d >= -20.0) & (wy > 0.0)
        tot += int(ok.sum())
        if ok.any():
            for j in np.flatnonzero(ok):
                best.append((float(a[j]), float(d[j]), float(wy[j]), Wb[:, j].copy()))
    if (b0 // BATCH) % 6 == 0:
        el = (pd.Timestamp.now() - t0).total_seconds()
        print("  %6d/%d  可行累计 %d  已用 %.0fs" % (b0 + BATCH, N_RAND, tot, el))

A = np.array([x[0] for x in best]); D = np.array([x[1] for x in best])
print("\n  可行解 %d 个（含重复锚点）" % len(best))
print("  年化: 中位 %.2f%%  p90 %.2f%%  上包络 %.2f%%  下界 %.2f%%" % (
    np.median(A), np.percentile(A, 90), A.max(), A.min()))
print("  回撤: 中位 %.2f%%  最深 %.2f%%" % (np.median(D), D.min()))
CAL = A / np.abs(D)
print("  Calmar: 上包络 %.3f  中位 %.3f" % (CAL.max(), np.median(CAL)))
k = int(np.argmax(A))
print("\n=== 年化最优解（扩展池）===")
print("  年化 %.2f%%  回撤 %.2f%%  Calmar %.3f  最差完整年 %+.2f%%" % (
    A[k], D[k], A[k] / abs(D[k]), best[k][2]))
w = best[k][3]
for i in np.argsort(-w):
    if w[i] > 0.001:
        print("     %-10s %.4f" % (LEGS[i] if i < N else 'cash', w[i]))
print("\n=== 对照基线（10 腿，§52）===")
print("  D 档 24.84%% / -20.00%% / Calmar 1.242 / 盲扫上包络 24.53%%")
print("  扩展池上包络 %.2f%% → %s" % (A.max(), "超过基线" if A.max() > 24.53 else "未超过基线"))
print("58B done")
