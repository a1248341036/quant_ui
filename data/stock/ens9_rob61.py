# -*- coding: utf-8 -*-
"""§58-C Calmar 前沿的正确画法（纠正 §57）

§57 的「Calmar 沿回撤轴最高 1.31」来自五个手搓组合（D/A/U/LC/EQ95），
从未做 Calmar 最优搜索。本脚本对【10 腿基线】与【14 腿扩展池】各做一次盲扫，
分别报出两个不同目标的最优：
  (a) 年化最优（DD>=-gate, 最差年>0）     —— 回答「这一档最多能赚多少」
  (b) Calmar 最优（同约束）               —— 回答「比值最高能到多少」
以及 DD 门槛阶梯上的 年化 与 Calmar 双前沿。
"""
import pandas as pd, numpy as np, warnings, sys
from pathlib import Path
warnings.filterwarnings('ignore')
TD = 252.0; CAP = 50000.0; CASH_R = 0.01449
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index
fs = [pd.read_parquet(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                                   'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                                   'data/etf/_leg_cand5w2.parquet']]
for f in fs:
    f['date'] = pd.to_datetime(f['date'])
pool = pd.concat([f[['date', 'code', 'close']] for f in fs]).drop_duplicates(['date', 'code'])
LOF = pd.read_parquet('data/etf/_lof_px.parquet'); LOF['date'] = pd.to_datetime(LOF['date'])

BASE = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}
NEWC = {'lof_info': 'sz161128', 'lof_oil1': 'sh501018', 'lof_oil2': 'sz162719', 'lof_oil3': 'sz160723'}
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0,
        'lof_info': 0.06, 'lof_oil1': 0.05, 'lof_oil2': 0.05, 'lof_oil3': 0.05}
NO_DISC = ('eq',)
per = pd.Series(idx).dt.to_period('M').values
month_order = np.zeros(len(idx), int); c = 0
for t in range(len(idx)):
    if t == 0 or per[t] != per[t - 1]:
        c = 0
    month_order[t] = c; c += 1
YC = idx.year.to_numpy(); YU = np.unique(YC); YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]; FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
N1 = len(idx) // 2
YEND = []
for i in range(len(YU)):
    ix = np.flatnonzero(YM[i]); YEND.append((int(ix[0]) - 1, int(ix[-1])))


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


KINDS = ['D1'] + ['D%d' % i for i in range(2, 23)] + ['DL']


def run(LEGS, CODE2, tag, N_RAND=60000):
    def series(code):
        src = LOF if code in NEWC.values() else pool
        g = src[src['code'] == code].sort_values('date')
        s = g.set_index('date')['close'].astype(float); s = s[s.index.duplicated() == False]
        r = s.pct_change(); r = r.where(r.abs() <= 0.25, 0.0)
        return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values
    N = len(LEGS)
    DF = np.column_stack([R['eq'].values, R['cmd'].values] + [series(CODE2[k]) for k in LEGS[2:]])
    MU = DF.mean(0); I = {k: i for i, k in enumerate(LEGS)}
    DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
    N2 = DF2.shape[1]; MU2 = DF2.mean(0)
    SH2 = np.concatenate([[0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS],
                          [CASH_R / TD - MU2[-1]]])
    INC0 = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
            for e in np.arange(0.0, 1.0001, 0.05)}
    KS = np.array(sorted(INC0)); KV = np.array([INC0[k] for k in KS])

    def build(anc):
        W = np.ones((len(idx), N2)); WM = np.zeros_like(DF2)
        for t in range(len(idx)):
            W[t] = (1.0 + DF2[t]) if (t == 0 or anc[t]) else W[t - 1] * (1.0 + DF2[t])
            WM[t] = W[t] - 1.0
        return WM

    def batch_eval(WM, Wm, SEGI):
        segid, starts, ends = SEGI
        S = WM @ Wm; M = Wm.shape[1]
        LEN = (ends - starts + 1).astype(float)
        eq = np.clip(Wm[I['eq']], 0.0, 1.0)
        C = np.interp(eq, KS, KV) + Wm.T @ SH2
        lC = np.log1p(C); E = S[ends]
        CL = np.vstack([np.zeros((1, M)), np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
        k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
        nv = np.exp(CL[segid] + np.log1p(S) + k[:, None] * lC[None, :])
        T_ = nv.shape[0]
        ann = (nv[-1] ** (TD / T_) - 1) * 100
        dd = (nv / np.maximum.accumulate(nv, axis=0) - 1).min(axis=0) * 100
        yrs = np.zeros((len(YU), M))
        for i, (p0, p1) in enumerate(YEND):
            base = nv[p0] if p0 >= 0 else 1.0
            yrs[i] = (nv[p1] / base - 1) * 100
        return ann, dd, yrs[FULL].min(axis=0)

    N_CASH = N2 - 1; EQJ = I['eq']; OTHJ = [I[k] for k in LEGS if k != 'eq']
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
            s = W.sum(0); room = np.zeros_like(W)
            room[EQJ] = capeq - W[EQJ]
            for j in OTHJ:
                room[j] = capo - W[j]
            room[N_CASH] = 1e9
            room = np.maximum(room, 0.0); rs = room.sum(0); rs[rs <= 1e-12] = 1.0
            W = np.maximum(W + room * ((1.0 - s) / rs)[None, :], 0.0)
            if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
                break
        return W / W.sum(0, keepdims=True)

    rng = np.random.default_rng(20261203)
    BATCH = 2000
    All = []
    for b0 in range(0, N_RAND, BATCH):
        Wb = project(rng.dirichlet(np.ones(N2), BATCH).T)
        for WMk, Sgk in ANCV:
            a, d, wy = batch_eval(WMk, Wb, Sgk)
            ok = (d >= -20.0) & (wy > 0.0) & (d <= -0.5)
            if ok.any():
                for j in np.flatnonzero(ok):
                    All.append((float(a[j]), float(d[j]), float(wy[j]), Wb[:, j].copy()))
    A = np.array([x[0] for x in All]); D = np.array([x[1] for x in All])
    CAL = A / np.abs(D)
    print("\n" + "=" * 74)
    print("【%s】%d 腿，可行解 %d" % (tag, N, len(All)))
    ka = int(np.argmax(A)); kc = int(np.argmax(CAL))
    print("  (a) 年化最优 : %.2f%% / 回撤 %.2f%% / Calmar %.3f / 最差完整年 %+.2f%%" % (
        A[ka], D[ka], CAL[ka], All[ka][2]))
    print("  (b) Calmar最优: %.2f%% / 回撤 %.2f%% / Calmar %.3f / 最差完整年 %+.2f%%" % (
        A[kc], D[kc], CAL[kc], All[kc][2]))
    print("  Calmar 上包络 %.3f  vs 需求 2.00  → 差 %.1f%%" % (CAL.max(), (2.0 / CAL.max() - 1) * 100))
    for lbl, kk in (("年化最优", ka), ("Calmar最优", kc)):
        w = All[kk][3]
        top = [(LEGS[i] if i < N else 'cash', w[i]) for i in np.argsort(-w) if w[i] > 0.005]
        print("  %s 权重: %s" % (lbl, "  ".join("%s %.3f" % (n, v) for n, v in top)))
    # DD 门槛阶梯
    print("  --- 回撤门槛阶梯（该档内 年化最优 / Calmar最优）---")
    print("  %6s %10s %9s %8s | %10s %9s %8s" % ("gate", "年化", "回撤", "Calmar", "年化", "回撤", "Calmar"))
    for g in (8, 10, 12, 15, 18, 20):
        m = D >= -g
        if not m.any():
            continue
        ai = np.argmax(np.where(m, A, -1e9)); ci = np.argmax(np.where(m, CAL, -1e9))
        print("  %5d%% %9.2f%% %8.2f%% %8.3f | %9.2f%% %8.2f%% %8.3f" % (
            g, A[ai], D[ai], CAL[ai], A[ci], D[ci], CAL[ci]))
    return A.max(), CAL.max()


b_a, b_c = run(BASE, CODE, "基线 10 腿")
e_a, e_c = run(BASE + list(NEWC), {**CODE, **NEWC}, "扩展 14 腿（+4 条 LOF 商品腿）")
print("\n" + "=" * 74)
print("【结论】")
print("  基线 10 腿  : 年化上包络 %.2f%%   Calmar 上包络 %.3f" % (b_a, b_c))
print("  扩展 14 腿  : 年化上包络 %.2f%%   Calmar 上包络 %.3f" % (e_a, e_c))
print("  Δ年化 %+.2fpp   ΔCalmar %+.3f" % (e_a - b_a, e_c - b_c))
print("  40/20 需 Calmar 2.00；最好 %.3f，差 %.1f%%" % (max(b_c, e_c), (2.0 / max(b_c, e_c) - 1) * 100))
print("58C done")
