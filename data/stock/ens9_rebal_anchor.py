# -*- coding: utf-8 -*-
"""§35 调仓日的位置：月度归位日偏移五日扫描（判据 #59 平台检验）

此前所有前沿都隐含一个假设——**归位发生在每月第一个交易日**（`per[t] != per[t-1]`）。
归位日的位置是一个从未被扫描过的自由度：它不改变持仓节奏（仍是月度），
只改变"哪一天的收盘价被用来定权重"。

锚点定义（都在同一个月内，只换日期不改频率）：
  D0  = 月初（现行口径）
  D5  = 每月第 5 个交易日
  D10 = 第 10 个
  D15 = 第 15 个（月中）
  D20 = 第 20 个
  DL  = 每月最后一个交易日（月末）
"""
import pandas as pd, numpy as np, sys, warnings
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
KS = sorted(INC0)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC0[lo] if lo == hi else INC0[lo] + (e - lo) / (hi - lo) * (INC0[hi] - INC0[lo])


# ---------- 锚点 ----------
per = pd.Series(idx).dt.to_period('M').values
month_order = np.zeros(len(idx), int)      # 每笔日期在其月内的序号（0-based）
cnt = 0
for t in range(len(idx)):
    if t == 0 or per[t] != per[t - 1]:
        cnt = 0
    month_order[t] = cnt
    cnt += 1
month_size = np.zeros(len(idx), int)
mp = pd.Series(month_order)
for t in range(len(idx)):
    month_size[t] = (per == per[t]).sum()
month_pos = month_size - 1 - month_order   # 距月末还有几天（0 = 月末）


def anchors(kind):
    a = np.zeros(len(idx), bool)
    if kind == 'D0':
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


def segs(anc):
    out = []
    s = 0
    for t in range(1, len(idx)):
        if anc[t]:
            out.append((s, t - 1))
            s = t
    out.append((s, len(idx) - 1))
    return out


def evaluate(w, anc):
    WM = build(anc)
    SG = segs(anc)
    C = incL(w[I['eq']]) + float(w @ SH2)
    nv = np.ones(len(idx))
    cur = 1.0
    for a, b in SG:
        sg = WM[a:b + 1] @ w
        k = np.arange(1, b - a + 2)
        nv[a:b + 1] = cur * (1.0 + sg) * (1.0 + C) ** k
        cur = nv[b]
    dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
    ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
    yrs = []
    for i in range(len(YU)):
        ix = np.flatnonzero(YM[i])
        prev = nv[ix[0] - 1] if ix[0] > 0 else 1.0
        yrs.append((nv[ix[-1]] / prev - 1) * 100)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
    turn = float(np.abs(np.diff(WM[anc])).sum(1).mean()) if anc.sum() > 1 else 0.0
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2), len(SG)


def mk(d):
    w = np.zeros(N2)
    for k, v in d.items():
        w[I[k]] = v
    w[N2 - 1] = max(0.0, 1.0 - w[:N].sum())
    return w


def from_npz(fn, key):
    zz = np.load(fn)
    zl = list(zz['legs'])
    v = np.asarray(zz[key], float).ravel()
    w = np.zeros(N2)
    for j, nm in enumerate(zl):
        if nm in I:
            w[I[nm]] += v[j]
    w[N2 - 1] = max(0.0, 1.0 - w[:N].sum())
    return w


W_L40 = from_npz('data/stock/_frontier_etf_legcap.npz', 'lc40')
W_C20 = from_npz('data/stock/_frontier_m_etf.npz', 'cap20')
W_35 = from_npz('data/stock/_frontier_etf_legcap.npz', 'lc35')
zc = np.load('data/stock/_frontier_exec5w.npz')
EXEC_LEGS = list(zc['legs'])
W_CAND0 = mk({k: float(zc['cand0'][j]) for j, k in enumerate(EXEC_LEGS)})

KINDS = ['D0', 'D5', 'D10', 'D15', 'D20', 'DL']
print('### 35.1 归位日偏移五日扫描（权重固定，只换归位日）')
print('%5s %9s %9s %9s %9s %9s %9s' % ('锚点', 'lc40年化', 'lc40回撤', 'lc40年化差',
                                       'cap20年化', 'cap20回撤', 'cand0年化'))
res = {}
for kd in KINDS:
    anc = anchors(kd)
    a1, d1, y1, h1, n1 = evaluate(W_L40, anc)
    a2, d2, y2, h2, n2 = evaluate(W_C20, anc)
    a3, d3, y3, h3, n3 = evaluate(W_CAND0, anc)
    res[kd] = (a1, d1, y1, h1, a2, d2, a3, d3, y3, h3)
    print('%5s %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f' % (kd, a1, d1, h1, a2, d2, a3))

print()
print('### 35.2 判据 #59 平台检验（lc40 / cand0）')
a_l = np.array([res[k][0] for k in KINDS])
a_c = np.array([res[k][6] for k in KINDS])
print('  lc40 年化 %.2f / %.2f / %.2f / %.2f / %.2f / %.2f   极差 %.2fpp  中位 %.2f' % (
    tuple(a_l) + (a_l.max() - a_l.min(), np.median(a_l))))
print('  cand0 年化 %.2f / %.2f / %.2f / %.2f / %.2f / %.2f  极差 %.2fpp  中位 %.2f' % (
    tuple(a_c) + (a_c.max() - a_c.min(), np.median(a_c))))
best = KINDS[int(np.argmax(a_l))]
print('  lc40 最优锚点 %s；次优 %.2fpp 内共有 %d 个锚点（±1.0pp 内 %d 个）' % (
    best, a_l.max() - a_l[np.argsort(-a_l)[1]],
    int((a_l >= a_l.max() - 0.5).sum()), int((a_l >= a_l.max() - 1.0).sum())))
print('  ⇒ 若最优锚点孤立（±0.5pp 内只它一个）视为尖点，不采信；否则视为平台。')

print()
print('### 35.3 lc40 在全部锚点上的完整指标')
print('%5s %8s %8s %9s %8s %7s' % ('锚点', '年化', '回撤', '最差完整年', '年化差', 'Calmar'))
for kd in KINDS:
    a, d, y, h = res[kd][0], res[kd][1], res[kd][2], res[kd][3]
    print('%5s %8.2f %8.2f %+9.2f %8.2f %7.3f' % (kd, a, d, y, h, a / abs(d)))
# ---------- 35.4 判据 #59 严格版：逐日 1..22 + 月末的平台检验 ----------
print()
print('### 35.4 归位日逐日扫描（判据 #59：相邻值必须构成平台）')
ks = ['D%d' % i for i in range(1, 23)] + ['DL']
tab = []
for kd in ks:
    anc = anchors(kd)
    a, d, y, h, n = evaluate(W_L40, anc)
    tab.append((kd, a, d, y, h))
A = np.array([t[1] for t in tab])
D = np.array([t[2] for t in tab])
print('  lc40 年化：min %.2f / 中位 %.2f / max %.2f / 极差 %.2fpp' % (
    A.min(), np.median(A), A.max(), A.max() - A.min()))
print('  %5s %8s %8s %9s %8s' % ('锚点', '年化', '回撤', '最差完整年', '年化差'))
for t in tab:
    print('  %5s %8.2f %8.2f %+9.2f %8.2f' % t)
imax = int(np.argmax(A))
print()
print('  最优锚点 %s (%.2f%%)；相邻 ±1 日: %s' % (
    tab[imax][0], A[imax],
    ' / '.join('%s %.2f' % (tab[j][0], A[j]) for j in range(max(0, imax - 1), min(len(tab), imax + 2)))))
print('  ±1 日平台判据 (Calmar(峰)/Calmar(邻) < 2): %s' % (
    '平台' if all(tab[j][4] > tab[imax][4] / 2 for j in range(max(0, imax - 1), min(len(tab), imax + 2))) else '尖点'))
print('  回撤：月初(D1) %.2f%% vs 全部锚点中位 %.2f%% vs 最优 %.2f%%  ⇒ %s' % (
    tab[0][2], np.median(D), D.max(),
    '月初不是最差也不是最好（无系统性）' if abs(tab[0][2] - np.median(D)) < 0.35 else '月初系统性偏离'))
print('  回撤好于月初的锚点：%d/%d' % (int((D > tab[0][2] + 1e-9).sum()), len(D)))
print()
print('§35 全部完成')
