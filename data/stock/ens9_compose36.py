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

# ---------- §36 合成：把 §34 的实盘解 × §35 的锚点 ----------
EXE = list(np.load('data/stock/_frontier_exec5w.npz')['legs'])


def w6(fn, key, exe=None):
    zz = np.load(fn)
    legs = list(zz['legs']) if exe is None else list(exe)
    v = np.asarray(zz[key], float).ravel()
    w = np.zeros(N2)
    for j, nm in enumerate(legs):
        if nm in I:
            w[I[nm]] += v[j]
    w[N2 - 1] = max(0.0, 1.0 - w[:N].sum())
    return w


W_02 = w6('data/stock/_start1000_lc40.npz', 's02')
W_C1 = w6('data/stock/_frontier_exec5w.npz', 'cand1', EXE)
W_C2 = w6('data/stock/_frontier_exec5w.npz', 'cand2', EXE)
W_C0 = w6('data/stock/_frontier_exec5w.npz', 'cand0', EXE)

CAND = [('cap20 无上限', W_C20), ('lc40 推荐', W_L40), ('lc35 路径最稳', W_35),
        ('#02 最差年优先', W_02), ('cand0 实盘六腿', W_C0),
        ('cand1 深谷', W_C1), ('cand2 最深谷', W_C2)]
ANC = ['D1', 'D18', 'DL']

print('### 36.1 七套权重 × 三个锚点（年化/回撤/最差完整年/年化差）')
print('%-18s %-4s %8s %8s %9s %8s %7s' % ('配置', '锚点', '年化', '回撤', '最差完整年', '年化差', 'Calmar'))
BEST = {}
for nm, w in CAND:
    for kd in ANC:
        a, d, y, h, n = evaluate(w, anchors(kd))
        print('%-18s %-4s %8.2f %8.2f %+9.2f %8.2f %7.3f' % (nm, kd, a, d, y, h, a / abs(d)))
        BEST[(nm, kd)] = (a, d, y, h)
    print()

print('### 36.2 锚点收益（同一权重，D18/DL 相对 D1）')
print('%-18s %8s %8s %8s   %8s %8s %8s' % ('配置', 'D1年化', 'D18年化', 'DL年化',
                                          'D1回撤', 'D18回撤', 'DL回撤'))
for nm, w in CAND:
    r = [BEST[(nm, k)] for k in ANC]
    print('%-18s %8.2f %8.2f %8.2f   %8.2f %8.2f %8.2f' % (
        nm, r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1]))

print()
print('### 36.3 逐年（cand0@D18 vs lc40@D1 vs #02@D18）')


def yrs_full(w, kd):
    anc = anchors(kd)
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
    out = []
    for i in range(len(YU)):
        ix = np.flatnonzero(YM[i])
        prev = nv[ix[0] - 1] if ix[0] > 0 else 1.0
        out.append((nv[ix[-1]] / prev - 1) * 100)
    return np.array(out)


print('%-18s' % '配置' + ''.join(' %8d' % v for v in YU))
base = None
for nm, w, kd in [('lc40@D1', W_L40, 'D1'), ('lc40@D18', W_L40, 'D18'),
                  ('cand0@D1', W_C0, 'D1'), ('cand0@D18', W_C0, 'D18'),
                  ('#02@D18', W_02, 'D18'), ('cap20@D18', W_C20, 'D18')]:
    y = yrs_full(w, kd)
    if nm == 'lc40@D1':
        base = y
    print('%-18s' % nm + ''.join(' %+8.2f' % v for v in y)
          + ('   胜 %d/%d' % (int((y > base + 1e-9).sum()), len(YU)) if base is not None else ''))

print()
print('### 36.4 cand0@D18 的 5 万下单表（六腿全部买得到一手）')
last = pool.sort_values('date').groupby('code').tail(1).set_index('code')['close'].astype(float)
CODE2 = {'gold': ['sh518880'], 'nq': ['sh513100'], 'dlv': ['sh512890'],
         'soy': ['sz159985'], 'cmd': ['sz159980', 'sz159981']}
w0 = W_C0
tot = 0.0
for k in EXE:
    amt = w0[I[k]] * CAP
    if k == 'eq':
        print('  %-5s 目标 %8.0f 元  （A 股 top10，整手规则见 §27.2）' % (k, amt))
        tot += amt
        continue
    cs = CODE2[k]
    slots = []
    for c in cs:
        px = float(last.get(c, np.nan))
        sub = amt / len(cs)
        sh = int(np.floor(sub / (px * 100))) * 100
        slots.append('%s %.3f %d份 %.0f元' % (c, px, sh, sh * px))
        tot += sh * px
    print('  %-5s 目标 %8.0f 元   %s' % (k, amt, ' | '.join(slots)))
cash = max(0.0, CAP - tot)
print('  现金  %8.0f 元 (%.1f%%)' % (cash, cash / CAP * 100))
print('  已下单 %.0f 元  建仓率 %.1f%%' % (tot, tot / CAP * 100))
print()
print('§36 全部完成')
