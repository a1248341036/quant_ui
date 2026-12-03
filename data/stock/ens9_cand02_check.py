# -*- coding: utf-8 -*-
"""§33 五腿候选（#02）的合规三检：判据 #52 五档折价敏感性 + 5 万整手下单表 + 板块口径

#02 = eq .400 / cmd .249 / dlv .279 / sb .030 / gz .014
     23.19% / −18.50% / 最差完整年 +8.28% / 年化差 1.11（§32.4）

进菜单前必须过的三关：
① 判据 #52：逐腿折价 0/3/6/8%（dlv 另加历史 11.5%）敏感性，看排序是否翻转；
② 5 万整手可买性：ETF 按 100 份/手取整，看实际建仓率；
③ 板块口径：eq 腿与 incumbent 完全相同 ⇒ §31 的 74.9% 主板 / 25.2% 不可买直接沿用。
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
NAME = {'eq': 'ens9 top10(A股)', 'cmd': '159980/159981 商品', 'gold': '518880 黄金',
        'b5': '511010 国债5年', 'nq': '513100 纳指', 'dlv': '512890 红利低波',
        'soy': '159985 豆粕', 'bond': '511260 十年国债', 'sb': '511360 短融',
        'gz': '511020 活跃国债'}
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
INC0 = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
        for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC0)
per = pd.Series(idx).dt.to_period('M').values
WM = np.zeros_like(DF)
W = np.ones((len(idx), N))
for t in range(len(idx)):
    W[t] = (1.0 + DF[t]) if (t == 0 or per[t] != per[t - 1]) else W[t - 1] * (1.0 + DF[t])
    WM[t] = W[t] - 1.0
SEGS = []
t = 0
while t < len(idx):
    u = t
    while u + 1 < len(idx) and per[u + 1] == per[t]:
        u += 1
    SEGS.append((t, u))
    t = u + 1


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC0[lo] if lo == hi else INC0[lo] + (e - lo) / (hi - lo) * (INC0[hi] - INC0[lo])


def SHV(disc):
    return np.array([0.0 if k in NO_DISC else disc.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])


def ev(w, disc=None):
    SH = SHV(DISC if disc is None else disc)
    C = incL(w[I['eq']]) + float(w @ SH)
    nv = np.ones(len(idx))
    cur = 1.0
    for a, b in SEGS:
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
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2), yrs


def mk(d):
    w = np.zeros(N)
    for k, v in d.items():
        w[I[k]] = v
    return w / w.sum()


W_I = mk({'eq': .3999, 'dlv': .3789, 'cmd': .1242, 'gold': .0262,
          'soy': .0195, 'bond': .0184, 'nq': .0178, 'b5': .0101})
W_2R = mk({'eq': .400, 'cmd': .249, 'dlv': .279, 'sb': .030, 'gz': .014})

# 真正的 #02 必须从 npz 取（§32 打印只列 >1% 的腿，重建会丢残差权重）
z = np.load('data/stock/_start1000_lc40.npz')
zl = list(z['legs'])
W_2 = np.zeros(N)
for j, nm in enumerate(zl):
    W_2[I[nm]] = float(z['s02'][j])
W_2 /= W_2.sum()
print('### 33.0 存档 #02（npz s02）全权重')
print('  ' + '  '.join('%s=%.6f' % (LEGS[i], W_2[i]) for i in range(N) if W_2[i] > 1e-6))
print('  重建版（§32 表里 >1%% 的 5 条腿归一）')
print('  ' + '  '.join('%s=%.6f' % (LEGS[i], W_2R[i]) for i in range(N) if W_2R[i] > 1e-6))

print()
print('### 33.1 基准复核（折价向量 = §26 定稿）')
for nm, w in (('incumbent 8 腿', W_I), ('#02 存档', W_2), ('#02 重建 5 腿', W_2R)):
    a, d, wy, hd, _ = ev(w)
    print('%-14s 年化 %6.2f%%  回撤 %6.2f%%  最差完整年 %+6.2f%%  年化差 %5.2f  Calmar %5.3f' % (
        nm, a, d, wy, hd, a / abs(d)))

print()
print('### 33.2 判据 #52：逐腿折价五档敏感性（其余腿保持定稿折价）')
print('%6s %6s   %-30s   %-30s %s' % ('', '', 'incumbent 8 腿', '#02 五腿', '排序'))
for k in ('dlv', 'cmd', 'nq', 'gold', 'soy'):
    lv = [0.0, 0.03, 0.06, 0.08]
    if k == 'dlv':
        lv = [0.0, 0.03, 0.06, 0.08, 0.115]
    if k == 'gold':
        lv = [0.0, 0.03, 0.06]
    print('  %s 折价:' % k)
    for v in lv:
        dd2 = dict(DISC)
        dd2[k] = v
        a1, d1, w1, h1, _ = ev(W_I, dd2)
        a2, d2, w2, h2, _ = ev(W_2, dd2)
        print('    %5.1f%%   inc %6.2f%%/%6.2f%%/%+6.2f%%/%4.2f   #02 %6.2f%%/%6.2f%%/%+6.2f%%/%4.2f   %s' % (
            v * 100, a1, d1, w1, h1, a2, d2, w2, h2, '#02 更优' if a2 > a1 else 'incumbent 更优'))

print()
print('### 33.3 全腿同时归零折价（最保守下界）')
z = {kk: 0.0 for kk in DISC}
for nm, w in (('incumbent', W_I), ('#02', W_2)):
    a, d, wy, hd, _ = ev(w, z)
    print('%-14s 年化 %6.2f%%  回撤 %6.2f%%  最差完整年 %+6.2f%%  年化差 %5.2f' % (nm, a, d, wy, hd))

print()
print('### 33.4 #02 的 5 万整手下单表')
last = pool.sort_values('date').groupby('code').tail(1).set_index('code')['close'].astype(float)


def parts(k, amt):
    """返回 [(code, 金额)]：cmd 由 159980/159981 各半构成"""
    if k == 'cmd':
        return [('sz159980', amt / 2), ('sz159981', amt / 2)]
    return [(CODE[k], amt)]


rows = []
for k in LEGS:
    if W_2[I[k]] < 1e-6:
        continue
    amt = W_2[I[k]] * CAP
    if k == 'eq':
        rows.append((k, W_2[I[k]], amt, None, None, '10 只 A 股，整手规则同 §27.2'))
        continue
    for c, a in parts(k, amt):
        px = float(last.get(c, np.nan))
        lots = int(np.floor(a / (px * 100))) if px == px and px > 0 else 0
        rows.append((k, W_2[I[k]] * (1.0 if k != 'cmd' else 0.5),
                     lots * px * 100, px, lots * 100, c))
rows.sort(key=lambda x: -x[2])
used = 0.0
print('%5s  %-20s %7s %9s %8s %8s  %s' % ('腿', '名称', '权重', '金额', '收盘价', '份额', '代码'))
for k, wt, amt, px, sh, note in rows:
    print('%5s  %-20s %6.2f%% %9.0f %8s %8s  %s' % (
        k, NAME[k], wt * 100, amt,
        '-' if px is None or px != px else '%.3f' % px,
        '-' if sh is None else '%d' % sh, note))
    used += amt
print('  现金(511880)  %-14s %6.2f%% %9.0f' % ('', (CAP - used) / CAP * 100, CAP - used))
print('  已下单 %.0f 元 / 建仓率 %.1f%%（差额为整手取整与现金）' % (used, used / CAP * 100))

print()
print('### 33.5 板块口径')
print('  `eq` 腿与 incumbent 逐位相同 ⇒ §31 结论直接沿用：')
print('  top10 板块 mix 主板 74.9% / 不可买 25.2%（创业板 19.9% + 科创板 5.3%），')
print('  三档口径最差差 0.22pp，不触发判据 #61 的 >40% 重写线。')
print()
print('§33 done')

# ---------- 33.6 整手截断：目标权重 vs 5 万实际可买权重 ----------
print()
print('### 33.6 整手截断审计（5 万、ETF 100 份/手、A 股 100 股/手）')
CASH_R = 0.01449
DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
N2 = DF2.shape[1]
MU2 = DF2.mean(0)
SH2 = np.concatenate([SHV(DISC), [CASH_R / TD - MU2[-1]]])
W2m = np.ones((len(idx), N2))
WM2 = np.zeros_like(DF2)
for t in range(len(idx)):
    W2m[t] = (1.0 + DF2[t]) if (t == 0 or per[t] != per[t - 1]) else W2m[t - 1] * (1.0 + DF2[t])
    WM2[t] = W2m[t] - 1.0


def ev2(w):
    C = incL(w[I['eq']]) + float(w @ SH2)
    nv = np.ones(len(idx))
    cur = 1.0
    for a, b in SEGS:
        sg = WM2[a:b + 1] @ w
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
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2)


def to_exec(w):
    e = np.zeros(N2)
    for k in LEGS:
        j = I[k]
        if w[j] < 1e-9:
            continue
        amt = w[j] * CAP
        if k == 'eq':
            e[j] = amt / CAP          # A 股按 100 股取整在 §27.2 处理，这里按金额计
            continue
        for c, a in parts(k, amt):
            px = float(last.get(c, np.nan))
            if px != px or px <= 0:
                continue
            lots = int(np.floor(a / (px * 100)))
            e[j] += lots * px * 100 / CAP
    e[N2 - 1] = max(0.0, 1.0 - e.sum())
    return e


def from_npz(fn, key):
    zz = np.load(fn)
    zl2 = list(zz['legs'])
    v = np.asarray(zz[key], float).ravel()
    ww = np.zeros(N)
    for j, nm in enumerate(zl2):
        if nm in I:
            ww[I[nm]] += v[j]
    return ww / ww.sum() if ww.sum() > 0 else ww


# 全部从存档 npz 取，禁止手打权重（判据 #51/#55）
W_C20 = from_npz('data/stock/_frontier_m_etf.npz', 'cap20')        # 无单腿上限、cap20
W_L40 = from_npz('data/stock/_frontier_etf_legcap.npz', 'lc40')    # 单腿≤40%
W_35 = from_npz('data/stock/_frontier_etf_legcap.npz', 'lc35')     # 单腿≤35%

print('%14s  %-6s %8s %8s %8s %8s' % ('配置', '口径', '年化', '回撤', '最差完整年', '年化差'))
for nm, w in (('incumbent', W_I), ('#02', W_2), ('cap20上限无', W_C20),
              ('lc40官方', W_L40), ('lc35', W_35)):
    a0, d0, y0, h0 = ev2(np.concatenate([w, [0.0]]))
    e = to_exec(w)
    a1_, d1_, y1_, h1_ = ev2(e)
    nz = int((np.abs(e[:N] - w) > 1e-9).sum())
    print('%14s  %-6s %8.2f %8.2f %+8.2f %8.2f' % (nm, '目标', a0, d0, y0, h0))
    print('%14s  %-6s %8.2f %8.2f %+8.2f %8.2f   Δ年化 %+.2f  现金 %.1f%%  被截断腿 %d' % (
        '', '可执行', a1_, d1_, y1_, h1_, a1_ - a0, e[-1] * 100, nz))
    print('%14s  %s' % ('', ' '.join('%s%.3f' % (LEGS[i], e[i]) for i in range(N) if e[i] > 1e-9)))
print()
print('§33 全部完成')
