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

# ================= §34 5 万实盘腿空间重搜 =================
# 整手审计（§33.6）说明：511xxx 债券 ETF 一手 1.1~1.4 万元（占 5 万的 22~28%），
# 5 万下买不到一手 ⇒ 5 万账户真实可选腿只有：eq / dlv / cmd / nq / gold / soy + 现金。
# 本段就在这个"实盘腿空间"里重搜，目标函数本身就是整手截断后的可执行权重。

EXEC_LEGS = ['eq', 'dlv', 'cmd', 'nq', 'gold', 'soy']
EX = {k: I[k] for k in EXEC_LEGS}
PX = {k: i for i, k in enumerate(EXEC_LEGS)}
NE = len(EXEC_LEGS)
CASH_R = 0.01449

last = pool.sort_values('date').groupby('code').tail(1).set_index('code')['close'].astype(float)


def parts(k, amt):
    if k == 'cmd':
        return [('sz159980', amt / 2), ('sz159981', amt / 2)]
    return [(CODE[k], amt)]


def lot_amt(k, amt):
    """返回该腿在 5 万下真正能买到的金额"""
    if k == 'eq':
        return amt
    tot = 0.0
    for c, a in parts(k, amt):
        px = float(last.get(c, np.nan))
        if px != px or px <= 0:
            continue
        tot += int(np.floor(a / (px * 100))) * px * 100
    return tot


DF2 = np.column_stack([DF, np.full(len(idx), CASH_R / TD)])
N2 = DF2.shape[1]
MU2 = DF2.mean(0)
SH2 = np.concatenate([SHV(DISC), [CASH_R / TD - MU2[-1]]])
W2m = np.ones((len(idx), N2))
WM2 = np.zeros_like(DF2)
for t in range(len(idx)):
    W2m[t] = (1.0 + DF2[t]) if (t == 0 or per[t] != per[t - 1]) else W2m[t - 1] * (1.0 + DF2[t])
    WM2[t] = W2m[t] - 1.0


def evw(w):
    """w 长度 N2，最后一维是现金"""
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


def to_full(we):
    """6 腿权重 -> 10 腿 + 现金（其余腿归零），现金吃掉剩余"""
    w = np.zeros(N2)
    for k in EXEC_LEGS:
        w[I[k]] = we[PX[k]]
    w[N2 - 1] = max(0.0, 1.0 - w[:N].sum())
    return w


def ev_ex(we):
    """把 6 腿目标权重先过整手，再评估"""
    full = np.zeros(N2)
    for k in EXEC_LEGS:
        amt = we[PX[k]] * CAP
        full[I[k]] = lot_amt(k, amt) / CAP
    full[N2 - 1] = max(0.0, 1.0 - full[:N].sum())
    a, d, wy, hd = evw(full)
    return a, d, wy, hd, full


def climb_ex(we0, cap, legcap):
    w = np.asarray(we0, float).copy()
    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        w = np.ones(NE) / NE
    w /= w.sum()
    w = np.minimum(w, legcap)
    w /= w.sum()
    best = ev_ex(w)
    a, d, wy, hd = best[0], best[1], best[2], best[3]
    for s in (0.04, 0.02, 0.008, 0.002):
        for _ in range(80):
            imp = False
            for i in range(NE):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c.sum() <= 0:
                        continue
                    c /= c.sum()
                    if c.max() > legcap + 1e-9:
                        continue
                    a2, d2, wy2, hd2, _ = ev_ex(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


# baseline：§27.2 推荐档过整手（§33.6 已测 = 23.35 / -18.10 / +6.93 / 1.65）
we_I = np.array([W_I[I[k]] for k in EXEC_LEGS])
we_I /= we_I.sum()
a0, d0, y0, h0, f0 = ev_ex(we_I)
print()
print('### 34.1 baseline：推荐档 6 腿目标 + 真实现金（§33.6 口径）')
print('  目标(归一到 6 腿) ' + ' '.join('%s%.4f' % (k, we_I[PX[k]]) for k in EXEC_LEGS))
print('  可执行           ' + ' '.join('%s%.4f' % (k, f0[I[k]]) for k in EXEC_LEGS)
      + '  cash %.4f' % f0[-1])
print('  年化 %.2f%%  回撤 %.2f%%  最差完整年 %+.2f%%  年化差 %.2f' % (a0, d0, y0, h0))

# ---------- 1000 起点盲评 ----------
rng2 = np.random.default_rng(7788)
S2 = [rng2.dirichlet(np.ones(NE)) for _ in range(600)]
S2 += [rng2.dirichlet(np.full(NE, 0.3)) for _ in range(300)]
S2 += [rng2.dirichlet(np.full(NE, 3.0)) for _ in range(100)]
S2.append(we_I)
S2 = S2[:1000] + [we_I]
rows2 = []
for s in S2:
    s = np.asarray(s, float)
    s = np.minimum(s, 0.40)
    s /= s.sum()
    a, d, wy, hd, _ = ev_ex(s)
    rows2.append((a, d, wy, hd))
rows2 = np.array(rows2)
feas2 = (rows2[:, 1] >= -20.0) & (rows2[:, 2] > 0)
print()
print('### 34.2 1000 起点盲评（6 腿实盘空间 + 单腿≤40%）')
print('  可行 %d/%d = %.1f%%  上包络 %.2f%%  中位 %.2f%%  跨度 %.2fpp' % (
    feas2.sum(), len(rows2), feas2.sum() / len(rows2) * 100,
    rows2[feas2, 0].max(), np.median(rows2[feas2, 0]),
    rows2[feas2, 0].max() - rows2[feas2, 0].min()))
print('  可行解中超 baseline %.2f%% 的：%d' % (a0, int((feas2 & (rows2[:, 0] > a0)).sum())))

# ---------- 爬升 ----------
order2 = [i for i in np.argsort(-rows2[:, 0]) if feas2[i]][:40]
sols2 = []
for j in order2:
    w, a, d, wy, hd = climb_ex(S2[j], 20.0, 0.40)
    if d >= -20.0 - 1e-9 and wy > 0 and w.max() <= 0.40 + 1e-9:
        sols2.append((a, d, wy, hd, w))
print()
print('### 34.3 爬升后（%d/%d 可行）' % (len(sols2), len(order2)))
if sols2:
    sols2.sort(key=lambda x: -x[0])
    aa = np.array([s[0] for s in sols2])
    print('  上包络 %.2f%%  中位 %.2f%%  跨度 %.2fpp  超 baseline 的 %d/%d' % (
        aa.max(), np.median(aa), aa.max() - aa.min(), int((aa > a0 + 1e-9).sum()), len(aa)))
    print('%8s %8s %9s %8s %7s   %s' % ('年化', '回撤', '最差完整年', '年化差', 'Calmar', '可执行权重'))
    for a, d, wy, hd, w in sols2[:8]:
        _, _, _, _, full = ev_ex(w)
        print('%8.2f %8.2f %+9.2f %8.2f %7.3f   %s' % (
            a, d, wy, hd, a / abs(d),
            ' '.join('%s%.3f' % (k, full[I[k]]) for k in EXEC_LEGS if full[I[k]] > 1e-9)
            + '  cash%.3f' % full[-1]))
    print()
    print('  前 8 名严格超过 baseline(%.2f%%) 且最差完整年 ≥ baseline(%+.2f%%) 的：' % (a0, y0))
    dom = [s for s in sols2 if s[0] > a0 + 0.05 and s[2] >= y0]
    print('    %d 个' % len(dom))
    for a, d, wy, hd, w in dom[:5]:
        _, _, _, _, full = ev_ex(w)
        print('    %6.2f%% / %7.2f%% / %+6.2f%% / %5.2f   %s  cash%.3f' % (
            a, d, wy, hd,
            ' '.join('%s%.3f' % (k, full[I[k]]) for k in EXEC_LEGS if full[I[k]] > 1e-9),
            full[-1]))
    bestw = sols2[0][4]
    savek = {'wexec_%s' % k: np.array([bestw[PX[k]]]) for k in EXEC_LEGS}
    np.savez('data/stock/_frontier_exec5w.npz', legs=np.array(EXEC_LEGS),
             best=bestw, baseline=we_I, **savek)
# ---------- 34.4 逐年对决 + 存档 ----------
print()
print('### 34.4 逐年对决（可执行权重口径，含整手）')
cands = []
for a, d, wy, hd, w in sols2:
    if wy >= 6.0 and hd <= 1.2:
        cands.append((a, d, wy, hd, w))
cands.sort(key=lambda x: -x[0])
print('  筛选：最差完整年 ≥ +6.0%% 且 年化差 ≤ 1.2 → %d 个' % len(cands))
sel = cands[:6]


def yrs_of(we):
    _, _, _, _, full = ev_ex(we)
    C = incL(full[I['eq']]) + float(full @ SH2)
    nv = np.ones(len(idx))
    cur = 1.0
    for a, b in SEGS:
        sg = WM2[a:b + 1] @ full
        k = np.arange(1, b - a + 2)
        nv[a:b + 1] = cur * (1.0 + sg) * (1.0 + C) ** k
        cur = nv[b]
    out = []
    for i in range(len(YU)):
        ix = np.flatnonzero(YM[i])
        prev = nv[ix[0] - 1] if ix[0] > 0 else 1.0
        out.append((nv[ix[-1]] / prev - 1) * 100)
    return np.array(out), full


head = '%-14s' + ' %8d' * len(YU)
print(head % (('配置',) + tuple(YU)))
rec = {}
base_yrs, _ = yrs_of(we_I)
rec['base6腿'] = base_yrs
print(('%-14s' % 'base6腿') + ''.join(' %+8.2f' % v for v in base_yrs))
for j, (a, d, wy, hd, w) in enumerate(sel):
    y, full = yrs_of(w)
    nm = 'cand%d' % j
    rec[nm] = y
    print(('%-14s' % nm) + ''.join(' %+8.2f' % v for v in y))
    print('   %-11s 年化 %6.2f%% 回撤 %6.2f%% 最差完整年 %+6.2f%% 年化差 %5.2f Calmar %5.3f' % (
        '', a, d, wy, hd, a / abs(d)))
    print('   %-11s %s  cash%.3f' % (
        '', ' '.join('%s%.3f' % (k, full[I[k]]) for k in EXEC_LEGS if full[I[k]] > 1e-9), full[-1]))
print()
print('  逐年胜（对 base6腿）:')
for nm, y in rec.items():
    if nm == 'base6腿':
        continue
    print('    %-6s 胜 %d/%d  最差年 %+.2f%% (base %+.2f%%)' % (
        nm, int((y > base_yrs + 1e-9).sum()), len(YU), y.min(), base_yrs.min()))
if sel:
    np.savez('data/stock/_frontier_exec5w.npz', legs=np.array(EXEC_LEGS),
             baseline=we_I, **{'cand%d' % j: sel[j][4] for j in range(len(sel))})
    print()
    print('  存档 data/stock/_frontier_exec5w.npz：baseline + cand0..cand%d' % (len(sel) - 1))
print()
print('§34 全部完成')
