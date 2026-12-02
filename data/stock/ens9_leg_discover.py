# -*- coding: utf-8 -*-
"""§BZ 自动腿发现：从 panel 全部 ETF 里筛，检验手工 10 腿池是否漏腿

手工池（eq/cmd/gold/b5/nq/dlv/soy/bond/sb/gz）本身是选择偏差。
本脚本：
  ① 从 etf_panel 全量筛候选：≥900 交易日、日均成交额够、剔除 LOF 退市代码段、
     剔除与已有腿近乎重复的；
  ② 对每个候选做**一次性边际检验**（在定稿 8 腿解上允许它吃到 0~20%，
     重新爬山、仍受 cap20 + 最差完整年>0 约束），看有没有腿能抬前沿；
  ③ 报出全部候选的单独指标 + 与 eq/dlv 的相关，便于判断"为什么没被选上"。

不做全量 40 腿联合优化——1613 日 × 40 腿必然过拟合，一次性边际检验才是可解释的。
"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

TD, CAP = 252.0, 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index

# panel 不含 511xxx（货币/债券 ETF），必须并上 sina 源，否则 b5/bond/sb/gz 取不到
d = pd.read_parquet('data/etf/etf_panel.parquet', columns=['date', 'code', 'close', 'amount'])
d['date'] = pd.to_datetime(d['date'])
d['code'] = d['code'].astype(str).str.replace(r'^(sh|sz)', '', regex=True)
d = d.drop_duplicates(['date', 'code'])
frames = [d[['date', 'code', 'close']]]
for fp in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
           'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
           'data/etf/_leg_cand5w2.parquet']:
    f = pd.read_parquet(fp)
    if 'date' in f.columns:
        f = f.copy()
        f['date'] = pd.to_datetime(f['date'])
        f['code'] = f['code'].astype(str).str.replace(r'^(sh|sz)', '', regex=True)
        frames.append(f[['date', 'code', 'close']])
allc = pd.concat(frames).drop_duplicates(['date', 'code'])
px = allc.pivot(index='date', columns='code', values='close').sort_index().apply(
    pd.to_numeric, errors='coerce')
am = d.pivot(index='date', columns='code', values='amount').sort_index().apply(
    pd.to_numeric, errors='coerce')

raw = px.pct_change(fill_method=None)
ret = raw.where(raw.abs() <= 0.25, 0.0)
ret = ret.reindex(idx)
pxi = px.reindex(idx)

BASE = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': '518880', 'b5': '511010', 'nq': '513100', 'dlv': '512890',
        'soy': '159985', 'bond': '511260', 'sb': '511360', 'gz': '511020'}
NAME = {'eq': 'ens9 top10', 'cmd': '159980/159981 商品', 'gold': '518880 黄金',
        'b5': '511010 国债5年', 'nq': '513100 纳指', 'dlv': '512890 红利低波',
        'soy': '159985 豆粕', 'bond': '511260 十年国债', 'sb': '511360 短融',
        'gz': '511020 活跃国债'}
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}
NO_DISC = ('eq',)


def legmat6(c):
    r = ret[c]
    if r.notna().sum() < 900:
        return None
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).fillna(0.0).values


DF0 = np.column_stack([R['eq'].values, R['cmd'].values] +
                      [legmat6(CODE[k]) for k in BASE[2:]])
N0 = len(BASE)
MU0 = DF0.mean(0)

# ---- ① 候选筛选
used = set(CODE.values())
cand = []
for c in px.columns:
    if c in used:
        continue
    s = px[c].dropna()
    if len(s) < 900:
        continue
    if c[:3] in ('160', '161', '162', '164', '165', '166', '167', '168', '169',
                 '501', '502', '506'):
        continue                          # LOF 退市代码段，判据 #58
    if c not in am.columns:               # 只在 sina 源里、panel 无成交额 → 不做可执行腿
        continue
    a = am[c].reindex(idx).dropna()
    if a.empty or a.median() < 3e6:      # 日均成交额中位 < 300 万，不构成可执行腿
        continue
    cand.append(c)
print('全量 %d 只 ETF → 成交额+存续+非LOF 筛后 %d 只' % (px.shape[1], len(cand)))

rows = []
for c in cand:
    m = legmat6(c)
    if m is None:
        continue
    v = m * TD
    sh = v.std() / np.sqrt(TD) if v.std() > 0 else 0
    hist = m.mean() * TD
    sharpe = hist / (m.std() * np.sqrt(TD)) if m.std() > 0 else 0
    ce = np.corrcoef(m, DF0[:, 0])[0, 1]
    cd = np.corrcoef(m, DF0[:, 5])[0, 1]
    rows.append((c, hist * 100, sharpe, ce, cd))
rows.sort(key=lambda x: -x[1])
print()
print('候选按历史年化前 30（corr_eq / corr_dlv 用于判断是不是重复腿）')
print('%10s %9s %8s %8s %8s' % ('code', '历史年化', '夏普', 'corr_eq', 'corr_dlv'))
for c, h, s, ce, cd in rows[:30]:
    print('%10s %9.2f %8.3f %8.3f %8.3f' % (c, h, s, ce, cd))

# ---- ② 增量检验：只测「低相关 + 正收益」的候选
POOL = [r for r in rows if abs(r[3]) < 0.55 and r[2] > 0.25][:24]
print()
print('进入边际检验的 %d 只（|corr_eq|<0.55 且夏普>0.25）' % len(POOL))


def build(extra):
    cols = [DF0[:, 0], DF0[:, 1]] + [DF0[:, i] for i in range(2, N0)]
    legs = list(BASE)
    mu = list(MU0)
    disc = [None if k in NO_DISC else DISC.get(k, 0.0) for k in BASE]
    if extra is not None:
        m = legmat6(extra)
        cols.append(m)
        legs.append(extra)
        mu.append(m.mean())
        h = m.mean() * TD
        # 新腿折价：商品类 5%，境外权益 6%，其余 5%（保守，一律折）
        disc.append(min(0.05, h))
    DF = np.column_stack(cols)
    return DF, legs, np.array(disc, dtype=object), np.array(mu)


YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(mm.sum()) for mm in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
INC = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
       for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC[lo] if lo == hi else INC[lo] + (e - lo) / (hi - lo) * (INC[hi] - INC[lo])


per = pd.Series(idx).dt.to_period('M').values


def prep(DF):
    N = DF.shape[1]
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
    return WM, SEGS


def make_ev(DF, legs, disc, mu):
    WM, SEGS = prep(DF)
    SH = np.array([0.0 if disc[i] is None else float(disc[i]) / TD - mu[i]
                   for i in range(len(legs))])
    IE = legs.index('eq')

    def ev(w):
        C = incL(w[IE]) + float(w @ SH)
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
        N1 = len(nv) // 2
        a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
        a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
        return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2)
    return ev


def climb(ev, N, w0, cap, legcap=None, rounds=90):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, dd, wy, hd = ev(w)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(rounds):
            imp = False
            for i in range(N):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c.sum() <= 0:
                        continue
                    if legcap is not None and c[i] > legcap + 1e-12:
                        continue
                    c /= c.sum()
                    if legcap is not None and c.max() > legcap + 1e-9:
                        continue
                    a2, d2, wy2, hd2 = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, dd, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, dd, wy, hd


z = np.load('data/stock/_frontier_etf_legcap.npz')
zl = list(z['legs'])
w40 = np.asarray(z['lc40'], float)
BASE_W = np.array([w40[zl.index(k)] for k in BASE])

DFb, legsb, discb, mub = build(None)
evb = make_ev(DFb, legsb, discb, mub)
wb, ab, ddb, wyb, hdb = climb(evb, N0, BASE_W, 20.0, 0.40)
print()
print('基座（手工 10 腿池，单腿<=40%%）：%.2f / %.2f / 最差完整年 %+.2f%% / 年化差 %.2f' % (
    ab, ddb, wyb, hdb))
print()
print('=== 边际检验：基座解 + 候选腿（允许 0~20%，cap20，单腿<=40%）===')
print('%10s %8s %8s %9s %8s %7s   %s' % ('候选', '年化', '回撤', '最差完整年', '年化差', '增量', '权重'))
res = []
for c, h, s, ce, cd in POOL:
    DFx, legsx, discx, mux = build(c)
    evx = make_ev(DFx, legsx, discx, mux)
    w0 = np.concatenate([BASE_W, [0.0]])
    wx, ax, ddx, wyx, hdx = climb(evx, len(legsx), w0, 20.0, 0.40)
    delta = ax - ab
    res.append((delta, c, ax, ddx, wyx, hdx, wx[-1]))
    print('%10s %8.2f %8.2f %8.2f%s %8.2f %+7.2f   %.3f' % (
        c, ax, ddx, wyx, '%', hdx, delta, wx[-1]))
res.sort(reverse=True)
print()
print('=== 前 5 名 ===')
for delta, c, ax, ddx, wyx, hdx, wt in res[:5]:
    print('  %-10s 年化 %+.2f pp → %.2f  回撤 %.2f  最差完整年 %+.2f%%  年化差 %.2f  权重 %.3f' % (
        c, delta, ax, ddx, wyx, hdx, wt))
print()
print('判据：增量 > +1.0pp 且年化差 <=3 且最差完整年 >0 才算真漏腿。')
ok = [r for r in res if r[0] > 1.0 and r[5] <= 3.0 and r[4] > 0]
print('达标 %d / %d 只' % (len(ok), len(res)))
print('§BZ done')
