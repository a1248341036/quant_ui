# -*- coding: utf-8 -*-
"""§BV LOF 退市新规下的纯 ETF 池重搜

背景（2026-08-07 沪深交易所《关于完善上市开放式基金相关安排的通知（征求意见稿）》）：
商品期货 LOF 与 QDII LOF 被划入过渡期退市范畴，最晚 2027-12-31 前终止上市；
约 125 只 / 261 亿元；连续 60 交易日场内净值 <1000 万的小规模 LOF 直接退市。
新规后八成 QDII LOF 溢价率已不足 1%，不少转折价。

本组合此前的解有 30.62% 权重压在会退市的 LOF 上：
  ind 164824 (25.44%, QDII LOF) / oil3 162719 / oil4 501018 / oil2 161129 (商品 LOF)
必须剔除，改用纯 ETF 池重搜。

ETF 池（10 条，全部交易所 ETF，不受 LOF 新规影响）：
  eq      ens9 top10（A股选股，非基金）
  cmd     159980 有色 / 159981 能化（商品期货 ETF）
  gold    518880 黄金 ETF
  b5      511010 国债 5 年 ETF
  nq      513100 纳指 ETF（跨境 ETF，非 LOF，无溢价限制问题）
  dlv     512890 红利低波 ETF
  soy     159985 豆粕 ETF
  bond    511260 十年国债 ETF
  sb      511360 短融 ETF
  gz      511020 活跃国债 ETF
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
NAME = {'eq': 'ens9 top10 等权', 'cmd': '159980 有色 / 159981 能化', 'gold': '518880 黄金',
        'b5': '511010 国债 5 年', 'nq': '513100 纳指', 'dlv': '512890 红利低波',
        'soy': '159985 豆粕', 'bond': '511260 十年国债', 'sb': '511360 短融',
        'gz': '511020 活跃国债'}
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}
# `eq` 不打折 = 前瞻收益等同于历史（当前口径），故 SH[eq] 必须为 0。
# 绝不能让它落进 DISC.get('eq', 0.0) 那条分支——那等于假设 eq 前瞻 0%/年。
NO_DISC = ('eq',)


def legmat(code):
    g = pool[pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values


N = len(LEGS)
DF = np.column_stack([pd.Series(R['eq'].values, index=idx).values,
                      pd.Series(R['cmd'].values, index=idx).values] +
                     [legmat(CODE[k]) for k in LEGS[2:]])
MU = DF.mean(0)
I = {k: i for i, k in enumerate(LEGS)}
SH = np.array([0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])
print('纯 ETF 池历史年化 / 折价：')
for k in LEGS:
    _d = None if k in NO_DISC else DISC.get(k, 0.0)
    print('  %-5s %-26s 历史 %6.2f%%   折价 %-6s   carry %+6.2fpp' % (
        k, NAME[k], MU[I[k]] * TD * 100,
        '不打折' if _d is None else '%.1f%%' % (_d * 100),
        (0.0 if _d is None else _d / TD - MU[I[k]]) * TD * 100))
print()

YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
N1 = len(idx) // 2
INC = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
       for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC[lo] if lo == hi else INC[lo] + (e - lo) / (hi - lo) * (INC[hi] - INC[lo])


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


def ev(w):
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
    return ann, dd, min(yrs[i] for i in FULL), abs(a1 - a2), yrs, nv


def climb(w0, cap):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    a, d, wy, hd, _, _ = ev(w)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(90):
            imp = False
            for i in range(N):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c[i] > 1 or c.sum() <= 0:
                        continue
                    c /= c.sum()
                    a2, d2, wy2, hd2, _, _ = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


rng = np.random.default_rng(20261211)
START = [rng.dirichlet(np.ones(N)) for _ in range(320)]
nw = 0
for fp in ('_frontier_m_honest.npz', '_frontier_m_eqsc.npz', '_frontier_m_v2.npz'):
    p = Path('data/stock') / fp
    if not p.exists():
        continue
    z = np.load(p)
    zl = list(z['legs']) if 'legs' in z.files else []
    for k in z.files:
        if not (k.startswith('cap') or k.startswith('dlv') or k.startswith('eq')):
            continue
        v = np.asarray(z[k], float)
        if len(v) != len(zl):
            continue
        w0 = np.zeros(N)
        for j, nm in enumerate(zl):
            if nm in I:
                w0[I[nm]] += v[j]
        if w0.sum() > 0:
            START.append(w0 / w0.sum())
            nw += 1
print('起点 %d（320 dirichlet + %d 暖启动）' % (len(START), nw))
print()
print('§BV 纯 ETF 池（无 LOF）· 月度归位 · 全腿诚实折价 · 最差完整年 > 0')
print('%5s %8s %8s %9s %8s %7s %6s %6s   %s' % (
    'cap', '年化', '回撤', '最差完整年', '年化差', 'Calmar', '腿数', '可行', '主要腿'))
best = None
keep = {}
for cap in (16, 18, 20, 22):
    sols = []
    for w0 in START:
        w, a, d, wy, hd = climb(w0, float(cap))
        if d >= -cap - 1e-9 and wy > 0:
            sols.append((a, d, wy, hd, w))
    if not sols:
        print('%5d 无可行解' % cap)
        continue
    sols.sort(key=lambda x: -x[0])
    a, d, wy, hd, w = sols[0]
    aa = np.array([s[0] for s in sols])
    print('%5d %8.2f %8.2f %8.2f%s %8.2f %7.3f %6d %6d   %s' % (
        cap, a, d, wy, '%', hd, a / abs(d), int((w > 0.01).sum()), len(sols),
        ' '.join('%s%.3f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.01)))
    print('      解分布 中位 %.2f / 90分位 %.2f / 最高 %.2f' % (
        np.median(aa), np.percentile(aa, 90), aa.max()))
    keep['cap%d' % cap] = w
    if cap == 20:
        best = w
np.savez('data/stock/_frontier_m_etf.npz', legs=np.array(LEGS), period=np.array(['M']), **keep)

if best is not None:
    w = best
    ann, dd, wy, hd, yrs, nv = ev(w)
    rt = np.diff(nv) / nv[:-1]
    sharpe = float(rt.mean() / rt.std() * np.sqrt(TD))
    nv2 = nv[N1:]
    dd2 = float((nv2 / np.maximum.accumulate(nv2) - 1).min() * 100)
    print()
    print('=== 纯 ETF 定稿（cap20）===')
    print('年化 %.2f%%  回撤 %.2f%%  夏普 %.3f  年化差 %.2f  后半段DD %.2f%%  最差完整年 %+.2f%%' % (
        ann, dd, sharpe, hd, dd2, wy))
    print('逐年: ' + ' '.join('%d %+7.2f%%' % (YU[i], yrs[i]) for i in range(len(YU))))
    print()
    print('5 万下单表')
    rows = sorted([(LEGS[i], w[i], w[i] * CAP) for i in range(N) if w[i] > 0.005],
                  key=lambda x: -x[2])
    tot = 0
    for k, wt, amt in rows:
        print('  %-5s %-26s %6.2f%%  %8.0f 元' % (k, NAME[k], wt * 100, amt))
        tot += amt
    print('  %-5s %-26s %6.2f%%  %8.0f 元' % ('现金', '—', (CAP - tot) / CAP * 100, CAP - tot))
print()
print('§BV done')
