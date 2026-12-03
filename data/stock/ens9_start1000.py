# -*- coding: utf-8 -*-
"""§32 判据 #49 合规：≥1000 起始扫描，并公布「多少可行起始优于 incumbent」

判据 #49 要求前沿只能从 ≥1000 起始扫描报出，且必须同时公布
① 上包络 ② 可行解分布中位 ③ 跨度 ④ "多少可行起始打败 incumbent"。
此前 §26–§31 的扫描用 200–333 个起始，是判据 #49 的已知缺口。

本脚本：
- 三轮起点共 1000 个（Dirichlet(1) 宽分布 / Dirichlet(0.3) 稀疏 / 历史 npz 解映射）+ incumbent
- 第一层：全部起点直接 evalu（不爬升）→ 可行率、年化中位、上包络、跨度
- 第二层：取可行且年化最高的 60 个起点跑 climb(cap20, legcap 40%) →
  统计多少起点爬升后仍优于 incumbent 23.21%
口径与 §BW 完全一致（判据 #54 真实归位日程、判据 #51 腿序、NO_DISC 白名单）。
"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp

TD = 252.0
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
SH = np.array([0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])

YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
N1 = len(idx) // 2
INC = {round(float(e), 3): (1 + (ipo_pp(50000.0, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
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


def climb(w0, cap, legcap):
    w = np.asarray(w0, float).copy()
    w /= w.sum()
    w = np.minimum(w, legcap)
    w /= w.sum()
    a, d, wy, hd, _, _ = ev(w)
    for s in (0.030, 0.015, 0.006, 0.002):
        for _ in range(90):
            imp = False
            for i in range(N):
                for sg in (1.0, -1.0):
                    c = w.copy()
                    c[i] += sg * s
                    if c[i] < 0 or c.sum() <= 0:
                        continue
                    c /= c.sum()
                    if c.max() > legcap + 1e-9:
                        continue
                    a2, d2, wy2, hd2, _, _ = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, d, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, d, wy, hd


# incumbent：§27.2 推荐档（单腿≤40%）
W_INC = np.zeros(N)
for k, v in {'eq': .3999, 'dlv': .3789, 'cmd': .1242, 'gold': .0262,
             'soy': .0195, 'bond': .0184, 'nq': .0178, 'b5': .0101}.items():
    W_INC[I[k]] = v
W_INC /= W_INC.sum()
INC_ANN, INC_DD, INC_WY, INC_HD, _, _ = ev(W_INC)
print('incumbent(推荐档) 年化 %.2f%%  回撤 %.2f%%  最差完整年 %+.2f%%  年化差 %.2f' % (
    INC_ANN, INC_DD, INC_WY, INC_HD))
print()

rng = np.random.default_rng(3212)
STARTS = [rng.dirichlet(np.ones(N)) for _ in range(500)]          # 宽
STARTS += [rng.dirichlet(np.full(N, 0.3)) for _ in range(200)]    # 稀疏
STARTS += [rng.dirichlet(np.full(N, 3.0)) for _ in range(100)]    # 近等权
md = 0
for fn in ['data/stock/_frontier_etf_legcap.npz', 'data/stock/_frontier_m_etf.npz']:
    try:
        z = np.load(fn)
        zl = list(z['legs'])
        for k in z.files:
            if k == 'legs' or k == 'period':
                continue
            v = np.asarray(z[k], float).ravel()
            w0 = np.zeros(N)
            for j, nm in enumerate(zl):
                if nm in I:
                    w0[I[nm]] += v[j]
            if w0.sum() > 1e-9:
                STARTS.append(w0 / w0.sum())
                md += 1
    except Exception as e:
        print('  (跳过 %s: %s)' % (fn, e))
STARTS.append(W_INC)
for _ in range(1000 - len(STARTS)):
    STARTS.append(rng.dirichlet(np.ones(N) * 1.5))
STARTS = STARTS[:1000] + [W_INC]
print('起点总数 %d（含历史 npz 解 %d 个 + incumbent）' % (len(STARTS), md))
print()

# ---------- 第一层：不爬升，直接评估 ----------
rows = []
for w0 in STARTS:
    a, d, wy, hd, _, _ = ev(w0)
    rows.append((a, d, wy, hd))
rows = np.array(rows)
feas = (rows[:, 1] >= -20.0) & (rows[:, 2] > 0)
print('=== 第一层：1000 起点直接评估（cap20 / 无单腿上限 / 不爬升）===')
print('可行(回撤≥-20 且 最差完整年>0)：%d / %d = %.1f%%' % (
    feas.sum(), len(rows), feas.sum() / len(rows) * 100))
if feas.sum():
    fa = rows[feas, 0]
    fd = rows[feas, 1]
    print('可行解 年化：上包络 %8.2f%%  中位 %8.2f%%  下界 %8.2f%%  跨度 %6.2fpp' % (
        fa.max(), np.median(fa), fa.min(), fa.max() - fa.min()))
    print('可行解 回撤：中位 %8.2f%%  最好 %8.2f%%' % (np.median(fd), fd.max()))
    print('可行解中 年化已超 incumbent %.2f%% 的个数：%d' % (INC_ANN, int((fa > INC_ANN).sum())))
    print('全部 1000 起点 年化：上包络 %8.2f%%  中位 %8.2f%%' % (rows[:, 0].max(), np.median(rows[:, 0])))
print()

# ---------- 第二层：可行且最高的 60 个起点跑 climb ----------
order = np.argsort(-rows[:, 0])
picks = [i for i in order if feas[i]][:60]
print('=== 第二层：可行且年化最高的 %d 个起点 → climb(cap20, 单腿≤40%%) ===' % len(picks))
sols = []
for j in picks:
    w, a, d, wy, hd = climb(STARTS[j], 20.0, 0.40)
    if d >= -20.0 - 1e-9 and wy > 0 and w.max() <= 0.40 + 1e-9:
        sols.append((a, d, wy, hd, w))
print('爬升后仍可行：%d / %d = %.1f%%' % (len(sols), len(picks), len(sols) / max(len(picks), 1) * 100))
if sols:
    sols.sort(key=lambda x: -x[0])
    aa = np.array([s[0] for s in sols])
    dd = np.array([s[1] for s in sols])
    ww = np.array([s[2] for s in sols])
    hh = np.array([s[3] for s in sols])
    print('上包络 %8.2f%%  中位 %8.2f%%  下界 %8.2f%%  跨度 %6.2fpp' % (
        aa.max(), np.median(aa), aa.min(), aa.max() - aa.min()))
    print('回撤 中位 %8.2f%% | 最差完整年 中位 %+7.2f%% | 年化差 中位 %6.2f' % (
        np.median(dd), np.median(ww), np.median(hh)))
    print('打败 incumbent(%.2f%%) 的起点数：%d / %d = %.1f%%' % (
        INC_ANN, int((aa > INC_ANN + 1e-9).sum()), len(sols),
        (aa > INC_ANN + 1e-9).sum() / len(sols) * 100))
    print()
    print('%8s %8s %9s %8s %7s   %s' % ('年化', '回撤', '最差完整年', '年化差', 'Calmar', '权重(>1%)'))
    for a, d, wy, hd, w in sols[:12]:
        print('%8.2f %8.2f %+9.2f %8.2f %7.3f   %s' % (
            a, d, wy, hd, a / abs(d),
            ' '.join('%s%.3f' % (LEGS[i], w[i]) for i in range(N) if w[i] > 0.01)))
print()
print('§32 done')

# ---------- 落盘 + 与 incumbent 的逐年对决 ----------
if sols:
    keep = {'s%02d' % j: s[4] for j, s in enumerate(sols[:12])}
    keep['incumbent'] = W_INC
    np.savez('data/stock/_start1000_lc40.npz', legs=np.array(LEGS),
             period=np.array(['M']), **keep)
    print()
    print('=== 逐年对决：incumbent vs 前 6 名（同一 ev 口径）===')
    cand = [(' incumbent', W_INC)] + [('  #%02d' % j, s[4]) for j, s in enumerate(sols[:6])]
    head = '%-11s' + ' %8d' * len(YU)
    print(head % (('配置',) + tuple(YU)))
    rec = {}
    for nm, w in cand:
        a, d, wy, hd, yrs, _ = ev(w)
        rec[nm.strip()] = np.array(yrs)
        print(('%-11s' % nm) + ''.join(' %+8.2f' % v for v in yrs))
        print('%-11s  年化 %6.2f%% 回撤 %6.2f%% 最差完整年 %+6.2f%% 年化差 %5.2f Calmar %5.3f' % (
            '', a, d, wy, hd, a / abs(d)))
    base = rec['incumbent']
    print()
    for nm, v in rec.items():
        if nm == 'incumbent':
            continue
        win = int((v > base + 1e-9).sum())
        print('%-6s 逐年胜 %d/%d  最差年 %+.2f%% (incumbent %+.2f%%)  最差年差 %+.2fpp' % (
            nm, win, len(YU), v.min(), base.min(), v.min() - base.min()))
print()
print('§32 全部完成')

