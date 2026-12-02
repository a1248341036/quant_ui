# -*- coding: utf-8 -*-
"""§31 板块权限口径审计：5 万新账户到底能买定稿组合里的多少

定稿的 `eq` 腿是全 A 股池选 top10，没有施加板块权限约束。但 5 万新开账户：
  主板     600/601/603/605/000/001/002/003                    可买
  创业板   300/301   需 10 万日均 + 24 个月交易经验          新账户不可
  科创板   688/689   需 50 万日均 + 24 个月交易经验          不可
  北交所   43/83/87/92 等 需 50 万日均 + 24 个月             不可

做法：同一套腿构造，只改 `eq` 的候选池，看三条口径的年化/回撤/最差年/年化差，
以及 top10 里各板块的实际占比。三档：
  all      全池（现行，= 定稿口径）
  main     只主板（5 万新账户真实可执行）
  maingem  主板 + 创业板（老账户 / 已开创业板）
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path('.').resolve()))
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))

import numpy as np
import pandas as pd
from alphaagent.data.adapters.cnequity import load_panel_from_cne
from core.data.panel import load_pred_scores

TD = 252.0
P = load_panel_from_cne(start='2019-10-01', end='2026-11-24', include_fundamentals=True,
                        keep_columns=('close', 'amount'))
P = P.reset_index()
P['code'] = P['instrument'].astype(str).str.split('.').str[0]
sub = P[['datetime', 'code', 'close', 'is_trade', 'not_st']].copy()
CP = sub.pivot_table(index='datetime', columns='code', values='close').sort_index()
TR = sub.pivot_table(index='datetime', columns='code', values='is_trade').sort_index().fillna(0)
NS = sub.pivot_table(index='datetime', columns='code', values='not_st').sort_index().fillna(0)
del P, sub
CP = CP.loc[:, CP.notna().sum() > 300]
TR = TR.reindex(columns=CP.columns).fillna(0)
NS = NS.reindex(columns=CP.columns).fillna(0)
RET = CP.pct_change(fill_method=None)
RET = RET.where(RET.abs() <= 0.25, 0.0)
idx = CP.index
first = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).first()
RB = [d for d in sorted(first.values)]
print('价格矩阵 %s  %s~%s  调仓 %d 次' % (CP.shape, idx[0].date(), idx[-1].date(), len(RB)))

R0 = pd.read_parquet('data/stock/_r5o_legs.parquet')
idxR = R0.index

# ---------- 板块分类
COLS = np.array(CP.columns)


def board(c):
    p3 = c[:3]
    if p3 in ('600', '601', '603', '605'):
        return 'SH主板'
    if p3 in ('000', '001', '002', '003'):
        return 'SZ主板'
    if p3 in ('300', '301'):
        return '创业板'
    if p3 in ('688', '689'):
        return '科创板'
    if c[:1] in ('4', '8') or p3 in ('920',):
        return '北交所'
    return '其他'


BD = np.array([board(c) for c in COLS])
print()
print('全池板块构成：')
for b in pd.unique(BD):
    print('  %-8s %5d 只' % (b, int((BD == b).sum())))

MASK_POOL = {
    'all': np.ones(len(COLS), bool),
    'main': np.isin(BD, ['SH主板', 'SZ主板']),
    'maingem': np.isin(BD, ['SH主板', 'SZ主板', '创业板']),
}

# ---------- ens9 分数（生产口径 = pred_ens9 通道）
m = load_pred_scores(channel='ens9')
m.index = pd.to_datetime(m.index)
m.columns = [str(c).split('.')[0] for c in m.columns]
S = m.reindex(index=idx, columns=CP.columns)
print('ens9 分数 %s  %s~%s' % (S.shape, S.index[0].date(), S.index[-1].date()))

TOPN = 10


def build_leg(poolmask, track=False):
    r = pd.Series(0.0, index=idx)
    comp = []
    for k, rb in enumerate(RB):
        if rb not in S.index:
            continue
        ok = (TR.loc[rb] > 0) & (NS.loc[rb] > 0)
        ok = ok.values & poolmask
        sc = S.loc[rb].where(ok).dropna()
        if len(sc) < TOPN * 3:
            continue
        pk = sc.nlargest(TOPN).index
        if track:
            comp.append(pd.Series(BD[[int(np.flatnonzero(COLS == c)[0]) for c in pk]]).value_counts())
        nxt = RB[k + 1] if k + 1 < len(RB) else idx[-1]
        seg = RET.loc[(RET.index > rb) & (RET.index <= nxt), pk].fillna(0.0)
        r.loc[seg.index] = seg.mean(axis=1).values
    if track:
        T = pd.concat(comp, axis=1).fillna(0).sum(axis=1)
        return r, (T / T.sum() * 100)
    return r


def st(r):
    nav = (1 + r).cumprod()
    n = len(r)
    y = r.index.year
    ann = (nav.iloc[-1] ** (TD / n) - 1) * 100
    dd = (nav / nav.cummax() - 1).min() * 100
    yy = pd.Series({k: float((1 + r[y == k]).prod() - 1) for k in np.unique(y)})
    uk = np.unique(y)
    mid = len(uk) // 2
    half = abs(float((1 + r[y <= uk[mid]]).prod() - 1) -
               float((1 + r[y > uk[mid]]).prod() - 1)) * 100
    return ann, dd, r.mean() / r.std(ddof=1) * np.sqrt(TD), yy, half


LEG = {}
print()
print('=== ① eq 腿：三条板块口径（区间截到 %s 起，%d 日）===' % (idxR[0].date(), len(idxR)))
print('%-10s %8s %8s %7s %9s %6s %8s' % ('口径', '年化', '回撤', '夏普', '最差完整年', '正年', '年化差'))
for k, pm in MASK_POOL.items():
    if k == 'all':
        r, comp = build_leg(pm, track=True)
        print('  top10 板块占比：' + '  '.join('%s %.1f%%' % (a, b) for a, b in comp.items()))
    else:
        r = build_leg(pm)
    LEG[k] = r.reindex(idxR).fillna(0.0)
    ann, dd, sh, yy, half = st(LEG[k])
    full = [v for v in yy.values if abs(v) < 0.9]
    print('%-10s %8.2f %8.2f %7.3f %9.2f %4d/%d %8.2f' % (
        k, ann, dd, sh, min(full) * 100, int((yy > 0).sum()), len(yy), half))

print()
print('=== ② 组合层（10 腿 ETF 池，同 §BW 参数：cap20 + 单腿<=40%）===')
from ens9_income import ipo_pp, div_pp

LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}


def _rd(p):
    d = pd.read_parquet(p)
    if 'date' in d.columns:
        d['date'] = pd.to_datetime(d['date'])
    return d


_pool = pd.concat([_rd(p)[['date', 'code', 'close']] for p in
                   ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                    'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                    'data/etf/_leg_cand5w2.parquet']]).drop_duplicates(['date', 'code'])


def legmat(code):
    g = _pool[_pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change().where(lambda x: x.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idxR).fillna(0.0).values


ETF_COLS = [legmat(CODE[k]) for k in LEGS[2:]]
CMD = R0['cmd'].values
per = pd.Series(idxR).dt.to_period('M').values
YC = idxR.year.to_numpy()
YU = np.unique(YC)
YM_ = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM_]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
INC = {round(float(e), 3): (1 + (ipo_pp(50000.0, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
       for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC[lo] if lo == hi else INC[lo] + (e - lo) / (hi - lo) * (INC[hi] - INC[lo])


def make_ev(DF):
    N = DF.shape[1]
    WM = np.zeros_like(DF)
    W = np.ones((len(idxR), N))
    for t in range(len(idxR)):
        W[t] = (1.0 + DF[t]) if (t == 0 or per[t] != per[t - 1]) else W[t - 1] * (1.0 + DF[t])
        WM[t] = W[t] - 1.0
    SEGS = []
    t = 0
    while t < len(idxR):
        u = t
        while u + 1 < len(idxR) and per[u + 1] == per[t]:
            u += 1
        SEGS.append((t, u))
        t = u + 1
    MU = DF.mean(0)
    SH = np.array([0.0 if k == 'eq' else DISC.get(k, 0.0) / TD - MU[i]
                   for i, k in enumerate(LEGS)])
    IE = LEGS.index('eq')

    def ev(w):
        C = incL(w[IE]) + float(w @ SH)
        nv = np.ones(len(idxR))
        cur = 1.0
        for A_, B_ in SEGS:
            sg = WM[A_:B_ + 1] @ w
            kk = np.arange(1, B_ - A_ + 2)
            nv[A_:B_ + 1] = cur * (1.0 + sg) * (1.0 + C) ** kk
            cur = nv[B_]
        dd = float((nv / np.maximum.accumulate(nv) - 1).min() * 100)
        ann = float((nv[-1] ** (TD / len(nv)) - 1) * 100)
        ys = []
        for i in range(len(YU)):
            ix = np.flatnonzero(YM_[i])
            pv = nv[ix[0] - 1] if ix[0] > 0 else 1.0
            ys.append((nv[ix[-1]] / pv - 1) * 100)
        N1 = len(nv) // 2
        a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
        a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
        return ann, dd, min(ys[i] for i in FULL), abs(a1 - a2)
    return ev


z = np.load('data/stock/_frontier_etf_legcap.npz')
zl = [str(x) for x in z['legs']]
w40 = np.asarray(z['lc40'], float)
base_w = np.array([w40[zl.index(k)] for k in LEGS])


def climb(ev, N, w0, cap, legcap=0.40, rounds=90):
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
                    if c[i] < 0 or c.sum() <= 0 or c[i] > 0.99:
                        continue
                    c = c / c.sum()
                    if legcap is not None and c.max() > legcap + 1e-9:
                        continue
                    a2, d2, wy2, hd2 = ev(c)
                    if d2 >= -cap - 1e-9 and wy2 > 0 and a2 > a + 1e-10:
                        w, a, dd, wy, hd = c, a2, d2, wy2, hd2
                        imp = True
            if not imp:
                break
    return w, a, dd, wy, hd


print('%-10s %8s %8s %9s %8s %7s' % ('板块口径', '年化', '回撤', '最差完整年', '年化差', 'eq权重'))
for k in ('all', 'main', 'maingem'):
    DF = np.column_stack([LEG[k].values, CMD] + ETF_COLS)
    ev = make_ev(DF)
    w, ann, dd, wy, hd = climb(ev, len(LEGS), base_w, 20.0)
    print('%-10s %8.2f %8.2f %9.2f %8.2f %7.3f' % (k, ann, dd, wy, hd, w[LEGS.index('eq')]))

print()
print('参考：§BW 定稿（存档 eq，引擎口径）23.21 / -18.00 / +6.45 / 1.73')
print('判据 #60：本表 all 档重建 eq 与存档 eq corr 见 §30.4（0.8419），故绝对值不作横向对比，')
print('          只读【同一重建口径下 all→main→maingem 的差】。')
print('§31 done')
