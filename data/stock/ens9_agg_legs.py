# -*- coding: utf-8 -*-
"""§BB ens9 聚合算子：中位数版接进组合层（修正 trim 索引 bug 后的完整版）

§BA 诊断说 mean vs median 的 top10 日均重合只有 7.37/10 —— 不是同一通道，
值得真跑。本脚本用**与 ens9_chan_legs.py 完全相同的腿构造**（月初首个交易日、
top10 等权、is_trade&not_st 掩码、close-to-close、|r|>25% 置 0）重建：
  eq      = 9 通道 pct rank 算术平均（= 现行 ens9，用作校验）
  eq_med  = 9 通道 pct rank 中位数
  eq_t1   = 去掉最高+最低后平均（修正 cumsum 索引）
  eq_min  = 9 通道最小 rank（最保守）
然后：
  ① 单腿指标对照（年化/回撤/夏普/最差完整年/正年数/年化差）
  ② 把 eq 换成 eq_med，在 cap20 + 单腿<=40% 下重新爬前沿，看定稿 23.21 动不动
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
from ens9_income import ipo_pp, div_pp

TD, CAP = 252.0, 50000.0
CH = ["long6y_bag", "long6y_blend", "long6y_nost", "long6y_tm17",
      "long6y_tm19", "long6y_v2", "long6y_v2b", "long6y_v2bag", "long6y_v2ens"]

# ---------- 1. 面板（必须命中缓存；见 AGENTS.md 内存红线）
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
print('价格矩阵 %s  %s~%s' % (CP.shape, idx[0].date(), idx[-1].date()), flush=True)
first = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).first()
RB = [d for d in sorted(first.values)]
print('调仓 %d 次' % len(RB), flush=True)
TOPN = 10

# ---------- 2. 9 通道 pct rank 张量
mats = []
names = []
for ch in CH:
    m = load_pred_scores(channel=ch)
    if m is None or m.empty:
        continue
    m.index = pd.to_datetime(m.index)
    m.columns = [str(c).split('.')[0] for c in m.columns]
    mats.append(m.rank(axis=1, pct=True).reindex(index=idx, columns=CP.columns))
    names.append(ch)
    print('  %-16s ok' % ch, flush=True)
A = np.stack([m.values for m in mats], axis=2)
del mats
print('张量 %s' % (A.shape,), flush=True)
NN = np.isfinite(A).sum(2)

SORT = np.sort(A, axis=2)          # NaN 排最后


def trim_mean(k):
    n = NN
    out = np.full(A.shape[:2], np.nan)
    for t in range(A.shape[0]):
        m = n[t] > 2 * k
        if not m.any():
            continue
        sub_ = SORT[t][m]
        nsub = n[t][m]
        cs = np.cumsum(np.where(np.isfinite(sub_), sub_, 0.0), axis=1)
        r = np.arange(sub_.shape[0])
        tot = cs[r, nsub - 1]
        lo_ = np.minimum(k, nsub - 1)
        hi_ = np.minimum(k, nsub - 1)
        left = np.where(lo_ > 0, cs[r, np.maximum(lo_ - 1, 0)], 0.0)
        # 关键修正：丢掉最高 k 个 => cs 里切掉 tot - cs[nsub-k-1]
        right = np.where(hi_ > 0, tot - cs[r, np.maximum(nsub - hi_ - 1, 0)], 0.0)
        m2 = nsub - lo_ - hi_
        out[t][m] = (tot - left - right) / np.maximum(m2, 1)
    return out


AGG = {
    'eq': np.nanmean(A, axis=2),
    'eq_med': np.nanmedian(A, axis=2),
    'eq_t1': trim_mean(1),
    'eq_min': np.nanmin(A, axis=2),
}
z = np.load('data/stock/_frontier_etf_legcap.npz')
zl = [str(x) for x in z['legs']]
w40 = np.asarray(z['lc40'], float)
R0 = pd.read_parquet('data/stock/_r5o_legs.parquet')   # 只有 eq / cb / cmd
# 组合层只用纯 ETF 10 腿池（npz 里还有 6 条 LOF 腿，这里不用）
LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']
CODE = {'gold': 'sh518880', 'b5': 'sh511010', 'nq': 'sh513100', 'dlv': 'sh512890',
        'soy': 'sz159985', 'bond': 'sh511260', 'sb': 'sh511360', 'gz': 'sh511020'}


def _rd(p):
    d = pd.read_parquet(p)
    if 'date' in d.columns:
        d['date'] = pd.to_datetime(d['date'])
    return d


_fs = [_rd(p) for p in ['data/etf/_cross_etf_sina.parquet', 'data/etf/_bond_gold_sina.parquet',
                        'data/etf/_leg_cand_sina.parquet', 'data/etf/_leg_cand5w.parquet',
                        'data/etf/_leg_cand5w2.parquet']]
_pool = pd.concat([f[['date', 'code', 'close']] for f in _fs]).drop_duplicates(['date', 'code'])


def legmat(code):
    g = _pool[_pool['code'] == code].sort_values('date')
    s = g.set_index('date')['close'].astype(float)
    s = s[s.index.duplicated() == False]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(R0.index).fillna(0.0).values


ETF_COLS = [legmat(CODE[k]) for k in LEGS[2:]]
CMD = R0['cmd'].values

# ---------- 3. 腿构造
def build_leg(SC):
    """月初首个交易日 top10 等权，段内漂移，close-to-close。"""
    S = pd.DataFrame(SC, index=idx, columns=CP.columns)
    r = pd.Series(0.0, index=idx)
    for k, rb in enumerate(RB):
        if rb not in S.index:
            continue
        ok = (TR.loc[rb] > 0) & (NS.loc[rb] > 0)
        sc = S.loc[rb].where(ok).dropna()
        if len(sc) < TOPN * 3:
            continue
        pk = sc.nlargest(TOPN).index
        nxt = RB[k + 1] if k + 1 < len(RB) else idx[-1]
        seg = RET.loc[(RET.index > rb) & (RET.index <= nxt), pk].fillna(0.0)
        r.loc[seg.index] = seg.mean(axis=1).values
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
print('=== ① 单腿指标（未扣成本，同口径横向可比）===')
print('%-8s %8s %8s %7s %9s %6s %8s %8s' % ('腿', '年化', '回撤', '夏普', '最差年', '正年', '年化差', 'corr_eq'))
print('   （区间统一截到 _r5o_legs 的 %s~%s，%d 日）' % (
    R0.index[0].date(), R0.index[-1].date(), len(R0)))
for k, SC in AGG.items():
    r = build_leg(SC).reindex(R0.index).fillna(0.0)   # 区间对齐，否则年化不可比
    LEG[k] = r
    ann, dd, sh, yy, half = st(r)
    full = [v for v in yy.values if abs(v) < 0.9]   # 剔除 2020 残缺年
    worst = min(full) * 100 if full else float('nan')
    pos = int((yy > 0).sum())
    print('%-8s %8.2f %8.2f %7.3f %9.2f %4d/%d %8.2f %8s' % (
        k, ann, dd, sh, worst, pos, len(yy), half,
        '-' if k == 'eq' else '%.4f' % r.corr(LEG['eq'])))

b = R0['eq']
m_eq = st(LEG['eq'])
m_st = st(b)
print()
print('校验 eq 重建 vs _r5o_legs["eq"]：corr %.4f，年化 %.2f vs %.2f，回撤 %.2f vs %.2f' % (
    LEG['eq'].corr(b), m_eq[0], m_st[0], m_eq[1], m_st[1]))
for k in ('eq_med', 'eq_t1', 'eq_min'):
    mm = st(LEG[k])
    print('   %-8s vs 存档 eq：corr %.4f，年化 %.2f vs %.2f，最差年 %+.2f vs %+.2f' % (
        k, LEG[k].corr(b), mm[0], m_st[0],
        min(v for v in mm[3].values if abs(v) < 0.9) * 100,
        min(v for v in m_st[3].values if abs(v) < 0.9) * 100))

# ---------- 4. 组合层：把 eq 换掉，cap20 + 单腿<=40% 重爬
per = pd.Series(R0.index).dt.to_period('M').values
YC = R0.index.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
INC = {round(float(e), 3): (1 + (ipo_pp(CAP, float(e), 'main') + div_pp(float(e))) / 100) ** (1 / TD) - 1
       for e in np.arange(0.0, 1.0001, 0.05)}
KS = sorted(INC)


def incL(e):
    e = min(max(float(e), 0.0), 1.0)
    lo = max([k for k in KS if k <= e])
    hi = min([k for k in KS if k >= e])
    return INC[lo] if lo == hi else INC[lo] + (e - lo) / (hi - lo) * (INC[hi] - INC[lo])


LEGS = list(zl)
DISC = {'nq': 0.06, 'dlv': 0.06, 'gold': 0.03, 'soy': 0.05, 'cmd': 0.05,
        'b5': 0.0, 'bond': 0.0, 'sb': 0.0, 'gz': 0.0}


def prep(DF):
    N = DF.shape[1]
    WM = np.zeros_like(DF)
    W = np.ones((len(R0), N))
    for t in range(len(R0)):
        W[t] = (1.0 + DF[t]) if (t == 0 or per[t] != per[t - 1]) else W[t - 1] * (1.0 + DF[t])
        WM[t] = W[t] - 1.0
    SEGS = []
    t = 0
    while t < len(R0):
        u = t
        while u + 1 < len(R0) and per[u + 1] == per[t]:
            u += 1
        SEGS.append((t, u))
        t = u + 1
    return WM, SEGS


def make_ev(DF):
    WM, SEGS = prep(DF)
    MU = DF.mean(0)
    SH = np.array([0.0 if k == 'eq' else DISC.get(k, 0.0) / TD - MU[i]
                   for i, k in enumerate(LEGS)])
    IE = LEGS.index('eq')

    def ev(w):
        C = incL(w[IE]) + float(w @ SH)
        nv = np.ones(len(R0))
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
            ix = np.flatnonzero(YM[i])
            pv = nv[ix[0] - 1] if ix[0] > 0 else 1.0
            ys.append((nv[ix[-1]] / pv - 1) * 100)
        N1 = len(nv) // 2
        a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
        a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (len(nv) - N1)) - 1) * 100
        return ann, dd, min(ys[i] for i in FULL), abs(a1 - a2)
    return ev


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
                    if c.max() > 1.0:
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


base_w = np.array([w40[zl.index(k)] for k in LEGS])
print()
print('=== ② 组合层 cap20 + 单腿<=40%，换掉 eq 腿 ===')
print('%8s %9s %9s %10s %8s %7s' % ('eq 腿', '年化', '回撤', '最差完整年', '年化差', 'eq权重'))
best = None
for k in ('eq', 'eq_med', 'eq_t1', 'eq_min'):
    DF = np.column_stack([LEG[k].values, CMD] + ETF_COLS)
    ev = make_ev(DF)
    w, ann, dd, wy, hd = climb(ev, len(LEGS), base_w, 20.0)
    print('%8s %9.2f %9.2f %10.2f %8.2f %7.3f' % (
        k, ann, dd, wy, hd, w[LEGS.index('eq')]))
    if best is None or ann > best[1]:
        best = (k, ann, dd, wy, hd, w)
print()
print('最优：%s → %.2f / %.2f / 最差完整年 %+.2f%% / 年化差 %.2f' % (
    best[0], best[1], best[2], best[3], best[4]))
print('权重：' + ' '.join('%s %.4f' % (k, v) for k, v in zip(LEGS, best[5]) if v > 0.002))
print()
print('参考：§BW 定稿（mean 聚合）23.21 / -18.00 / +6.45 / 1.73')
print('§BB done')
