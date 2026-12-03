# -*- coding: utf-8 -*-
"""§59 从基本面/另类数据造腿（不用分钟线、不用高频）—— 第二版，带口径校验

关键修正：
  1. R 用行差分 PX[1:]/PX[:-1]（第一版误用列差分，列数 1591→1590）
  2. 日期一律转 int64 ns 再建映射（np.datetime64 与 pd.Timestamp 哈希不等，map 会静默全 False）
  3. 加两条校验腿：all_eq（等权全主板）、rand50（固定伪随机 50 只）
     —— 它们必须先给出「大盘的味道」，否则价格面板有问题，因子结论全部作废
"""
import pandas as pd, numpy as np, pyarrow.parquet as pq, datetime, warnings
warnings.filterwarnings('ignore')

TD = 252.0
IDX = pd.read_parquet('data/stock/_r5o_legs.parquet').index
W0, W1 = IDX.min(), IDX.max()
print("目标窗口 %s ~ %s  (%d 日)" % (W0.date(), W1.date(), len(IDX)))

# ---------------- 1. 价格面板（主板 only） ----------------
print("\n[1] 读 stock_daily")
tb = pq.read_table('data/pg_parquet/stock_daily.parquet',
                   columns=['ts_code', 'trade_date', 'close', 'amount', 'adj_factor',
                            'total_mv', 'pb', 'pe_ttm'],
                   filters=[('trade_date', '>=', datetime.date(2019, 10, 1))])
d = tb.to_pandas()
del tb
d['td'] = pd.to_datetime(d['trade_date']).values.astype('datetime64[ns]').astype('int64')
d = d[d.ts_code.str[:3].isin(('60', '000', '001', '002', '003'))]
d = d[d.ts_code.str[:2].isin(('60', '00'))]
print("   主板 %d 行 / %d 只" % (len(d), d.ts_code.nunique()))
d['cadj'] = d['close'].astype('float64') * d['adj_factor'].astype('float64')
codes = np.sort(d.ts_code.unique())
C2I = {c: i for i, c in enumerate(codes)}
dates_i = np.sort(d.td.unique())
D2I = {int(x): i for i, x in enumerate(dates_i)}
dates = pd.DatetimeIndex(dates_i)
print("   面板 %d 日 × %d 只" % (len(dates), len(codes)))

ri = d.td.map(D2I).to_numpy()
ci = d.ts_code.map(C2I).to_numpy()
T_, NC_ = len(dates), len(codes)
PX = np.full((T_, NC_), np.nan, 'float32')
AM = np.full((T_, NC_), np.nan, 'float32')
PB = np.full((T_, NC_), np.nan, 'float32')
PE = np.full((T_, NC_), np.nan, 'float32')
PX[ri, ci] = d['cadj'].to_numpy()
AM[ri, ci] = d['amount'].to_numpy()
PB[ri, ci] = d['pb'].to_numpy()
PE[ri, ci] = d['pe_ttm'].to_numpy()
del d

# 行差分（修正）
R = np.full((T_, NC_), 0.0, 'float32')
R[1:] = PX[1:] / PX[:-1] - 1.0
R = np.where(np.isfinite(R), R, 0.0)
R = np.where(np.abs(R) <= 0.25, R, 0.0).astype('float32')

ALIVE = np.isfinite(AM) & (AM > 1.0e3)
first = np.where(np.isfinite(PX).any(0), np.argmax(np.isfinite(PX), axis=0), 10**6)
LISTED = np.zeros_like(ALIVE)
for j in range(NC_):
    LISTED[min(max(0, first[j] + 250), T_):, j] = True
OK = ALIVE & LISTED & np.isfinite(PX)
print("   可交易占比 %.1f%%  |R|均值 %.4f%%  日截面标准差中位 %.3f%%" % (
    100 * OK.mean(), 100 * np.abs(R[OK]).mean(), 100 * np.nanmedian(np.nanstd(
        np.where(OK, R, np.nan), axis=1))))

# ---------------- 2. 调仓日 ----------------
sv_ = pd.Series(dates)
rebal = np.array([x for x in sv_.groupby(sv_.dt.to_period('M')).max().values
                  if x >= np.datetime64(W0 - pd.Timedelta(days=40))])
rdi = np.array([D2I[int(pd.Timestamp(x).value)] for x in rebal])
print("\n[2] 调仓日 %d 个：%s ... %s" % (len(rebal), pd.Timestamp(rebal[0]).date(),
                                          pd.Timestamp(rebal[-1]).date()))

# ---------------- 3. 校验腿 ----------------
print("\n[3] 口径校验腿（必须先有「大盘的味道」）")


def leg_from_picks(picks_by_k):
    ser = np.zeros(T_, 'float64')
    for k in range(len(rdi)):
        pick = picks_by_k[k]
        if pick is None or len(pick) == 0:
            continue
        i0 = rdi[k]
        i1 = rdi[k + 1] if k + 1 < len(rdi) else T_ - 1
        if i1 <= i0:
            continue
        ser[i0 + 1:i1 + 1] = R[i0 + 1:i1 + 1][:, pick].mean(axis=1)
    s = pd.Series(ser, index=dates).reindex(IDX).fillna(0.0).values
    return s


def st(r):
    nv = np.cumprod(1 + r)
    ann = (nv[-1] ** (TD / len(r)) - 1) * 100
    dd = ((nv / np.maximum.accumulate(nv)) - 1).min() * 100
    vol = float(np.std(r, ddof=1) * np.sqrt(TD) * 100)
    return ann, dd, vol, (ann / abs(dd) if dd < 0 else np.nan)


p_all = []
rng = np.random.default_rng(7)
for k in range(len(rdi)):
    ok = np.flatnonzero(OK[rdi[k]])
    p_all.append(ok if len(ok) >= 50 else None)
ra = []
for k in range(len(rdi)):
    ok = np.flatnonzero(OK[rdi[k]])
    ra.append(rng.choice(ok, 50, replace=False) if len(ok) >= 50 else None)
r_alleq = leg_from_picks(p_all)
r_rand = leg_from_picks(ra)
for nm, r in (('all_eq', r_alleq), ('rand50', r_rand)):
    a, dd_, vol, cal = st(r)
    print("   %-8s 年化 %7.2f%%  回撤 %8.2f%%  波动 %6.2f%%  Calmar %6.3f" % (nm, a, dd_, vol, cal))

eq = pd.read_parquet('data/stock/_r5o_legs.parquet')['eq'].values.astype(float)
print("   %-8s 年化 %7.2f%%  回撤 %8.2f%%  波动 %6.2f%%  Calmar %6.3f   corr(all_eq)=%+.3f" % (
    'eq', *st(eq), float(np.corrcoef(eq, r_alleq)[0, 1])))
print("   对照：全 A 股等权 6 年应有 5~15%% 量级年化；若 all_eq 异常则价格面板有错，下面结论作废")

# ---------------- 4. 基本面 PIT ----------------
print("\n[4] 基本面 PIT")
fi = pq.read_table('data/pg_parquet/fina_indicator.parquet',
                   columns=['ts_code', 'ann_date', 'end_date', 'roe', 'grossprofit_margin',
                            'debt_to_assets', 'or_yoy', 'dt_netprofit_yoy']).to_pandas()
fi = fi[fi.ts_code.isin(C2I)]
fi['rd'] = pd.to_datetime(fi['ann_date'], errors='coerce').values.astype('datetime64[ns]')
fi = fi.dropna(subset=['rd'])
fi = fi.sort_values(['rd', 'end_date']).drop_duplicates(['ts_code', 'end_date'], keep='last')
print("   %d 条 / %d 只" % (len(fi), fi.ts_code.nunique()))
FI = {}
for cd, g in fi.groupby('ts_code'):
    FI[cd] = (g['rd'].values.astype('int64'), g[['roe', 'grossprofit_margin', 'debt_to_assets',
                                                 'or_yoy', 'dt_netprofit_yoy']].to_numpy('float64'))


def pit_at(k):
    """返回 dict code -> (5,) 因子，PIT 用 ann_date <= 调仓日"""
    rd = int(pd.Timestamp(rebal[k]).value)
    out = {}
    for cd, (ad, vals) in FI.items():
        pos = np.searchsorted(ad, rd, side='right') - 1
        if pos >= 0:
            out[cd] = vals[pos]
    return out


# 调研 90 日滚动
sv = pq.read_table('data/pg_parquet/stk_surv.parquet',
                   columns=['ts_code', 'surv_date', 'fund_visitors']).to_pandas()
sv = sv[sv.ts_code.isin(C2I)]
sv['td'] = pd.to_datetime(sv['surv_date'], errors='coerce').values.astype('datetime64[ns]').astype('int64')
sv = sv.dropna(subset=['td'])
sv['fv'] = pd.to_numeric(sv['fund_visitors'], errors='coerce').fillna(1.0)
gg = sv.groupby(['td', 'ts_code']).agg(c=('fv', 'size'), v=('fv', 'sum')).reset_index()
CNT = np.zeros((T_, NC_), 'float32'); VIS = np.zeros((T_, NC_), 'float32')
gi = gg.td.map(D2I).to_numpy(); mk = ~pd.isna(gi)
CNT[gi[mk].astype(int), gg.ts_code[mk].map(C2I).to_numpy()] = gg.c.to_numpy()[mk]
VIS[gi[mk].astype(int), gg.ts_code[mk].map(C2I).to_numpy()] = gg.v.to_numpy()[mk]
print("   调研 %d 条 / %d 只 / 命中日 %d / %d" % (len(sv), sv.ts_code.nunique(), mk.sum(), len(gg)))
CNT90 = pd.DataFrame(CNT).rolling(90, min_periods=1).sum().to_numpy()
VIS90 = pd.DataFrame(VIS).rolling(90, min_periods=1).sum().to_numpy()


def rk(x):
    x = np.asarray(x, 'float64'); out = np.full(x.shape, 0.5)
    ok = np.isfinite(x)
    if ok.sum() < 20:
        return out
    v = x[ok]
    out[ok] = np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
    return out


COLS = ['roe', 'grossprofit_margin', 'debt_to_assets', 'or_yoy', 'dt_netprofit_yoy']
INDEX_OF = {c: i for i, c in enumerate(COLS)}


def arr_from_pit(k, col):
    dd = pit_at(k)
    a = np.full(NC_, np.nan)
    j_ = INDEX_OF[col]
    for cd, v in dd.items():
        x = v[j_]
        if np.isfinite(x):
            a[C2I[cd]] = x
    return a


def pick_top(k, score, topn=50):
    ok = OK[rdi[k]] & np.isfinite(score)
    ix = np.flatnonzero(ok)
    if len(ix) < topn:
        return None
    return ix[np.argsort(-score[ix])[:topn]]


def build(score_of):
    return leg_from_picks([pick_top(k, score_of(k)) for k in range(len(rdi))])


print("\n[5] 四条腿")
eqn = np.cumprod(1 + eq); und = eqn / np.maximum.accumulate(eqn) - 1
wins = []; i = 0
while i < len(eq):
    if und[i] < -0.005:
        j = i; pk = i - 1 if i > 0 else 0
        while j < len(eq) and und[j] < 0:
            j += 1
        wins.append((pk, i + int(np.argmin(und[i:j])), min(j, len(eq) - 1))); i = j
    else:
        i += 1
wins.sort(key=lambda x: float(und[x[1]])); EQW = wins[:5]

LEGF = {
    'quality': lambda k: rk(arr_from_pit(k, 'roe')) + rk(arr_from_pit(k, 'grossprofit_margin'))
                          - rk(arr_from_pit(k, 'debt_to_assets')),
    'growth': lambda k: rk(arr_from_pit(k, 'or_yoy')) + rk(arr_from_pit(k, 'dt_netprofit_yoy')),
    'surv': lambda k: rk(CNT90[rdi[k]].astype('float64')) + rk(VIS90[rdi[k]].astype('float64')),
    'value': lambda k: -rk(np.where(PB[rdi[k]] > 0, PB[rdi[k]], np.nan))
                       - rk(np.where((PE[rdi[k]] > 0) & (PE[rdi[k]] < 500), PE[rdi[k]], np.nan)),
}
rows = {}
print("  %-9s %8s %9s %7s %8s %9s %10s %7s %6s" % ("腿", "年化", "回撤", "波动", "Calmar",
                                                    "corr(eq)", "窗口内", "正年", "夏普"))
for nm, f in LEGF.items():
    r = build(f)
    a, dd_, vol, cal = st(r)
    cr = float(np.corrcoef(eq, r)[0, 1])
    wr = float(np.mean([(np.prod(1 + r[x[0]:x[2] + 1]) - 1) * 100 for x in EQW]))
    yr = pd.Series(r, index=IDX).groupby(IDX.year).apply(lambda x: (np.prod(1 + x) - 1) * 100)
    shp = (a - 1.449) / vol if vol > 0 else np.nan
    rows[nm] = dict(r=r, ann=a, dd=dd_, vol=vol, cal=cal, corr=cr, wr=wr)
    print("  %-9s %7.2f%% %8.2f%% %6.2f%% %8.3f %+9.3f %9.2f%% %5d/%d %6.2f" % (
        nm, a, dd_, vol, cal, cr, wr, int((yr > 0).sum()), len(yr), shp))
    print("            逐年: " + "  ".join("%d %+.1f" % (y, v) for y, v in yr.items()))

print("\n[6] 与 eq 两腿（w = 腿权重）")
print("  %-9s %11s %11s %11s %10s" % ("腿", "Calmar w10", "Calmar w20", "Calmar w30", "夏普 w20"))
base_cal = st(eq)[3]
for nm in rows:
    cs = [st((1 - w) * eq + w * rows[nm]['r'])[3] for w in (0.10, 0.20, 0.30)]
    r2 = 0.8 * eq + 0.2 * rows[nm]['r']
    a2, d2, v2, _ = st(r2)
    print("  %-9s %11.3f %11.3f %11.3f %10.3f" % (nm, *cs, (a2 - 1.449) / v2))
print("  eq 单腿 Calmar = %.3f" % base_cal)

out = pd.DataFrame({nm: rows[nm]['r'] for nm in rows}, index=IDX)
out['eq'] = eq; out['all_eq'] = r_alleq; out['rand50'] = r_rand
out.to_parquet('data/stock/_r5o_fundleggs.parquet')
print("\n[7] 已写 _r5o_fundleggs.parquet  %s" % (out.shape,))
print("62 done")
