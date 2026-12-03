# -*- coding: utf-8 -*-
"""§60 qweave alpha158 因子库 → 能不能做出比 eq 更好的主腿（加数据的最后一个未测资产）

关键口径问题必须先解决：quantile_returns.mean_ret_1 是「当期实现收益」还是「未来一日收益」？
  判法：把 mean_ret_1 分别与 all_eq(t) 和 all_eq(t+1) 比相关，哪个高就是哪个口径。
"""
import pandas as pd, numpy as np, glob, os, io, json, warnings
warnings.filterwarnings('ignore')

TD = 252.0
BASE = [p for p in glob.glob('data/qweave/alpha158*') if os.path.isdir(p)]
BASE = sorted(BASE, key=lambda p: os.path.getsize(os.path.join(p, 'quantile_returns.parquet')))[-1]
print("用数据集:", BASE)

qr = pd.read_parquet(os.path.join(BASE, 'quantile_returns.parquet'))
qr['date'] = pd.to_datetime(qr['date'])
print("quantile_returns %s  日期 %s ~ %s  因子数 %d  bin %s" % (
    qr.shape, qr.date.min().date(), qr.date.max().date(),
    qr.factor.nunique(), sorted(qr.bin.unique())))

if os.path.exists(os.path.join(BASE, 'summary.parquet')):
    sm = pd.read_parquet(os.path.join(BASE, 'summary.parquet'))
    print("summary cols:", list(sm.columns)[:14])
    print(sm.head(3).to_string()[:600])

IDX = pd.read_parquet('data/stock/_r5o_legs.parquet').index
eq = pd.read_parquet('data/stock/_r5o_legs.parquet')['eq'].values.astype(float)
fundleg = pd.read_parquet('data/stock/_r5o_fundleggs.parquet')

# ---------- 1. 全 A 等权基准（同 rob62，用于口径判定） ----------
import pyarrow.parquet as pq, datetime
tb = pq.read_table('data/pg_parquet/stock_daily.parquet',
                   columns=['ts_code', 'trade_date', 'close', 'amount', 'adj_factor'],
                   filters=[('trade_date', '>=', datetime.date(2019, 10, 1))])
d = tb.to_pandas(); del tb
d['td'] = pd.to_datetime(d['trade_date']).values.astype('datetime64[ns]')
d = d[d.ts_code.str[:3].isin(('60', '000', '001', '002', '003'))]
d['cadj'] = d['close'].astype('float64') * d['adj_factor'].astype('float64')
pv = d.pivot_table(index='td', columns='ts_code', values='cadj', aggfunc='last')
av = d.pivot_table(index='td', columns='ts_code', values='amount', aggfunc='last')
R = pv.pct_change()
R = R.where(R.abs() <= 0.25, 0.0)
ALLR = R.where(av > 1.0e3).mean(axis=1)
del d, pv, av, R
ALLEQ = ALLR.values
print("\nall_eq 基准 %d 日 %s ~ %s" % (len(ALLEQ), ALLR.index[0].date(), ALLR.index[-1].date()))

# ---------- 2. 取「最高分位」bin，看口径 ----------
BIN_HI = qr.bin.max()
sub = qr[qr.bin == BIN_HI]
piv = sub.pivot_table(index='date', columns='factor', values='mean_ret_1', aggfunc='last')
print("最高分位 bin=%s  面板 %s" % (BIN_HI, piv.shape))

AL = pd.Series(ALLEQ, index=ALLR.index)
A0 = AL.reindex(piv.index)             # all_eq(t)
A1 = AL.shift(-1).reindex(piv.index)   # all_eq(t+1)
for nm, A in (('all_eq(t)', A0), ('all_eq(t+1)', A1)):
    c = piv.corrwith(A, axis=0)
    print("  corr(mean_ret_1, %s): 中位 %+.3f  最大 %+.3f  最小 %+.3f" % (
        nm, c.median(), c.max(), c.min()))
print("  ⇒ 哪个高，mean_ret_1 就是那个口径；若 t+1 高则当前行是前视收益，必须 shift(1)")

# ---------- 3. 逐因子评分 ----------
def st(r):
    nv = np.cumprod(1 + r)
    a = (nv[-1] ** (TD / len(r)) - 1) * 100
    dd = ((nv / np.maximum.accumulate(nv)) - 1).min() * 100
    vol = float(np.std(r, ddof=1) * np.sqrt(TD) * 100)
    return a, dd, vol, (a / abs(dd) if dd < 0 else np.nan)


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

rows = []
for fac in piv.columns:
    s = piv[fac]
    if s.notna().sum() < 300:
        continue
    r = s.shift(1)                      # 保守：当作未来收益，右移一日
    r = r.reindex(IDX).ffill().fillna(0.0).values
    a, dd, vol, cal = st(r)
    cr = float(np.corrcoef(eq, r)[0, 1])
    ca = float(np.corrcoef(ALLEQ[:len(r)] if len(ALLEQ) >= len(r) else
                           np.interp(np.linspace(0, len(ALLEQ) - 1, len(r)),
                                     np.arange(len(ALLEQ)), ALLEQ), r)[0, 1])
    wr = float(np.mean([(np.prod(1 + r[x[0]:x[2] + 1]) - 1) * 100 for x in EQW]))
    yr = pd.Series(r, index=IDX).groupby(IDX.year).apply(lambda x: (np.prod(1 + x) - 1) * 100)
    rows.append(dict(fac=fac, ann=a, dd=dd, vol=vol, cal=cal, corr_eq=cr, corr_all=ca,
                     win=wr, posy=int((yr > 0).sum()), nyr=len(yr),
                     worst_full=float(yr[[y for y in yr.index if y not in (2020, 2026)]].min()
                                      if len([y for y in yr.index if y not in (2020, 2026)]) else np.nan)))

S = pd.DataFrame(rows)
print("\n### 60.1 因子最高分位组合总览（%d 个因子）" % len(S))
print("  年化 中位 %.2f%%  max %.2f%%  min %.2f%%" % (S.ann.median(), S.ann.max(), S.ann.min()))
print("  Calmar 中位 %.3f  max %.3f" % (S['cal'].median(), S['cal'].max()))
print("  corr(eq) 中位 %+.3f  max %+.3f  min %+.3f" % (
    S.corr_eq.median(), S.corr_eq.max(), S.corr_eq.min()))
print("  corr(all_eq) 中位 %+.3f" % S.corr_all.median())
print("  ⇒对照 eq: 年化 51.08%% / Calmar 1.149")

print("\n### 60.2 按 Calmar 排序 top12（能否替换 eq 当主腿）")
print("  %-10s %8s %9s %7s %8s %9s %8s %7s %7s" % (
    "factor", "年化", "回撤", "波动", "Calmar", "corr(eq)", "corr全A", "正年", "最差完整年"))
for _, x in S.sort_values('cal', ascending=False).head(12).iterrows():
    print("  %-10s %7.2f%% %8.2f%% %6.2f%% %8.3f %+9.3f %+8.3f %5d/%d %+7.2f%%" % (
        x.fac, x.ann, x.dd, x.vol, x['cal'], x.corr_eq, x.corr_all, x.posy, x.nyr, x.worst_full))

print("\n### 60.3 年化超过 eq(51.08%) 的因子")
hi = S[S.ann > 51.08].sort_values('ann', ascending=False)
print("  个数 %d / %d" % (len(hi), len(S)))
for _, x in hi.head(10).iterrows():
    print("  %-10s 年化 %7.2f%% 回撤 %8.2f%% Calmar %.3f corr(eq) %+.3f 正年 %d/%d" % (
        x.fac, x.ann, x.dd, x['cal'], x.corr_eq, x.posy, x.nyr))

print("\n### 60.4 corr(eq) 最低的 12 个（能否当错配腿，判据 #76 门槛 0.45）")
print("  %-10s %+9s %8s %9s %8s %7s" % ("factor", "corr(eq)", "年化", "回撤", "Calmar", "正年"))
for _, x in S.sort_values('corr_eq').head(12).iterrows():
    print("  %-10s %+9.3f %7.2f%% %8.2f%% %8.3f %5d/%d" % (
        x.fac, x.corr_eq, x.ann, x.dd, x['cal'], x.posy, x.nyr))
print("  通过 corr(eq)<0.45 的个数: %d / %d" % ((S.corr_eq < 0.45).sum(), len(S)))

print("\n### 60.5 与 eq / 现有腿的最高相关（判据 #78 替代品检测，门槛 0.70）")
top = S.sort_values('cal', ascending=False).head(20)
print("  top20 Calmar 因子中 corr(eq)>=0.70 的: %d / 20" % (top.corr_eq >= 0.70).sum())

S.to_csv('data/stock/_r5xaq_alpha158.csv', index=False, encoding='utf-8')
best = S.sort_values('cal', ascending=False).head(5)
np.save('data/stock/_r5xaq_bestfac.npy', best.fac.values)
print("\n### 60.6 落盘 _r5xaq_alpha158.csv / _r5xaq_bestfac.npy")
print("  top5 因子:", list(best.fac))
print("65 done")
