# -*- coding: utf-8 -*-
"""§60d 终审：quantile_returns 的 label 是否含市场成分（决定它能不能当腿）

最干净的判定：把 10 个 bin 按 count 加权平均 = 当日全样本组合收益。
  若它与全市场等权(all_eq)相关 ≈0，则该 label 里没有市场成分 ⇒ 不能当多头腿。
另修：回撤窗口函数（原版取峰位置错，算出正收益）。
"""
import pandas as pd, numpy as np, glob, os, warnings
warnings.filterwarnings('ignore')

BASE = sorted([p for p in glob.glob('data/qweave/alpha158*') if os.path.isdir(p)],
              key=lambda p: os.path.getsize(os.path.join(p, 'quantile_returns.parquet')))[-1]
qr = pd.read_parquet(os.path.join(BASE, 'quantile_returns.parquet'))
qr['date'] = pd.to_datetime(qr['date'])

# ---------- A. 全样本组合 = 跨 bin 按 count 加权 ----------
qr['wc'] = qr['mean_ret_1'] * qr['count']
U = (qr.groupby('date')['wc'].sum() / qr.groupby('date')['count'].sum()).rename('uni')
print("=== A. 全样本组合（跨bin按count加权）===")
print("  %s ~ %s  n=%d  累计 %+.2f%%  算术年化 %+.2f%%  波动 %.2f%%" % (
    U.index[0].date(), U.index[-1].date(), len(U),
    (np.prod(1 + U) - 1) * 100, U.mean() * 252 * 100, U.std() * np.sqrt(252) * 100))
print("  ⇒ 目标对照: 全A等权(all_eq) 8.31%%/6年, 波动约 21%%")

# ---------- B. 与真实全市场等权比 ----------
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
R = pv.pct_change(); R = R.where(R.abs() <= 0.25, 0.0)
AL = R.where(av > 1.0e3).mean(axis=1).rename('all_eq')
CSUB = R.where(av > 1.0e3)
del d, pv, av, R

COM = U.index.intersection(AL.index)
u = U.reindex(COM).values; a = AL.reindex(COM).values
print("\n=== B. 决定性判定 ===")
print("  交集 %d 日 %s ~ %s" % (len(COM), COM[0].date(), COM[-1].date()))
print("  corr(全样本组合, all_eq) = %+.3f" % np.corrcoef(u, a)[0, 1])
print("  beta(全样本组合 vs all_eq) = %+.3f" % (np.cov(u, a)[0, 1] / np.var(a, ddof=1)))
print("  ⇒ 若 corr < 0.3，该 label 不含市场成分，不能建成 A 股多头腿")

# 逐年
print("\n  逐年 corr(全样本组合, all_eq)：")
for y in sorted(set(COM.year)):
    m = COM.year == y
    if m.sum() < 60:
        continue
    c = np.corrcoef(u[m], a[m])[0, 1]
    print("    %d  n=%3d  corr %+.3f  组合累计 %+7.2f%%  all_eq %+7.2f%%" % (
        y, m.sum(), c, (np.prod(1 + u[m]) - 1) * 100, (np.prod(1 + a[m]) - 1) * 100))

# ---------- C. label 与「同日截面收益的截面标准差」对比 ----------
print("\n=== C. 量级体检：label 的日截面离散度 vs 真实股票日截面离散度 ===")
CSD = CSUB.std(axis=1).reindex(COM)
print("  真实股票日截面标准差 中位 %.4f%%" % (CSD.median() * 100))
b10 = qr[qr.bin == qr.bin.max()].pivot_table(index='date', columns='factor',
                                             values='mean_ret_1', aggfunc='last')
spread = b10.std(axis=1).reindex(COM)
print("  158 个因子 bin10 组合的日截面标准差 中位 %.4f%%" % (spread.median() * 100))
print("  ⇒ 若两者量级差 2 倍以上，说明 label 已被某种方式缩放/中性化")

# ---------- D. 用真实数据自己算一个 top-decile 组合，直接对照 ----------
print("\n=== D. 自己用原始行情造一个「高波动 top-decile」组合，看 corr(all_eq) ===")
pv2 = None
import pyarrow.parquet as pq2
tb2 = pq2.read_table('data/pg_parquet/stock_daily.parquet',
                     columns=['ts_code', 'trade_date', 'close', 'amount', 'adj_factor'],
                     filters=[('trade_date', '>=', datetime.date(2024, 1, 1)),
                              ('trade_date', '<=', datetime.date(2026, 8, 14))])
d2 = tb2.to_pandas(); del tb2
d2['td'] = pd.to_datetime(d2['trade_date']).values.astype('datetime64[ns]')
d2 = d2[d2.ts_code.str[:3].isin(('60', '000', '001', '002', '003'))]
d2['cadj'] = d2['close'].astype('float64') * d2['adj_factor'].astype('float64')
P = d2.pivot_table(index='td', columns='ts_code', values='cadj', aggfunc='last').sort_index()
A2 = d2.pivot_table(index='td', columns='ts_code', values='amount', aggfunc='last').sort_index()
RR = P.pct_change(); RR = RR.where(RR.abs() <= 0.25, 0.0)
RET = RR.where(A2 > 1.0e3)
VOL30 = RET.rolling(30, min_periods=20).std()
fwd = RET.shift(-1)
mask = VOL30.notna() & fwd.notna() & (VOL30.index >= VOL30.index[20])
rk = VOL30.where(mask).rank(axis=1, pct=True)
top = fwd.where(rk >= 0.9).mean(axis=1)
bot = fwd.where(rk <= 0.1).mean(axis=1)
allr = RET.mean(axis=1)
cc = top.notna() & allr.notna()
print("  自造 STD30-top10%%: n=%d 累计 %+.2f%%  corr(all_eq) %+.3f  vs 低波组 corr %+.3f" % (
    cc.sum(), (np.prod(1 + top[cc]) - 1) * 100,
    np.corrcoef(top[cc], allr[cc])[0, 1], np.corrcoef(bot[cc], allr[cc])[0, 1]))
print("  ⇒ 真实 A 股 top-decile 组合与市场相关必然 0.7+；若 qweave 的 label 给的是 ≈0，则口径不同")

print("\n68 done")
