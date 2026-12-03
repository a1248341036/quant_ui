# -*- coding: utf-8 -*-
"""§60b 口径体检：quantile_returns.mean_ret_1 到底是不是「已实现组合收益」

致命疑点：158 个因子的 top-bin 组合 corr(all_eq) 中位 −0.025。
A 股任何多头分位组合不可能与全市场零相关 ⇒ mean_ret_1 必是某种去均值/相对量。
判据：对每个 date，按 count 加权的跨 bin 平均若 ≈0，则 mean_ret_1 是「横截面去均值后的超额」。
"""
import pandas as pd, numpy as np, glob, os, json, warnings
warnings.filterwarnings('ignore')

BASE = sorted([p for p in glob.glob('data/qweave/alpha158*') if os.path.isdir(p)],
              key=lambda p: os.path.getsize(os.path.join(p, 'quantile_returns.parquet')))[-1]
print("数据集:", BASE)
print("\n=== meta.json ===")
mj = json.load(open(os.path.join(BASE, 'meta.json'), encoding='utf-8'))
for k, v in mj.items():
    s = str(v)
    print("  %-28s %s" % (k, s[:160]))

qr = pd.read_parquet(os.path.join(BASE, 'quantile_returns.parquet'))
qr['date'] = pd.to_datetime(qr['date'])

print("\n=== 每个 bin 的 mean_ret_1 统计（全样本）===")
g = qr.groupby('bin').agg(n=('mean_ret_1', 'size'), mean=('mean_ret_1', 'mean'),
                          std=('mean_ret_1', 'std'), cnt=('count', 'median'))
print(g.to_string())

print("\n=== 决定性检验：按 count 加权的跨 bin 均值是否 ≈ 0 ===")
for h in ['mean_ret_1', 'mean_ret_5', 'mean_ret_20']:
    t = qr.copy()
    t['wc'] = t[h] * t['count']
    s = t.groupby('date').apply(lambda d: d['wc'].sum() / d['count'].sum())
    print("  %-12s 跨bin加权均值: 全样本 mean %+.6f | 中位 %+.6f | std %.6f | |均值|/std %.4f" % (
        h, s.mean(), s.median(), s.std(), abs(s.mean()) / s.std()))
print("  ⇒ 若 |均值|/std 接近 0（<0.1），mean_ret_* 是横截面去均值后的【超额】收益，不是绝对收益")

print("\n=== 一个因子的具体数字（STD30，看量级与符号）===")
f = qr[qr.factor == 'STD30'].pivot_table(index='date', columns='bin', values='mean_ret_1')
print(f.tail(5).to_string())
print("\n  逐 bin 累计（复利）:")
for b in f.columns:
    s = f[b].dropna()
    print("    bin %-3s n=%4d 累计 %+9.2f%%  日均 %+.5f  年化(算术) %+8.2f%%" % (
        b, len(s), (np.prod(1 + s) - 1) * 100, s.mean(), s.mean() * 252 * 100))

print("\n=== 对照 summary 里该因子的多空收益（ls_gross_ann）===")
sm = pd.read_parquet(os.path.join(BASE, 'summary.parquet'))
sel = sm[(sm.factor == 'STD30')]
print(sel[['factor', 'horizon', 'ic_mean', 'rank_ic_mean', 'ls_gross_ann', 'ls_net_ann',
           'ls_ir', 'spread_mean', 'monotonicity', 'avg_coverage']].to_string())

print("\n=== bin 含义检验：是 bin1=最低 还是 bin1=最高？===")
print("  若因子名含 ROC/MA（动量类），高动量 bin 后续收益应更高。看 STD30 各 bin 年化(算术)：")
for b in sorted(f.columns):
    s = f[b].dropna()
    print("    bin %-3s 年化(算术) %+8.2f%%" % (b, s.mean() * 252 * 100))

print("\n=== summary 全表：ls_gross_ann 分布 ===")
h1 = sm[sm.horizon == 1] if 'horizon' in sm.columns else sm
print("  n=%d  ls_gross_ann 中位 %.4f  最大 %.4f  最小 %.4f" % (
    len(h1), h1.ls_gross_ann.median(), h1.ls_gross_ann.max(), h1.ls_gross_ann.min()))
print("  ls_gross_ann > 0 的个数: %d / %d" % ((h1.ls_gross_ann > 0).sum(), len(h1)))
print("  rank_ic_mean 中位 %.4f |ic|>0.02 的个数 %d" % (
    h1.rank_ic_mean.median(), (h1.rank_ic_mean.abs() > 0.02).sum()))

print("\n=== coverage.parquet ===")
cv = pd.read_parquet(os.path.join(BASE, 'coverage.parquet'))
print(cv.shape, list(cv.columns)[:10])
print(cv.head(3).to_string()[:500])
print("66 done")
