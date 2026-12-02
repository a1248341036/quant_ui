# -*- coding: utf-8 -*-
"""§BA ens9 聚合算子诊断：算术平均 vs 中位数 vs 修正均值（全部零参数）

ens9 = 9 个 long6y 通道逐日 cross-sectional pct rank 后**算术平均**。
算术平均对"某个通道这天崩了"极敏感。中位数/修正均值是同样零参数的替代聚合器，
不引入拟合自由度，因此不受「挑 max = 多重比较偏差」那条判据的约束。

只做诊断，不跑回测：先看 rank 相关与 top10 重叠。
重合 >=8 则四个聚合器本质同一通道 => 直接判掉。
本版全部向量化（上一版逐行 apply 在 287 万行上不收敛）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()))

import numpy as np
import pandas as pd
from core.data.panel import load_pred_scores

CH = ["long6y_bag", "long6y_blend", "long6y_nost", "long6y_tm17",
      "long6y_tm19", "long6y_v2", "long6y_v2b", "long6y_v2bag",
      "long6y_v2ens"]

mats = {}
for ch in CH:
    m = load_pred_scores(channel=ch)
    if m is None or m.empty:
        print('  缺 %s' % ch)
        continue
    mats[ch] = m.rank(axis=1, pct=True)
    print('  %-16s %d 行 x %d 列' % (ch, mats[ch].shape[0], mats[ch].shape[1]))
names = list(mats)
idx = mats[names[0]].index
cols = mats[names[0]].columns
for ch in names[1:]:
    idx = idx.intersection(mats[ch].index)
    cols = cols.union(mats[ch].columns)
print('对齐后 %d 行 x %d 列, %d 通道' % (len(idx), len(cols), len(names)))

A = np.stack([mats[ch].reindex(index=idx, columns=cols).values
              for ch in names], axis=2)          # (T, N, K)
print('张量 %s, 内存 %.0f MB' % (A.shape, A.nbytes / 1e6))
NN = np.isfinite(A).sum(2)
print('有效通道数分布: %s' % dict(zip(*np.unique(NN, return_counts=True))))

S = np.sort(A, axis=2)                            # NaN 排在后
cnt = NN


def trim_mean(k):
    """去掉最高 k 个和最低 k 个后的均值（按行内有效数自适应）。"""
    n = cnt
    lo = np.minimum(k, np.maximum(n - 1, 0))
    hi = n - lo
    out = np.full(A.shape[:2], np.nan)
    for t in range(A.shape[0]):
        m = n[t] > 2 * k
        if not m.any():
            continue
        sub = S[t][m]
        nsub = n[t][m]
        cs = np.cumsum(np.where(np.isfinite(sub), sub, 0.0), axis=1)
        r = np.arange(sub.shape[0])
        tot = cs[r, nsub - 1]
        # 去掉最低 lo 个：cs[nsub-lo-1]；去掉最高 k 个：tot - cs[nsub-k-1]
        lo_ = np.minimum(k, nsub - 1)
        left = np.where(lo_ > 0, cs[r, np.maximum(lo_ - 1, 0)], 0.0)
        hi_ = np.minimum(k, nsub - 1)
        right = np.where(hi_ > 0, cs[r, np.maximum(nsub - hi_ - 1, 0)], 0.0)
        m2 = nsub - lo_ - hi_
        out[t][m] = (tot - left - right) / np.maximum(m2, 1)
    return out


AGG = {}
AGG['mean'] = np.nanmean(A, axis=2)
AGG['median'] = np.nanmedian(A, axis=2)
AGG['trim1'] = trim_mean(1)
AGG['trim2'] = trim_mean(2)
AGG['min'] = np.nanmin(A, axis=2)
AGG['max'] = np.nanmax(A, axis=2)

base = AGG['mean']
ok = np.isfinite(base)
print()
print('=== 各聚合器与算术平均的一致性 ===')
print('%8s %10s %12s' % ('聚合器', 'rank相关', 'top10重叠'))
T = {}


def topn(sc, n=10):
    out = []
    for t in range(sc.shape[0]):
        v = sc[t]
        g = np.isfinite(v)
        if g.sum() < n:
            out.append(set())
            continue
        pos = np.flatnonzero(g)
        top = pos[np.argsort(-v[pos])[:n]]
        out.append(set(cols[top]))
    return out


T['mean'] = topn(base)
for k in ('median', 'trim1', 'trim2', 'min', 'max'):
    v = AGG[k]
    g = np.isfinite(base) & np.isfinite(v)
    cc = np.corrcoef(base[g], v[g])[0, 1]
    T[k] = topn(v)
    ov = np.mean([len(a & b) for a, b in zip(T['mean'], T[k])])
    print('%8s %10.4f %12.2f' % (k, cc, ov))

print()
print('=== 逐年 top10 重叠（vs mean）===')
yrs = np.array([d.year for d in idx])
for k in ('median', 'trim1', 'trim2'):
    line = []
    for y in np.unique(yrs):
        sel = [i for i in range(len(idx)) if yrs[i] == y and T['mean'][i]]
        if not sel:
            continue
        line.append('%d %.2f' % (y, np.mean([len(T['mean'][i] & T[k][i]) for i in sel])))
    print('%-8s %s' % (k, '  '.join(line)))

ov_m = np.mean([len(a & b) for a, b in zip(T['mean'], T['median'])])
print()
print('=== 判据 ===')
print('mean vs median：top10 日均重合 %.2f / 10' % ov_m)
if ov_m >= 8:
    print('→ 重合 >=8，聚合器本质同一通道。不跑回测，直接判掉（已证伪第 36 条）。')
else:
    print('→ 重合 <8，存在实质差异，值得跑引擎回测。')

dts = np.repeat(idx.values, len(cols))
med = pd.DataFrame({'date': dts, 'code': np.tile(cols.values, len(idx)),
                    'score': AGG['median'].ravel()})
med = med[np.isfinite(med['score'])]
med.to_parquet('data/stock/_ba_median_pred.parquet', index=False)
print('中位数版已存 data/stock/_ba_median_pred.parquet（%d 行）' % len(med))
print('§BA done')
