# -*- coding: utf-8 -*-
"""§40（修订）全腿前瞻归零的硬下界 —— 用对数空间精确平移，避免算术均值陷阱

第一版的错误（记入判据）：把"年化 X%"实现成 `SH2[j] = X/TD - mean(r)`，那是扣掉
**算术**均值再加常数。高波动腿的算术均值比几何均值高 ½σ²（eq 腿差 20pp+），
于是 eq 从 45.07% 变成 19.56%，场景 A 复现不出定稿。
正确做法：`log1p(r') = log1p(r) + c`，c 由目标几何均值反解，净值正好乘 exp(c·T)。
"""
import io

HDR = io.open('data/stock/ens9_scan300k.py', encoding='utf-8').read()
HDR = HDR[:HDR.index("ANCS = {k: build(anchors(k))")]

BODY = r'''

# ---------- §40 全腿归零 / 半衰 的联合下界（对数空间精确平移） ----------
SEGI0 = seg_index(anchors('D18'))
BASE = SH2.copy()
N_EQ, N_CASH = I['eq'], N2 - 1
LOG = np.log1p(DF2)
MLOG = LOG.mean(0)                      # 每腿的日均对数收益
GEO = np.expm1(MLOG * TD)               # 每腿的几何年化
print('### 40.0 各腿几何年化（用于反解平移量）')
print('  ' + ' '.join('%s%.1f%%' % (k, GEO[I[k]] * 100) for k in LEGS))
print('  cash %.2f%%   eq 腿几何 %.2f%%（算术 %.2f%%）' % (
    GEO[N_CASH] * 100, GEO[N_EQ] * 100, MU[N_EQ] * TD * 100))


def shift_legs(mult, eq_ann, cash_ann=None):
    """返回平移后的 WM：非 eq 腿几何年化 ×mult，eq 几何年化 = eq_ann。"""
    c = np.zeros(N2)
    for k in LEGS:
        if k == 'eq':
            tgt = np.log1p(eq_ann) / TD
            c[I[k]] = tgt - MLOG[I[k]]
        else:
            c[I[k]] = (mult - 1.0) * MLOG[I[k]]
    if cash_ann is not None:
        c[N_CASH] = np.log1p(cash_ann) / TD - MLOG[N_CASH]
    D2 = np.expm1(LOG + c[None, :])
    W = np.ones((len(idx), N2))
    WM = np.zeros_like(D2)
    anc = anchors('D18')
    for t in range(len(idx)):
        W[t] = (1.0 + D2[t]) if (t == 0 or anc[t]) else W[t - 1] * (1.0 + D2[t])
        WM[t] = W[t] - 1.0
    return WM


def wof(fn, key):
    zz = np.load(fn)
    lg = [str(x) for x in zz['legs']]
    v = np.asarray(zz[key], float).ravel()
    w = np.zeros((N2, 1))
    for j, nm in enumerate(lg):
        if nm in I:
            w[I[nm], 0] += v[j]
    w[N_CASH, 0] = max(0.0, 1.0 - w[:N, 0].sum())
    return w


SETS = [('cap20 效率档', wof('data/stock/_frontier_m_etf.npz', 'cap20')),
        ('lc40 推荐档', wof('data/stock/_frontier_etf_legcap.npz', 'lc40')),
        ('lc35 路径最稳', wof('data/stock/_frontier_etf_legcap.npz', 'lc35'))]
SCEN = [('A 全部腿维持历史（定稿）', 1.0, GEO[N_EQ]),
        ('B 非 eq 腿几何打五折', 0.5, GEO[N_EQ]),
        ('C 非 eq 腿前瞻归零', 0.0, GEO[N_EQ]),
        ('D 非 eq 归零 + eq×0.9', 0.0, GEO[N_EQ] * 0.9),
        ('E 非 eq 归零 + eq×0.8', 0.0, GEO[N_EQ] * 0.8),
        ('F 非 eq 归零 + eq×0.7', 0.0, GEO[N_EQ] * 0.7)]

print()
print('### 40.1 场景矩阵（D18）  年化 / 回撤 / 最差完整年 / 年化差')
out = {}
for nm, w in SETS:
    print('  --- %s ---' % nm)
    for tag, lm, ea in SCEN:
        WMx = shift_legs(lm, ea)
        a, d_, y, h, yy, nv = batch_eval(WMx, w, SEGI0)
        out[(nm, tag)] = (a[0], d_[0], y[0], h[0], yy[:, 0])
        print('    %-24s %6.2f%% %8.2f%% %+7.2f %6.2f | %s' % (
            tag, a[0], d_[0], y[0], h[0], ' '.join('%+.1f' % v for v in yy[:, 0])))

print()
print('### 40.2 lc40 在 E 档（eq×0.8 且所有 ETF 腿前瞻零收益）的逐年')
a, d_, y, h, yy = out[('lc40 推荐档', 'E 非 eq 归零 + eq×0.8')]
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  %s' % ' '.join('%+6.1f' % v for v in yy))
print('  年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (a, d_, y, h))
print()
print('§40 全部完成')
'''
io.open('data/stock/ens9_floor40.py', 'w', encoding='utf-8', newline='\n').write(HDR + BODY)
print('built')
