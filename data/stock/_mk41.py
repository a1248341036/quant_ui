# -*- coding: utf-8 -*-
"""§41 单腿上限阶梯：eq <= 50/45/40/35 各档的可行域上包络（同一个 20 万点样本）

动机：cap20（26.35%）的 eq 权重 0.457 已经超过 40%，被 lc40 的构造直接排除；
而 lc40（23.39%）把 eq 摁在 0.400。两者之间是 3pp 年化的空档，归因是"eq 权重上限"
这一个旋钮，但此前只扫过 40/35 两档，从未扫 50/45。本节补上，看能不能拿到一个
"回撤 20% 门内、年化 24.5~25.5、路径仍平滑"的中间档。
"""
import io

HDR = io.open('data/stock/ens9_scan300k.py', encoding='utf-8').read()
HDR = HDR[:HDR.index("ANCS = {k: build(anchors(k))")]

BODY = r'''

# ---------- §41 单腿上限阶梯 ----------
WM = build(anchors('D18'))
SEG18 = seg_index(anchors('D18'))
rng = np.random.default_rng(20261203)
parts = []
for alpha, n in [(1.0, 60000), (0.35, 140000)]:
    parts.append(rng.dirichlet(np.full(N2, alpha), size=n).T)
Wm = np.hstack(parts)
T0 = time.time()
ann, dd, wy, hf, yrs, nv = batch_eval(WM, Wm, SEG18)
print('20 万点评估 %.1fs' % (time.time() - T0))
base = (dd >= -20.0) & (wy > 0)
print('基础可行（DD>=-20 且 最差完整年>0）：%d / %d = %.2f%%' % (
    base.sum(), len(ann), base.sum() / len(ann) * 100))
print()

TIERS = [('eq<=50%% 其他<=40%%', 0.50, 0.40),
         ('eq<=45%% 其他<=40%%', 0.45, 0.40),
         ('eq<=42.5%% 其他<=40%%', 0.425, 0.40),
         ('eq<=40%% 其他<=40%% (=lc40)', 0.40, 0.40),
         ('eq<=35%% 其他<=35%% (=lc35)', 0.35, 0.35)]
print('### 41.1 各档可行域（同一批 20 万点，D18）')
print('  %-28s %8s %9s %8s %8s %8s' % ('档位', '可行数', '上包络', '中位', '回撤@上包络', '最差年@上包络'))
res = {}
for tag, ce, co in TIERS:
    mk = np.zeros(N2, bool)
    for k in LEGS:
        mk[I[k]] = True
    wmax = Wm[:N].max(axis=0)
    eqw = Wm[I['eq']]
    ok = base & (eqw <= ce + 1e-9)
    # 其他腿上限：除 eq 外任一条超过 co 即排除
    oth = np.zeros(len(ann), bool)
    for k in LEGS:
        if k == 'eq':
            continue
        oth |= (Wm[I[k]] > co + 1e-9)
    ok &= ~oth
    res[tag] = ok
    if ok.sum() == 0:
        print('  %-28s %8d  ---' % (tag, 0)); continue
    j = int(np.argmax(np.where(ok, ann, -9e9)))
    print('  %-28s %8d %8.2f%% %7.2f%% %8.2f%% %+8.2f%%' % (
        tag, ok.sum(), ann[j], np.median(ann[ok]), dd[j], wy[j]))

print()
print('### 41.2 每档前 4 解（年化/回撤/最差完整年/年化差 + 权重）')
for tag, ce, co in TIERS:
    ok = res[tag]
    if ok.sum() == 0:
        continue
    print('  --- %s ---' % tag)
    o = np.argsort(-np.where(ok, ann, -9e9))[:4]
    for j in o:
        print('    %6.2f %7.2f %+7.2f %6.2f  %s  cash%.3f' % (
            ann[j], dd[j], wy[j], hf[j],
            ' '.join('%s%.3f' % (k, Wm[I[k], j]) for k in LEGS if Wm[I[k], j] > 0.004),
            Wm[N2 - 1, j]))

print()
print('### 41.3 eq<=45 档最优解的逐年 与 D1 对照')
ok = res['eq<=45%% 其他<=40%%']
j = int(np.argmax(np.where(ok, ann, -9e9)))
print('  权重 ' + ' '.join('%s%.4f' % (k, Wm[I[k], j]) for k in LEGS) + ' cash%.4f' % Wm[N2 - 1, j])
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  D18 %s' % ' '.join('%+6.2f' % v for v in yrs[:, j]))
print('  D18 年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (ann[j], dd[j], wy[j], hf[j]))
WM1 = build(anchors('D1'))
a1, d1, y1, h1, yy1, _ = batch_eval(WM1, Wm[:, [j]], seg_index(anchors('D1')))
print('  D1  %s' % ' '.join('%+6.2f' % v for v in yy1[:, 0]))
print('  D1  年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (a1[0], d1[0], y1[0], h1[0]))
print()
print('§41 全部完成')
'''
io.open('data/stock/ens9_tiers41.py', 'w', encoding='utf-8', newline='\n').write(HDR + BODY)
print('built')
