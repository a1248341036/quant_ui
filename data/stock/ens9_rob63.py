# -*- coding: utf-8 -*-
"""§59 基本面/另类腿进框架测试：value 腿能否改善 DD 约束下的年化上包络

复用 ens9_rob52.py 的前导（LEGS/DF/DF2/SH2/batch_eval/anchors/seg_index/build/project 语义完全相同），
只在 DF 构造处注入新的取腿逻辑，保证与既有 26.07/25.83 基线逐位可比。

三种池配置：
  A base  : 10 腿基线（对照，应复现 26.07 / 25.83）
  B add   : 10 腿 + value（11 腿）
  C subst : 10 腿，但把 b5（短融 511010，年化 ~1.4%）换成 value（8.16%，回撤 −21.28%）
"""
import pandas as pd, numpy as np, io, sys, os, warnings
warnings.filterwarnings('ignore')

MODE = os.environ.get('MODE', 'base')
SEED = int(os.environ.get('SEED', '20261203'))
NR = int(os.environ.get('NR', '60000'))

if MODE == 'base':
    EXTRA_LEGS = []
    SUBST = {}
elif MODE == 'add':
    EXTRA_LEGS = ['value']
    SUBST = {}
elif MODE == 'subst':
    EXTRA_LEGS = []
    SUBST = {'b5': 'value'}
elif MODE == 'subst2':          # b5+bond+sb+gz 四条固收腿全换 value 的一半
    EXTRA_LEGS = []
    SUBST = {'b5': 'value'}
else:
    raise SystemExit('bad MODE')

src = io.open('data/stock/ens9_rob52.py', encoding='utf-8').read()
mark = "\nKD = {"
head = src.split(mark)[0]

# 注入取腿逻辑
old = "DF = np.column_stack([R['eq'].values, R['cmd'].values] + [legmat(CODE[k]) for k in LEGS[2:]])"
assert old in head, 'DF 行未找到'
new = """FE = pd.read_parquet('data/stock/_r5o_fundleggs.parquet')


def _leg(k):
    if k in SUBST:
        return FE[SUBST[k]].values.astype('float64')
    if k in R.columns:
        return R[k].values.astype('float64')
    if k in FE.columns:
        return FE[k].values.astype('float64')
    return legmat(CODE[k])


DF = np.column_stack([_leg(k) for k in LEGS])"""
head = head.replace(old, new)

old2 = "LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']"
assert old2 in head, 'LEGS 行未找到'
head = head.replace(old2, "LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz'] + EXTRA_LEGS")

g = {'__name__': '__main__', 'EXTRA_LEGS': EXTRA_LEGS, 'SUBST': SUBST}
exec(compile(head, 'rob52_head', 'exec'), g)
for k in ('idx', 'LEGS', 'I', 'N', 'N2', 'DF2', 'DF', 'ANCV', 'batch_eval', 'project', 'TD',
          'KINDS', 'CASH_R'):
    globals()[k] = g[k]

print("MODE=%s  SEED=%d  NR=%d  LEGS=%s" % (MODE, SEED, NR, LEGS))
print("\n[腿自检] 年化 / 回撤 / Calmar")
for k in LEGS:
    v = g['_leg'](k) if '_leg' in g else None
    r = DF[:, I[k]]
    nv = np.cumprod(1 + r)
    a = (nv[-1] ** (TD / len(r)) - 1) * 100
    d_ = ((nv / np.maximum.accumulate(nv)) - 1).min() * 100
    print("  %-7s 年化 %7.2f%%  回撤 %8.2f%%  Calmar %6.3f" % (k, a, d_, a / abs(d_) if d_ < 0 else np.nan))

# ---------------- 盲扫 ----------------
N_CASH = N2 - 1
EQJ = I['eq']
OTHJ = [I[k] for k in LEGS if k != 'eq']
rng = np.random.default_rng(SEED)
BATCH = 2000
GATES = [-8.0, -10.0, -12.0, -15.0, -18.0, -20.0]
res = {gg: [] for gg in GATES}
cal_best = None
n_ok = 0
for st in range(0, NR, BATCH):
    n = min(BATCH, NR - st)
    C = project(rng.dirichlet(np.full(N2, 0.55), size=n).T)
    As, Ds, Ys = [], [], []
    for WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, C, Sgk)
        As.append(a); Ds.append(d); Ys.append(y)
    As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
    med = np.median(As, 0); ddm = Ds.min(0); ym = Ys.min(0)
    ok0 = (ddm >= -20.0) & (ym > 0.0)
    n_ok += int(ok0.sum())
    for gg in GATES:
        ok = (ddm >= gg) & (ym > 0.0)
        if ok.any():
            j = int(np.argmax(np.where(ok, med, -9e9)))
            res[gg].append((med[j], As[:, j].min(), ddm[j], ym[j], C[:, j].copy()))
    okc = (ddm >= -5.0) & (ym > 0.0)
    if okc.any():
        cal = np.where(okc, med / np.maximum(-ddm, 1e-9), -9e9)
        j = int(np.argmax(cal))
        if cal_best is None or cal[j] > cal_best[0]:
            cal_best = (float(cal[j]), med[j], As[:, j].min(), ddm[j], ym[j], C[:, j].copy())

print("\n[盲扫] 可行解 %d / %d = %.1f%%" % (n_ok, NR, 100.0 * n_ok / NR))
print("\n### 回撤门槛阶梯（每档内年化最优）")
print("  %-6s %8s %9s %8s %9s %8s" % ("DD门槛", "年化", "最小年化", "DD", "最差年", "Calmar"))
for gg in GATES:
    if not res[gg]:
        print("  %-6.0f%%   —— 无可行解" % gg)
        continue
    b = max(res[gg], key=lambda r: r[0])
    print("  %-6.0f%% %7.2f%% %8.2f%% %7.2f%% %+8.2f%% %8.3f" % (
        gg, b[0], b[1], b[2], b[3], b[0] / abs(b[2])))

if cal_best:
    print("\n### Calmar 最优（DD>=-5 且最差年>0）")
    print("  Calmar %.3f / 年化 %.2f%% / DD %.2f%% / 最差年 %+.2f%%" % (
        cal_best[0], cal_best[1], cal_best[3], cal_best[4]))

b20 = max(res[-20.0], key=lambda r: r[0]) if res[-20.0] else None
if b20:
    print("\n### -20%% 档最优权重")
    print("  " + " ".join("%s%.4f" % (k, b20[4][I[k]]) for k in LEGS) + " cash%.4f" % b20[4][N_CASH])
    np.save('data/stock/_r5xaj_%s_%d.npy' % (MODE, SEED), b20[4])
print("\n63 done  MODE=%s" % MODE)
