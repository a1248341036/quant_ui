# -*- coding: utf-8 -*-
"""§41b 在 eq<=42.5 / 其他<=40 / DD>=-20 域内做局部爬山（盲扫 24.31 的邻域精修）

盲扫在 17 维里分辨率很粗：eq<=40 档的 20 万点上包络只有 23.06，而局部优化器给出
23.39 —— 说明盲扫上包络只是**真前沿的下界**。所以 24.31 那个点必须做邻域精修，
才知道这一档的真实天花板。
"""
import io

HDR = io.open('data/stock/ens9_scan300k.py', encoding='utf-8').read()
HDR = HDR[:HDR.index("ANCS = {k: build(anchors(k))")]

BODY = r'''

# ---------- §41b 约束域内爬山 ----------
WM = build(anchors('D18'))
SEG18 = seg_index(anchors('D18'))
CAP_EQ, CAP_OTH, DDLIM, WYMIN = 0.425, 0.40, -20.0, 0.0
N_CASH = N2 - 1
EQJ = I['eq']
OTHJ = [I[k] for k in LEGS if k != 'eq']


def project(w):
    """把 (N2,1) 或 (N2,k) 投影到约束：非负、sum=1、eq<=CAP_EQ、非 eq 腿<=CAP_OTH。"""
    W = np.array(w, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(40):
        # 上限截断
        W[EQJ] = np.minimum(W[EQJ], CAP_EQ)
        for j in OTHJ:
            W[j] = np.minimum(W[j], CAP_OTH)
        s = W.sum(0)
        deficit = 1.0 - s
        # 把缺口分给还有余量的位置（按余量比例）
        room = np.zeros_like(W)
        room[EQJ] = CAP_EQ - W[EQJ]
        for j in OTHJ:
            room[j] = CAP_OTH - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * (deficit / rs)[None, :]
        W = np.maximum(W, 0.0)
        W[EQJ] = np.minimum(W[EQJ], CAP_EQ + 1e-12)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    W = W / W.sum(0, keepdims=True)
    return W


def score(Wm, filt=True):
    a, d_, y, h, yy, nv = batch_eval(WM, Wm, SEG18)
    ok = (d_ >= DDLIM) & (y > WYMIN)
    return a, d_, y, h, yy, ok


rng = np.random.default_rng(20261204)
# 起点：eq<=42.5 盲扫前若干解 + 随机
seed = np.zeros((N2, 1))
for k, v in {'eq': .419, 'cmd': .376, 'b5': .019, 'nq': .024, 'dlv': .126,
             'soy': .005, 'bond': .012, 'sb': .006, 'gz': .013}.items():
    seed[I[k], 0] = v
seed[N_CASH, 0] = 1 - seed[:N, 0].sum()
cur = project(seed)
a0, d0, y0, h0, yy0, ok0 = score(cur)
print('### 41b.0 起点（盲扫 24.31 解投影后）：%.2f%% / %.2f%% / %+.2f / %.2f  ok=%s'
      % (a0[0], d0[0], y0[0], h0[0], ok0[0]))

FREEZE = np.zeros((N2, 1))
NF, SIG = 240, 0.055
for it in range(260):
    C = np.repeat(cur, NF, axis=1)
    noise = rng.dirichlet(np.full(N2, 0.6), size=NF).T
    C = project(C * (1.0 - SIG) + noise * SIG)
    a, d_, y, h, yy, ok = score(C)
    if ok.any():
        j = int(np.argmax(np.where(ok, a, -9e9)))
        if a[j] > a0[0] + 1e-9:
            cur = C[:, [j]]
            a0, d0, y0, h0, yy0, ok0 = a[[j]], d_[[j]], y[[j]], h[[j]], yy[:, [j]], ok[[j]]
    if it % 40 == 0 or it == 259:
        print('  it%3d  %6.2f%% %7.2f%% %+6.2f %5.2f  SIG=%.3f' % (it, a0[0], d0[0], y0[0], h0[0], SIG))
    if it in (120, 200):
        SIG *= 0.5

w = cur[:, 0]
print()
print('### 41b.1 eq<=42.5 / 其他<=40 域内爬山最优解（D18）')
print('  ' + ' '.join('%s%.4f' % (k, w[I[k]]) for k in LEGS) + ' cash%.4f' % w[N_CASH])
print('  年化 %.2f%%  回撤 %.2f%%  最差完整年 %+.2f%%  年化差 %.2f' % (a0[0], d0[0], y0[0], h0[0]))
print('  %s' % ' '.join('%6d' % v for v in YU))
print('  %s' % ' '.join('%+6.2f' % v for v in yy0[:, 0]))
WM1 = build(anchors('D1'))
a1, d1, y1, h1, yy1, _ = batch_eval(WM1, cur, seg_index(anchors('D1')))
print('  D1 同权重：年化 %.2f%% 回撤 %.2f%% 最差完整年 %+.2f%% 年化差 %.2f' % (a1[0], d1[0], y1[0], h1[0]))
print('  D1 逐年 %s' % ' '.join('%+6.2f' % v for v in yy1[:, 0]))

# 邻域平台检查（判据 #59）：eq 与 cmd 各 ±0.02, ±0.04 的 Calmar
print()
print('### 41b.2 邻域平台检查（判据 #59）：单腿权重 ±2%/±4% 后的年化/回撤')
bcal = a0[0] / abs(d0[0])
for k in ['eq', 'cmd', 'dlv', 'nq']:
    row = []
    for dv in (-0.04, -0.02, 0.0, 0.02, 0.04):
        t = w.copy()
        t[I[k]] = max(0.0, t[I[k]] + dv)
        t[N_CASH] = max(0.0, 1.0 - t[:N].sum())
        aa, ddd, yy_, hh, _, okk = score(t[:, None])
        row.append('%+.0f%%:%5.2f/%5.2f' % (dv * 100, aa[0], ddd[0]))
    print('  %-5s %s' % (k, '  '.join(row)))
print()
print('§41b 全部完成')
'''
io.open('data/stock/ens9_climb41b.py', 'w', encoding='utf-8', newline='\n').write(HDR + BODY)
print('built')
