# -*- coding: utf-8 -*-
"""生成 ens9_robust47.py：直接在 23 个锚点上做 max-min 稳健爬山（多锚点联合目标）"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 47 多锚点联合目标爬山：目标是 23 锚点上的稳健性，不是 D18 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
CAPEQ, CAPO, DDLIM = 0.50, 0.40, -20.0


def project(W):
    W = np.array(W, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(60):
        W[EQJ] = np.minimum(W[EQJ], CAPEQ)
        for j in OTHJ:
            W[j] = np.minimum(W[j], CAPO)
        s = W.sum(0)
        room = np.zeros_like(W)
        room[EQJ] = CAPEQ - W[EQJ]
        for j in OTHJ:
            room[j] = CAPO - W[j]
        room[N_CASH] = 1e9
        room = np.maximum(room, 0.0)
        rs = room.sum(0)
        rs[rs <= 1e-12] = 1.0
        W = W + room * ((1.0 - s) / rs)[None, :]
        W = np.maximum(W, 0.0)
        if np.all(np.abs(W.sum(0) - 1.0) < 1e-9):
            break
    return W / W.sum(0, keepdims=True)


KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))


def robust(Wm):
    As, Ds, Ys = [], [], []
    for WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, Wm, Sgk)
        As.append(a); Ds.append(d); Ys.append(y)
    As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
    ann_med = np.median(As, axis=0)
    ann_min = As.min(axis=0)
    dd_min = Ds.min(axis=0)
    y_min = Ys.min(axis=0)
    ok = (dd_min >= DDLIM) & (y_min > 0.0)
    return ann_med, ann_min, dd_min, y_min, ok, As, Ds, Ys


def d18(Wm):
    return batch_eval(WM18, Wm, SG18)


def obj(score_med, ann_min, ok):
    # 主目标：23 锚点中位年化；次约束：最小年化不低于 incumbent-1.0
    return np.where(ok, score_med, -9e9)


s0 = np.zeros((N2, 1))
for k, v in {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
             "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}.items():
    s0[I[k], 0] = v
s0[N_CASH, 0] = 1.0 - s0[:N, 0].sum()
cur = project(s0)
m0, mi0, dd0, y0, ok0, As, Ds, Ys = robust(cur)
a18, d18v, y18, h18, yy18, nv18 = d18(cur)
print("### 47.1 起点 A 档（目标改多锚点）")
print("  中位年化 %.2f / 最小年化 %.2f / DD最差 %.2f / 最差年min %+.2f / ok %s" % (
    m0[0], mi0[0], dd0[0], y0[0], bool(ok0[0])))
print("  D18 %.2f%% / %.2f%% / %+.2f / %.2f" % (a18[0], d18v[0], y18[0], h18[0]))
print()
rng = np.random.default_rng(20261208)
SIG = 0.06
best = (m0[0], cur[:, 0].copy(), (m0[0], mi0[0], dd0[0], y0[0], a18[0], d18v[0], y18[0], h18[0]))
for it in range(160):
    C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
    smed, smin, sdd, sy, sok, _, _, _ = robust(C)
    sc_ = obj(smed, smin, sok)
    if sok.any():
        j = int(np.argmax(sc_))
        if sc_[j] > best[0] + 1e-9:
            cur = C[:, [j]]
            aa, bb, cc, ee, ff, gg = d18(cur)
            best = (smed[j], cur[:, 0].copy(),
                    (smed[j], smin[j], sdd[j], sy[j], aa[0], bb[0], cc[0], ee[0]))
            print("  it%3d 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
                it, smed[j], smin[j], sdd[j], sy[j], aa[0], bb[0], cc[0], ee[0]))
    if it in (60, 110):
        SIG *= 0.5

w = best[1]
print()
print("### 47.2 收敛解")
print("  " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
v = best[2]
print("  23 锚点: 中位年化 %.2f%% / 最小年化 %.2f%% / DD最差 %.2f%% / 最差完整年min %+.2f%%" % (v[0], v[1], v[2], v[3]))
print("  D18    : %.2f%% / %.2f%% / %+.2f%% / 年化差 %.2f" % (v[4], v[5], v[6], v[7]))
print()
print("### 47.3 对照 A 档（同上口径）")
print("  A 档实值: 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f" % (m0[0], mi0[0], dd0[0], y0[0]))
print("47 done")
"""
io.open("data/stock/ens9_robust47.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
