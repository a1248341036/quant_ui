# -*- coding: utf-8 -*-
"""生成 ens9_robust49.py：从 D 档继续精修 300 轮 × 3 seed"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 49 D 档精修：3 seed x 300 轮，目标 = 23 锚点中位年化 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]


def project(W, capeq=0.50, capo=0.40):
    W = np.array(W, float)
    if W.ndim == 1:
        W = W[:, None]
    W = np.maximum(W, 0.0)
    for _ in range(60):
        W[EQJ] = np.minimum(W[EQJ], capeq)
        for j in OTHJ:
            W[j] = np.minimum(W[j], capo)
        s = W.sum(0)
        room = np.zeros_like(W)
        room[EQJ] = capeq - W[EQJ]
        for j in OTHJ:
            room[j] = capo - W[j]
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
    return np.median(As, 0), As.min(0), Ds.min(0), Ys.min(0)


WD = {"eq": .4370, "dlv": .2858, "cmd": .0971, "gold": .0498, "nq": .0357,
      "soy": .0191, "bond": .0204, "gz": .0164, "b5": .0139, "sb": .0071}
sD = np.zeros((N2, 1))
for k, v in WD.items():
    sD[I[k], 0] = v
sD[N_CASH, 0] = 1.0 - sD[:N, 0].sum()
curD = project(sD)
mD, miD, ddD, yD = robust(curD)
print("### 49.1 D 档起点: 中位 %.2f / 最小 %.2f / DD %.2f / 年min %+.2f" % (mD[0], miD[0], ddD[0], yD[0]))
best = (mD[0], curD[:, 0].copy(), (mD[0], miD[0], ddD[0], yD[0]))
for sd in range(3):
    cur = curD.copy()
    rng = np.random.default_rng(9100 + sd)
    SIG = 0.045
    cb = mD[0]
    for it in range(300):
        C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.7), size=200).T * SIG)
        smed, smin, sdd, sy = robust(C)
        ok = (sdd >= -20.0) & (sy > 0.0)
        if ok.any():
            j = int(np.argmax(np.where(ok, smed, -9e9)))
            if smed[j] > cb + 1e-9:
                cur = C[:, [j]]
                cb = smed[j]
        if it in (80, 150, 220):
            SIG *= 0.6
    smed, smin, sdd, sy = robust(cur)
    a18, d18v, y18, h18, yy18, nv18 = d18v2 = batch_eval(WM18, cur, SG18)
    print("  seed%d: 中位 %.2f / 最小 %.2f / DD %.2f / 年min %+.2f | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
        sd, smed[0], smin[0], sdd[0], sy[0], a18[0], d18v[0], y18[0], h18[0]))
    if smed[0] > best[0]:
        best = (smed[0], cur[:, 0].copy(), (smed[0], smin[0], sdd[0], sy[0], a18[0], d18v[0], y18[0], h18[0]))
print()
w = best[1]
v = best[2]
print("### 49.2 最终最优")
print("  " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
print("  23 锚点: 中位 %.2f%% / 最小 %.2f%% / DD最差 %.2f%% / 最差完整年min %+.2f%%" % (v[0], v[1], v[2], v[3]))
print("  D18    : %.2f%% / %.2f%% / %+.2f%% / 年化差 %.2f" % (v[4], v[5], v[6], v[7]))
print()
print("### 49.3 逐锚点明细")
for kd, (WMk, Sgk) in zip(KINDS, ANCV):
    a, d, y, h, yy, nv = batch_eval(WMk, w[:, None], Sgk)
    print("  %-4s %6.2f%% %7.2f%% %+7.2f%% %5.2f" % (kd, a[0], d[0], y[0], h[0]))
print("49 done")
"""
io.open("data/stock/ens9_robust49.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
