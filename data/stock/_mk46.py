# -*- coding: utf-8 -*-
"""生成 ens9_cb46.py：11 腿（含 cb）带正确投影的爬山，起点 = A 档"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]
HDR = HDR.replace("LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']",
                  "LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz', 'cb']")
HDR = HDR.replace("'sb': 'sh511360', 'gz': 'sh511020'}",
                  "'sb': 'sh511360', 'gz': 'sh511020', 'cb': 'sh511380'}")
HDR = HDR.replace("DISC = {'nq': 0.06,", "DISC = {'cb': 0.06, 'nq': 0.06,")

BODY = r"""

# ---------- 46 11 腿（含 cb 511380）正确投影爬山：cb 能否改进 A 档 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
CAPEQ, CAPO, DDLIM = 0.415, 0.40, -20.0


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
    W = W / W.sum(0, keepdims=True)
    assert (W[EQJ] <= CAPEQ + 1e-9).all() and all((W[j] <= CAPO + 1e-9).all() for j in OTHJ)
    return W


WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))
KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(kd, build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]


def sc(Wm):
    a, d, y, h, yy, nv = batch_eval(WM18, Wm, SG18)
    return a, d, y, h, (d >= DDLIM) & (y > 0.0)


s0 = np.zeros((N2, 1))
for k, v in {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
             "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}.items():
    s0[I[k], 0] = v
s0[N_CASH, 0] = 1.0 - s0[:N, 0].sum()
cur = project(s0)
a0, d0, y0, h0, ok0 = sc(cur)
print("### 46.1 起点 A 档（11 腿口径，cb=0）: %.2f%% / %.2f%% / %+.2f / %.2f ok=%s" % (
    a0[0], d0[0], y0[0], h0[0], bool(ok0[0])))
rng = np.random.default_rng(20261207)
SIG = 0.06
best = (a0[0], cur[:, 0].copy())
for it in range(240):
    C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
    a, d, y, h, ok = sc(C)
    if ok.any():
        j = int(np.argmax(np.where(ok, a, -9e9)))
        if a[j] > a0[0] + 1e-9:
            cur = C[:, [j]]
            a0, d0, y0, h0 = a[[j]], d[[j]], y[[j]], h[[j]]
            best = (a0[0], cur[:, 0].copy())
    if it in (100, 170):
        SIG *= 0.5

w = best[1]
print("### 46.2 11 腿爬山收敛 D18: %.2f%% / %.2f%% / %+.2f / %.2f" % (a0[0], d0[0], y0[0], h0[0]))
print("  " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
print()
print("### 46.3 23 锚点复核")
As, Ds, Ys, Hs = [], [], [], []
for kd, WMk, Sgk in ANCV:
    a2, d2, y2, h2, yy2, nv2 = batch_eval(WMk, w[:, None], Sgk)
    As.append(a2[0]); Ds.append(d2[0]); Ys.append(y2[0]); Hs.append(h2[0])
As, Ds, Ys, Hs = map(np.array, (As, Ds, Ys, Hs))
print("  年化 min %.2f / 中位 %.2f / max %.2f ; DD 最差 %.2f 中位 %.2f ; 破20 %d/%d ; 最差年 min %+.2f ; 年化差中位 %.2f" % (
    As.min(), np.median(As), As.max(), Ds.min(), np.median(Ds), int((Ds < -20).sum()), len(Ds), Ys.min(), np.median(Hs)))
print()
print("### 46.4 删 cb 腿后（同权重复核）")
w2 = project(project(w)[:, None] * np.where([k == "cb" for k in LEGS] + [True], 0.0, 1.0)[:, None])
w2 = w.copy(); w2[I["cb"]] = 0.0; w2 = w2 / w2.sum()
a3, d3, y3, h3, yy3, nv3 = batch_eval(WM18, w2[:, None], SG18)
print("  cb=0 归一: %.2f%% / %.2f%% / %+.2f / %.2f" % (a3[0], d3[0], y3[0], h3[0]))
print("46 done")
"""
io.open("data/stock/ens9_cb46.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
