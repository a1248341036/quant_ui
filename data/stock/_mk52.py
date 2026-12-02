# -*- coding: utf-8 -*-
"""生成 ens9_rob52.py：6 万个随机点在 23 锚点稳健目标上的盲扫（独立确认 D 档）"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 52 稳健目标盲扫：6 万随机点 x 23 锚点 ----------
N_CASH = N2 - 1
EQJ = I["eq"]
OTHJ = [I[k] for k in LEGS if k != "eq"]
KINDS = ["D1"] + ["D%d" % i for i in range(2, 23)] + ["DL"]
ANCV = [(build(anchors(kd)), seg_index(anchors(kd))) for kd in KINDS]
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))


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


KD = {"eq": .4374, "dlv": .2831, "cmd": .0963, "gold": .0494, "nq": .0392,
      "bond": .0204, "soy": .0190, "gz": .0164, "b5": .0140, "sb": .0071}
wD = np.zeros((N2, 1))
for k, v in KD.items():
    wD[I[k], 0] = v
wD[N_CASH, 0] = 1.0 - wD[:N, 0].sum()

N_RAND = 60000
rng = np.random.default_rng(20261210)
BATCH = 2000
best = []
n_ok = 0
sums_med = []
for st in range(0, N_RAND, BATCH):
    n = min(BATCH, N_RAND - st)
    C = project(rng.dirichlet(np.full(N2, 0.55), size=n).T)
    As, Ds, Ys = [], [], []
    for WMk, Sgk in ANCV:
        a, d, y, h, yy, nv = batch_eval(WMk, C, Sgk)
        As.append(a); Ds.append(d); Ys.append(y)
    As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
    med = np.median(As, 0); ddm = Ds.min(0); ym = Ys.min(0)
    ok = (ddm >= -20.0) & (ym > 0.0)
    n_ok += int(ok.sum())
    if ok.any():
        sums_med.append(med[ok])
        idx = np.argsort(-np.where(ok, med, -9e9))[:5]
        for j in idx:
            if ok[j]:
                best.append((med[j], As[:, j].min(), ddm[j], ym[j], C[:, j].copy()))
    if (st // BATCH) % 5 == 0:
        print("  进度 %5d/%d  可行累计 %5d  当前最好 %.2f" % (
            st + n, N_RAND, n_ok, max([b[0] for b in best]) if best else -99), flush=True)

best.sort(key=lambda r: -r[0])
alls = np.concatenate(sums_med) if sums_med else np.array([0.0])
print()
print("### 52.1 盲扫统计（目标 = 23 锚点中位年化，约束 = 每锚点 DD>=-20 且最差年>0）")
print("  随机点 %d ；可行 %d = %.1f%%" % (N_RAND, n_ok, n_ok * 100.0 / N_RAND))
print("  可行解中位年化分布: 中位 %.2f%%  90分位 %.2f%%  max %.2f%%" % (
    np.median(alls), np.percentile(alls, 90), alls.max()))
print()
print("### 52.2 盲扫 top5")
for i, (m, mn, d, y, w) in enumerate(best[:5]):
    print("  #%d 中位 %.2f%% / 最小 %.2f%% / DD %.2f%% / 年min %+.2f%%" % (i + 1, m, mn, d, y))
    print("     " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
print()
print("### 52.3 对照 D 档（爬山解）")
As, Ds, Ys = [], [], []
for WMk, Sgk in ANCV:
    a, d, y, h, yy, nv = batch_eval(WMk, wD, Sgk)
    As.append(a); Ds.append(d); Ys.append(y)
As = np.vstack(As); Ds = np.vstack(Ds); Ys = np.vstack(Ys)
medD = np.median(As, 0)[0]; ddD = Ds.min(0)[0]; ymD = Ys.min(0)[0]
print("  D 档: 中位 %.2f%% / 最小 %.2f%% / DD %.2f%% / 年min %+.2f%%" % (
    medD, As[:, 0].min(), ddD, ymD))
print("  盲扫最好 %.2f%% ；**盲扫是否超过 D 档: %s**（差 %+.2fpp）" % (
    best[0][0] if best else -99, "是" if (best and best[0][0] > medD) else "否",
    (best[0][0] - medD) if best else -99))
print()
print("52 done")
"""
io.open("data/stock/ens9_rob52.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
