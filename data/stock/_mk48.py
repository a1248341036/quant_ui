# -*- coding: utf-8 -*-
"""生成 ens9_robust48.py：多锚点目标 + 最差年硬约束，找四指标全面支配 A 档的解"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 48 多锚点目标 + 最差完整年下限硬约束 ----------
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


def d18(Wm):
    return batch_eval(WM18, Wm, SG18)


SEEDS = {}
SEEDS["A 档"] = {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
               "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}
SEEDS["D 档(上轮)"] = {"eq": .4370, "dlv": .2858, "cmd": .0971, "gold": .0498, "nq": .0357,
                  "soy": .0191, "bond": .0204, "gz": .0164, "b5": .0139, "sb": .0071}

for YFLOOR in (5.0, 6.0):
    print()
    print("=" * 78)
    print("### 48 约束：23 锚点 DD >= -20 且 最差完整年 min >= %+.1f%%" % YFLOOR)
    bestall = None
    for nm, d in SEEDS.items():
        s0 = np.zeros((N2, 1))
        for k, v in d.items():
            s0[I[k], 0] = v
        s0[N_CASH, 0] = 1.0 - s0[:N, 0].sum()
        cur = project(s0)
        m0, mi0, dd0, y0 = robust(cur)
        okb = (dd0 >= -20.0) & (y0 >= YFLOOR)
        print("  起点 %-12s 中位 %.2f 最小 %.2f DD %.2f 年min %+.2f 合规 %s" % (
            nm, m0[0], mi0[0], dd0[0], y0[0], bool(okb[0])))
        if not okb[0]:
            print("    -> 起点不满足硬约束，跳过")
            continue
        rng = np.random.default_rng(20261209 + int(YFLOOR * 10))
        SIG = 0.06
        cur_best = m0[0]
        for it in range(140):
            C = project(np.repeat(cur, 200, axis=1) * (1 - SIG) + rng.dirichlet(np.full(N2, 0.6), size=200).T * SIG)
            smed, smin, sdd, sy = robust(C)
            ok = (sdd >= -20.0) & (sy >= YFLOOR)
            if ok.any():
                j = int(np.argmax(np.where(ok, smed, -9e9)))
                if smed[j] > cur_best + 1e-9:
                    cur = C[:, [j]]
                    cur_best = smed[j]
            if it in (50, 95):
                SIG *= 0.5
        smed, smin, sdd, sy = robust(cur)
        a18, d18v, y18, h18, yy18, nv18 = d18(cur)
        w = cur[:, 0]
        print("  收敛: 23锚点 中位 %.2f%% 最小 %.2f%% DD %.2f%% 年min %+.2f%% | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
            smed[0], smin[0], sdd[0], sy[0], a18[0], d18v[0], y18[0], h18[0]))
        print("    " + " ".join("%s%.4f" % (k, w[I[k]]) for k in LEGS) + " cash%.4f" % w[N_CASH])
        if bestall is None or smed[0] > bestall[0]:
            bestall = (smed[0], smin[0], sdd[0], sy[0], a18[0], d18v[0], y18[0], h18[0], w.copy())
    if bestall:
        print("  >>> 本约束最优: 中位 %.2f%% / 最小 %.2f%% / DD %.2f%% / 年min %+.2f%% | D18 %.2f%%/%.2f%%/%+.2f/%.2f" % (
            bestall[0], bestall[1], bestall[2], bestall[3], bestall[4], bestall[5], bestall[6], bestall[7]))
print()
print("48 done")
"""
io.open("data/stock/ens9_robust48.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
