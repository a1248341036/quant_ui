# -*- coding: utf-8 -*-
"""生成 ens9_roll50.py：D/E/A 三档的滚动窗口稳定性（判据 #5 的加强版）"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 50 三档的滚动窗口稳定性 ----------
N_CASH = N2 - 1
WM18 = build(anchors("D18")); SG18 = seg_index(anchors("D18"))
KD = {"eq": .4374, "dlv": .2831, "cmd": .0963, "gold": .0494, "nq": .0392,
      "bond": .0204, "soy": .0190, "gz": .0164, "b5": .0140, "sb": .0071}
KE = {"eq": .4341, "cmd": .1106, "dlv": .2550, "nq": .0524, "bond": .0306,
      "gold": .0282, "soy": .0246, "b5": .0213, "gz": .0097, "sb": .0080}
KA = {"eq": .4150, "dlv": .3275, "cmd": .1216, "gold": .0266, "nq": .0253,
      "b5": .0163, "soy": .0213, "bond": .0208, "gz": .0079, "sb": .0012}
KL = {"eq": .4000, "dlv": .3789, "cmd": .1242, "gold": .0262, "soy": .0195,
      "bond": .0184, "nq": .0178, "b5": .0101}


def mk(d):
    w = np.zeros((N2, 1))
    for k, v in d.items():
        w[I[k], 0] = v
    w[N_CASH, 0] = 1.0 - w[:N, 0].sum()
    return w


NAMES = [("D 档 24.84", mk(KD)), ("E 档 24.66", mk(KE)),
         ("A 档 23.97", mk(KA)), ("lc40 23.39", mk(KL))]


def nav_of(w):
    a, d, y, h, yy, nv = batch_eval(WM18, w, SG18)
    return np.asarray(nv).ravel(), a[0], d[0]


print("### 50.1 全样本 + 滚动窗口年化（24M / 36M，窗口内年化）")
print("  滚动窗口只在完整月边界切，窗口年化 = (末值/初值)^(252/天数)-1")
for nm, w in NAMES:
    nv, a0, d0 = nav_of(w)
    cum = nv + 1.0
    row = [nm, a0, d0]
    for WL in (24, 36):
        res = []
        for i in range(len(idx) - WL):
            if not (idx[i].is_month_start or i == 0):
                continue
            j = i + WL
            if j >= len(idx):
                break
            r = (cum[j] / cum[i]) ** (252.0 / WL) - 1.0
            res.append(r * 100)
        res = np.array(res)
        row += [len(res), res.min(), np.median(res), res.max(),
                (res >= 20).mean() * 100, (res <= 0).mean() * 100]
    print("  %-12s 全样本 %6.2f%% / %7.2f%%" % (row[0], row[1], row[2]))
    for k, WL in enumerate((24, 36)):
        o = 3 + k * 6
        print("     %dM 窗口 n=%3d  min %6.2f%%  中位 %6.2f%%  max %6.2f%%  >=20%% 占比 %5.1f%%  <=0 占比 %4.1f%%" % (
            WL, row[o], row[o + 1], row[o + 2], row[o + 3], row[o + 4], row[o + 5]))
print()
print("### 50.2 逐年（完整年）三档对照")
yrs = []
for i in range(len(YU)):
    if NDAY[i] >= 60:
        yrs.append(i)
print("  %-12s %s" % ("档位", "  ".join("%d" % YU[i] for i in yrs)))
for nm, w in NAMES:
    a, d, y, h, yy, nv = batch_eval(WM18, w, SG18)
    nv = np.asarray(nv).ravel()
    cum = nv + 1.0
    vals = []
    for i in yrs:
        mm = np.flatnonzero(YM[i])
        base = cum[mm[0] - 1] if mm[0] > 0 else 1.0
        vals.append((cum[mm[-1]] / base - 1.0) * 100)
    print("  %-12s %s  | 最差 %+.2f%%  正年 %d/%d" % (
        nm, "  ".join("%+6.1f" % v for v in vals), min(vals),
        sum(1 for v in vals if v > 0), len(vals)))
print()
print("50 done")
"""
io.open("data/stock/ens9_roll50.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
