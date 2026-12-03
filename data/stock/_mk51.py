# -*- coding: utf-8 -*-
"""生成 ens9_roll51.py：用 batch_eval 的逐年数组做不重叠跨年窗口（权威口径）"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

BODY = r"""

# ---------- 51 逐年数组驱动的跨年窗口（权威口径，不做日度净值切窗） ----------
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


NAMES = [("D 档", mk(KD)), ("E 档", mk(KE)), ("A 档", mk(KA)), ("lc40", mk(KL))]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 200]
print("### 51.0 完整年 = ", [int(YU[i]) for i in FULL], " (NDAY>=200)")
print()
res = {}
print("### 51.1 逐年（batch_eval 权威数组，与净值乘积严格一致）")
print("  %-8s %s   | 最差  正年  复合年化" % ("档位", "  ".join("%7d" % YU[i] for i in FULL)))
for nm, w in NAMES:
    a, d, y, h, yy, nv = batch_eval(WM18, w, SG18)
    yy = np.asarray(yy).ravel()
    v = [yy[i] for i in FULL]
    cum = np.prod([1.0 + x / 100.0 for x in v])
    yrs = sum(NDAY[i] for i in FULL) / 242.0
    res[nm] = (yy, v, cum, yrs, a[0], d[0], h[0])
    print("  %-8s %s   | %+6.2f%% %d/%d  %6.2f%%(年数%.2f)" % (
        nm, "  ".join("%+6.2f" % x for x in v), min(v),
        sum(1 for x in v if x > 0), len(v), (cum ** (1 / yrs) - 1) * 100, yrs))
print()
print("### 51.2 不重叠跨年窗口年化（这是'是不是靠一两年撑起来的'的直接答案）")
for WL in (2, 3):
    print("  --- %d 年窗口 ---" % WL)
    for nm, w in NAMES:
        yy, v, *_ = res[nm]
        outs = []
        for s in range(0, len(v) - WL + 1):
            c = np.prod([1.0 + x / 100.0 for x in v[s:s + WL]])
            outs.append((c ** (1.0 / WL) - 1) * 100)
        outs = np.array(outs)
        print("    %-8s n=%d  min %.2f%%  中位 %.2f%%  max %.2f%%  全 >=20%%: %s" % (
            nm, len(outs), outs.min(), np.median(outs), outs.max(),
            "是" if (outs >= 20).all() else "否"))
print()
print("### 51.3 剔除最好一年后的复合年化（压力测试）")
for nm, w in NAMES:
    yy, v, cum, yrs, a0, d0, h0 = res[nm]
    k = int(np.argmax(v))
    rest = np.prod([1.0 + x / 100.0 for j, x in enumerate(v) if j != k])
    print("  %-8s 全期 %.2f%%  ->  剔除 %d 年(%+.2f%%)后 %.2f%%（剩余 %.2f 年）" % (
        nm, a0, YU[FULL[k]], v[k], (rest ** (1 / (yrs - 1)) - 1) * 100, yrs - 1))
print()
print("51 done")
"""
io.open("data/stock/ens9_roll51.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built")
