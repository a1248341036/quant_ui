# -*- coding: utf-8 -*-
"""生成 ens9_cb45.py：11 腿（含 511380 转债ETF）20 万点盲扫"""
import io

t = io.open("data/stock/ens9_scan300k.py", encoding="utf-8").read()
HDR = t[:t.index("ANCS = {k: build(anchors(k))")]

old_legs = "LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz']"
new_legs = ("LEGS = ['eq', 'cmd', 'gold', 'b5', 'nq', 'dlv', 'soy', 'bond', 'sb', 'gz', 'cb']")
assert old_legs in HDR
HDR = HDR.replace(old_legs, new_legs)

old_c = "'sb': 'sh511360', 'gz': 'sh511020'}"
new_c = "'sb': 'sh511360', 'gz': 'sh511020', 'cb': 'sh511380'}"
assert old_c in HDR
HDR = HDR.replace(old_c, new_c)

old_d = "DISC = {'nq': 0.06,"
new_d = "DISC = {'cb': 0.06, 'nq': 0.06,"
assert old_d in HDR
HDR = HDR.replace(old_d, new_d)

BODY = r"""

# ---------- 45 第 11 腿 cb（511380 转债ETF）：11 腿 20 万点盲扫 ----------
print("LEGS=", LEGS, " N=", N)
ANCS = {k: build(anchors(k)) for k in ("D18", "D1", "DL")}
SGI = {k: seg_index(anchors(k)) for k in ANCS}
rng = np.random.default_rng(20261206)
M = 200000
EQJ = I["eq"]
REQ = np.random.default_rng(77001).random(M)
WS = rng.dirichlet(np.full(N2, 0.45), size=M).T
WS[:N, :] = WS[:N, :] * 0.0 + WS[:N, :]
# 直接构造：先定 eq 比例，其余按同分布填
WS = rng.dirichlet(np.full(N2, 0.45), size=M).T
eqfrac = rng.uniform(0.02, 0.50, M)
rest = WS[:N, :].sum(0)
WS[:N, :] = WS[:N, :] / np.maximum(rest, 1e-9)[None, :] * (1.0 - eqfrac)[None, :]
WS[EQJ, :] = eqfrac
WS = np.minimum(WS, 0.40)
WS[EQJ, :] = np.minimum(WS[EQJ, :], 0.50)
WS[N2 - 1, :] = 0.0
WS = WS / WS.sum(0, keepdims=True)

print("### 45.1 11 腿 / eq<=0.50 / 单腿<=0.40 / DD>=-20 / 最差完整年>0   (D18)")
a, d, y, h, yy, ok = batch_eval(ANCS["D18"], WS, SGI["D18"])
print("  可行 %d / %d = %.2f%%" % (ok.sum(), M, 100.0 * ok.sum() / M))
if ok.any():
    av = a[ok]
    print("  上包络 %.2f%%   中位 %.2f%%   跨度 %.2fpp" % (av.max(), np.median(av), av.max() - av.min()))
    j = int(np.flatnonzero(ok)[int(np.argmax(av))])
    w = WS[:, j:j + 1]
    print("  上包络解 %.2f%% / %.2f%% / %+.2f / %.2f" % (a[j], d[j], y[j], h[j]))
    print("    " + " ".join("%s%.4f" % (k, WS[I[k], j]) for k in LEGS) + " cash%.4f" % WS[N2 - 1, j])
    for kd in ("D1", "DL"):
        a2, d2, y2, h2, yy2, ok2 = batch_eval(ANCS[kd], w, SGI[kd])
        print("    %s: %.2f%% / %.2f%% / %+.2f" % (kd, a2[0], d2[0], y2[0]))
print()
print("### 45.2 11 腿 / eq<=0.415 / 单腿<=0.40 / DD>=-20")
m2 = (WS[EQJ] <= 0.415) & ok
print("  可行 %d / %d ; 上包络 %.2f%% 中位 %.2f%%" % (
    m2.sum(), M, a[m2].max() if m2.any() else float('nan'),
    np.median(a[m2]) if m2.any() else float('nan')))
if m2.any():
    j2 = int(np.flatnonzero(m2)[int(np.argmax(a[m2]))])
    print("  解 %.2f%% / %.2f%% / %+.2f / %.2f  %s cash%.4f" % (
        a[j2], d[j2], y[j2], h[j2],
        " ".join("%s%.3f" % (k, WS[I[k], j2]) for k in LEGS if WS[I[k], j2] > 0.01),
        WS[N2 - 1, j2]))
    w2 = WS[:, j2:j2 + 1]
    for kd in ("D1", "DL"):
        a2, d2, y2, h2, yy2, ok2 = batch_eval(ANCS[kd], w2, SGI[kd])
        print("    %s: %.2f%% / %.2f%% / %+.2f" % (kd, a2[0], d2[0], y2[0]))
print()
print("### 45.3 对照（10 腿同域历史）: eq<=0.50 = 26.21 / eq<=0.45 = 25.43 / eq<=0.40 = 23.06")
print("45 done")
"""
io.open("data/stock/ens9_cb45.py", "w", encoding="utf-8", newline="\n").write(HDR + BODY)
print("built ok, LEGS check:", "cb" in HDR)
