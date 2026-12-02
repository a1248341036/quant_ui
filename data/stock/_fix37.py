import io
p = "data/stock/ens9_scan300k.py"
s = io.open(p, encoding="utf-8").read()

old_start = s.index("def batch_eval(WM, Wm):")
old_end = s.index("ANCS = {k: build(anchors(k))")
new = '''SEG = None


def seg_index(anc):
    """返回 (segid_per_day, starts, ends)"""
    starts, ends = [], []
    st = 0
    for t in range(1, len(idx)):
        if anc[t]:
            starts.append(st)
            ends.append(t - 1)
            st = t
    starts.append(st)
    ends.append(len(idx) - 1)
    segid = np.zeros(len(idx), int)
    for s, (a, b) in enumerate(zip(starts, ends)):
        segid[a:b + 1] = s
    return segid, np.array(starts), np.array(ends)


def batch_eval(WM, Wm, SEGI):
    """段内漂移净值：nv_t = 已完成段累乘 × (1 + WM_t·w) × (1+C)^k_t"""
    segid, starts, ends = SEGI
    S = WM @ Wm                                   # (T, M) 段内累计收益
    M = Wm.shape[1]
    E = S[ends]                                   # (nseg, M) 每段末累计
    CL = np.vstack([np.zeros((1, M)), np.cumsum(np.log1p(E), axis=0)])  # CL[s]=前 s 段累乘对数
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    lnv = CL[segid] + np.log1p(S) + k[:, None] * np.log1p(C)[None, :]
    nv = np.exp(lnv)
    T_ = nv.shape[0]
    ann = (nv[-1] ** (TD / T_) - 1) * 100
    run = np.maximum.accumulate(nv, axis=0)
    dd = (nv / run - 1).min(axis=0) * 100
    yrs = np.zeros((len(YU), M))
    for i, (p0, p1) in enumerate(YEND):
        base = nv[p0] if p0 >= 0 else 1.0
        yrs[i] = (nv[p1] / base - 1) * 100
    wy = yrs[FULL].min(axis=0)
    a1 = (nv[N1 - 1] ** (TD / N1) - 1) * 100
    a2 = ((nv[-1] / nv[N1 - 1]) ** (TD / (T_ - N1)) - 1) * 100
    return ann, dd, wy, np.abs(a1 - a2), yrs, nv


'''
s = s[:old_start] + new + s[old_end:]
s = s.replace("ANCS = {k: build(anchors(k)) for k in ['D1', 'D18']}",
              "ANCS = {k: build(anchors(k)) for k in ['D1', 'D18']}\nSEGI = {k: seg_index(anchors(k)) for k in ['D1', 'D18']}")
s = s.replace("ann, dd, wy, hf, yrs, nv = batch_eval(WM, Wm)", "ann, dd, wy, hf, yrs, nv = batch_eval(WM, Wm, SEGI[kd])")
s = s.replace("a1, d1, y1, h1, yy1, _ = batch_eval(WM1, Wm[:, [o[0]]])", "a1, d1, y1, h1, yy1, _ = batch_eval(WM1, Wm[:, [o[0]]], SEGI['D1'])")
s = s.replace("30 万点盲扫", "20 万点盲扫").replace("_scan300k_", "_scan200k_")
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
