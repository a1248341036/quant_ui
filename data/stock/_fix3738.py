import io, re
p = "data/stock/ens9_scan300k.py"
s = io.open(p, encoding="utf-8").read()
old = """    segid, starts, ends = SEGI
    S = WM @ Wm                                   # (T, M) 段内累计收益
    M = Wm.shape[1]
    E = S[ends]                                   # (nseg, M) 每段末累计
    CL = np.vstack([np.zeros((1, M)), np.cumsum(np.log1p(E), axis=0)])  # CL[s]=前 s 段累乘对数
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    lnv = CL[segid] + np.log1p(S) + k[:, None] * np.log1p(C)[None, :]"""
new = """    segid, starts, ends = SEGI
    S = WM @ Wm                                   # (T, M) 段内累计收益
    M = Wm.shape[1]
    LEN = (ends - starts + 1).astype(float)
    eq = np.clip(Wm[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + Wm.T @ SH2          # 每日收入
    lC = np.log1p(C)
    E = S[ends]                                     # (nseg, M) 每段末累计
    # CL[s] = 前 s 段的（交易 + 收入）累乘对数，收入按段长逐日复利
    CL = np.vstack([np.zeros((1, M)),
                    np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    lnv = CL[segid] + np.log1p(S) + k[:, None] * lC[None, :]"""
assert old in s
s = s.replace(old, new)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("scan patched")

p2 = "data/stock/ens9_frontier_sens38.py"
s2 = io.open(p2, encoding="utf-8").read()
m = s2.index("def batch_eval(WM, Wm, SEGI):")
n = s2.index("SEGI0 = seg_index(anchors('D18'))")
s2 = s2[:m] + s[s.index("def batch_eval(WM, Wm, SEGI):"):s.index("ANCS = {k: build(anchors(k))")] + s2[n:]
old2 = """    E = S[ends]
    CL = np.vstack([np.zeros((1, M)), np.cumsum(np.log1p(E), axis=0)])
    eq = np.clip(w[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + w.T @ SH2 - hair * eq
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    nv = np.exp(CL[segid] + np.log1p(S) + k[:, None] * np.log1p(C)[None, :])"""
new2 = """    LEN = (ends - starts + 1).astype(float)
    E = S[ends]
    eq = np.clip(w[I['eq']], 0.0, 1.0)
    C = np.interp(eq, KS, KV) + w.T @ SH2 - hair * eq / TD
    lC = np.log1p(C)
    CL = np.vstack([np.zeros((1, M)),
                    np.cumsum(np.log1p(E) + LEN[:, None] * lC[None, :], axis=0)])
    k = (np.arange(len(idx)) - starts[segid] + 1).astype(float)
    nv = np.exp(CL[segid] + np.log1p(S) + k[:, None] * lC[None, :])"""
assert old2 in s2, "hair block not found"
s2 = s2.replace(old2, new2)
io.open(p2, "w", encoding="utf-8", newline="\n").write(s2)
print("sens patched")
