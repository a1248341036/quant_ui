import io
p = "data/stock/ens9_frontier_sens38.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace("eqw = float(w0[I['eq']])", "eqw = float(w0[I['eq'], 0])")
s = s.replace("C = float(np.interp(eqw, KS, KV) + w0.T @ SH2)", "C = float((np.interp(eqw, KS, KV) + w0.T @ SH2)[0])")
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
