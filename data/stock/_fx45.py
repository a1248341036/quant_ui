# -*- coding: utf-8 -*-
import io
p = "data/stock/ens9_cb45.py"
t = io.open(p, encoding="utf-8").read()
t = t.replace(
 'a, d, y, h, yy, ok = batch_eval(ANCS["D18"], WS, SGI["D18"])\nprint("  可行 %d / %d = %.2f%%" % (ok.sum(), M, 100.0 * ok.sum() / M))',
 'a, d, y, h, yy, nv = batch_eval(ANCS["D18"], WS, SGI["D18"])\nok = (d >= -20.0) & (y > 0.0)\nprint("  可行 %d / %d = %.2f%%" % (int(ok.sum()), M, 100.0 * ok.sum() / M))')
t = t.replace("o k =", "ok =")
io.open(p, "w", encoding="utf-8", newline="\n").write(t)
print("patched", "ok = (d >= -20.0)" in t)
