import io
p = "data/stock/ens9_compose36.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace("for k in ['eq'] + EXE:", "for k in EXE:")
s = s.replace("print('  现金  %8.0f 元 (%.1f%%)' % (w0[N2 - 1] * CAP, w0[N2 - 1] * 100))",
              "cash = max(0.0, CAP - tot)\nprint('  现金  %8.0f 元 (%.1f%%)' % (cash, cash / CAP * 100))")
s = s.replace("print('  已下单 %.0f 元  建仓率 %.1f%%' % (tot, tot / CAP * 100))",
              "print('  已下单 %.0f 元  建仓率 %.1f%%' % (tot, tot / CAP * 100))")
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
