import io
p = "data/stock/ens9_scan300k.py"
s = io.open(p, encoding="utf-8").read()
cut = s.index("ANCS = {k: build(anchors(k))")
head = s[:cut].rstrip() + chr(10)
add = io.open("data/stock/_append38.py", encoding="utf-8-sig").read()
io.open("data/stock/ens9_frontier_sens38.py", "w", encoding="utf-8", newline="\n").write(head + add.rstrip() + chr(10))
print("built")
