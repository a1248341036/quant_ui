# -*- coding: utf-8 -*-
import io
p = "data/stock/_mk47.py"
t = io.open(p, encoding="utf-8").read()
t = t.replace('    """返回 (中位年化, 全部锚点最小年化, 全部锚点最差DD, 全部锚点最小最差完整年, 合规)"""\n', '')
t = t.replace('    """返回 (中位年化, D18 四指标, 合规)"""\n', '')
t = t.replace('print("  23 锚点: 中位年化 %.2f%% / 最小年化 %.2f%% / DD最差 %.2f%% / 最差完整年min %+.2f%%" % m0[0], )\n', '')
io.open(p, "w", encoding="utf-8", newline="\n").write(t)
print("cleaned")
