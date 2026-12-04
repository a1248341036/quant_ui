"""分析 probe_capital_depth 的输出：真实资金约束下 k 与可成交域超额的关系。

回答第十二节遗留的问题：把掩码口径与持仓深度**成对**计算后，
「提高 k 能把可成交域超额从负转正」是否仍成立？
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KS = ["k5", "k10", "k20", "k50"]


def med(v):
    v = sorted(x for x in v if isinstance(x, (int, float)))
    return st.median(v) if v else float("nan")


def posrate(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return 100.0 * sum(1 for x in v if x > 0) / len(v) if v else float("nan")


def spearman(a, b):
    n = len(a)
    if n < 3:
        return float("nan")
    def rank(xs):
        order = sorted(range(n), key=lambda i: xs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((ra[i] - ma) ** 2 for i in range(n)) ** 0.5
    db = sum((rb[i] - mb) ** 2 for i in range(n)) ** 0.5
    return num / (da * db) if da and db else float("nan")


def auc(vals, labels):
    pairs = sorted(zip(vals, labels))
    n = len(pairs)
    if n == 0:
        return float("nan")
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for t in range(i, j + 1):
            ranks[t] = (i + j) / 2.0 + 1
        i = j + 1
    pos = [ranks[t] for t in range(n) if pairs[t][1] > 0]
    neg = [ranks[t] for t in range(n) if pairs[t][1] <= 0]
    if not pos or not neg:
        return float("nan")
    return (sum(pos) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def main() -> int:
    # 默认读「实验 A：掩码固定 k=20」的产出（可比口径）。
    # 不带 _fixkN 后缀的那个文件是 --fix-mask-k 0 的成对掩码结果，基准池随 k 变化，
    # 与实验 A 不可混用（见 docs 12.10/12.11）。
    import sys as _sys
    name = _sys.argv[1] if len(_sys.argv) > 1 else "_probe_capital_depth_50000_fixk20.json"
    path = ROOT / name
    rows = json.load(open(path, encoding="utf-8"))
    print("文件 =", name)
    print("因子数 =", len(rows))

    usable = [r for r in rows
              if isinstance(r.get("eg_excess_ann"), (int, float))
              and all(isinstance((r["k"].get(k) or {}).get("gross"), (int, float)) for k in KS)]
    print("四档齐全且带 engine_gate 真值 = %d" % len(usable))
    if not usable:
        return 1
    base = 100.0 * sum(1 for r in usable if r["eg_excess_ann"] > 0) / len(usable)
    print("基准命中率（eg_excess_ann > 0）= %.0f%%" % base)

    print("\n【毛超额中位 / 为正比例 / 与 engine_gate 真值的关联】")
    print("%-6s %9s %8s %9s %9s %9s %9s" % ("k", "中位gross", "为正%", "Spearman", "AUC", "覆盖", "价上限"))
    for k in KS:
        g = [(r["k"][k] or {}).get("gross") for r in usable]
        cov = med([(r["k"][k] or {}).get("coverage") for r in usable])
        mp = med([(r["k"][k] or {}).get("max_price") for r in usable])
        y = [1 if r["eg_excess_ann"] > 0 else 0 for r in usable]
        print("%-6s %8.2f%% %7.0f%% %9.3f %9.3f %8.3f %9.0f"
              % (k, 100 * med(g), posrate(g), spearman(g, [r["eg_excess_ann"] for r in usable]),
                 auc(g, y), cov, mp))

    print("\n【k=5 vs k=20 逐因子对比】")
    better = sum(1 for r in usable if (r["k"]["k20"]["gross"] or 0) > (r["k"]["k5"]["gross"] or 0))
    print("  k=20 优于 k=5 的因子数: %d / %d (%.0f%%)" % (better, len(usable), 100.0 * better / len(usable)))
    d = [(r["k"]["k20"]["gross"] or 0) - (r["k"]["k5"]["gross"] or 0) for r in usable]
    print("  差值中位 %+.2fpp, p25 %+.2fpp, p75 %+.2fpp" % (100 * med(d),
          100 * sorted(d)[len(d) // 4], 100 * sorted(d)[3 * len(d) // 4]))
    flips = sum(1 for r in usable
                if (r["k"]["k5"]["gross"] or 0) <= 0 < (r["k"]["k20"]["gross"] or 0))
    unflips = sum(1 for r in usable
                  if (r["k"]["k20"]["gross"] or 0) <= 0 < (r["k"]["k5"]["gross"] or 0))
    print("  由负转正 %d 个 / 由正转负 %d 个" % (flips, unflips))

    print("\n【把「k 档毛超额 > 0」当筛选门：通过数与命中率】")
    print("%-6s %8s %9s %9s" % ("门", "通过数", "命中率", "被拒中真负%"))
    for k in KS:
        pas = [r for r in usable if (r["k"][k]["gross"] or 0) > 0]
        rej = [r for r in usable if (r["k"][k]["gross"] or 0) <= 0]
        hit = 100.0 * sum(1 for r in pas if r["eg_excess_ann"] > 0) / len(pas) if pas else float("nan")
        negr = 100.0 * sum(1 for r in rej if r["eg_excess_ann"] <= 0) / len(rej) if rej else float("nan")
        print("%-6s %8d %8.0f%% %8.0f%%" % (k, len(pas), hit, negr))

    print("\n【逐因子明细（按 eg_excess 升序）】")
    print("%-32s %9s %9s %9s %9s %9s" % ("factor", "eg_ex", "k5", "k10", "k20", "k50"))
    for r in sorted(usable, key=lambda x: x["eg_excess_ann"]):
        print("%-32s %8.2f%% %8.2f%% %8.2f%% %8.2f%% %8.2f%%"
              % (r["factor"][:32], 100 * r["eg_excess_ann"],
                 *[100 * (r["k"][k]["gross"] or 0) for k in KS]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
