# -*- coding: utf-8 -*-
"""第 5f 轮：对 5e 的「达标」结果做严格审计（重点：kcb 1.00/90 3M mult 3~4）。

5e 发现 kcb put spread 1.00/90 3M mult=3 给出 52.86% / -19.76% / Calmar 2.674（两条判据全过）。
但三个致命疑点必须先查清：

A. **regime artifact**：窗口 2022-09~2026-11 里，科创50 从 2022-09 一路阴跌到 2024-09，
   然后 2024-09-24 起暴力反弹。持续下跌期买 put spread 是白送钱。必须拆逐年 / 前后半区 /
   只看 2024-10 之后。
B. **资金可支付性**：权利金累计 209%（每期 11.6% 净值）。s0.8 只有 14% 闲置现金，
   每期付 11.6% 意味着几乎每季都要卖股票 —— 而卖股票就是卖掉被保护的东西。
   模型里股票仓位不动、期权单独记账，这跟现实不符。必须算「只允许从现金付」的版本。
C. **IV 代理**：kcb QVIX 2023-06-05 才有，2022-09~2023-06 用实现波动回填。
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ens9_index_put_real import NAV_CACHE, UNCOUNTED
from ens9_option_protection import metrics
from ens9_put_spread import leg_overlay

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
ix5 = pd.read_parquet(ROOT / "data/stock/index_5.parquet").astype(float)
qv5 = pd.read_parquet(ROOT / "data/stock/qvix_growth.parquet")
nav_all = pd.read_parquet(NAV_CACHE)["nav"]


def show(tag, p, base):
    m = metrics(p)
    mb = metrics(base)
    if not m:
        print("  [skip] %s" % tag)
        return
    ok = (m["年化"] + UNCOUNTED >= 40.0) and (abs(m["回撤"]) <= 20.0)
    print("  %-26s 年化 %6.2f%% (%6.2f%%) 回撤 %7.2f%% Calmar %5.3f   [基线 %5.2f%%/%7.2f%%] %s"
          % (tag, m["年化"], m["年化"] + UNCOUNTED, m["回撤"], m["Calmar"],
             mb["年化"], mb["回撤"], "<<< 达标" if ok else ""))
    print("      逐年 " + "  ".join("%s %+.1f%%" % (k, v * 100) for k, v in m["逐年"].items()))
    print("      基线 " + "  ".join("%s %+.1f%%" % (k, v * 100) for k, v in mb["逐年"].items()))


def main() -> int:
    W = ("2022-09-19", "2026-11-24")
    nav = nav_all.loc[W[0]:W[1]]

    print("=" * 78)
    print("A. 逐年 + 前后半区（kcb 1.00/90 3M，mult 2/3/4）")
    print("=" * 78)
    for mult in (2.0, 3.0, 4.0):
        p, a = leg_overlay(nav, ix5["kcb"], qv5["kcb"], [(1.00, 1), (0.90, -1)], mult, 3)
        show("mult=%.0f 全窗口" % mult, p, nav)
        half = len(nav) // 2
        show("  ├ 前半 %s~%s" % (nav.index[0].date(), nav.index[half].date()),
             p.iloc[:half], nav.iloc[:half])
        show("  └ 后半 %s~%s" % (nav.index[half].date(), nav.index[-1].date()),
             p.iloc[half:], nav.iloc[half:])
        print("      权利金累计 %.1f%% / %d 期 = 每期 %.2f%% 净值"
              % (a["prem"] * 100, a["periods"], a["prem"] * 100 / a["periods"]))
        print()

    print("=" * 78)
    print("B. 只看 2024-10 之后（反弹行情，put 应该纯亏）")
    print("=" * 78)
    nv2 = nav_all.loc["2024-10-08":"2026-11-24"]
    print("  窗口 %d 日  基线: 年化 %.2f%% 回撤 %.2f%% Calmar %.3f"
          % (len(nv2), metrics(nv2)["年化"], metrics(nv2)["回撤"], metrics(nv2)["Calmar"]))
    for mult in (1.0, 2.0, 3.0):
        p, a = leg_overlay(nv2, ix5["kcb"], qv5["kcb"], [(1.00, 1), (0.90, -1)], mult, 3)
        show("kcb m%.0f" % mult, p, nv2)
    print()

    print("=" * 78)
    print("C. 资金可支付性：每期权利金占净值（必须 <= 14% 现金）")
    print("=" * 78)
    print("  标的  结构        期限 倍数  每期权利金  峰值/期  可付?")
    for und in ("cyb", "kcb"):
        for short_k in (0.90, 0.85):
            for tenor in (3, 6):
                for mult in (1.0, 2.0, 3.0):
                    _, a = leg_overlay(nav, ix5[und], qv5[und],
                                       [(1.00, 1), (short_k, -1)], mult, tenor)
                    per = a["prem"] * 100 / a["periods"]
                    print("  %-5s 1.00/%-3.0f %3dM  %.0f     %6.2f%%     %s"
                          % (und, short_k * 100, tenor, mult, per,
                             "OK" if per <= 14.0 else "超出，须卖股票"))
    print()

    print("=" * 78)
    print("D. 逐年的 put 盈亏（是否只有 2023/2024 两年在赚钱）")
    print("=" * 78)
    for mult in (2.0, 3.0):
        p, _ = leg_overlay(nav, ix5["kcb"], qv5["kcb"], [(1.00, 1), (0.90, -1)], mult, 3)
        d = p - nav
        print("  mult=%.0f  put 年度损益（段末 delta 减段初 delta，占净值）:" % mult)
        for y in sorted(set(d.index.year)):
            seg = d[d.index.year == y]
            base_n = float(nav.loc[seg.index[0]])
            print("    %d  %+7.2f pp   (段初 %.0f -> 段末 %.0f 元, 期初净值 %.0f)"
                  % (y, (seg.iloc[-1] - seg.iloc[0]) / base_n * 100,
                     seg.iloc[0], seg.iloc[-1], base_n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
