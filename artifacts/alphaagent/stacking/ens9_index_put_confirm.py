# -*- coding: utf-8 -*-
"""第 5c 轮：确认中证1000 put 在 mult=1 上的结论是否稳健（IV 压力 + 逐年）。

5b 的转折点：把 put 放在**正确的标的**（中证1000）上、1 倍名义，回撤 -22.08%、
Calmar 1.916、年化 44.71%；而正确可交易但标的错的 500ETF put 最好只有 -32.95%（且
mult>=3 自毁）。结论：缺口是标的错配，不是合约粒度。

但中证1000 期权（MO）的真实 IV 拿不到（akshare 的 1000index_qvix 全 0），5b 用 中证500
的 QVIX 当代理，而中证1000 实际 IV 通常比中证500 高 2~4pp。本轮做 IV 压力。
同时按判据要求给逐年胜率与最差年，不能只看单窗口。

MO 合约：中证1000 股指期权，每点 100 元，指数 ~6000 点 → 1 手名义 ≈ 60 万。
5 万组合买 1 手 = mult 12（权利金约 52%/季，不可行）。因此 mult=1 的含义是
「需要约 60 万本金才能凑够 1 手且不过度对冲」。
"""
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from ens9_index_put_real import NAV_CACHE, IDX, QVIX, UNCOUNTED, overlay
from ens9_option_protection import metrics

warnings.filterwarnings("ignore")

W = ("2022-09-19", "2026-11-24")
BASE_DD = -37.26


def show(tag, p, nav_base):
    m = metrics(p)
    if not m:
        print("  [skip] %s" % tag)
        return None
    ok = (m["年化"] + UNCOUNTED >= 40.0) and (abs(m["回撤"]) <= 20.0)
    print("  %-30s 年化 %6.2f%% (%6.2f%%) 夏普 %5.3f 波动 %5.2f%% 回撤 %7.2f%% "
          "Calmar %5.3f 最差年 %6.2f%% 正年 %d/%d %s"
          % (tag, m["年化"], m["年化"] + UNCOUNTED, m["夏普"], m["波动"], m["回撤"],
             m["Calmar"], m["最差年"], m["正年"], m["总年"], "<<< 达标" if ok else ""))
    yoy = m.get("逐年")
    if yoy is not None:
        print("      逐年: " + "  ".join("%s %+.1f%%" % (k, v * 100) for k, v in yoy.items()))
        print("      基线逐年: " + "  ".join("%s %+.1f%%" % (k, v * 100)
                                          for k, v in metrics(nav_base)["逐年"].items()))
    return m


def main() -> int:
    df = pd.read_parquet(NAV_CACHE)
    nav_all = df["nav"]
    ix = pd.read_parquet(IDX).astype(float)
    qv = pd.read_parquet(QVIX)
    nav = nav_all.loc[W[0]:W[1]]

    m0 = metrics(nav)
    print("窗口 %s ~ %s  (%d 日)" % (W[0], W[1], len(nav)))
    print("基线: 年化 %.2f%% (+2.4=%.2f%%) 夏普 %.3f 回撤 %.2f%% Calmar %.3f"
          % (m0["年化"], m0["年化"] + UNCOUNTED, m0["夏普"], m0["回撤"], m0["Calmar"]))
    print("基线逐年: " + "  ".join("%s %+.1f%%" % (k, v * 100) for k, v in m0["逐年"].items()))

    print("\n########## 中证1000 put，mult=1（= 1 手 MO，需 ≈60 万本金）##########")
    for k in (1.00, 0.95, 0.90):
        for tenor in (3, 6):
            for mult in (1.0,):
                for bump, lab in ((1.00, "IV=QVIX500"), (1.15, "IV x1.15"), (1.25, "IV x1.25")):
                    p, _ = overlay(nav, ix["csi1000"], qv["q500"], k, mult, tenor, bump)
                    if (p <= 0).any():
                        print("  [skip] %dM put%3.0f %s 净值归零" % (tenor, k * 100, lab))
                        continue
                    show("%dM put%3.0f mult=%.1f %-10s" % (tenor, k * 100, mult, lab), p, nav)

    print("\n########## 同样 IV 压力下的 500ETF put（真可交易，mult=1）##########")
    for k in (1.00, 0.95):
        for tenor in (3, 6):
            p, _ = overlay(nav, ix["csi500"], qv["q500"], k, 1.0, tenor, 1.0)
            show("%dM put%3.0f csi500" % (tenor, k * 100), p, nav)

    print("\n########## 合约粒度换算（5万 vs 60万）##########")
    print("  MO 中证1000 股指期权: 每点 100 元 x 指数 %.0f 点 = 1 手名义 %.1f 万"
          % (float(ix["csi1000"].iloc[-1]), float(ix["csi1000"].iloc[-1]) * 100 / 1e4))
    print("  5 万组合要 1 倍名义保护 = 0.083 手 → 买不到；买 1 手 = 12 倍名义（权利金约 52%%/季）")
    print("  -> 可执行本金 ≈ 60 万（同时满足股指期权 50 万验资门槛）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
