# -*- coding: utf-8 -*-
"""β 对冲 vs 降仓位：唯一能"不削 alpha 而降回撤"的路径。

## 为什么这条路在数学上与前 12 条证伪方向不同

前 12 条全败的共同病根是**让暴露量随时间波动**。`position_scale` 不一样，它恒定，
所以有效——但它有一个结构性代价，本轮要打的就是这个代价：

    降仓位：收益 = s·(alpha + beta·r_mkt)      ← alpha 和 beta 一起被削
    对冲：  收益 = alpha + (1-h)·beta·r_mkt    ← 只削 beta，alpha 全留

威胁模型很明确：**如果 ens9 的收益主要来自 beta，对冲就等于自杀**。但既有归因已经
给出反方向证据：`docs/ens9_drawdown_attribution_20261130.md` 实测 5 个最大回撤区间
bench 全部大跌（−10.36%~−29.30%）而风格多空 3/5 为正；`docs/ens9_risk_attribution_20261130.md`
实测收益 86% 来自低流动性/低换手/低波/反动量风格溢价。**收益与回撤不同源** ——
这正是对冲能成立的前提，也解释了为什么它此前没人试（"回撤来自 beta"这条结论
是 2026-11-30 才确立的）。

## 口径与假设（必须写清，这是合成后处理不是引擎回测）

1. 先跑真实引擎回测拿日频 nav（`scale=1.0` 与 `0.8` 两档）。
2. 对冲合成：`r_h = r_p − h·r_b + h·carry`，`r_b` 取 **中证1000（sh000852）**
   —— IM 期货标的，也是与持仓（低流动性小盘）最匹配的对冲工具。
3. `carry` 是基差成本，**主口径取 0%**（不给空头任何额外好处，最保守）。
   敏感性另给 +8%/年：A 股 IC/IM 长期贴水，空头实际是**收**基差的，
   但幅度随年份波动大，不作为主结论。
4. 不含保证金占用（IM 一手约 12% 保证金，5 万本金做不到——容量结论单列）。
5. 逐日复利，`h` 固定（不做动态对冲比率，避免又变成"随时间波动的暴露"）。

## 判据

主结论看 **h=1.0（完全对冲 beta）在 carry=0 下的结果**：
若夏普显著高于 `scale=0.8`，且回撤与它同量级或更低，则"对冲优于降仓位"成立。
必须同时给**逐年收益**——对冲策略最典型的失败是某一年 beta 为正时把利润对冲掉。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.engine import run_backtest

FULL = ("2020-11-24", "2026-11-24")
HALF = "2023-11-24"
YEARS = 6.0
HEDGE = [0.0, 0.3, 0.5, 0.7, 1.0]
CARRY = [0.0, 0.08]
BENCH = "sh000852"

BASE = dict(
    capital=50000.0, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10,
    spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def load_bench() -> pd.Series:
    d = pd.read_parquet("data/stock/index.parquet")
    d = d[d["code"] == BENCH][["date", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d.set_index("date")["close"].sort_index().pct_change()


def metrics(r: pd.Series) -> dict:
    nav = (1.0 + r.fillna(0.0)).cumprod()
    n = len(r)
    ann = nav.iloc[-1] ** (243.0 / n) - 1.0
    vol = r.std() * np.sqrt(243.0)
    dd = float((nav / nav.cummax() - 1.0).min())
    return dict(年化=ann * 100, 夏普=ann / vol if vol else float("nan"),
                回撤=dd * 100, Calmar=ann / abs(dd) if dd else float("nan"),
                波动=vol * 100, nav=nav)


def run_scale(ef, scores_wide, scale):
    res = run_backtest(
        ef, codes=[str(c) for c in scores_wide.columns], factor="pred",
        ascending=False, start=FULL[0], end=FULL[1],
        external_scores=scores_wide, position_scale=scale, **BASE)
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    return nav.pct_change()


def yearly(nav: pd.Series) -> dict:
    out = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            out[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100
    return out


def half_ann(nav: pd.Series) -> tuple:
    cut = pd.Timestamp(HALF)
    out = []
    for seg in (nav[nav.index < cut], nav[nav.index >= cut]):
        r = seg.pct_change().dropna()
        out.append(((1 + r).prod() ** (243.0 / len(r)) - 1) * 100)
    return out[0], out[1]


def main() -> int:
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str)
    wide = d.pivot(index="date", columns="code", values="score").sort_index()

    rb = load_bench()
    rows = []
    for scale in (1.0, 0.8):
        print(f"\n>>> 引擎回测 scale={scale}（真实成本、真实撮合）", flush=True)
        rp = run_scale(ef, wide, scale).dropna()
        for carry in CARRY:
            for h in HEDGE:
                if carry > 0 and h == 0.0:
                    continue
                rb_a = rb.reindex(rp.index).fillna(0.0)
                rh = rp - h * rb_a + h * (carry / 243.0)
                m = metrics(rh)
                a1, a2 = half_ann(m["nav"])
                rows.append(dict(scale=scale, h=h, carry=carry,
                                 年化=m["年化"], 夏普=m["夏普"], 回撤=m["回撤"],
                                 Calmar=m["Calmar"], 波动=m["波动"],
                                 半区差=abs(a1 - a2),
                                 逐年=yearly(m["nav"]), nav=m["nav"]))
                print(f"    h={h:.1f} carry={carry*100:.0f}%  "
                      f"年化 {m['年化']:6.2f}%  夏普 {m['夏普']:.3f}  "
                      f"回撤 {m['回撤']:7.2f}%  Calmar {m['Calmar']:.3f}  "
                      f"波动 {m['波动']:.2f}%", flush=True)

    print("\n########## β 对冲 vs 降仓位（bench=中证1000, 主口径 carry=0）##########", flush=True)
    print("  %-22s %9s %8s %9s %8s %8s %8s"
          % ("配置", "年化", "夏普", "回撤", "Calmar", "波动", "半区差"), flush=True)
    for r in rows:
        if r["carry"] != 0.0:
            continue
        print("  %-22s %8.2f%% %8.3f %8.2f%% %8.3f %7.2f%% %7.2fpp"
              % (f"scale={r['scale']} h={r['h']:.1f}", r["年化"], r["夏普"],
                 r["回撤"], r["Calmar"], r["波动"], r["半区差"]), flush=True)

    print("\n########## 空头收基差敏感性（carry=+8%/年）##########", flush=True)
    print("  %-22s %9s %8s %9s %8s" % ("配置", "年化", "夏普", "回撤", "Calmar"), flush=True)
    for r in rows:
        if r["carry"] == 0.0:
            continue
        print("  %-22s %8.2f%% %8.3f %8.2f%% %8.3f"
              % (f"scale={r['scale']} h={r['h']:.1f}", r["年化"], r["夏普"],
                 r["回撤"], r["Calmar"]), flush=True)

    print("\n########## 逐年（scale=1.0 各对冲档, carry=0）##########", flush=True)
    sub = [r for r in rows if r["scale"] == 1.0 and r["carry"] == 0.0]
    years = sorted({y for r in sub for y in r["逐年"]})
    print("  %-16s %s" % ("h", " ".join("%8d" % y for y in years)), flush=True)
    for r in sub:
        print("  %-16s %s" % ("h=%.1f" % r["h"],
              " ".join("%7.1f%%" % r["逐年"].get(y, float("nan")) for y in years)), flush=True)

    print("\n########## 逐年（scale=0.8 各对冲档, carry=0）##########", flush=True)
    sub8 = [r for r in rows if r["scale"] == 0.8 and r["carry"] == 0.0]
    print("  %-16s %s" % ("h", " ".join("%8d" % y for y in years)), flush=True)
    for r in sub8:
        print("  %-16s %s" % ("h=%.1f" % r["h"],
              " ".join("%7.1f%%" % r["逐年"].get(y, float("nan")) for y in years)), flush=True)

    print("\n########## 判据 ##########", flush=True)
    base = next(r for r in rows if r["scale"] == 0.8 and r["h"] == 0.0 and r["carry"] == 0.0)
    full = next(r for r in rows if r["scale"] == 1.0 and r["h"] == 0.0 and r["carry"] == 0.0)
    print("  基准 scale=0.8 无对冲: %.2f%%/夏普 %.3f/回撤 %.2f%%/波动 %.2f%%"
          % (base["年化"], base["夏普"], base["回撤"], base["波动"]), flush=True)
    print("  满仓 scale=1.0 无对冲: %.2f%%/夏普 %.3f/回撤 %.2f%%/波动 %.2f%%"
          % (full["年化"], full["夏普"], full["回撤"], full["波动"]), flush=True)
    print("  对冲要成立必须：满仓+对冲的年化 > 降仓位年化，且回撤不更差。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
