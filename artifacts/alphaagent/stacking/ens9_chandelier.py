# -*- coding: utf-8 -*-
"""个股止损能否削掉回撤？——测引擎现成的 Chandelier/ATR 追踪止损。

## 动机

`docs/ens9_drawdown_attribution_20261130.md` 证明：回撤来自市场 beta 与小盘流动性
踩踏，不是风格反转（最大回撤 −39.10% 期间风格多空是 +4.66% 顺风、bench −29.30%）。
那么**唯一还没试过的针对性手段就是个股层面的止损**——它不需要预测市场，只在
单票跌破追踪线时离场，理论上能在踩踏中把损失切断。

`AGENTS.md` 记录的 5 类择时门（指数均线/市场宽度/风格动量/模型健康/成交额收缩）
全是**组合层择时**，与个股止损机制不同，不能替它下结论。

## 引擎现状（先查基建，不新写）

`core/engine/prepare.py:164-170` 已实现 Chandelier 出场：

    stop_mat = high.rolling(period).max() - mult * ATR(period)

`chandelier_mult` 默认 **0.0（关闭）**、`chandelier_period` 默认 22，
`core/engine/simulate.py:141` 在 `use_cash` 路径下每交易日检查
`close < stop` 则次日开盘卖出。`core/paper/rebalance.py:575` 也已接模拟盘。
**所以只需要传参，不改任何代码。**

## 设计

固定 period=22（ATR 标准值），扫 mult：0（基线）/ 1.5 / 2.0 / 2.5 / 3.0 / 4.0。
mult 越小止损越紧（3.0 是经典 Chandelier 取值）。

## 判据（沿用项目标准）

不看单点年化，看 **逐年胜率 + 最差年 + 换手代价**。
止损必然抬高换手（卖出后下个调仓日又买回），若年化改善抵不过成本则无效。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.data.panel import load_pred_scores
from core.engine import run_backtest

FULL = ("2020-11-24", "2026-11-24")
CAP = 50000.0
YEARS = 6.0
PERIOD = 22
MULTS = [0.0, 1.5, 2.0, 2.5, 3.0, 4.0]

BASE = dict(
    capital=CAP, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10, position_scale=1.0,
    spread_bps=22.0, slippage_bps=5.0, impact_coef=0.2,
)


def run_one(ef, sc, mult: float) -> dict:
    res = run_backtest(
        ef, codes=[str(c) for c in sc.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=sc,
        chandelier_mult=mult, chandelier_period=PERIOD, **BASE)
    m = res["metrics"]
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100

    tr = res.get("trades")
    turnover = np.nan
    n_trade = 0
    if isinstance(tr, pd.DataFrame) and len(tr):
        turnover = float(pd.to_numeric(tr["turnover"],
                                       errors="coerce").sum()) / YEARS
        n_trade = len(tr)
    return dict(
        年化=float(m["年化收益"]) * 100,
        夏普=float(m["夏普"]),
        回撤=float(m["最大回撤"]) * 100,
        累计=float(nav.iloc[-1] / nav.iloc[0] - 1.0) * 100,
        换手=turnover, 笔数=n_trade, 逐年=yearly, nav=nav)


def main() -> int:
    print("加载 6 年面板（end <= 2026-11-28 才命中缓存）...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    sc = load_pred_scores(channel="ens9")
    if sc is None or sc.empty:
        print("ens9 缺失，终止", flush=True)
        return 1

    rows = {}
    for mult in MULTS:
        tag = "基线(关闭)" if mult == 0 else f"mult={mult}"
        print(f"\n>>> {tag}  period={PERIOD}", flush=True)
        r = run_one(ef, sc, mult)
        rows[mult] = r
        print(f"    年化 {r['年化']:.2f}%  夏普 {r['夏普']:.3f}  "
              f"回撤 {r['回撤']:.2f}%  累计 {r['累计']:.1f}%  "
              f"换手 {r['换手']:.2f}x/年  成交 {r['笔数']}", flush=True)

    base = rows[0.0]
    print("\n########## 汇总（Δ vs 基线）##########", flush=True)
    print("  %-12s %8s %8s %8s %9s %9s %8s"
          % ("mult", "年化", "Δ年化", "夏普", "Δ回撤", "换手", "笔数"), flush=True)
    for mult in MULTS:
        r = rows[mult]
        tag = "基线" if mult == 0 else f"{mult}"
        print("  %-12s %7.2f%% %+7.2fpp %8.3f %+8.2fpp %8.2fx %8d"
              % (tag, r["年化"], r["年化"] - base["年化"], r["夏普"],
                 r["回撤"] - base["回撤"], r["换手"], r["笔数"]), flush=True)

    years = sorted(base["逐年"].keys())
    print("\n########## 逐年收益 ##########", flush=True)
    print("  %-12s" % "mult" + "".join("%9d" % y for y in years), flush=True)
    for mult in MULTS:
        y = rows[mult]["逐年"]
        tag = "基线" if mult == 0 else f"{mult}"
        print("  %-12s" % tag + "".join(
            ("%8.1f%%" % y[yy]) if yy in y else "%9s" % "-" for yy in years),
            flush=True)

    print("\n########## 逐年胜率（vs 基线，仅比共同年份）##########", flush=True)
    for mult in MULTS:
        if mult == 0:
            continue
        y, b = rows[mult]["逐年"], base["逐年"]
        common = [yy for yy in years if yy in y and yy in b]
        wins = sum(1 for yy in common if y[yy] > b[yy])
        diffs = [y[yy] - b[yy] for yy in common]
        worst = min(diffs) if diffs else float("nan")
        print("  mult=%-5s 胜 %d/%d  中位 %+6.2fpp  最差年 %+6.2fpp"
              % (mult, wins, len(common),
                 float(np.median(diffs)) if diffs else float("nan"), worst),
              flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  通过条件：逐年胜 ≥4/7 且 Δ回撤 ≤ -2pp 且 Δ年化 > 0。", flush=True)
    print("  止损必然抬高换手（卖出后下个调仓日又买回），若换手涨幅过大而年化", flush=True)
    print("  不升，说明切断的是波动而非损失。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
