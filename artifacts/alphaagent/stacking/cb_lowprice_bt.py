# -*- coding: utf-8 -*-
"""可转债低价轮动回测 —— 追 Calmar 2.0 的资产族切换实验。

## 为什么换资产族

前 18 条证伪全部落在「A 股股票多头」这一个资产族内。结论是：该族的多头组合
`波动/回撤` 被锁在 **0.66~0.80**，而 `Calmar = 夏普 × 波动/回撤`，
在 β 对冲最优态（0.793）下要到 2.0 需 **夏普 2.53**（现有 2.03，差 +25%）。

这个比值的物理含义是**收益分布的偏度**：`波动/回撤` 高 = 涨得分散、跌得集中，
即**正偏**。可转债天生正偏（债底给下界、股性给上界），而股票多头负偏
（涨得慢、跌得快，A 股尤甚）。**所以转债不是"另一个策略"，是另一条偏度曲线。**

## 三条对转债有利的结构性事实（都可用，不靠调参）

1. **无印花税**：股票成本里印花税卖出万 10 ≈ 1.1pp/年，转债一分不交。
2. **tick 极小**：转债报价 0.001 元 / 价格 ~110 ≈ **0.9bp**，是股票的 1/25
   （股票 1 tick ≈ 22.6bp）。买卖价差这一项（占股票成本 62%）基本消失。
3. **1 手 ≈ 1100 元**：5 万可持 40 余只，容量完全不构成约束。

## 口径与判据

- 信号用 t 日收盘算，**t+1 日收盘成交**（避免 look-ahead）。
- 段内等权、权重自然漂移（不日频再平衡）。
- 成本按 `换手比例 × COST_ROUND` 在换仓日扣除；COST_ROUND 默认 10bp
  （转债真实往返 ≈3~5bp，取 10bp 是保守 2~3 倍）。
- 判据与前面 18 条一致：**逐年胜率 + 最差年**，不看单一窗口。

## 变体维度（一次加载全跑）

- `top_n` ∈ {10, 20, 30}
- `freq` ∈ {weekly, monthly}
- `min_price` ∈ {0, 90, 95, 100}  ← 违约规避的核心旋钮
- `max_price` ∈ {999, 130}       ← 双低的价格上限侧
- `min_rating` ∈ {"", "AA-"}     ← 快照评级过滤（有前视偏差，见下）

## 已知偏差（必须在报告里写明）

- **评级与正股 ST 是当前快照**，用于历史 = 前视偏差。因此评级过滤那一档
  只能当**上界**看，不能当可执行结论。
- **强赎退市**：转债被强赎（价格 >130 触发）后从面板消失，按最后收盘价冻结
  （真实赎回价 100+应计利息，通常略低于最后市价）→ 对高价策略偏乐观，
  对低价策略影响小。
- 未建模：涨跌幅临停（20%/30%）、单日成交额上限、下修博弈。
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

DAILY = Path("data/cb/cb_daily.parquet")
BASIC = Path("data/cb/cb_basic.parquet")
START, END = "2020-01-01", "2026-11-24"
COST_ROUND = 0.0010          # 全部换一遍的往返成本（转债真实约 3~5bp，取 10bp 保守）
MIN_UNIVERSE = 30            # 可选标的少于此数不计净值


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(DAILY)
    d["code"] = d["code"].astype(str).str.zfill(6)
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] >= START) & (d["date"] <= END)]
    close = d.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.sort_index()
    # 只在真有交易的日期上前向填充（停牌用最后价，最多 20 天）
    close = close.ffill(limit=20)
    vol = d.pivot_table(index="date", columns="code", values="volume", aggfunc="last")
    vol = vol.reindex_like(close)
    amt = (vol * close).where(close > 0)          # 成交额近似（元）
    basic = pd.read_parquet(BASIC)
    basic["code"] = basic["code"].astype(str).str.zfill(6)
    basic = basic.set_index("code")
    return close, amt, basic


RATING_ORDER = ["C", "CC", "CCC", "B-", "B", "B+", "BB", "BB+", "BBB-", "BBB",
                "BBB+", "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"]


def rating_floor(basic: pd.DataFrame, min_rating: str) -> set[str]:
    if not min_rating or min_rating not in RATING_ORDER:
        return set(basic.index)
    r = basic["rating"].astype(str).str.replace("sti", "", regex=False).str.strip()
    ok = r.map(lambda x: RATING_ORDER.index(x) if x in RATING_ORDER else -1)
    return set(r.index[ok >= RATING_ORDER.index(min_rating)])


# --------------------------------------------------------------------------- #
# 策略
# --------------------------------------------------------------------------- #
def rebalance_dates(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    if freq == "weekly":
        key = s.dt.isocalendar().week.astype(int).values * 10000 + s.dt.year.values
    else:
        key = s.dt.year.values * 100 + s.dt.month.values
    last = pd.Series(idx).groupby(key).max()
    out = pd.DatetimeIndex(sorted(pd.to_datetime(last.values)))
    return out[out <= idx[-1]]


def select(close_row: pd.Series, amt_row: pd.Series, code_ok: set[str],
           top_n: int, min_price: float, max_price: float,
           min_amt: float) -> list[str]:
    s = close_row.dropna()
    s = s[(s >= min_price) & (s <= max_price)]
    s = s[s.index.isin(code_ok)]
    if min_amt > 0:
        a = amt_row.reindex(s.index).fillna(0.0)
        s = s[a >= min_amt]
    if len(s) < MIN_UNIVERSE:
        return []
    return s.nsmallest(top_n).index.tolist()


def backtest(close: pd.DataFrame, amt: pd.DataFrame, basic: pd.DataFrame,
             top_n: int, freq: str, min_price: float, max_price: float,
             min_rating: str, min_amt: float = 0.0) -> dict:
    idx = close.index
    rets = close.pct_change(fill_method=None)
    rbd = rebalance_dates(idx, freq)
    code_ok = rating_floor(basic, min_rating)

    pos = {d: i for i, d in enumerate(idx)}
    daily = pd.Series(0.0, index=idx)
    held: list[str] = []
    turn_log: list[float] = []
    nav = 1.0
    navs = np.ones(len(idx))

    # 每个决策日的持仓，从下一交易日起生效
    for k, rd in enumerate(rbd):
        i = pos[rd]
        sel = select(close.loc[rd], amt.loc[rd], code_ok, top_n,
                     min_price, max_price, min_amt)
        if not sel:
            sel = held          # 空池时维持原持仓（不加仓、不清仓）
        chg = len(set(sel) ^ set(held)) / max(len(sel), 1) if held else 1.0
        chg = min(chg, 1.0)
        turn_log.append(chg * (2 if held else 1) / 2)
        nav *= (1.0 - COST_ROUND * chg)
        held = sel
        # 持有段：i+1 .. 下一个决策日（含）
        j = pos[rbd[k + 1]] if k + 1 < len(rbd) else len(idx) - 1
        if not held:
            continue
        seg = rets.iloc[i + 1: j + 1][held].fillna(0.0)
        if seg.empty:
            continue
        growth = (1.0 + seg).cumprod()
        w = growth.div(growth.sum(axis=1), axis=0)           # 等权起、权重漂移
        port = (seg * w.shift(1).fillna(1.0 / len(held))).sum(axis=1)
        run = nav * (1.0 + port).cumprod()
        navs[i + 1: j + 1] = run.values
        nav = float(run.iloc[-1])

    navs = pd.Series(navs, index=idx)
    return dict(nav=navs, turnover=float(np.mean(turn_log)) * len(rbd) / (len(idx) / 252.0))


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def metrics(nav: pd.Series) -> dict:
    r = nav.pct_change().dropna()
    if r.empty:
        return {}
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    ann = nav.iloc[-1] ** (1 / yrs) - 1 if nav.iloc[-1] > 0 else -1.0
    vol = r.std() * np.sqrt(252)
    dd = float((nav / nav.cummax() - 1).min())
    yearly = nav.resample("YE").last()
    y0 = pd.Series([nav.iloc[0]], index=[nav.index[0]]).resample("YE").last()
    yearly = pd.concat([y0, yearly]).pct_change().dropna()
    return dict(年化=ann * 100, 夏普=ann / vol if vol > 0 else np.nan,
                波动=vol * 100, 回撤=dd * 100,
                Calmar=(ann * 100) / abs(dd * 100) if dd else np.nan,
                逐年=[round(v * 100, 1) for v in yearly.values],
                最差年=round(float(yearly.min()) * 100, 1) if len(yearly) else np.nan,
                正年=int((yearly > 0).sum()), 总年=int(len(yearly)))


def main() -> int:
    if not DAILY.exists():
        print("转债日线缺失，先跑 cb_fetch.py", flush=True)
        return 1
    close, amt, basic = load_panel()
    print(f"面板 {close.shape[0]} 日 × {close.shape[1]} 只  "
          f"{close.index[0].date()} ~ {close.index[-1].date()}", flush=True)
    live = close.notna().sum(axis=1)
    print(f"每日可选标的数：中位 {int(live.median())}  最小 {int(live.min())}  "
          f"最大 {int(live.max())}", flush=True)
    print(f"日成交额中位（元）：{float(np.nanmedian(amt.values)):,.0f}", flush=True)

    print("\n" + "=" * 118)
    print("可转债低价轮动 —— 全部变体")
    print("=" * 118)
    hdr = ("  %5s %8s %6s %6s %6s %6s %8s %7s %7s %8s %7s %6s  %s"
           % ("top_n", "freq", "minP", "maxP", "评级", "年化", "夏普", "波动",
              "回撤", "Calmar", "最差年", "正年", "逐年"))
    print(hdr, flush=True)

    rows = []
    for top_n, freq, min_p, max_p, mr in product(
            [10, 20, 30], ["weekly", "monthly"],
            [0.0, 90.0, 95.0, 100.0], [999.0, 130.0], ["", "AA-"]):
        try:
            bt = backtest(close, amt, basic, top_n, freq, min_p, max_p, mr)
        except Exception as e:
            print(f"  ERR {top_n}/{freq}/{min_p}/{max_p}/{mr}: {e}", flush=True)
            continue
        m = metrics(bt["nav"])
        if not m:
            continue
        rows.append(dict(top_n=top_n, freq=freq, min_price=min_p, max_price=max_p,
                         rating=mr, turn=bt["turnover"], **m))
        print("  %5d %8s %6.0f %6.0f %6s %7.2f%% %7.3f %6.1f%% %7.2f%% %8.3f %6.1f%% %3d/%d  %s"
              % (top_n, freq, min_p, max_p, mr or "-", m["年化"], m["夏普"], m["波动"],
                 m["回撤"], m["Calmar"], m["最差年"], m["正年"], m["总年"],
                 m["逐年"]), flush=True)

    if rows:
        df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
        df.to_parquet("data/cb/cb_lowprice_grid.parquet", index=False)
        print("\n" + "=" * 118)
        print("按 Calmar 排序 Top 10")
        print(df.head(10)[["top_n", "freq", "min_price", "max_price", "rating",
                           "年化", "夏普", "波动", "回撤", "Calmar", "最差年",
                           "正年", "总年", "turn"]].to_string(index=False), flush=True)
        print(f"\nCalmar 最大值 = {df['Calmar'].max():.3f}（目标 2.0）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
