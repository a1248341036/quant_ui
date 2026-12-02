# -*- coding: utf-8 -*-
"""ETF 动量轮动：与 ens9 完全无关的第二策略族，直接冲 Calmar 2.0（= 40%/20%）。

## 为什么换族

前 16 条证伪全部发生在 `ens9`（小盘股多头）内部。数学上封死的理由：

    Calmar = 夏普 × 波动 / 回撤

    满仓 ens9      夏普 1.837 × 25.63/38.62 = 1.219
    s1.0 + β对冲   夏普 2.030 × 23.40/29.52 = 1.609  <- 全族最高

要 2.0，在夏普 2.03 下需把回撤压到 23.75%（当前 29.52%），差的 5.8pp 是风格风险，
5 万本金没有任何工具能对冲它。**所以必须换标的池，不是换参数。**

线索：一篇跨境 ETF 动量轮动的实盘帖（2019-03 起，累计 1001%、**年化 39.35%、
最大回撤 16.14%，Calmar 2.44**）。它的超额来自**标的池**（跨境 ETF 低相关、可切换），
不是来自止盈手法 —— 我之前只搬了手法（第 16 条），从没测过池子。

## 数据（含必要的清洗，原因见下）

`data/etf/etf_panel.parquet`：1307907 行 / 1622 只 / 2017-10-13 ~ 2026-10-26。

**面板有两个必须处理的问题（2026-11-30 诊断）：**

1. **假跌幅**：单日跌幅榜前六名全在 2026-08~09，`588710` −69.96% / `588890` −67.07% /
   `588290` −66.63% / `159560` −51.66% / `159325` −51.27% / `588810` −47.73%。
   这些是科创/创业板 ETF，**交易所涨跌幅限制 20%**，不可能 −70%。
   而单日涨幅榜全是 +20.3%（规则上限）→ **涨幅侧正确，只有跌幅侧是假数据**。
   不清洗时动量策略会选中这些坑，得到 −87.75% 的假回撤。
2. **面板生长**：首日只有 1 只 ETF 有数据、末尾 1306 只 → 早期动量池极小，
   结果由极少数标的决定。所以要求 `MIN_UNIVERSE` 之后才起算。

**清洗规则（事前声明，都是客观约束不是拟合参数）**：
- 日收益 `clip(±21%)` 后重建 close（21% 高于交易所 20% 上限，留 1pp 缓冲）；
- 每只 ETF 需累计 250 个有效交易日（`MIN_HISTORY`）才可入选；
- 只在当日有效标的数 ≥ `MIN_UNIVERSE` 的区间回测。

## 策略（零拟合参数优先）

- 池：剔除 `511*`（货币，动量池里只会稀释）；
- 流动性门槛：当日 `amount` 20 日均值 ≥ 池内中位数；
- 打分：`mom_N = close / close.shift(N) - 1`；
- 选：按动量降序取 top_k 等权；
- 调仓：每月最后一个交易日重排（信号用当日收盘），**次日开盘**成交；
- 成本：ETF 无印花税，佣金万 0.5 + 价差。跨境 ETF 价差通常 0.1~0.3%，
  统一按 `COST_ROUND=0.10%` 单边。

## 判据

- 年化 ≥ 40% 且 回撤 ≤ 20%（Calmar ≥ 2.0）为直接达标；
- 逐年胜率、最差年、**参数平台性**（不是单点最优）；
- 与 ens9 的日收益相关性（若能组合则更好）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

ANN = 243.0
COST_ROUND = 0.0010      # 单边 10bp（佣金万0.5 + 价差 + 冲击）
MOM_WINDOWS = (10, 20, 60, 120)
TOPKS = (1, 2, 3, 5, 8)
CLIP_LIMIT = 0.21        # 交易所 20% 上限 + 1pp 缓冲
MIN_HISTORY = 250        # 每只 ETF 至少 250 个有效交易日
MIN_UNIVERSE = 100       # 当日有效标的数下限


def load_etf() -> pd.DataFrame:
    df = pd.read_parquet("data/etf/etf_panel.parquet",
                         columns=["date", "open", "close", "amount", "code"])
    df["code"] = df["code"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["close"] > 0].dropna(subset=["close"])
    return df


def build_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot_table(index="date", columns="code", values=col,
                          aggfunc="last").sort_index()


def clean_close(close: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """把日收益 clip 到 ±21% 后重建 close（修复 2026-08~09 的假跌幅）。"""
    r = close.pct_change(fill_method=None)
    n_bad = int((r.abs() > CLIP_LIMIT).sum().sum())
    r = r.clip(-CLIP_LIMIT, CLIP_LIMIT)
    out = {}
    for c in close.columns:
        s = close[c]
        if s.notna().sum() == 0:
            continue
        first = s.dropna().iloc[0]
        rr = r[c].fillna(0.0)
        rebuilt = first * (1.0 + rr).cumprod()
        out[c] = rebuilt.where(s.notna())
    return pd.DataFrame(out, index=close.index), n_bad


def backtest_momentum(close: pd.DataFrame, amount: pd.DataFrame,
                      mom_n: int, top_k: int, cost: float = COST_ROUND) -> dict:
    """月度调仓、动量 top_k 等权。信号用 T 日收盘，T+1 开盘成交。"""
    am20 = amount.rolling(20, min_periods=10).mean()
    mom = close / close.shift(mom_n) - 1.0
    hist = close.notna().cumsum() >= MIN_HISTORY
    universe_ok = close.notna().sum(axis=1) >= MIN_UNIVERSE

    idx = close.index[universe_ok]
    month_end = idx.to_series().groupby([idx.year, idx.month]).last()
    rebal_dates = set(pd.DatetimeIndex(month_end.values))

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cur_w = pd.Series(0.0, index=close.columns)
    for t in close.index:
        if t >= idx[0]:
            weights.loc[t] = cur_w
        if t in rebal_dates:
            m = mom.loc[t].where(hist.loc[t]).dropna()
            a = am20.loc[t].reindex(m.index)
            med = a.median()
            cand = m[(a.notna()) & (a >= med)] if np.isfinite(med) else m
            sel = (cand.nlargest(top_k) if len(cand) >= top_k else m.nlargest(min(top_k, len(m)))).index
            new_w = pd.Series(0.0, index=close.columns)
            if len(sel) > 0:
                new_w[list(sel)] = 1.0 / len(sel)
            cur_w = new_w

    w_exec = weights.shift(1).fillna(0.0)
    ret = close.pct_change(fill_method=None).fillna(0.0)
    gross = (w_exec * ret).sum(axis=1)
    turnover = w_exec.diff().abs().sum(axis=1).fillna(0.0)
    net = (gross - turnover * cost).loc[idx]
    nav = (1.0 + net).cumprod()
    ann = nav.iloc[-1] ** (ANN / len(nav)) - 1.0
    vol = net.std() * np.sqrt(ANN)
    dd = float((nav / nav.cummax() - 1.0).min())
    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 60:
            yearly[int(y)] = (seg.iloc[-1] / seg.iloc[0] - 1.0) * 100
    return dict(net=net, nav=nav, 年化=ann * 100,
                夏普=ann / vol if vol > 0 else np.nan, 回撤=dd * 100,
                Calmar=ann / abs(dd) if dd < 0 else float("nan"), 波动=vol * 100,
                换手=turnover.loc[idx].sum() / (len(nav) / ANN), 逐年=yearly)


def show(s: dict, label: str = "") -> None:
    worst = min(s["逐年"].values()) if s["逐年"] else float("nan")
    pos = sum(1 for v in s["逐年"].values() if v > 0)
    print(f"  {label:<22} 年化 {s['年化']:6.2f}%  夏普 {s['夏普']:5.3f}  回撤 {s['回撤']:7.2f}%  "
          f"Calmar {s['Calmar']:5.3f}  波动 {s['波动']:5.2f}%  换手 {s['换手']:5.2f}x  "
          f"正年 {pos}/{len(s['逐年'])}  最差年 {worst:+6.1f}%", flush=True)


def main() -> int:
    print("加载 ETF 面板...", flush=True)
    df = load_etf()
    close = build_wide(df, "close")
    amount = build_wide(df, "amount")
    print(f"原始：{close.shape[0]} 日 × {close.shape[1]} 只，"
          f"{close.index[0].date()} ~ {close.index[-1].date()}", flush=True)

    close, n_bad = clean_close(close)
    print(f"清洗：日收益超 ±{CLIP_LIMIT:.0%} 的异常点 {n_bad} 个已 clip 后重建 close", flush=True)

    # 剔除货币 ETF
    keep = [c for c in close.columns if not str(c).startswith("511")]
    close, amount = close[keep], amount.reindex(columns=keep)
    n_per_day = close.notna().sum(axis=1)
    ok = n_per_day >= MIN_UNIVERSE
    print(f"剔除 511* 货币 ETF 后剩 {len(keep)} 只；"
          f"有效标的数 ≥{MIN_UNIVERSE} 的交易日 {int(ok.sum())}，"
          f"区间 {n_per_day.index[ok][0].date()} ~ {n_per_day.index[ok][-1].date()}", flush=True)
    print(f"每日可选标的中位 {int(n_per_day.median())}，最近 {int(n_per_day.iloc[-1])}", flush=True)

    print("\n########## 动量窗口 × top_k（月度调仓，单边 10bp，已清洗） ##########", flush=True)
    rows = []
    for mom_n in MOM_WINDOWS:
        for k in TOPKS:
            s = backtest_momentum(close, amount, mom_n, k)
            if len(s["nav"]) < 100:
                print(f"  mom{mom_n} top{k} 有效区间过短，跳过", flush=True)
                continue
            s["label"] = f"mom{mom_n} top{k}"
            show(s, s["label"])
            rows.append(s)

    print("\n########## 按 Calmar 排序 top8 ##########", flush=True)
    for s in sorted(rows, key=lambda x: -x["Calmar"])[:8]:
        show(s, s["label"])

    ok_rows = [s for s in rows if s["Calmar"] >= 2.0]
    print(f"\n  >>> Calmar >= 2.0 的配置：{len(ok_rows)}", flush=True)
    for s in ok_rows:
        show(s, s["label"])

    if rows:
        best = max(rows, key=lambda x: x["Calmar"])
        print(f"\n  最优：{best['label']}  {best['年化']:.2f}%/{best['夏普']:.3f}/"
              f"{best['回撤']:.2f}%/Calmar {best['Calmar']:.3f}", flush=True)
        print("  逐年：", {y: round(float(v), 1) for y, v in best["逐年"].items()}, flush=True)
        best["net"].to_frame("ret").to_parquet("data/stock/etf_mom_best.parquet")
        print("  日收益已存 data/stock/etf_mom_best.parquet（供与 ens9 组合用）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
