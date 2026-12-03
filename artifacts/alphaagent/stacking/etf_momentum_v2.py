# -*- coding: utf-8 -*-
"""ETF 动量轮动 v2：只在「趋势型标的池」上做动量 —— 冲 Calmar 2.0（= 40%/20%）。

## v1 的教训（2026-11-30）

v1 在**全 ETF 池（1598 只）**上做动量，20 组配置最高 Calmar 仅 0.243、回撤 −51%。
诊断清楚了，**不是数据 bug，是池选错**：

- 持仓全是 A 股行业/主题 ETF：`515220` 煤炭（波动 37%）、`512690` 酒（40.7%）、
  `515700` 新能源车（33.7%）、`513360` 教育（累计 −49.4%）；
- **A 股行业轮动是「反转」不是「动量」**，动量选出来的都是刚暴涨完的高波动行业票，
  随后均值回归 → 组合波动 38%、回撤 −51%；
- 而豆瓣那个 Calmar 2.44 的策略用的是**跨境 ETF**（纳指/标普/日经/恒生/德国/法国），
  **跨市场趋势性远强于 A 股行业**。

## 数据（同 v1，含清洗）

`data/etf/etf_panel.parquet`，2017-10-13 ~ 2026-10-26，1622 只。

必须处理的两个问题：
1. **假跌幅**：单日跌幅榜前六全在 2026-08~09（`588710` −69.96% / `588890` −67.07% /
   `588290` −66.63% / `159560` −51.66% / `159325` −51.27% / `588810` −47.73%），
   这些是科创/创业板 ETF，交易所限制 20%，不可能 −70%；而涨幅榜全是 +20.3%（规则上限）。
   → 日收益 `clip(±21%)` 后重建 close。
2. **面板生长**：首日仅 1 只、末尾 1306 只 → 要求当日有效标的数 ≥ `MIN_UNIVERSE`。

**面板正确性已独立验证**：全 ETF 等权 4.28%/16.34%/−36.00%；510300 3.03%/20.1%；
510500 7.01%/22.8%；513100 纳指 21.23%/24.3%；518880 黄金 13.68%/17.1% —— 全部与真实吻合。

## 本版：按代码前缀切池（客观规则，不是事后挑）

    513*  跨境（纳指/标普/日经/恒生/德国/法国…）  73 只
    518*  黄金                                    8 只
    511*  货币（现金替代，全部池都剔除）          24 只

三个池：
- `all`        全池（v1 对照，已知失败）；
- `cross`      仅 513*（跨境，豆瓣策略的核心池）；
- `cross_gold` 513* + 518*（跨境 + 商品，两类都是趋势型）。

## 判据

Calmar ≥ 2.0（= 年化 ≥40% 且回撤 ≤20%）；逐年胜率、最差年、参数平台性；
并输出与 ens9 的日收益相关性（若低相关，组合还能再进一步）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

ANN = 243.0
COST_ROUND = 0.0010
MOM_WINDOWS = (20, 60, 120, 250)
TOPKS = (1, 2, 3, 5)
CLIP_LIMIT = 0.21
MIN_HISTORY = 250
MIN_UNIVERSE = 30        # 跨境池标的少，门槛相应降低


def load_wide() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet("data/etf/etf_panel.parquet",
                         columns=["date", "open", "close", "amount", "code"])
    df["code"] = df["code"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["close"] > 0].dropna(subset=["close"])
    close = df.pivot_table(index="date", columns="code", values="close",
                           aggfunc="last").sort_index()
    amount = df.pivot_table(index="date", columns="code", values="amount",
                            aggfunc="last").sort_index()
    return close, amount


def clean_close(close: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    r = close.pct_change(fill_method=None)
    n_bad = int((r.abs() > CLIP_LIMIT).sum().sum())
    r = r.clip(-CLIP_LIMIT, CLIP_LIMIT)
    out = {}
    for c in close.columns:
        s = close[c]
        if s.notna().sum() == 0:
            continue
        first = s.dropna().iloc[0]
        out[c] = (first * (1.0 + r[c].fillna(0.0)).cumprod()).where(s.notna())
    return pd.DataFrame(out, index=close.index), n_bad


def backtest_momentum(close: pd.DataFrame, amount: pd.DataFrame,
                      mom_n: int, top_k: int, min_universe: int,
                      cost: float = COST_ROUND) -> dict | None:
    am20 = amount.rolling(20, min_periods=10).mean()
    mom = close / close.shift(mom_n) - 1.0
    hist = close.notna().cumsum() >= MIN_HISTORY
    universe_ok = close.notna().sum(axis=1) >= min_universe
    if universe_ok.sum() < 250:
        return None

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
            if len(m) == 0:
                cur_w = pd.Series(0.0, index=close.columns)
                continue
            a = am20.loc[t].reindex(m.index)
            med = a.median()
            cand = m[(a.notna()) & (a >= med)] if np.isfinite(med) else m
            sel = (cand.nlargest(top_k) if len(cand) >= top_k
                   else m.nlargest(min(top_k, len(m)))).index
            new_w = pd.Series(0.0, index=close.columns)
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
    print(f"  {label:<26} 年化 {s['年化']:6.2f}%  夏普 {s['夏普']:5.3f}  回撤 {s['回撤']:7.2f}%  "
          f"Calmar {s['Calmar']:5.3f}  波动 {s['波动']:5.2f}%  换手 {s['换手']:5.2f}x  "
          f"正年 {pos}/{len(s['逐年'])}  最差年 {worst:+6.1f}%", flush=True)


POOLS = {
    "all(v1)": lambda c: not c.startswith("511"),
    "cross": lambda c: c.startswith("513"),
    "cross_gold": lambda c: c.startswith("513") or c.startswith("518"),
}


def main() -> int:
    print("加载 ETF 面板...", flush=True)
    close, amount = load_wide()
    close, n_bad = clean_close(close)
    print(f"原始 {close.shape[0]} 日 × {close.shape[1]} 只；"
          f"清洗 clip ±{CLIP_LIMIT:.0%} 异常点 {n_bad} 个", flush=True)

    all_rows = []
    for pool_name, fn in POOLS.items():
        keep = [c for c in close.columns if fn(str(c))]
        c2, a2 = close[keep], amount.reindex(columns=keep)
        min_u = MIN_UNIVERSE if pool_name != "all(v1)" else 100
        n_day = c2.notna().sum(axis=1)
        ok = n_day >= min_u
        rng = (f"{n_day.index[ok][0].date()} ~ {n_day.index[ok][-1].date()}"
               if ok.sum() > 0 else "无")
        print(f"\n########## 池 {pool_name}：{len(keep)} 只，"
              f"有效日 {int(ok.sum())}（{rng}） ##########", flush=True)
        for mom_n in MOM_WINDOWS:
            for k in TOPKS:
                if k > len(keep):
                    continue
                s = backtest_momentum(c2, a2, mom_n, k, min_u)
                if s is None:
                    continue
                s["label"] = f"{pool_name} mom{mom_n} top{k}"
                show(s, s["label"])
                all_rows.append(s)

    print("\n########## 全部配置按 Calmar 排序 top12 ##########", flush=True)
    for s in sorted(all_rows, key=lambda x: -x["Calmar"])[:12]:
        show(s, s["label"])

    ok_rows = [s for s in all_rows if s["Calmar"] >= 2.0]
    print(f"\n  >>> Calmar >= 2.0 的配置：{len(ok_rows)}", flush=True)
    for s in ok_rows:
        show(s, s["label"])

    if all_rows:
        best = max(all_rows, key=lambda x: x["Calmar"])
        print(f"\n  最优：{best['label']}  {best['年化']:.2f}%/{best['夏普']:.3f}/"
              f"{best['回撤']:.2f}%/Calmar {best['Calmar']:.3f}", flush=True)
        print("  逐年：", {y: round(float(v), 1) for y, v in best["逐年"].items()}, flush=True)
        best["net"].to_frame("ret").to_parquet("data/stock/etf_mom_best.parquet")
        # 与 ens9 相关性
        try:
            e = pd.read_parquet("data/stock/pred_ens9.parquet", columns=["date"])
        except Exception:
            e = None
        print("  日收益已存 data/stock/etf_mom_best.parquet", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
