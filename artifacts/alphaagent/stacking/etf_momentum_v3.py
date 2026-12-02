# -*- coding: utf-8 -*-
"""ETF 动量轮动 v3：跨境池 + **绝对动量过滤**（趋势跟踪），冲 Calmar 2.0（= 40%/20%）。

## 演进（为什么是一步步收窄到这里的）

- **v1**：全 ETF 池（1598 只）动量 → 最高 Calmar **0.243**、回撤 −51%。
  诊断：持仓全是 A 股行业/主题 ETF（515220 煤炭波动 37%、512690 酒 40.7%、
  513360 教育累计 −49.4%），**A 股行业轮动是「反转」不是「动量」**。
- **v2**：按代码前缀切池 → 跨境 `513*` 池 Calmar **0.447**（年化 11.33%、回撤 −25.35%），
  全池仍 0.243。**池选对了一半，但 Calmar 仍差 2.0 四倍。**
- **v2 最有价值的残留信号**：`cross mom250 top1` = 年化 18.37%、**正年 5/5、
  最差年 +5.7%**、但回撤 **−45.57%**。收益端干净，**问题纯粹在回撤**。

## v3 补的是什么

**绝对动量过滤（absolute momentum / trend filter）**：

    只在 `mom_N > 0` 时持有该标的；selected 里没有正动量标的就空仓（现金，收益 0）

**为什么这个不是第 17 条证伪**：已证伪的 11 条择时（指数均线/市场宽度/风格动量/模型健康/
成交额收缩 + 个股止损 + 阶梯止盈 + 波动率目标化）全部作用在 **ens9 组合层面**，
判断的是「我的组合该不该减仓」。绝对动量作用在 **标的层面**，判断的是
「这个 ETF 自己是否在涨」——它是横截面动量排序的**同一变量的符号**，
零新增参数（阈值就是 0），不是新引入的择时信号。

**代价要说清**：空仓期间收益为 0（未计货币 ETF 的约 2%/年，保守侧）。

## 数据与清洗（同 v1/v2，已验证）

`data/etf/etf_panel.parquet`，2017-10-13 ~ 2026-10-26。两个必须处理的缺陷：
1. **假跌幅**：单日跌幅榜前六全在 2026-08~09（`588710` −69.96% / `588890` −67.07% /
   `588290` −66.63% / `159560` −51.66% / `159325` −51.27% / `588810` −47.73%），
   科创/创业板 ETF 交易所限制 20%，不可能 −70%；涨幅榜全是 +20.3%（规则上限）。
   → 日收益 `clip(±21%)` 后重建 close。
2. **面板生长**：首日仅 1 只、末尾 1306 只 → 要求当日有效标的数 ≥ `MIN_UNIVERSE`。

**面板已独立验证**：全 ETF 等权 4.28%/16.34%/−36.00%；510300 3.03%/20.1%；
510500 7.01%/22.8%；513100 纳指 21.23%/24.3%；518880 黄金 13.68%/17.1% —— 全部吻合。

## 本版改动

1. `MIN_HISTORY` 从固定 250 改为 `max(mom_n, 60)` —— 固定 250 会把跨境池压缩到
   2022-01 才起算（只有 5 年样本），而 `mom` 本身已经隐含 `mom_n` 天要求。
2. 新增 `ABS_MOM` 开关：`True` 时只买 `mom>0` 的标的，空仓期收益 0。
3. `MIN_UNIVERSE` 降到 10（跨境池标的本来就少）。

## 判据

Calmar ≥ 2.0（年化 ≥40% 且回撤 ≤20%）；逐年胜率、最差年、参数平台性；空仓占比。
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
MIN_UNIVERSE = 10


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


def backtest(close: pd.DataFrame, amount: pd.DataFrame, mom_n: int, top_k: int,
             abs_mom: bool, cost: float = COST_ROUND) -> dict | None:
    min_hist = max(mom_n, 60)
    am20 = amount.rolling(20, min_periods=10).mean()
    mom = close / close.shift(mom_n) - 1.0
    hist = close.notna().cumsum() >= min_hist
    universe_ok = close.notna().sum(axis=1) >= MIN_UNIVERSE
    if universe_ok.sum() < 250:
        return None

    idx = close.index[universe_ok]
    month_end = idx.to_series().groupby([idx.year, idx.month]).last()
    rebal_dates = set(pd.DatetimeIndex(month_end.values))

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cur_w = pd.Series(0.0, index=close.columns)
    n_cash = 0
    n_reb = 0
    for t in close.index:
        if t >= idx[0]:
            weights.loc[t] = cur_w
        if t in rebal_dates:
            n_reb += 1
            m = mom.loc[t].where(hist.loc[t]).dropna()
            new_w = pd.Series(0.0, index=close.columns)
            if len(m) > 0:
                a = am20.loc[t].reindex(m.index)
                med = a.median()
                cand = m[(a.notna()) & (a >= med)] if np.isfinite(med) else m
                if len(cand) < top_k:
                    cand = m
                sel = cand.nlargest(top_k)
                if abs_mom:
                    sel = sel[sel > 0.0]
                if len(sel) > 0:
                    new_w[list(sel.index)] = 1.0 / len(sel)
                else:
                    n_cash += 1
            else:
                n_cash += 1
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
                换手=turnover.loc[idx].sum() / (len(nav) / ANN), 逐年=yearly,
                空仓率=n_cash / n_reb if n_reb else 0.0)


def show(s: dict, label: str = "") -> None:
    worst = min(s["逐年"].values()) if s["逐年"] else float("nan")
    pos = sum(1 for v in s["逐年"].values() if v > 0)
    print(f"  {label:<30} 年化 {s['年化']:6.2f}%  夏普 {s['夏普']:5.3f}  回撤 {s['回撤']:7.2f}%  "
          f"Calmar {s['Calmar']:5.3f}  波动 {s['波动']:5.2f}%  换手 {s['换手']:5.2f}x  "
          f"正年 {pos}/{len(s['逐年'])}  最差年 {worst:+6.1f}%  空仓 {s['空仓率']:.0%}", flush=True)


POOLS = {
    "cross": lambda c: c.startswith("513"),
    "cross_gold": lambda c: c.startswith("513") or c.startswith("518"),
}


def main() -> int:
    print("加载 ETF 面板...", flush=True)
    close, amount = load_wide()
    close, n_bad = clean_close(close)
    print(f"{close.shape[0]} 日 × {close.shape[1]} 只；清洗 clip ±{CLIP_LIMIT:.0%} "
          f"异常点 {n_bad} 个", flush=True)

    rows = []
    for pool_name, fn in POOLS.items():
        keep = [c for c in close.columns if fn(str(c))]
        c2, a2 = close[keep], amount.reindex(columns=keep)
        n_day = c2.notna().sum(axis=1)
        ok = n_day >= MIN_UNIVERSE
        rng = f"{n_day.index[ok][0].date()} ~ {n_day.index[ok][-1].date()}" if ok.sum() else "无"
        for abs_mom in (False, True):
            tag = "绝对动量" if abs_mom else "纯相对动量"
            print(f"\n########## {pool_name}（{len(keep)} 只，{rng}）· {tag} ##########", flush=True)
            for mom_n in MOM_WINDOWS:
                for k in TOPKS:
                    if k > len(keep):
                        continue
                    s = backtest(c2, a2, mom_n, k, abs_mom)
                    if s is None:
                        continue
                    s["label"] = f"{pool_name} mom{mom_n} top{k} {'ABS' if abs_mom else 'REL'}"
                    show(s, s["label"])
                    rows.append(s)

    print("\n########## 全部配置按 Calmar 排序 top12 ##########", flush=True)
    for s in sorted(rows, key=lambda x: -x["Calmar"])[:12]:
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
        print("  日收益已存 data/stock/etf_mom_best.parquet", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
