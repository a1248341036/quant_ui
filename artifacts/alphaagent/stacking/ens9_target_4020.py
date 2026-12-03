# -*- coding: utf-8 -*-
"""追 40% / 20%（Calmar 2.0）：两条网络调研来的机制，合成后处理快速筛选。

## 目标

平均年化 40%、最大回撤 20% => Calmar 2.0。当前 `ens9` 家族的最好 Calmar：

    s1.0 无对冲        47.35% / -38.62%  Calmar 1.226
    s1.0 + h=1.0       47.49% / -29.52%  Calmar 1.609   <- 全族最高，差 0.39

所以必须在"不损失 alpha"的前提下再削 10~19pp 回撤。两条候选机制：

### A. 波动率目标化（volatility targeting）

来源：Moreira & Muir (2016/2017) 证明波动率时机能大幅提升终身效用，
投资者应在波动上升后显著降低风险暴露；银河期货 2023 年 A 股实证报告称
目标波动率法在中国股票/债券/商品上均提升夏普与卡玛
（15% 目标波动率 -> 年化 28.0%、夏普 >1.8、卡玛 >1.3）。

机制：`lev[t] = clip(sigma_target / sigma[t-1], lev_lo, 1.0)`
（只用昨日及以前的波动，无前视；上限 1.0 不加杠杆）。

**为什么它与我此前 11 条"择时门"证伪不矛盾**：那些门监控的是**外部变量**
（指数均线/市场宽度/风格动量/成交额），实测无预测力；vol targeting 监控的是
**组合自身已实现波动**，是同一风险预算约束的连续表达，不是方向性判断。

### B. 组合层面左侧阶梯止盈

来源：豆瓣一篇实盘帖（2019-03 至今累计 1001%、年化 39.35%、最大回撤 16.14%）：
用 10 日涨幅判断持仓热度，>10% 降到 70%、>15% 降到 50%、>20% 降到 20%。

**为什么它不是第 10 条（个股止损）的重复**：止损作用于**单只票**且由**下跌**触发
（实测 0/6 全败、资金长期停现金）；这里作用于**整个组合**且由**上涨**触发，
减仓后仍有 20~70% 敞口继续参与，不是清零。
更关键：**ens9 的收益来源是反动量（低动量）溢价，"涨多了减仓"与自己的风格同向**，
不是逆着 alpha 来。

## 口径说明（重要）

两条都是 **nav 后处理**（用日收益率序列乘以一个时变杠杆），不是引擎回测：
- 优点：几分钟内扫完参数，快速判定方向；
- 缺点：**忽略减仓/加仓的额外交易成本**。所以额外报一列"成本折扣敏感性"
  （按每次仓位变动付 `TURNOVER_COST_BPS`，默认 10bp，双倍买入卖出=20bp 往返）。
若方向对，再进引擎重做。

## 判据

- Calmar >= 2.0（= 40/20 等价）；
- 逐年胜率 vs 满仓基准 >= 4/6；
- 最差年不恶化；
- 取**形状**（平台/单调），不取单点最优。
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
YEARS = 6.0
ANN = 243.0
TURNOVER_COST_BPS = 10.0   # 单边；仓位变动 dv 的往返成本 ≈ 2*dv*10bp

BASE = dict(
    capital=50000.0, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10, spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def stats(r: pd.Series, label: str, lev: pd.Series | None = None,
          cost: bool = False) -> dict:
    """r = 日收益（已乘杠杆）。lev 用于估交易成本。"""
    nav = (1.0 + r.fillna(0.0)).cumprod()
    n = len(nav)
    ann = nav.iloc[-1] ** (ANN / n) - 1
    vol = r.std() * np.sqrt(ANN)
    sr = ann / vol if vol > 0 else float("nan")
    dd = float((nav / nav.cummax() - 1.0).min())
    calm = ann / abs(dd) if dd < 0 else float("nan")
    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = (seg.iloc[-1] / seg.iloc[0] - 1.0) * 100
    cost_ann = float("nan")
    if cost and lev is not None:
        dv = lev.diff().abs().fillna(0.0)
        cost_ann = float((dv * 2 * TURNOVER_COST_BPS / 1e4).sum() / YEARS) * 100
    return dict(label=label, 年化=ann * 100, 夏普=sr, 回撤=dd * 100,
                Calmar=calm, 波动=vol * 100, 逐年=yearly, 成本=cost_ann,
                均值杠杆=float(lev.mean()) if lev is not None else 1.0)


def show(s: dict, base: dict | None = None) -> None:
    extra = ""
    if base is not None:
        wins = sum(1 for y in s["逐年"] if s["逐年"].get(y, -999) > base["逐年"].get(y, -999))
        wr = min(s["逐年"].values()) if s["逐年"] else float("nan")
        extra = f"  逐年胜 {wins}/{len(s['逐年'])}  最差年 {wr:+6.1f}%"
    cst = f"  成本 {s['成本']:4.2f}pp/年" if not np.isnan(s["成本"]) else ""
    print(f"  {s['label']:<30} 年化 {s['年化']:6.2f}%  夏普 {s['夏普']:.3f}  "
          f"回撤 {s['回撤']:7.2f}%  Calmar {s['Calmar']:5.3f}  "
          f"波动 {s['波动']:5.2f}%  杠杆 {s['均值杠杆']:.2f}{cst}{extra}", flush=True)


def main() -> int:
    print("加载面板并跑满仓基准...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    d = d.dropna(subset=["code"])
    wide = d.pivot(index="date", columns="code", values="score").sort_index()

    res = run_backtest(ef, codes=[str(c) for c in wide.columns], factor="pred",
                       ascending=False, start=FULL[0], end=FULL[1],
                       external_scores=wide, position_scale=1.0, **BASE)
    nav = pd.Series(np.asarray(res["nav"], float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"]))).dropna()
    r = nav.pct_change()
    base = stats(r, "基准 满仓 ens9 + 竞价")
    print()
    show(base)
    base_nav = (1.0 + r.fillna(0.0)).cumprod()
    base["逐年"] = {y: (s.iloc[-1] / s.iloc[0] - 1) * 100
                    for y, s in base_nav.groupby(base_nav.index.year) if len(s) > 30}

    one = pd.Series(1.0, index=r.index)

    # ---------- A. 波动率目标化 ----------
    print("\n########## A. 波动率目标化（lev = clip(σ_target/σ_20d, lo, 1.0)） ##########", flush=True)
    vol20 = r.rolling(20, min_periods=10).std() * np.sqrt(ANN)
    rows_a = []
    for sigma_t in (0.10, 0.12, 0.15, 0.18, 0.20):
        for lo in (0.20, 0.35):
            lev = (sigma_t / vol20).clip(lower=lo, upper=1.0).shift(1).fillna(1.0)
            lev.iloc[:25] = 1.0
            s = stats(r * lev, f"VT σ={sigma_t*100:.0f}% lo={lo:.2f}", lev=lev, cost=True)
            show(s, base)
            rows_a.append(s)

    # ---------- B. 组合层面左侧阶梯止盈 ----------
    print("\n########## B. 组合层面阶梯止盈（10 日涨幅分档降仓） ##########", flush=True)
    g10 = (nav / nav.shift(10) - 1.0)
    rows_b = []
    TIERS = [
        (0.10, 0.15, 0.20),   # 豆瓣原帖
        (0.08, 0.12, 0.18),
        (0.12, 0.18, 0.25),
        (0.15, 0.20, 0.30),
    ]
    for (t1, t2, t3) in TIERS:
        pos = pd.Series(1.0, index=r.index)
        pos = pos.mask(g10 > t1, 0.70)
        pos = pos.mask(g10 > t2, 0.50)
        pos = pos.mask(g10 > t3, 0.20)
        pos = pos.shift(1).fillna(1.0)
        pos.iloc[:25] = 1.0
        s = stats(r * pos, f"TP {t1:.0%}/{t2:.0%}/{t3:.0%}", lev=pos, cost=True)
        show(s, base)
        rows_b.append(s)

    # ---------- C. 两者叠加 ----------
    print("\n########## C. 波动率目标化 + 阶梯止盈 ##########", flush=True)
    best_a = max(rows_a, key=lambda s: s["Calmar"])
    best_b = max(rows_b, key=lambda s: s["Calmar"])
    print(f"  （取 A/B 各自 Calmar 最高者叠加：{best_a['label']} × {best_b['label']}）", flush=True)

    sigma_t = float(best_a["label"].split("σ=")[1].split("%")[0]) / 100
    lo = float(best_a["label"].split("lo=")[1])
    lev_a = (sigma_t / vol20).clip(lower=lo, upper=1.0).shift(1).fillna(1.0)
    lev_a.iloc[:25] = 1.0
    t1, t2, t3 = TIERS[0]
    for tier in TIERS:
        g_lbl = f"{tier[0]:.0%}/{tier[1]:.0%}/{tier[2]:.0%}"
        if g_lbl == best_b["label"].replace("TP ", ""):
            t1, t2, t3 = tier
    pos = pd.Series(1.0, index=r.index)
    pos = pos.mask(g10 > t1, 0.70).mask(g10 > t2, 0.50).mask(g10 > t3, 0.20)
    pos = pos.shift(1).fillna(1.0)
    pos.iloc[:25] = 1.0
    lev_c = (lev_a * pos).clip(upper=1.0)
    s_c = stats(r * lev_c, "C. VT + 阶梯止盈", lev=lev_c, cost=True)
    show(s_c, base)

    # ---------- 汇总 ----------
    print("\n########## 汇总（按 Calmar 排序，只列 Calmar > 基准的） ##########", flush=True)
    allrows = [base] + rows_a + rows_b + [s_c]
    for s in sorted(allrows, key=lambda x: -x["Calmar"])[:10]:
        show(s, base if s is not base else None)
    tgt = [s for s in allrows if s["Calmar"] >= 2.0]
    print(f"\n  >>> Calmar >= 2.0（≈ 40%/20%）的配置数：{len(tgt)}", flush=True)
    for s in tgt:
        show(s, base)
    print("\n  注：以上均为 nav 后处理，未计额外的减仓/加仓冲击成本；"
          "成本列已按每次仓位变动 20bp 往返估算。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
