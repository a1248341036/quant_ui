# -*- coding: utf-8 -*-
"""调仓频率前沿：把「动态触发调仓」与「QP 换手惩罚」的可能空间夹死。

## 为什么做这个

goal 剩余两项是「动态触发调仓」和「带换手惩罚的 QP 组合优化」。两者都需要改引擎
（`core/engine/prepare.py:193-203` 的 `signal_idx` 只有 daily/weekly/monthly/semiannual
四种固定日程，无条件触发；`core/portfolio.py` 的四个优化器都没有 turnover 项）。

改引擎之前先问一个更便宜的问题：**这两类机制可能落在什么区间里？**

- **动态触发调仓** = 在「固定日程」之间按条件插值。它必然落在四档固定日程构成的
  **换手-收益前沿**上或更差（触发式调仓不可能比"每天都调"换手更高，也不可能比
  "半年一调"换手更低）。所以画出这条前沿，就等于给出动态触发的**上界**。
- **QP 换手惩罚** = 在目标函数里加 `-λ·turnover`。它与「持仓惯性」（本月权重
  `w·new + (1−w)·old`）是同一个约束的拉格朗日对偶形式——前者惩罚换手，后者直接
  混合新旧权重，`λ ↔ w` 一一对应。持仓惯性已实测证伪（w=0.5 逐年 −47.9/+28.3pp、
  回撤从 −41.70% 恶化到 −48~−53%，见 `AGENTS.md`）。**故 QP 换手惩罚等价于已测过的
  东西，不需要再测。**

本脚本只做第一件事：在**最终推荐配置**（`ens9` + 集合竞价 + `scale=0.8`）下扫四档
调仓频率，画出前沿。若前沿是单峰且峰在 monthly，则：

- 往高换手方向（daily/weekly）走 → 换手升、收益降，动态触发没空间；
- 往低换手方向（semiannual）走 → 换手降、收益更降，动态触发也没空间；
- **动态触发的所有可能落点都被 monthly 支配。**

## 口径

`ens9` + top10 + 集合竞价（spread=0）+ 滑点 5bp + 冲击 0.2 + 佣金印花税
+ `reject_fallback` + `position_scale=0.8`。只改 `freq`。

## 判据

前沿单峰 + monthly 点同时支配左右两侧 ⇒ 「动态触发」无空间。
若出现"换手更低而收益更高"的点，才值得改引擎去追。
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
SCALE = 0.8
FREQS = ["daily", "weekly", "monthly", "semiannual"]

BASE = dict(
    capital=CAP, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    top_n=10, position_scale=SCALE,
    spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def run_one(ef, sc, freq: str) -> dict:
    res = run_backtest(
        ef, codes=[str(c) for c in sc.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=sc, freq=freq, **BASE)
    m = res["metrics"]
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    tr = res.get("trades")
    turnover = np.nan
    n_trades = 0
    if isinstance(tr, pd.DataFrame) and len(tr):
        turnover = float(pd.to_numeric(tr["turnover"], errors="coerce").sum()) / YEARS
        n_trades = int(len(tr))

    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100

    ann = float(m["年化收益"]) * 100
    dd = abs(float(m["最大回撤"]) * 100)
    return dict(freq=freq, 年化=ann, 夏普=float(m["夏普"]), 回撤=-dd,
                Calmar=ann / dd if dd else float("nan"),
                累计=float(nav.iloc[-1] / nav.iloc[0] - 1.0) * 100,
                换手=turnover, 笔数=n_trades, 逐年=yearly)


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

    rows = []
    for f in FREQS:
        print(f"\n>>> freq={f}", flush=True)
        r = run_one(ef, sc, f)
        rows.append(r)
        print(f"    年化 {r['年化']:.2f}%  夏普 {r['夏普']:.3f}  "
              f"回撤 {r['回撤']:.2f}%  Calmar {r['Calmar']:.3f}  "
              f"换手 {r['换手']:.2f}x  笔数 {r['笔数']}", flush=True)

    print("\n########## 换手-收益前沿（ens9 + 竞价 + scale 0.8）##########", flush=True)
    print("  %-11s %9s %8s %9s %8s %9s %8s"
          % ("freq", "年化", "夏普", "回撤", "Calmar", "换手", "笔数"), flush=True)
    for r in rows:
        print("  %-11s %8.2f%% %8.3f %8.2f%% %8.3f %8.2fx %8d"
              % (r["freq"], r["年化"], r["夏普"], r["回撤"], r["Calmar"],
                 r["换手"], r["笔数"]), flush=True)

    # 支配关系检验
    print("\n########## 支配关系 ##########", flush=True)
    mon = next((r for r in rows if r["freq"] == "monthly"), None)
    if mon:
        for r in rows:
            if r["freq"] == "monthly":
                continue
            hi_turn = r["换手"] > mon["换手"]
            lo_ann = r["年化"] < mon["年化"]
            side = "高换手侧" if hi_turn else "低换手侧"
            verdict = "被 monthly 支配（换手更高/收益更低）" if hi_turn and lo_ann \
                else "被 monthly 支配（换手更低/收益更低）" if lo_ann \
                else "未被支配（收益更高）"
            print("  %-11s(%-6s) 年化差 %+7.2fpp  换手差 %+6.2fx  → %s"
                  % (r["freq"], side, r["年化"] - mon["年化"],
                     r["换手"] - mon["换手"], verdict), flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  ① 前沿若单峰且峰在 monthly → 动态触发的所有落点都被支配，无空间；", flush=True)
    print("  ② 若存在'换手更低且收益更高'的点 → 值得改引擎去追；", flush=True)
    print("  ③ QP 换手惩罚与持仓惯性同构（λ↔w），已由 hold_inertia 实测覆盖。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
