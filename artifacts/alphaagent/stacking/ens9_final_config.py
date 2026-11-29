# -*- coding: utf-8 -*-
"""最终生产配置：集合竞价口径下的「仓位 → 年化/回撤」完整曲线。

## 为什么做这个

用户的两个痛点是「年化偏低」和「回撤太高」。经过三轮实证，两条结论已经确定：

- **提收益**：改策略全败（9 条证伪），唯一有效的是改执行通道 ——
  集合竞价（`spread_bps=0`）拿回约 6pp（`docs/cost_reduction_search_20261129.md`）。
- **降回撤**：唯一有效的是降仓位（`position_scale`），5 类择时门 + 个股止损
  全部劣于它（`docs/drawdown_gate_research_20261129.md`、`docs/ens9_stock_stop_loss_20261130.md`）。

两条结论各自成立，但**从未在同一张表上同时给出**。本脚本补上这张表：
在集合竞价口径下扫 `position_scale`，输出每一档的年化/夏普/回撤/Calmar，
并反推"想控制到目标回撤该配多少仓位"。

这是给生产决策用的最终对照表——它把"降回撤"从主张变成一个可选的旋钮刻度。

## 口径

`ens9` 通道 + top10 + monthly + 集合竞价（spread=0）+ 滑点 5bp + 冲击 0.2
+ 佣金与印花税 + `reject_fallback=True`（拒单顺延补位，降仓位时保实际仓位）。

## 判据

除单点年化外，看：**Calmar（年化/回撤）是否随 scale 单调改善**、
**前后半区年化差距是否缩小**（`scale<1` 应锁定仓位路径、提高可预测性）。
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
HALF = "2023-11-24"
CAP = 50000.0
YEARS = 6.0
SCALES = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

BASE = dict(
    capital=CAP, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10,
    spread_bps=0.0,            # 集合竞价：统一价撮合，无买卖价差
    slippage_bps=5.0, impact_coef=0.2,
)


def run_one(ef, sc, scale: float) -> dict:
    res = run_backtest(
        ef, codes=[str(c) for c in sc.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=sc,
        position_scale=scale, **BASE)
    m = res["metrics"]
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    h1 = nav.loc[:HALF]
    h2 = nav.loc[HALF:]
    def _ann(s: pd.Series) -> float:
        if len(s) < 30:
            return float("nan")
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        return float((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) * 100

    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100

    tr = res.get("trades")
    turnover = np.nan
    if isinstance(tr, pd.DataFrame) and len(tr):
        turnover = float(pd.to_numeric(tr["turnover"],
                                       errors="coerce").sum()) / YEARS

    ann = float(m["年化收益"]) * 100
    dd = abs(float(m["最大回撤"]) * 100)
    return dict(
        scale=scale, 年化=ann, 夏普=float(m["夏普"]), 回撤=-dd,
        Calmar=ann / dd if dd else float("nan"),
        累计=float(nav.iloc[-1] / nav.iloc[0] - 1.0) * 100,
        H1=_ann(h1), H2=_ann(h2), 半区差=abs(_ann(h1) - _ann(h2)),
        换手=turnover, 逐年=yearly)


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
    for s in SCALES:
        print(f"\n>>> position_scale={s}", flush=True)
        r = run_one(ef, sc, s)
        rows.append(r)
        print(f"    年化 {r['年化']:.2f}%  夏普 {r['夏普']:.3f}  "
              f"回撤 {r['回撤']:.2f}%  Calmar {r['Calmar']:.3f}  "
              f"累计 {r['累计']:.1f}%  换手 {r['换手']:.2f}x", flush=True)

    print("\n########## 集合竞价口径下的仓位曲线 ##########", flush=True)
    print("  %6s %9s %8s %9s %8s %10s %8s %9s"
          % ("scale", "年化", "夏普", "回撤", "Calmar", "累计(万元)", "半区差", "换手"), flush=True)
    for r in rows:
        print("  %6.1f %8.2f%% %8.3f %8.2f%% %8.3f %9.1f万 %7.2fpp %8.2fx"
              % (r["scale"], r["年化"], r["夏普"], r["回撤"], r["Calmar"],
                 CAP * (1 + r["累计"] / 100) / 10000, r["半区差"], r["换手"]),
              flush=True)

    # 反推：目标回撤 → 需要多少仓位（在已测点之间线性插值）
    print("\n########## 反推：目标最大回撤 → 建议仓位 ##########", flush=True)
    dd = np.array([abs(r["回撤"]) for r in rows])
    sc_ = np.array([r["scale"] for r in rows])
    for target in (20, 25, 30, 35, 40):
        if target <= dd.min():
            print(f"  目标回撤 {target}%：已测最低 {dd.min():.2f}%（scale={sc_[dd.argmin()]}），"
                  f"需低于该档才能达到", flush=True)
            continue
        if target > dd.max():
            print(f"  目标回撤 {target}%：已测最高 {dd.max():.2f}%，"
                  f"放宽仓位即可", flush=True)
            continue
        # dd 随 scale 单调增（仓位越高回撤越大），用插值求 scale
        est = float(np.interp(target, dd, sc_))
        near = min(rows, key=lambda r: abs(abs(r["回撤"]) - target))
        print(f"  目标回撤 {target}%：约需 scale={est:.2f}"
              f"（最近实测 scale={near['scale']} 回撤 {near['回撤']:.2f}%、"
              f"年化 {near['年化']:.2f}%）", flush=True)

    years = sorted(rows[0]["逐年"].keys())
    print("\n########## 逐年收益（选 3 档）##########", flush=True)
    print("  %6s" % "scale" + "".join("%9d" % y for y in years), flush=True)
    for r in rows:
        if r["scale"] not in (0.5, 0.7, 1.0):
            continue
        y = r["逐年"]
        print("  %6.1f" % r["scale"] + "".join(
            ("%8.1f%%" % y[yy]) if yy in y else "%9s" % "-" for yy in years),
            flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  Calmar 随 scale 是否单调？半区差是否随 scale 下降缩窄？", flush=True)
    print("  若 Calmar 在某一档见顶，该档就是风险调整后的最优点；", flush=True)
    print("  若 Calmar 单调下降，说明满仓最优、降仓位是为个人风险偏好付费。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
