# -*- coding: utf-8 -*-
"""多周期集成：把 5 日标签（ens9）与 20 日标签（long20）两个正交系统组合。

## 为什么这是真正的突破口

`ens9` 的 9 个通道**全部是 5 日标签**的变体，彼此 rank 相关 0.78~0.99 —— 融合它们
只是降噪，不引入新信息。历史上所有组合尝试（z_avg 融合、通道挑选）都在这个
近共线的空间里做文章，所以全部证伪。

`pred_long20_6y` 是 **20 日标签**的 6 年通道，实测：

    ens9 vs long20   rank corr 0.3979   top10 重叠 0.94/10
    ens9 vs long6y   rank corr 0.4973
    long20 vs long6y rank corr 0.6369

**top10 只重叠 0.94 只**（中位 1 只、p10 为 0）——这不是"同一个系统的两个版本"，
是两个几乎独立的选股器。**不同持有期捕获的是不同信息**：5 日标签学短期反转/动量，
20 日标签学月度趋势，二者在 A 股的小盘池里正交。

组合数学：两个相关性 ρ 的策略等权，夏普 `SR_c = SR·sqrt(2/(1+ρ))`。
ρ=0.40 ⇒ 放大系数 1.195。若各自 1.63，组合理论 1.95。

## 判据（守死，否则就是多重比较偏差）

- **主结论用等权 50/50**——不选任何参数，零拟合自由度（与 ens9 本身同一判据）。
- 权重扫描 0.4~0.7 只作**稳健性展示**：要看到"单调且中间是平台"才算真信号，
  若只有某一个点好、邻点掉，那是噪声。
- 必须给**逐年胜率**与**前后半区**，不能只看全窗口点估计。

## 口径

`ens9` / `long20` 各自的得分先做逐日 pct rank，再按权重线性加权。
其余与最终推荐配置一致：top10 + monthly + **集合竞价**（spread=0）+ 滑点 5bp
+ 冲击 0.2 + 佣金印花税 + `reject_fallback` + `position_scale=0.8`。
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
CAP = 50000.0
YEARS = 6.0
SCALE = 0.8

BASE = dict(
    capital=CAP, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10, position_scale=SCALE,
    spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)

# (标签, ens9 权重)  → 1.0 表示纯 ens9，0.0 表示纯 long20
COMBOS = [
    ("纯 long20", 0.0),
    ("纯 ens9", 1.0),
    ("50/50 等权", 0.5),
    ("ens9 0.6", 0.6),
    ("ens9 0.7", 0.7),
    ("ens9 0.4", 0.4),
]


def load_ranked(name: str) -> pd.DataFrame:
    d = pd.read_parquet(f"data/stock/{name}.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str)
    d["r"] = d.groupby("date")["score"].rank(pct=True)
    return d[["date", "code", "r"]]


def blend(w_ens: float) -> pd.DataFrame:
    """w_ens 是 ens9 的权重；两路各自 pct rank 后线性加权，缺失按另一路填充。"""
    a = load_ranked("pred_ens9").rename(columns={"r": "ra"})
    b = load_ranked("pred_long20_6y").rename(columns={"r": "rb"})
    m = a.merge(b, on=["date", "code"], how="outer")
    if w_ens >= 1.0:
        m["score"] = m["ra"]
    elif w_ens <= 0.0:
        m["score"] = m["rb"]
    else:
        m["score"] = w_ens * m["ra"].fillna(0.5) + (1.0 - w_ens) * m["rb"].fillna(0.5)
    return m.dropna(subset=["score"])[["date", "code", "score"]]


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot(index="date", columns="code", values="score").sort_index()


def run_one(ef, scores: pd.DataFrame, label: str) -> dict:
    sc = to_wide(scores)
    res = run_backtest(
        ef, codes=[str(c) for c in sc.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=sc, **BASE)
    m = res["metrics"]
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    tr = res.get("trades")
    turnover = np.nan
    if isinstance(tr, pd.DataFrame) and len(tr):
        turnover = float(pd.to_numeric(tr["turnover"], errors="coerce").sum()) / YEARS

    yearly = {}
    for y, seg in nav.groupby(nav.index.year):
        if len(seg) > 30:
            yearly[int(y)] = float(seg.iloc[-1] / seg.iloc[0] - 1.0) * 100

    cut = pd.Timestamp(HALF)
    h1 = nav[nav.index < cut]
    h2 = nav[nav.index >= cut]
    a1 = (h1.iloc[-1] / h1.iloc[0]) ** (YEARS / 2 / (len(h1) / 243.0)) - 1
    a2 = (h2.iloc[-1] / h2.iloc[0]) ** (YEARS / 2 / (len(h2) / 243.0)) - 1

    ann = float(m["年化收益"]) * 100
    dd = abs(float(m["最大回撤"]) * 100)
    return dict(label=label, 年化=ann, 夏普=float(m["夏普"]), 回撤=-dd,
                Calmar=ann / dd if dd else float("nan"),
                累计=float(nav.iloc[-1] / nav.iloc[0] - 1.0) * 100,
                换手=turnover, 逐年=yearly,
                前半=a1 * 100, 后半=a2 * 100, 半区差=abs(a1 - a2) * 100)


def main() -> int:
    print("加载 6 年面板（end=2026-11-24 命中缓存）...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    rows = []
    for label, w in COMBOS:
        print(f"\n>>> {label} (ens9 权重 {w})", flush=True)
        r = run_one(ef, blend(w), label)
        rows.append(r)
        print(f"    年化 {r['年化']:.2f}%  夏普 {r['夏普']:.3f}  "
              f"回撤 {r['回撤']:.2f}%  Calmar {r['Calmar']:.3f}  "
              f"半区差 {r['半区差']:.2f}pp  换手 {r['换手']:.2f}x", flush=True)

    print("\n########## 多周期集成（ens9-x 5日 / long20-20日）##########", flush=True)
    print("  %-14s %9s %8s %9s %8s %9s %8s %8s"
          % ("配置", "年化", "夏普", "回撤", "Calmar", "换手", "半区差", "累计"), flush=True)
    for r in rows:
        print("  %-14s %8.2f%% %8.3f %8.2f%% %8.3f %8.2fx %7.2fpp %7.1f%%"
              % (r["label"], r["年化"], r["夏普"], r["回撤"], r["Calmar"],
                 r["换手"], r["半区差"], r["累计"]), flush=True)

    print("\n########## 逐年收益 ##########", flush=True)
    years = sorted({y for r in rows for y in r["逐年"]})
    print("  %-14s %s" % ("配置", " ".join("%8d" % y for y in years)), flush=True)
    for r in rows:
        print("  %-14s %s" % (r["label"],
              " ".join("%7.1f%%" % r["逐年"].get(y, float("nan")) for y in years)), flush=True)

    print("\n########## 逐年胜负（对照纯 ens9）##########", flush=True)
    base = next(r for r in rows if r["label"] == "纯 ens9")
    for r in rows:
        if r is base:
            continue
        wins = sum(1 for y in years
                   if r["逐年"].get(y, -999) > base["逐年"].get(y, -999))
        print("  %-14s 胜 %d/%d 年，最差年 %+6.2f%% vs %+6.2f%%"
              % (r["label"], wins, len(years),
                 min(r["逐年"].values()) if r["逐年"] else float("nan"),
                 min(base["逐年"].values()) if base["逐年"] else float("nan")), flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  ① 主结论看 50/50 等权（零自由度）；", flush=True)
    print("  ② 权重扫描要单调且中间成平台，单点突起＝噪声；", flush=True)
    print("  ③ 必须逐年胜率过半且最差年不恶化，否则只是换押注。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
