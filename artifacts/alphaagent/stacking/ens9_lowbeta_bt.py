# -*- coding: utf-8 -*-
"""5 万本金可执行的 β 削减：候选池内按个股 β 二次排序。

## 为什么这是本轮对用户真正有用的那条

`ens9_beta_hedge.py` 的夏普 2.27 需要 IM 期货，一手 ≈ 120 万名义 / 14.4 万保证金，
**5 万本金一手都开不了**。本脚本走另一条路：

    在 ens9 的 top-P 候选池里，按个股 β 升序挑 10 只

零资金占用、零额外交易成本（换手率不变，只是**换人**）、5 万完全可执行。

## 为什么它有空间（`ens9_lowbeta_select.py` 的实测）

    ens9 top10 平均 β = 0.660，但 top50 的 β 跨度达 0.671（p10 0.411 / p90 1.082）
    top50 里 β 最低 10 只：β=0.382（Δβ −0.278），**ens9 分数只掉 1.0%**，名次仅 22
    top100 低β10：β=0.320（Δβ −0.340），分数掉 2.2%，名次 42

根因：**ens9 的"低波"倾斜 ≠ "低 β"**。同属低波组的两只票，β 可以差一倍；
而 pct rank 把第 11~50 名的分数差异压平了（0.9859 vs 0.9964）。所以换人几乎不损失
分数，却拿掉 0.28 的 β。

## 判据（守死，`pool` 是暴露旋钮不是待挑参数）

`pool` 与 `position_scale` 同类：越大 = 削 β 越多，是**连续暴露参数**不是"选最优"。
所以判据不是"看哪个 pool 夏普最高"，而是：

- ① **单调性**：pool 增大 → 回撤必须单调改善、年化不能断崖（掉幅 < 15%）；
- ② **平台**：相邻 pool 的夏普差异要小于 pool 与基准的差异，否则是噪声；
- ③ **逐年胜率**：对基准逐年胜率 ≥ 4/6，且**最差年不得恶化**；
- ④ 主结论取 **pool=50**（β 跨度实测 p10~p90 正好覆盖、名次仅 22、分数保留 99%），
  不取夏普最高的那档。

## 实现

构造新的日频分数矩阵：每月用**该月最后交易日的** ens9 top-P + β 升序选出 10 只，
选中票分数置顶（1.0 递减），其余票保留 `ens9 原分 × 0.5`（保持相对序，
这样 `reject_fallback` 顺延时仍按 ens9 质量顺延，不会落到垃圾票）。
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
BETA_WIN = 250
BENCH = "sh000852"
POOLS = [30, 50, 100]
TOP_N = 10
SCALES = [1.0, 0.8]

BASE = dict(
    capital=50000.0, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=TOP_N, spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def rolling_beta(panel) -> pd.DataFrame:
    close = panel["adj_close"].unstack("instrument").sort_index()
    close = close.loc[:, ~close.columns.duplicated()]
    r = close.pct_change(fill_method=None).astype("float32")
    del close
    idx = pd.read_parquet("data/stock/index.parquet")[["date", "code", "close"]]
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    idx = idx[idx["code"] == BENCH].set_index("date")["close"].sort_index()
    b = idx.pct_change(fill_method=None).reindex(r.index).astype("float32")
    w = BETA_WIN
    mp = int(w * 0.8)
    mb = b.rolling(w, min_periods=mp).mean()
    vb = (b * b).rolling(w, min_periods=mp).mean() - mb * mb
    mr = r.rolling(w, min_periods=mp).mean()
    mrb = r.mul(b, axis=0).rolling(w, min_periods=mp).mean()
    beta = (mrb - mr.mul(mb, axis=0)).div(vb, axis=0)
    beta.columns = beta.columns.astype(str).str.extract(r"(\d{6})", expand=False).to_numpy()
    return beta.loc[:, ~pd.Index(beta.columns).duplicated()]


def build_scores(score: pd.DataFrame, beta: pd.DataFrame, pool: int) -> pd.DataFrame:
    """每月按 ens9 top-pool + β 升序选 TOP_N，选中的置顶，其余按 ens9 原分 ×0.5 保序。"""
    s = score.copy()
    # 每月最后一个有分数的交易日作为决策日
    last = s.groupby(s["date"].dt.to_period("M"))["date"].transform("max")
    is_dec = (s["date"] == last)
    out = s[["date", "code"]].copy()
    out["score"] = s["score"].to_numpy() * 0.5

    dec = s[is_dec].copy()
    if dec.empty:
        return out
    # 每个决策日：top-pool by ens9，再 β 升序取 TOP_N
    pick_rows = []
    for dt, g in dec.groupby("date"):
        if dt not in beta.index:
            continue
        bb = beta.loc[dt]
        g = g.assign(beta=g["code"].map(bb)).dropna(subset=["beta"])
        if len(g) < TOP_N:
            continue
        top = g.nlargest(pool, "score").nsmallest(TOP_N, "beta")
        pick_rows.append(pd.DataFrame({"date": dt, "code": top["code"].to_numpy()}))
    if not pick_rows:
        return out
    picks = pd.concat(pick_rows, ignore_index=True)
    picks["prio"] = 1.0

    # 决策日当天的分数用 pick 覆盖（引擎 monthly 只看月初前一日的分数，
    # 所以把整月都覆盖成同一批票最稳）
    dec_period = dec[["date"]].copy()
    dec_period["period"] = dec_period["date"].dt.to_period("M")
    pmap = dict(zip(dec_period["period"], dec_period["date"]))
    out["period"] = out["date"].dt.to_period("M")
    out["dec"] = out["period"].map(pmap)
    picked = set(zip(picks["date"], picks["code"]))
    mask = [(d, c) in picked for d, c in zip(out["dec"], out["code"])]
    out.loc[mask, "score"] = 1.0
    # 选中内部按 ens9 原分微调序，保证 top_n 截断时不会截掉低分那只
    orig = s.set_index(["date", "code"])["score"]
    idx = pd.MultiIndex.from_arrays([out.loc[mask, "dec"], out.loc[mask, "code"]])
    out.loc[mask, "score"] = 1.0 + orig.reindex(idx).to_numpy() * 1e-6
    return out.drop(columns=["period", "dec"])


def run_one(ef, sc: pd.DataFrame, scale: float, label: str) -> dict:
    wide = sc.pivot(index="date", columns="code", values="score").sort_index()
    res = run_backtest(
        ef, codes=[str(c) for c in wide.columns], factor="pred", ascending=False,
        start=FULL[0], end=FULL[1], external_scores=wide,
        position_scale=scale, **BASE)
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
    h1, h2 = nav[nav.index < cut], nav[nav.index >= cut]
    a1 = (h1.iloc[-1] / h1.iloc[0]) ** (YEARS / 2 / (len(h1) / 243.0)) - 1
    a2 = (h2.iloc[-1] / h2.iloc[0]) ** (YEARS / 2 / (len(h2) / 243.0)) - 1
    ann = float(m["年化收益"]) * 100
    dd = abs(float(m["最大回撤"]) * 100)
    print(f"    {label}: 年化 {ann:.2f}%  夏普 {float(m['夏普']):.3f}  "
          f"回撤 -{dd:.2f}%  Calmar {ann/dd:.3f}  换手 {turnover:.2f}x  半区差 "
          f"{abs(a1-a2)*100:.2f}pp", flush=True)
    return dict(label=label, scale=scale, 年化=ann, 夏普=float(m["夏普"]),
                回撤=-dd, Calmar=ann / dd, 换手=turnover, 逐年=yearly,
                半区差=abs(a1 - a2) * 100)


def main() -> int:
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    print("  算滚动 beta...", flush=True)
    beta = rolling_beta(panel)
    print(f"  beta {beta.shape}", flush=True)

    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    d = d.dropna(subset=["code"])

    rows = []
    for scale in SCALES:
        print(f"\n>>> scale={scale}", flush=True)
        rows.append(run_one(ef, d, scale, f"基准 top10 s{scale}"))
        for pool in POOLS:
            print(f"  构造 pool={pool} 的低β10 分数...", flush=True)
            sc = build_scores(d, beta, pool)
            rows.append(run_one(ef, sc, scale, f"低β10 pool{pool} s{scale}"))

    print("\n########## 候选池低β选股 vs 基准 ##########", flush=True)
    print("  %-20s %9s %8s %9s %8s %8s %8s"
          % ("配置", "年化", "夏普", "回撤", "Calmar", "换手", "半区差"), flush=True)
    for r in rows:
        print("  %-20s %8.2f%% %8.3f %8.2f%% %8.3f %7.2fx %7.2fpp"
              % (r["label"], r["年化"], r["夏普"], r["回撤"], r["Calmar"],
                 r["换手"], r["半区差"]), flush=True)

    print("\n########## 逐年 ##########", flush=True)
    years = sorted({y for r in rows for y in r["逐年"]})
    print("  %-20s %s" % ("配置", " ".join("%8d" % y for y in years)), flush=True)
    for r in rows:
        print("  %-20s %s" % (r["label"],
              " ".join("%7.1f%%" % r["逐年"].get(y, float("nan")) for y in years)), flush=True)

    print("\n########## 逐档判据（对同 scale 基准）##########", flush=True)
    for scale in SCALES:
        base = next(r for r in rows if r["label"] == f"基准 top10 s{scale}")
        print(f"  --- scale={scale} 基准 {base['年化']:.2f}%/{base['夏普']:.3f}/"
              f"{base['回撤']:.2f}% ---", flush=True)
        for pool in POOLS:
            r = next(x for x in rows if x["label"] == f"低β10 pool{pool} s{scale}")
            wins = sum(1 for y in years
                       if r["逐年"].get(y, -999) > base["逐年"].get(y, -999))
            worst_r = min(r["逐年"].values()) if r["逐年"] else float("nan")
            worst_b = min(base["逐年"].values()) if base["逐年"] else float("nan")
            print("    pool%-4d Δ年化 %+6.2fpp  Δ夏普 %+.3f  Δ回撤 %+6.2fpp  "
                  "逐年胜 %d/%d  最差年 %+.1f%% vs %+.1f%%"
                  % (pool, r["年化"] - base["年化"], r["夏普"] - base["夏普"],
                     r["回撤"] - base["回撤"], wins, len(years), worst_r, worst_b), flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  ① 单调性：pool 增大→回撤单调改善、年化掉幅 <15%；", flush=True)
    print("  ② 平台：相邻 pool 夏普差 < pool 与基准差；", flush=True)
    print("  ③ 逐年胜率 ≥4/6 且最差年不恶化；", flush=True)
    print("  ④ 主结论取 pool=50（覆盖 β 跨度、名次 22、分数保留 99%），不取最高夏普档。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
