# -*- coding: utf-8 -*-
"""第 5 轮：用真实市场 IV（QVIX）与真实可交易合约重估期权保护（第 20 条的诚实化）。

第 4 轮的三处不诚实，本轮逐个消掉：
  ① 成本用 `bench 实现波动 × 1.10` —— 是 BS 模型假设，不是盘口价。
     本轮换成「中金所公布的 QVIX 隐含波动率指数」日频真实值。
  ② put 打在「组合自己的 NAV」或「中证1000 指数」上 —— 这两个标的都没有期权。
     510500 期权 2022-09-19 才上市，510300 期权 2019-12-23 上市。
     本轮只允许买真实存在的合约，并显式量化「标的错配」的代价。
  ③ 全窗口 2020-11~2026-11 买 510500 put —— 前 480 个交易日该合约不存在。
     本轮分两个窗口：全窗口只允许 510300 put；510500 put 从上市日起算。

判据不变：年化(+2.4 打新/现金端) >= 40% 且 回撤 <= -20%。

输出：
  data/stock/ens9_base_s08.parquet         基础 nav/bench（后续轮次直接复用，不再重跑回测）
  data/stock/ens9_index_put_real.parquet   各臂结果
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alphaagent.data.adapters import cnequity as cne  # noqa: E402
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame  # noqa: E402
from core.data.panel import load_pred_scores  # noqa: E402
from core.engine import run_backtest  # noqa: E402
from ens9_option_protection import BASE, FULL, bs_call, bs_put, metrics  # noqa: E402

warnings.filterwarnings("ignore")

UNCOUNTED = 2.4                 # 打新 +2.0 + 现金端 +0.4
NAV_CACHE = Path("data/stock/ens9_base_s08.parquet")
QVIX = Path("data/stock/qvix_multi.parquet")
IDX = Path("data/stock/index_3.parquet")
OUT = Path("data/stock/ens9_index_put_real.parquet")


# ───────────────────────── 基础净值 ─────────────────────────
def base_nav() -> pd.DataFrame:
    if NAV_CACHE.exists():
        df = pd.read_parquet(NAV_CACHE)
        print("[cache] %s  %s ~ %s  %d 日" %
              (NAV_CACHE.name, df.index[0].date(), df.index[-1].date(), len(df)), flush=True)
        return df
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel
    ens = load_pred_scores(channel="ens9")
    res = run_backtest(ef, codes=[str(c) for c in ens.columns], factor="pred",
                       ascending=False, start=FULL[0], end=FULL[1],
                       external_scores=ens, position_scale=0.8, **BASE)
    df = pd.DataFrame({"nav": res["nav"], "bench": res["bench"]}).dropna()
    df.to_parquet(NAV_CACHE)
    print("[new] 落盘 %s  %d 日" % (NAV_CACHE, len(df)), flush=True)
    return df


# ───────────────────────── 期权叠加 ─────────────────────────
def overlay(nav: pd.Series, px: pd.Series, iv_pct: pd.Series, k_put: float,
            mult: float, tenor: int, iv_bump: float = 1.0) -> pd.Series:
    """put 买在真实标的 px 上，sig 用真实 IV（iv_pct，百分数）。

    nav/px/iv_pct 必须已对齐到同一 index。连续缺 IV 的日子用 px 的实现波动回填
    （只在期权上市初期/数据空洞时发生，会打印占比）。
    """
    idx = nav.index
    p = px.reindex(idx).ffill()
    ret = p.pct_change()
    rv = (ret.rolling(250, min_periods=60).std() * math.sqrt(252)).clip(0.10, 1.50)
    iv = (iv_pct.reindex(idx) / 100.0).where(lambda s: s > 0.02)
    gap = float(iv.isna().mean())
    iv = iv.fillna(rv).bfill().fillna(0.25).clip(0.08, 2.00) * iv_bump

    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}

    delta = np.zeros(len(idx))
    carry = 0.0
    for j, d0 in enumerate(roll):
        i0 = pos[d0]
        i1 = pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1
        if i1 <= i0:
            continue
        P0 = float(p.iloc[i0])
        N = float(nav.iloc[i0])
        if not np.isfinite(P0) or not np.isfinite(N) or P0 <= 0 or N <= 0:
            continue
        units = mult * N / P0
        v_iv = float(iv.iloc[i0])
        T_full = max((idx[i1] - idx[i0]).days or 30, 1) / 365.0
        prem = bs_put(1.0, k_put, T_full, v_iv) * P0 * units
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = float(p.iloc[i]) / P0
            if not np.isfinite(S):
                S = 1.0
            v = bs_put(S, k_put, T_rem, v_iv) * P0 * units
            delta[i] = carry + (v - prem)
        carry = delta[i1]
    return nav + pd.Series(delta, index=idx), gap


def row(tag, p, extra=None):
    m = metrics(p)
    if not m:
        print("  [skip] %-34s metrics 为空" % tag, flush=True)
        return None
    d = dict(arm=tag, **{k: m[k] for k in ("年化", "夏普", "波动", "回撤",
                                           "Calmar", "最差年", "正年", "总年")})
    d["年化p"] = d["年化"] + UNCOUNTED
    d["pass"] = bool(d["年化p"] >= 40.0 and d["回撤"] <= -20.0)
    if extra:
        d.update(extra)
    print("  %-34s 年化 %6.2f%% (+2.4=%6.2f%%) 夏普 %5.3f 波动 %5.2f%% 回撤 %7.2f%% "
          "Calmar %5.3f 最差年 %6.2f%% 正年 %d/%d %s"
          % (tag, d["年化"], d["年化p"], d["夏普"], d["波动"], d["回撤"],
             d["Calmar"], d["最差年"], d["正年"], d["总年"],
             "<<< PASS" if d["pass"] else ""), flush=True)
    return d


def main() -> int:
    df = base_nav()
    nav_all, bench_all = df["nav"], df["bench"]

    ix = pd.read_parquet(IDX)
    qv = pd.read_parquet(QVIX)
    for c in ix.columns:
        ix[c] = ix[c].astype(float)
    hs300, csi500, csi1000 = ix["hs300"], ix["csi500"], ix["csi1000"]

    print("\n########## 标的可得性（硬约束）##########")
    print("  510300 期权（沪深300）QVIX: %s ~ %s  %d 日"
          % (qv["q300"].dropna().index[0].date(), qv["q300"].dropna().index[-1].date(),
             qv["q300"].notna().sum()))
    print("  510500 期权（中证500）QVIX: %s ~ %s  %d 日"
          % (qv["q500"].dropna().index[0].date(), qv["q500"].dropna().index[-1].date(),
             qv["q500"].notna().sum()))
    print("  中证1000 无期权 → 组合必然只能用别人的标的对冲（标的错配无法消除）")

    print("\n########## 标的错配有多大（日收益回归）##########")
    r_nav = nav_all.pct_change()
    for tag, s in (("hs300", hs300), ("csi500", csi500), ("csi1000", csi1000)):
        r = s.reindex(nav_all.index).ffill().pct_change()
        j = pd.concat([r_nav.rename("p"), r.rename("m")], axis=1).dropna()
        beta = float(np.polyfit(j["m"], j["p"], 1)[0])
        print("  vs %-7s corr %.3f  beta %.3f  R2 %.3f  年化波动 %.2f%%"
              % (tag, j["p"].corr(j["m"]), beta, j["p"].corr(j["m"]) ** 2,
                 j["m"].std() * math.sqrt(252) * 100))

    # ── 分窗口 ──
    W_FULL = ("2020-11-24", "2026-11-24")
    W_500 = ("2022-09-19", "2026-11-24")
    rows = []

    for wname, (a, b), put_px, put_iv, arms in (
            ("FULL", W_FULL, hs300, qv["q300"], "hs300"),
            ("500LIVE", W_500, csi500, qv["q500"], "csi500"),
    ):
        nav = nav_all.loc[a:b]
        m0 = metrics(nav)
        print("\n########## 窗口 %s  %s ~ %s  (%d 日) ##########" % (wname, a, b, len(nav)))
        print("  基线（无保护）: 年化 %.2f%% (+2.4=%.2f%%) 夏普 %.3f 回撤 %.2f%% Calmar %.3f"
              % (m0["年化"], m0["年化"] + UNCOUNTED, m0["夏普"], m0["回撤"], m0["Calmar"]),
              flush=True)
        rows.append({"arm": "%s | 基线" % wname, **{k: m0[k] for k in (
            "年化", "夏普", "波动", "回撤", "Calmar", "最差年", "正年", "总年")},
            "年化p": m0["年化"] + UNCOUNTED,
            "pass": bool(m0["年化"] + UNCOUNTED >= 40.0 and m0["回撤"] <= -20.0)})

        # 各臂：真实 IV 基准 / 模型价基准（对照） / 真实 IV x1.15 压力
        for tag, ivsrc, bump in (
                ("真实QVIX", put_iv, 1.00),
                ("真实QVIXx1.15", put_iv, 1.15),
                ("模型rv*1.10", None, 1.10),
        ):
            for tenor in (3, 6):
                for k in (1.00, 0.95, 0.90):
                    if ivsrc is None:
                        q = put_px.reindex(nav.index).ffill().pct_change()
                        rv = (q.rolling(250, min_periods=60).std()
                              * math.sqrt(252)).bfill().fillna(0.25)
                        p, gap = overlay(nav, put_px, rv * 100.0, k, 1.0, tenor, 1.10)
                    else:
                        p, gap = overlay(nav, put_px, ivsrc, k, 1.0, tenor, bump)
                    if (p <= 0).any():
                        print("  [skip] %s %dM put%3.0f 净值归零" % (tag, tenor, k * 100))
                        continue
                    r = row("%s | %s | %s %dM put%3.0f"
                            % (wname, tag, arms, tenor, k * 100), p,
                            {"window": wname, "ivsrc": tag, "underlying": arms,
                             "tenor": tenor, "strike": k * 100,
                             "iv_gap": round(gap, 4)})
                    if r:
                        rows.append(r)

    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    print("\n落盘 %s (%d 行)" % (OUT, len(out)), flush=True)

    ok = out[out["pass"].astype(bool)]
    print("\n########## 判据：年化(含+2.4) >= 40%% 且 回撤 <= -20%% ##########")
    if ok.empty:
        print("  无任何配置通过")
    else:
        print(ok[["arm", "年化", "年化p", "夏普", "回撤", "Calmar",
                  "最差年", "正年"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
