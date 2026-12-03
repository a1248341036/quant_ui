# -*- coding: utf-8 -*-
"""补算 ens9 对中证1000 的真实 beta —— 决定 h=0.5 是"参数最优"还是"完全对冲"。

若 beta≈0.5，则 h=0.5 = 完全中性、h=1.0 = 净空头 0.5，`h` 不该被当成可调旋钮汇报，
正确表述是"**完全对冲 beta 后夏普 2.27**"。这个区别决定结论是"又一个待挑参数"
（多重比较偏差）还是"一条结构性事实"（可复现、零自由度）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.engine import run_backtest

BENCHES = ["sh000852", "sh000905", "sh000300", "sh000001"]
BASE = dict(
    capital=50000.0, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", top_n=10, spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
)


def main() -> int:
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str)
    wide = d.pivot(index="date", columns="code", values="score").sort_index()

    idx = pd.read_parquet("data/stock/index.parquet")[["date", "code", "close"]].copy()
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    idx["r"] = idx.groupby("code")["close"].pct_change()

    print("引擎回测 scale=1.0（满仓，用于取 nav）...", flush=True)
    res = run_backtest(
        ef, codes=[str(c) for c in wide.columns], factor="pred", ascending=False,
        start="2020-11-24", end="2026-11-24", external_scores=wide,
        position_scale=1.0, **BASE)
    nav = pd.Series(np.asarray(res["nav"], dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(res["dates"])))
    rp = nav.pct_change().dropna()

    print("\n########## ens9（scale=1.0）对各指数的全样本回归 ##########", flush=True)
    print("  %-10s %8s %9s %9s %9s %9s" % ("指数", "beta", "corr", "alpha年化", "t(beta)", "R²"), flush=True)
    stats = {}
    for b in BENCHES:
        rb = idx[idx["code"] == b].set_index("date")["r"].reindex(rp.index)
        m = pd.concat([rp.rename("p"), rb.rename("b")], axis=1).dropna()
        X = np.column_stack([np.ones(len(m)), m["b"].values])
        coef, *_ = np.linalg.lstsq(X, m["p"].values, rcond=None)
        resid = m["p"].values - X @ coef
        s2 = resid.var(ddof=2)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        r2 = 1 - resid.var() / m["p"].var()
        corr = m["p"].corr(m["b"])
        stats[b] = dict(beta=coef[1], corr=corr, alpha=coef[0] * 243 * 100,
                        t=coef[1] / se, r2=r2)
        print("  %-10s %8.3f %9.3f %8.2f%% %9.2f %9.4f"
              % (b, coef[1], corr, coef[0] * 243 * 100, coef[1] / se, r2), flush=True)

    print("\n########## beta 稳定性（对中证1000，逐年）##########", flush=True)
    rb = idx[idx["code"] == "sh000852"].set_index("date")["r"].reindex(rp.index)
    m = pd.concat([rp.rename("p"), rb.rename("b")], axis=1).dropna()
    print("  %-6s %8s %9s %9s %9s" % ("年份", "beta", "corr", "策略年化", "中证1000"), flush=True)
    for y, g in m.groupby(m.index.year):
        if len(g) < 100:
            continue
        beta = np.polyfit(g["b"], g["p"], 1)[0]
        print("  %-6d %8.3f %9.3f %8.2f%% %8.2f%%"
              % (y, beta, g["p"].corr(g["b"]),
                 ((1 + g["p"]).prod() ** (243 / len(g)) - 1) * 100,
                 ((1 + g["b"]).prod() ** (243 / len(g)) - 1) * 100), flush=True)

    print("\n########## 结论 ##########", flush=True)
    b852 = stats["sh000852"]
    print("  ens9 对中证1000：beta=%.3f  corr=%.3f  R²=%.4f  alpha=%.2f%%/年"
          % (b852["beta"], b852["corr"], b852["r2"], b852["alpha"]), flush=True)
    print("  => h=%.2f 即为完全对冲 beta；h=1.0 则是净空头 %.2f。"
          % (b852["beta"], 1 - b852["beta"]), flush=True)
    print("  R²=%.4f 说明市场 beta 只解释策略日收益的 %.1f%%——这是对冲能"
          "降波动而不降收益的直接证据。" % (b852["r2"], b852["r2"] * 100), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
