"""引擎基准估值边界（缺陷 EJ 正解）的回归测试。

背景：现金/整手路径的净值是**收盘对收盘**（`nav[t] = (cash + Σ shares·close[t]) / capital`），
而基准一直用 `o2o = open_ff.pct_change()`（**开盘对开盘**）。两者跨的区间不同
（o2o(t) = 日内(t−1)+隔夜(t)，c2c(t) = 隔夜(t)+日内(t)），只共用隔夜腿 ⇒
「超额」里混进一天错位的日内噪声：实测 σ 37.47% → 16.51%（2.27 倍），
z +0.95 → +2.07（§70.61）。

本测试用合成面板钉住三条语义：
  1. 默认（`bench_basis_cash="close"`）⇒ 基准日增量 == 等权**收盘对收盘**池收益；
  2. 显式 `"open"` ⇒ 回到旧口径（等权开盘对开盘），且两组读数确实不同（阳性对照）；
  3. 权重连续路径（`cash_mode=False`）不受本开关影响 —— 那条路径的净值本来就是按
     o2o 复利，基准继续走 o2o 才同口径。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.engine import run_backtest

CODES = ["600000.SH", "600001.SH", "600002.SH"]


def _frame() -> pd.DataFrame:
    """三票面板：open 与 close 走势不同，使 o2o 池 ≠ c2c 池。"""
    n = 12
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for i, code in enumerate(CODES):
        base = 10.0 + i
        close = base * np.array([1.00, 1.01, 1.03, 1.02, 1.05, 1.04,
                                 1.06, 1.08, 1.07, 1.09, 1.10, 1.12])
        # open 取前一日 close 与当日 close 之间：制造独立的隔夜/日内分解
        openp = base * np.array([1.00, 1.00, 1.02, 1.03, 1.01, 1.06,
                                 1.03, 1.07, 1.09, 1.06, 1.10, 1.09])
        rows.append(pd.DataFrame({
            "date": dates,
            "code": code,
            "open": openp,
            "high": np.maximum(openp, close),
            "low": np.minimum(openp, close),
            "close": close,
            "turnover": np.full(n, 0.05),
            "amount": np.full(n, 1e9),
            "am20": np.full(n, 1e9),
            "turn20": np.full(n, 0.05),
            "adjfactor": np.ones(n),
        }))
    return pd.concat(rows, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)


def _run(frame: pd.DataFrame, basis: str | None, cash_mode: bool = True) -> pd.Series:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = pd.DataFrame(1.0, index=dates, columns=CODES)
    kw = {} if basis is None else {"bench_basis_cash": basis}
    res = run_backtest(
        frame,
        codes=list(CODES),
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=1,
        freq="daily",
        warmup_days=0,
        external_scores=scores,
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=0.0,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
        cash_mode=cash_mode,
        **kw,
    )
    bench = res["bench"]
    return bench if isinstance(bench, pd.Series) else pd.Series(
        np.asarray(bench, dtype=float), index=pd.to_datetime(res["dates"]))


def _expected(frame: pd.DataFrame, field: str) -> pd.Series:
    px = frame.pivot_table(index="date", columns="code", values=field, aggfunc="last")
    px = px.sort_index()
    return (px / px.shift(1) - 1.0).mean(axis=1).dropna()


def _daily(bench: pd.Series) -> pd.Series:
    return bench.pct_change().dropna()


def _max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.intersection(b.index)
    return float(np.nanmax(np.abs(a.loc[idx].to_numpy() - b.loc[idx].to_numpy())))


def test_default_bench_is_close_to_close() -> None:
    frame = _frame()
    got = _daily(_run(frame, None))
    want = _expected(frame, "close")
    assert _max_abs_diff(got, want) < 1e-12


def test_explicit_open_restores_old_basis() -> None:
    frame = _frame()
    got = _daily(_run(frame, "open"))
    want = _expected(frame, "open")
    assert _max_abs_diff(got, want) < 1e-12


def test_two_bases_are_measurably_different() -> None:
    """阳性对照：夹具必须让 o2o 池与 c2c 池分得开，否则上两条测试没有分辨力。"""
    frame = _frame()
    c2c_pool = _expected(frame, "close")
    o2o_pool = _expected(frame, "open")
    diff = (c2c_pool - o2o_pool).abs()
    assert float(diff.max()) > 1e-3
    assert float(c2c_pool.corr(o2o_pool)) < 0.99


def test_weight_path_keeps_o2o_bench() -> None:
    """权重连续路径的净值按 o2o 复利 ⇒ 基准仍取 o2o（不可被本开关改掉）。"""
    frame = _frame()
    got = _daily(_run(frame, "close", cash_mode=False))
    want = _expected(frame, "open")
    assert _max_abs_diff(got, want) < 1e-12
