"""事件驱动引擎（`core.event_engine.runner`）基准估值边界的回归测试。

背景：事件引擎的净值同样是**收盘对收盘**——循环末尾 `ctx.mark_to_market(t, close_mat[t])`
后取 `nav[t] = ctx.portfolio_value / capital`；而基准一直是 `o2o = open_ff.pct_change()`
（开盘对开盘）。两者跨的区间不同（`o2o(t) = 日内(t−1)+隔夜(t)`，`c2c(t) = 隔夜(t)+日内(t)`），
只共用隔夜腿 ⇒ 超额里混进一天错位的日内噪声 —— 这是主引擎缺陷 EJ（§70.61/§70.62）的
**第二处**，本项目回测页 / 聚宽复现 / 模拟盘都走这条链路。

本测试用合成面板钉住三条语义（策略全程不交易，净值恒为 1，只观察基准）：
  1. 默认（`bench_basis="close"`）⇒ 基准日增量 == 等权**收盘对收盘**池收益；
  2. 显式 `"open"` ⇒ 回到旧口径（等权开盘对开盘），两组读数确实不同（阳性对照）；
  3. 未知取值 ⇒ 可见告警并回退 `"close"`（纪律⑭：降级不得静默）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.event_engine import EventStrategy, run_event_backtest

CODES = ["600000.SH", "600001.SH", "600002.SH"]


class _NoTrade(EventStrategy):
    """全程不下单：nav ≡ 1，只让基准单独跑。"""

    def on_bar(self, ctx, bar):  # noqa: D401 - 故意空实现
        return None


def _frame() -> pd.DataFrame:
    """三票面板：open 与 close 走势刻意不同，使 o2o 池 ≠ c2c 池。"""
    n = 12
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for i, code in enumerate(CODES):
        base = 10.0 + i
        close = base * np.array([1.00, 1.01, 1.03, 1.02, 1.05, 1.04,
                                 1.06, 1.08, 1.07, 1.09, 1.10, 1.12])
        openp = base * np.array([1.00, 1.00, 1.02, 1.03, 1.01, 1.06,
                                 1.03, 1.07, 1.09, 1.06, 1.10, 1.09])
        rows.append(pd.DataFrame({
            "date": dates,
            "code": code,
            "open": openp,
            "close": close,
            "turnover": np.full(n, 0.05),
            "am20": np.full(n, 1e9),
        }))
    return pd.concat(rows, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)


def _run(frame: pd.DataFrame, basis: str | None = None) -> pd.Series:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    kw = {} if basis is None else {"bench_basis": basis}
    res = run_event_backtest(
        frame,
        codes=list(CODES),
        strategy_class=_NoTrade,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        buy_cost=0.0,
        sell_cost=0.0,
        slippage_bps=0.0,
        limit_flags=False,
        amount_q=0.0,
        **kw,
    )
    nav = res["nav"]
    assert float(np.nanmax(np.abs(np.asarray(nav, dtype=float) - 1.0))) == 0.0  # 不交易守卫
    bench = res["bench"]
    return bench if isinstance(bench, pd.Series) else pd.Series(
        np.asarray(bench, dtype=float), index=pd.to_datetime(res["dates"]))


def _expected(frame: pd.DataFrame, field: str) -> pd.Series:
    px = frame.pivot_table(index="date", columns="code", values=field, aggfunc="last").sort_index()
    return (px / px.shift(1) - 1.0).mean(axis=1).dropna()


def _daily(bench: pd.Series) -> pd.Series:
    return bench.pct_change().dropna()


def _max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.intersection(b.index)
    return float(np.nanmax(np.abs(a.loc[idx].to_numpy() - b.loc[idx].to_numpy())))


def test_default_bench_is_close_to_close() -> None:
    got = _daily(_run(_frame()))
    want = _expected(_frame(), "close")
    assert _max_abs_diff(got, want) < 1e-12


def test_explicit_open_restores_old_basis() -> None:
    frame = _frame()
    got = _daily(_run(frame, "open"))
    want = _expected(frame, "open")
    assert _max_abs_diff(got, want) < 1e-12


def test_two_bases_are_measurably_different() -> None:
    """阳性对照：夹具必须让 o2o 池与 c2c 池分得开，否则前两条没有分辨力。"""
    frame = _frame()
    c2c_pool, o2o_pool = _expected(frame, "close"), _expected(frame, "open")
    assert float((c2c_pool - o2o_pool).abs().max()) > 1e-3
    assert float(c2c_pool.corr(o2o_pool)) < 0.99


def test_unknown_basis_warns_and_falls_back_to_close(capsys: pytest.CaptureFixture) -> None:
    frame = _frame()
    got = _daily(_run(frame, "close_to_close"))
    want = _expected(frame, "close")
    assert _max_abs_diff(got, want) < 1e-12
    assert "bench_basis" in capsys.readouterr().out
