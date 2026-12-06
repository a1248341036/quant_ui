"""基准**分母口径**双参照（缺陷 HJ，docs §70.135）的回归测试。

背景：超额分子是「可买集合」（`exclude_st` / `board` / `min_am20_yuan` 收窄，
自 GG 起还剔 ST），而 `core/engine/simulate.py` 的基准一直是**全池等权**
（`elig_c = valid_close[prev] & valid_close[t]`，只问「有没有收盘价」）。
分子可买、分母全池 ⇒ 头条超额被系统性读歪（实测主板口径下基准年化差
−2.30 / +0.79 / −8.01 / −7.01 pp，符号随窗翻，不是常数偏移）。

本测试钉住四条语义：
  1. **默认口径逐位不变**：`bench` 的算式仍是全池 `elig_c`（结构性守卫）；
  2. 所有票都能排名时，`bench_candidates` 与 `bench` **逐位相同**（不引入新噪声）；
  3. 有票被 `fmat` 置 NaN（= 不可买）时，两者分叉，且方向由被剔票的收益决定；
  4. `bench_scope_diag` 只并列报两套口径，不产出「是否一致」的合成判断（纪律 125）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest
from alphaagent.factor.mining.delivery.engine_gate import bench_scope_diag


CODES = ["600000.SH", "000001.SZ", "600519.SH"]


def _frame(returns: dict[str, float], n: int = 8) -> pd.DataFrame:
    """三票面板：逐日按固定日收益复利，open=close（不引入日内腿）。"""
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for code in CODES:
        r = returns[code]
        close = 10.0 * np.cumprod(np.concatenate([[1.0], np.full(n - 1, 1.0 + r)]))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(n, 0.05),
            "amount": np.full(n, 1e9),
            "am20": np.full(n, 1e9),
            "turn20": np.full(n, 0.05),
        }))
    return pd.concat(rows, ignore_index=True)


def _run(frame: pd.DataFrame, scores: pd.DataFrame) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return run_backtest(
        frame,
        codes=list(CODES),
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=2,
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
    )


def _scores(dates: pd.DatetimeIndex, nan_codes: tuple[str, ...] = ()) -> pd.DataFrame:
    """固定分数：第一只最高；`nan_codes` 里的票分数全 NaN（= 不可买）。"""
    s = pd.DataFrame(
        {c: np.full(len(dates), 3.0 - i) for i, c in enumerate(CODES)},
        index=dates,
    )
    for c in nan_codes:
        s[c] = np.nan
    return s


def test_pool_bench_formula_unchanged():
    """结构性守卫：既有 `bench` 仍只用全池可估值掩码 `elig_c`，没被改成分母收窄。"""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
           ).read_text(encoding="utf-8")
    assert "np.where(elig_c, c2c[t], np.nan)" in src
    # 候选池掩码必须挂在 `~np.isnan(fmat[prev])` 上（与选股同一判据）。
    assert "~np.isnan(fmat[prev])" in src


def test_candidates_equal_pool_when_all_rankable():
    """所有票都能排名 ⇒ 两套基准逐位相同（第二参照不引入噪声）。"""
    frame = _frame({"600000.SH": 0.01, "000001.SZ": -0.02, "600519.SH": 0.005})
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    res = _run(frame, _scores(dates))
    bench = res["bench"]
    cand = res["bench_candidates"]
    assert cand is not None
    assert list(cand.index) == list(bench.index)
    assert np.allclose(cand.to_numpy(), bench.to_numpy(), atol=0.0, rtol=0.0)
    # 起点归 1（与既有 bench 同一兜底）
    assert cand.iloc[0] == pytest.approx(1.0)


def test_candidates_exclude_unbuyable_names():
    """被 `fmat` 置 NaN 的票不进候选池基准：方向由被剔票收益决定。"""
    # 被剔的 000001.SZ 是跌的 ⇒ 候选池基准应高于全池基准。
    frame = _frame({"600000.SH": 0.01, "000001.SZ": -0.05, "600519.SH": 0.01})
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    res = _run(frame, _scores(dates, nan_codes=("000001.SZ",)))
    bench, cand = res["bench"], res["bench_candidates"]
    assert cand.iloc[-1] > bench.iloc[-1]
    # 全池口径仍把那只跌票算进去（分母没收窄）
    assert bench.iloc[-1] < 1.0 + 1e-12

    # 反向：被剔的票是涨的 ⇒ 候选池基准更低。ids 固定，只改收益，读数必须翻面。
    frame2 = _frame({"600000.SH": 0.01, "000001.SZ": 0.05, "600519.SH": 0.01})
    res2 = _run(frame2, _scores(dates, nan_codes=("000001.SZ",)))
    assert res2["bench_candidates"].iloc[-1] < res2["bench"].iloc[-1]


def test_candidates_metrics_present():
    frame = _frame({"600000.SH": 0.01, "000001.SZ": -0.02, "600519.SH": 0.0})
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    res = _run(frame, _scores(dates))
    assert res["bench_candidates_metrics"] is not None
    assert "年化收益" in res["bench_candidates_metrics"]


def _mk_nav_bench(days: int = 250, pool: float = 0.10, cand: float = 0.20,
                  nav: float = 0.30):
    idx = pd.bdate_range("2024-01-02", periods=days)
    t = np.arange(days) / float(days)
    return (pd.Series(1.0 + nav * t, index=idx),
            pd.Series(1.0 + pool * t, index=idx),
            pd.Series(1.0 + cand * t, index=idx))


def test_bench_scope_diag_reports_both_without_verdict():
    nav, bench, cand = _mk_nav_bench()
    out = bench_scope_diag(nav, bench, cand)
    assert out["pool"] is not None and out["candidates"] is not None
    assert out["candidates"] > out["pool"]
    assert out["delta_pp"] == pytest.approx((out["candidates"] - out["pool"]) * 100.0,
                                            abs=0.01)
    # 纪律 125：不许出现「是否一致」这类合成判断。
    assert not any(k in out for k in ("consistent", "matches", "is_same", "verdict"))
    # 超额两条口径必须分开报；`nav` 共用 ⇒ Δ超额 恒等于 −Δ基准（故只报基准侧差值）
    assert out["excess_annual_pool"] is not None
    assert out["excess_annual_candidates"] is not None
    _gap = out["excess_annual_pool"] - out["excess_annual_candidates"]
    assert _gap == pytest.approx(out["delta_pp"] / 100.0, abs=0.005)


def test_bench_scope_diag_missing_candidates_is_none_not_zero():
    """结构性缺项显式：没有第二参照时报 None，绝不拿全池值冒充（纪律 79）。"""
    nav, bench, _ = _mk_nav_bench()
    out = bench_scope_diag(nav, bench, None)
    assert out["pool"] is None and out["candidates"] is None
    assert out["delta_pp"] is None
