"""core.metrics.compute_excess_profile 的单测（docs §40/§41 缺陷 BC 替代判据）。

核心命题：`超额年化` 被窗口长度放大（244/交易日数），同一条净值在 183 天与
730 天窗口上会报出完全不同的数；`累计超额` 不做年化，因此跨窗口可比。

这组测试把那句话钉成可执行断言：同一个策略、同样的累计超额，两个窗口的
超额年化可以差 20pp 以上，而累计超额差不到 0.1pp。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.metrics import compute_excess_metrics, compute_excess_profile


def _nav(levels: list[float], index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(levels, index=index, dtype=float)


def _straight(total: float, index: pd.DatetimeIndex) -> pd.Series:
    """按几何复利长成 total（如 0.42 = 涨 42%），日收益恒定。"""
    return pd.Series(np.power(1.0 + total, np.linspace(0.0, 1.0, len(index))), index=index)


def test_cumulative_excess_is_window_invariant():
    """同一策略两个窗口：超额年化差 >20pp，累计超额差 <0.1pp。

    这就是 §41.6 方案 B 的全部理由——把判据从年化换成累计。
    """
    idx_short = pd.date_range("2024-07-01", "2024-12-31", freq="B")   # 183 天
    idx_long = pd.date_range("2023-01-01", "2024-12-31", freq="B")    # 730 天
    nav_s, bench_s = _straight(0.42, idx_short), _straight(0.70, idx_short)
    nav_l, bench_l = _straight(0.42, idx_long), _straight(0.70, idx_long)

    ann_s = compute_excess_metrics(nav_s, bench_s)["超额年化"]
    ann_l = compute_excess_metrics(nav_l, bench_l)["超额年化"]
    cum_s = compute_excess_profile(nav_s, bench_s)["累计超额"]
    cum_l = compute_excess_profile(nav_l, bench_l)["累计超额"]

    # 年化：短窗口放大，两窗口差 20pp 以上
    assert abs(ann_s - ann_l) > 0.20
    # 累计：几乎相同
    assert cum_s == pytest.approx(cum_l, abs=1e-3)
    # 两者都显著为负（组合跑输基准）
    assert ann_s < 0 and cum_s < 0


def test_cumulative_excess_matches_manual_ratio():
    """累计超额 = (nav末/nav初) / (bench末/bench初) - 1。"""
    idx = pd.date_range("2024-01-02", periods=40, freq="B")
    nav = _nav(list(np.linspace(1.0, 1.20, 40)), idx)
    bench = _nav(list(np.linspace(1.0, 1.10, 40)), idx)
    prof = compute_excess_profile(nav, bench)
    expected = (1.20 / 1.0) / (1.10 / 1.0) - 1
    assert prof["累计超额"] == pytest.approx(expected, abs=1e-12)


def test_monthly_win_rate_on_monotonic_underperformance():
    """基准一路领先 ⇒ 每个月超额都为负 ⇒ 月度胜率 0。"""
    idx = pd.date_range("2024-01-02", "2024-12-31", freq="B")
    prof = compute_excess_profile(_straight(0.05, idx), _straight(0.50, idx))
    assert prof["覆盖月数"] >= 10
    assert prof["月度超额胜率"] == pytest.approx(0.0)
    assert prof["超额最差月"] < 0
    assert prof["月度超额均值"] < 0


def test_monthly_win_rate_on_monotonic_outperformance():
    """反过来，组合一路领先 ⇒ 胜率 1。"""
    idx = pd.date_range("2024-01-02", "2024-12-31", freq="B")
    prof = compute_excess_profile(_straight(0.50, idx), _straight(0.05, idx))
    assert prof["月度超额胜率"] == pytest.approx(1.0)
    assert prof["累计超额"] > 0


def test_excess_drawdown_uses_active_nav():
    """超额最大回撤量的是相对基准的失血，用 active_nav 而不是原始 nav。"""
    idx = pd.date_range("2024-01-02", periods=30, freq="B")
    # 组合先跌后涨回到原点；基准一路上涨 ⇒ 超额最大回撤约 -10%
    nav = _nav([1.0] * 15 + [0.9] * 5 + [1.0] * 10, idx)
    bench = _nav(list(np.linspace(1.0, 1.10, 30)), idx)
    prof = compute_excess_profile(nav, bench)
    assert prof["超额最大回撤"] < -0.05
    # 组合自身最大回撤只有 -10%，超额回撤应更深（叠加基准上涨）
    assert prof["超额最大回撤"] < -0.10


def test_short_input_returns_none_not_crash():
    """不足两个点时不编造，全部返回 None / 0。"""
    idx = pd.date_range("2024-01-02", periods=1, freq="B")
    prof = compute_excess_profile(_nav([1.0], idx), _nav([1.0], idx))
    assert prof["累计超额"] is None
    assert prof["超额最大回撤"] is None
    assert prof["月度超额胜率"] is None
    assert prof["覆盖月数"] == 0


def test_non_datetime_index_skips_monthly():
    """索引不是日期时不猜月度，累计超额仍然给。"""
    nav = pd.Series([1.0, 1.10, 1.20])
    bench = pd.Series([1.0, 1.05, 1.10])
    prof = compute_excess_profile(nav, bench)
    assert prof["累计超额"] == pytest.approx((1.20 / 1.0) / (1.10 / 1.0) - 1, abs=1e-12)
    assert prof["月度超额胜率"] is None
    assert prof["覆盖月数"] == 0


def test_profile_keys_are_stable():
    """键名是下游 report.json 的契约，改名会静默丢字段。"""
    idx = pd.date_range("2024-01-02", "2024-06-28", freq="B")
    prof = compute_excess_profile(_straight(0.10, idx), _straight(0.05, idx))
    assert set(prof) == {
        "累计超额", "超额最大回撤", "月度超额胜率",
        "月度超额均值", "月度超额中位", "超额最差月", "覆盖月数",
    }
