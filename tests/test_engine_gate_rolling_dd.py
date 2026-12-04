"""`engine_gate.rolling_drawdown_stats` 单测（docs §34，缺陷 AM 的对照诊断）。

## 背景

单段 `max_drawdown` 把整段 val 窗口压成一个数，对窗口选择极度敏感：38 个
`pending_recheck` 在 val 2023-2024 的 dd 绝对值最小 0.3389（门槛 0.30 落在
分布支撑集之外 ⇒ 100% 拒绝），同一批因子在 OOS 2025-2026 中位 0.2273（只拒 4/38）。

滚动多窗口把一次观测变成 N 次观测的分布。本函数目前**只测量、不裁决**。

## 本测试守的边界

1. 已知形状的曲线算出精确 dd（先涨 20% 再跌 25%）；
2. 窗口数按 `(n - window) / step + 1` 计，`n < window` 时 `n_windows == 0`；
3. 四种退化输入（None / 空 / 全 NaN / 太短）一律返回三个 `None` 且 `n_windows == 0`
   —— 调用方据此判「诊断缺失」，**不得当作通过**；
4. 单调上涨曲线 dd 恒为 0（不是 None，是真实的零回撤）。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from alphaagent.factor.mining.delivery.engine_gate import rolling_drawdown_stats


def _known_shape() -> np.ndarray:
    """1.0 → 1.2（涨 20%）→ 0.9（自峰值跌 25%）→ 1.1。"""
    return np.concatenate([
        np.linspace(1.0, 1.2, 100),
        np.linspace(1.2, 0.9, 100),
        np.linspace(0.9, 1.1, 100),
    ])


def test_known_drawdown_is_exact():
    """覆盖完整下跌段的窗口，max dd 必须精确等于 1 - 0.9/1.2 = 0.25。"""
    out = rolling_drawdown_stats(_known_shape(), window=120, step=20)
    assert out["n_windows"] > 0
    assert out["worst"] == pytest.approx(0.25, abs=1e-6)


def test_window_count_formula():
    """n=300 / window=120 / step=20 → start ∈ {0,20,...,180} = 10 个窗口。"""
    out = rolling_drawdown_stats(_known_shape(), window=120, step=20)
    assert out["n_windows"] == (300 - 120) // 20 + 1 == 10


def test_median_le_worst():
    out = rolling_drawdown_stats(_known_shape(), window=120, step=20)
    assert out["p25"] <= out["median"] <= out["worst"]


def test_monotonic_rise_has_zero_drawdown():
    """单调上涨没有回撤，但**不是**缺失——必须是 0.0 而不是 None。"""
    out = rolling_drawdown_stats(np.linspace(1.0, 1.5, 200), window=120, step=20)
    assert out["n_windows"] == 5
    assert out["median"] == 0.0
    assert out["worst"] == 0.0
    assert out["p25"] == 0.0


@pytest.mark.parametrize(
    "nav",
    [
        None,
        np.array([]),
        np.full(200, np.nan),
        np.linspace(1.0, 1.1, 50),          # 短于 window
        np.array([1.0, 1.1]),               # 极短
    ],
)
def test_degenerate_inputs_report_missing(nav):
    """退化输入一律 n_windows=0 + 三个 None，调用方不得当通过。"""
    out = rolling_drawdown_stats(nav, window=120, step=20)
    assert out["n_windows"] == 0
    assert out["median"] is None
    assert out["worst"] is None
    assert out["p25"] is None


def test_window_below_two_rejected():
    out = rolling_drawdown_stats(np.linspace(1.0, 1.2, 100), window=1, step=1)
    assert out["n_windows"] == 0


def test_nan_tail_trimmed_before_windowing():
    """尾部 NaN 被滤掉，不制造假回撤、也不制造假窗口数。"""
    nav = np.concatenate([np.linspace(1.0, 1.1, 200), np.full(50, np.nan)])
    clean = rolling_drawdown_stats(np.linspace(1.0, 1.1, 200), window=120, step=20)
    dirty = rolling_drawdown_stats(nav, window=120, step=20)
    assert dirty["n_windows"] == clean["n_windows"]
    assert dirty["worst"] == clean["worst"]


def test_all_values_finite_in_result():
    out = rolling_drawdown_stats(_known_shape(), window=120, step=20)
    for k in ("median", "worst", "p25"):
        assert isinstance(out[k], float)
        assert math.isfinite(out[k])
