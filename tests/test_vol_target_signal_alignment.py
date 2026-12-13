# -*- coding: utf-8 -*-
"""缺陷 S5：vol targeting 的 σ_p 窗口曾按**调用顺序**消费信号日 ⇒ 漏一次调用即错位。

修前 `PortfolioBuilder._consume_signal_slice()` 只吃游标（`_vol_cursor`），隐含
「每次调仓恰好调用一次 build_targets」这个前提，而它不成立：

- `core/engine/simulate.py` 只在候选集合非空时才调用 `build_targets`
  （预热、全池停牌、ADX/流动性过滤清空候选的日子根本不调用）；
- 门控把候选清空时 `build_targets` 在第 339 行提前 return，也不会消费游标。

任一处漏一次，游标就与真实信号日错位，此后每次 σ_p 都停在前一个信号日的窗口上；
末尾 `min(cursor, len-1)` 钳制还会把它永久钉在最后一个信号日。方向安全（只读更早
的数据、不前视）但读数系统性偏旧。

修后：`build_targets(..., as_of=信号日)` 按日期切片（`close_history.loc[:as_of]`），
与调用次数无关；未给 `as_of` 才退回旧游标口径（库外调用/旧单测）。

本文件用合成价表，不依赖 CNE 面板。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.selection import PortfolioBuilder, SelectionPolicy

CODES = ["000001", "000002", "000003"]
ROOT = Path(__file__).resolve().parents[1]


def _frame(n: int = 60) -> pd.DataFrame:
    """60 个交易日的合成收盘价（三只票，互不相关的随机游走）。"""
    dates = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(20261213)
    rets = rng.normal(0.0, 0.012, size=(n, len(CODES)))
    px = 10.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=dates, columns=CODES)


def _policy(**kw) -> SelectionPolicy:
    base = dict(top_n=2, vol_target_annual=0.05, vol_target_lo=0.3,
                vol_target_hi=1.5, vol_target_window=10)
    base.update(kw)
    return SelectionPolicy(**base)


def _builder(frame: pd.DataFrame, signal_dates=None) -> PortfolioBuilder:
    return PortfolioBuilder(CODES, close_history=frame, signal_dates=signal_dates)


# ── 1. 按日期切片（`as_of` 通道）──────────────────────────────────────────


def test_as_of_slices_to_signal_date():
    frame = _frame()
    b = _builder(frame, signal_dates=[frame.index[5], frame.index[10]])
    hist = b._consume_signal_slice(frame.index[5])
    assert hist is not None
    assert hist.index.max() == frame.index[5]
    # 不消费游标：连续两次同一 as_of 返回同一窗口
    again = b._consume_signal_slice(frame.index[5])
    assert again.equals(hist)


def test_as_of_works_without_signal_dates():
    """prepare 只注入 close_history 时也能按日期切片（不再依赖 signal_dates）。"""
    frame = _frame()
    b = _builder(frame, signal_dates=None)
    assert b._consume_signal_slice() is None      # 无 as_of、无 signal_dates ⇒ 拒绝
    hist = b._consume_signal_slice(frame.index[42])
    assert hist.index.max() == frame.index[42]


def test_no_close_history_returns_none():
    b = PortfolioBuilder(CODES)
    assert b._consume_signal_slice(pd.Timestamp("2024-03-01")) is None


# ── 2. 核心回归：跳过一天不许把后续窗口整体前移 ────────────────────────────


def test_skipped_rebalance_day_does_not_shift_window():
    """d5 → 跳过 d10 → d19：σ_p 必须切到 d19，而不是停在 d10。"""
    frame = _frame()
    d5, d10, d19 = frame.index[5], frame.index[10], frame.index[19]
    b = _builder(frame, signal_dates=[d5, d10, d19])

    assert b._consume_signal_slice(d5).index.max() == d5
    hist = b._consume_signal_slice(d19)
    assert hist.index.max() == d19, "漏一次调仓后 σ_p 窗口不许滞后"


def test_old_cursor_path_still_lags_documented():
    """旧口径（不传 as_of）复现错位：第二次调用读到 d10 的窗口。

    这条用例钉住「修前为什么错」，也说明 `as_of` 缺失时的回落行为没被改动。
    """
    frame = _frame()
    d5, d10, d19 = frame.index[5], frame.index[10], frame.index[19]
    b = _builder(frame, signal_dates=[d5, d10, d19])

    assert b._consume_signal_slice().index.max() == d5
    assert b._consume_signal_slice().index.max() == d10      # 期望 d19，实际 d10


def test_cursor_clamps_at_last_signal_date():
    frame = _frame()
    b = _builder(frame, signal_dates=[frame.index[5]])
    for _ in range(3):
        assert b._consume_signal_slice().index.max() == frame.index[5]


# ── 3. 端到端：as_of 通道的结果必须等于「显式切片」的结果 ──────────────────


def test_build_targets_as_of_equals_explicit_slice():
    frame = _frame()
    d5, d10, d19 = frame.index[5], frame.index[10], frame.index[19]
    cand = np.arange(len(CODES), dtype=np.intp)
    scores = np.array([3.0, 2.0, 1.0])

    # ① 引擎通道：连续两天调仓，中间漏掉 d10
    live = _builder(frame, signal_dates=[d5, d10, d19])
    live.build_targets(_policy(), cand, scores, as_of=d5)
    _, t_live = live.build_targets(_policy(), cand, scores, as_of=d19)

    # ② 独立路径：显式传「已截到 d19」的收盘价窗口（close_wide 优先于 builder 通道）
    ref = _builder(frame, signal_dates=None)
    _, t_ref = ref.build_targets(_policy(), cand, scores,
                                 close_wide=frame.loc[:d19])

    assert set(t_live) == set(t_ref)
    for k in t_ref:
        assert t_live[k] == pytest.approx(t_ref[k], rel=1e-12, abs=1e-15)
    # 真实缩过仓（否则这条等价性没有分辨力）
    assert max(t_live.values()) < 1.0


def test_old_cursor_path_gives_different_scale():
    """同一序列走旧游标口径 ⇒ σ_p 取自 d10，缩放系数与正确窗口不同。"""
    frame = _frame()
    d5, d10, d19 = frame.index[5], frame.index[10], frame.index[19]
    cand = np.arange(len(CODES), dtype=np.intp)
    scores = np.array([3.0, 2.0, 1.0])

    live = _builder(frame, signal_dates=[d5, d10, d19])
    live.build_targets(_policy(), cand, scores, as_of=d5)
    _, t_live = live.build_targets(_policy(), cand, scores, as_of=d19)

    old = _builder(frame, signal_dates=[d5, d10, d19])
    old.build_targets(_policy(), cand, scores)
    _, t_old = old.build_targets(_policy(), cand, scores)

    assert set(t_live) == set(t_old)
    assert max(abs(t_live[k] - t_old[k]) for k in t_live) > 1e-9


# ── 4. 功能关 / 空候选不受影响 ────────────────────────────────────────────


def test_vol_off_is_identity():
    frame = _frame()
    cand = np.arange(len(CODES), dtype=np.intp)
    scores = np.array([3.0, 2.0, 1.0])
    b = _builder(frame, signal_dates=[frame.index[5]])
    _, t = b.build_targets(_policy(vol_target_annual=None), cand, scores,
                           as_of=frame.index[5])
    assert sum(t.values()) == pytest.approx(1.0)
    assert max(t.values()) == pytest.approx(0.5)


def test_empty_gated_candidates_returns_empty():
    frame = _frame()
    b = _builder(frame, signal_dates=[frame.index[5]])
    chosen, t = b.build_targets(_policy(min_score=99.0),
                                np.arange(len(CODES), dtype=np.intp),
                                np.array([3.0, 2.0, 1.0]),
                                as_of=frame.index[5])
    assert chosen == [] and t == {}


# ── 5. 结构锁：引擎必须把信号日传下去 ─────────────────────────────────────


def test_simulate_passes_signal_date():
    src = (ROOT / "core" / "engine" / "simulate.py").read_text(encoding="utf-8")
    assert "as_of=dates[sig]" in src
