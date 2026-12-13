# -*- coding: utf-8 -*-
"""screener 的 IC 窗口不许吃「信号日之后才实现」的前瞻收益（§1.33）。

`_compute_fwd_returns(horizon=1)` 的第 t 行是 t→t+1 的收益，signal 日收盘时还没实现
⇒ IC 窗口末行只能到 `signal_idx - IC_FWD_HORIZON`。修前是 `end_i = signal_idx`，
等于把「信号日之后那一天的涨跌」算进了因子权重与前视收益。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.screener import (
    IC_FWD_HORIZON,
    ScreenerConfig,
    screen_factors,
    _compute_fwd_returns,
    _daily_rank_ic,
)

N_DAYS = 80
N_COLS = 40
SIG = 60


def _panel(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.02, size=(N_DAYS, N_COLS))
    px = 10.0 * np.cumprod(1.0 + ret, axis=0)
    idx = pd.bdate_range("2024-01-01", periods=N_DAYS)
    cols = [f"{i:06d}.SZ" for i in range(N_COLS)]
    return pd.DataFrame(px, index=idx, columns=cols)


def _momentum(close: pd.DataFrame, w: int = 20) -> pd.DataFrame:
    return close.pct_change(w, fill_method=None)


def _run(close: pd.DataFrame, sig: int = SIG, **cfg):
    factors = {"mom20": _momentum(close), "mom60": _momentum(close, 60)}
    config = ScreenerConfig(**cfg) if cfg else ScreenerConfig()
    return screen_factors(factors, close, sig, config, all_dates=close.index)


# ── 1. 拖后数据扰动不改读数（前视的最强锁） ──────────────────

def test_future_rows_do_not_affect_weights():
    close = _panel()
    base = _run(close)

    # 把 signal 日之后的所有价格放大 3 倍：signal 日之前的因子值、以及 signal 日
    # 之前那几行已实现的前瞻收益都不变 ⇒ 读数必须逐位相同。
    noisy = close.copy()
    noisy.iloc[SIG + 1:] *= 3.0
    after = _run(noisy)

    assert base.factor_ic == after.factor_ic
    assert base.weights == after.weights
    assert base.directions == after.directions
    assert base.selected == after.selected


# ── 2. 窗口末行 = signal_idx - H（手算逐位对齐） ─────────────

def test_ic_window_excludes_unrealised_row():
    close = _panel()
    res = _run(close)
    fwd = _compute_fwd_returns(close, horizon=IC_FWD_HORIZON)
    cfg = ScreenerConfig()
    start = max(0, SIG - cfg.lookback)
    end = SIG - IC_FWD_HORIZON

    expected = {}
    for name, fmat in {"mom20": _momentum(close), "mom60": _momentum(close, 60)}.items():
        ic = _daily_rank_ic(fmat.iloc[start:end + 1], fwd.iloc[start:end + 1],
                            cfg.min_cross_section)
        if ic is not None:
            expected[name] = float(ic)
    assert res.factor_ic == expected


def test_rejected_signal_day_row_carries_information():
    """teeth：被排除的那一行本身有信息 —— 说明这条锁不是空转。"""
    close = _panel()
    fwd = _compute_fwd_returns(close, horizon=IC_FWD_HORIZON)
    cfg = ScreenerConfig()
    start = max(0, SIG - cfg.lookback)
    mom = _momentum(close)
    with_sig = _daily_rank_ic(mom.iloc[start:SIG + 1], fwd.iloc[start:SIG + 1],
                              cfg.min_cross_section)
    without_sig = _daily_rank_ic(mom.iloc[start:SIG], fwd.iloc[start:SIG],
                                 cfg.min_cross_section)
    assert with_sig is not None and without_sig is not None
    assert with_sig != without_sig


# ── 3. 窗口不足 ⇒ 空权重 + 逐因子披露 ──────────────────────

def test_short_window_is_disclosed_not_silent():
    """signal_idx=0：之前没有任何已实现的 1 日前瞻收益 ⇒ 空权重 + 逐因子披露。

    signal_idx=1 不算不足（第 0 行是 day0→day1 的收益，收盘时已实现），
    所以边界是「end_i < start_i」而不是「signal_idx < lookback」。
    """
    close = _panel()
    res = _run(close, sig=0, lookback=10)
    assert res.weights == {}
    assert res.selected == []
    assert set(res.rejected) == {"mom20", "mom60"}
    assert all("IC 窗口不足" in v for v in res.rejected.values())
    assert res.regime_measured is False or res.regime is None


def test_signal_idx_one_is_not_short_window():
    close = _panel()
    res = _run(close, sig=1, lookback=10)
    assert res.rejected == {}


# ── 4. 结构锁 ────────────────────────────────────────────

def test_single_implementation_ic_window():
    src = Path("core/screener.py").read_text(encoding="utf-8")
    assert "IC_FWD_HORIZON = 1" in src
    assert "end_i = signal_idx - IC_FWD_HORIZON" in src
    assert "end_i = signal_idx\n" not in src          # 旧写法不许复活
    assert src.count("_compute_fwd_returns(close, horizon=IC_FWD_HORIZON") == 1
    # 四处窗口切片（IC 的两处 + 相关性去重的两处）全部走 end_i
    assert len(re.findall(r"\.iloc\[start_i:end_i \+ 1\]", src)) == 4
    assert "iloc[start_i:signal_idx" not in src
    assert src.count("signal_idx + 1]") == 0
