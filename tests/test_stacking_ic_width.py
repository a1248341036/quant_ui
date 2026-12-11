"""截面宽度读数（缺陷 NU，§70.260）。

修的是什么：`_spearman_daily_nb` / `daily_spearman_ic_pd` 在 `n = 2` 时给出**恒为 ±1.0**
的秩相关（数学退化，零信息量），而且整个读数层没有任何「这天有几只票」的字段——于是
「3 只票的一天」与「5000 只票的一天」在 `mean/std·√n` 里权重完全相同，读的人无从判断
`z` 是被谁撑起来的。

本文件锁四件事：
1. `MIN_CROSS_SECTION = 3` 的下界（两条路径都剔 n=2，位级一致）；
2. `READABLE_CROSS_SECTION = 10` 是**读数线不是过滤器**：只报 `n_below_readable` /
   `readable_ratio`，`z` 一个字节都不动；
3. `widths=None` 与 `widths=<实测>` 是两种状态（没测到 ≠ 测过为零）；
4. 三个返回分支（`n<2` / 零方差 / 正常）都带同一组宽度键。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alphaagent.factor.stacking.dataset import (  # noqa: E402
    MIN_CROSS_SECTION,
    READABLE_CROSS_SECTION,
    _width_stats,
    daily_spearman_ic_np,
    daily_spearman_ic_pd,
    ic_significance,
)

_TMC_PATH = ROOT / "scripts" / "train_ml_composite.py"

_WIDTH_KEYS = (
    "width_measured",
    "width_min",
    "width_median",
    "n_below_readable",
    "readable_ratio",
    "readable_cross_section",
)


def _ic_series(n_days: int = 40, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    return pd.Series(rng.normal(0.03, 0.05, n_days), index=idx)


def test_constants_are_the_declared_lines() -> None:
    # n=2 的 Spearman 秩相关恒 ±1 ⇒ 下界只能是 3（低于它就等于把几何恒等式当观测）
    assert MIN_CROSS_SECTION == 3
    # 可读线是判断不是数学：n=3 时零假设下有 1/3 概率取到 |IC|=1.0
    assert READABLE_CROSS_SECTION == 10
    assert READABLE_CROSS_SECTION > MIN_CROSS_SECTION


def test_n2_day_is_dropped_on_both_paths() -> None:
    """两条实现同一条下界（位级一致），不是只改了一侧。"""
    dts = pd.DatetimeIndex(["2024-01-01"] * 2 + ["2024-01-02"] * 3)
    p = np.array([1.0, 2.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 2.0, 1.0, 3.0])
    ic_np = daily_spearman_ic_np(p, y, dts)
    ic_pd = daily_spearman_ic_pd(p, y, dts)
    assert ic_np.equals(ic_pd)
    assert list(ic_np.index) == [pd.Timestamp("2024-01-02")]


def test_widths_none_means_not_measured() -> None:
    """`widths=None` ⇒ `width_measured=False` 且四个读数都是 `None`（不是 0）。"""
    sig = ic_significance(_ic_series(), horizon_days=1)
    assert sig["width_measured"] is False
    for key in ("width_min", "width_median", "n_below_readable", "readable_ratio"):
        assert sig[key] is None
    assert sig["readable_cross_section"] == READABLE_CROSS_SECTION


def test_narrow_days_are_reported_but_z_is_untouched() -> None:
    """宽度只报不丢：`z` / `z_iid` / `ic_mean` 与不给 widths 时逐位相同。"""
    ic = _ic_series(30)
    widths = pd.Series([500] * 27 + [3, 4, 6], index=ic.index, dtype="int64")
    base = ic_significance(ic, horizon_days=5)
    sig = ic_significance(ic, horizon_days=5, widths=widths)
    for key in ("ic_mean", "ic_std", "ic_ir", "n_days", "z", "z_iid", "variance_inflation"):
        assert sig[key] == base[key], key
    assert sig["width_measured"] is True
    assert sig["width_min"] == 3
    assert sig["width_median"] == 500.0
    assert sig["n_below_readable"] == 3
    assert sig["readable_ratio"] == pytest.approx(27 / 30)


def test_width_series_is_aligned_by_index_not_position() -> None:
    """宽度按 index 对齐：乱序传入不能被位置错配（那是 §70.34 的老坑）。"""
    ic = _ic_series(12)
    widths = pd.Series([100] * 11 + [2], index=ic.index, dtype="int64").sort_index(ascending=False)
    sig = ic_significance(ic, widths=widths)
    assert sig["width_min"] == 2
    assert sig["n_below_readable"] == 1
    # 与正序传入完全一致
    assert sig == ic_significance(ic, widths=widths.sort_index())


def test_all_three_return_branches_carry_width_keys() -> None:
    """三个出口（`n<2` / 零方差 / 正常）必须带同一组键，读侧不用分支。"""
    ic = _ic_series(6)
    widths = pd.Series(200, index=ic.index, dtype="int64")

    empty = ic_significance(ic.iloc[:1], widths=widths.iloc[:1])
    assert empty["n_days"] == 1
    for key in _WIDTH_KEYS:
        assert key in empty

    flat = ic_significance(pd.Series([0.01] * 6, index=ic.index[:6]), widths=widths.iloc[:6])
    for key in _WIDTH_KEYS:
        assert key in flat

    full = ic_significance(ic, widths=widths)
    for key in _WIDTH_KEYS:
        assert key in full
    assert full["width_measured"] is True


def test_empty_width_series_degrades_to_not_measured() -> None:
    """给了宽度但一天也对不上 ⇒ 退回「没测到」，不许编一个 0。"""
    ic = _ic_series(4)
    other = pd.Series(300, index=pd.bdate_range("2030-01-01", periods=4), dtype="int64")
    sig = ic_significance(ic, widths=other)
    assert sig["width_measured"] is False
    assert sig["n_below_readable"] is None


def test_width_stats_helper_ignores_nan_widths() -> None:
    ic = _ic_series(6)
    widths = pd.Series([50.0, np.nan, 4.0, 12.0, np.nan, 30.0], index=ic.index)
    stats = _width_stats(ic, widths)
    assert stats["width_measured"] is True
    assert stats["width_min"] == 4
    assert stats["n_below_readable"] == 1
    assert stats["readable_ratio"] == pytest.approx(3 / 4)


# ---------------------------------------------------------------- 脚本侧结构锁


def test_training_script_wires_widths_through() -> None:
    src = _TMC_PATH.read_text(encoding="utf-8")
    # 两处读数（oos_ic_blended / oos_pool.pooled_ic）都把 widths 传进 ic_significance
    assert src.count("widths=width") == 2
    # 窄截面告警只在两条读数路径上打，不许散落成第三份实现
    assert src.count("_warn_narrow_ic(") == 3  # 定义 1 + 调用 2
    # 落盘列：`n_used` 是宽度，`n_codes` 语义未变
    assert '"n_used": int(width_series.get(key, 0))' in src
    assert '"n_codes": int(counts.get(key, 0))' in src
    assert "\ufffd" not in src
