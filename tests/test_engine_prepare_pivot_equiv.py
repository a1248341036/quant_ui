"""阶段 1 一次性 unstack 与逐列 unstack 的逐位等价性（性能改造回归）。

`core/engine/prepare.py::_pivot_columns` 把 8 列一次性展成宽表（一次因式分解），
替掉原先逐列 `sub[col].unstack()`。语义必须与旧实现逐位相同——旧实现原样留在
本文件的 `_legacy_pivot` 里当参照系。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.prepare import PIVOT_COLUMNS, _pivot_columns


def _legacy_pivot(sub: pd.DataFrame, col: str, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """改造前的实现（原样复制，作为参照系，不参与生产）。"""
    out = sub[col].unstack()
    out = out.dropna(axis=1, how="all")
    return out.reindex(cal).sort_index()


def _panel(dates, codes, cols, *, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"date": np.repeat(dates, len(codes)),
                          "code": np.tile(codes, len(dates))})
    for col in cols:
        frame[col] = rng.random(len(frame)) * 100.0
    return frame


def _prepared(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """复刻 _prepare_backtest 里的去重/排序/建索引三步。"""
    dup = frame.duplicated(["date", "code"], keep="last")
    if dup.any():
        frame = frame[~dup]
    frame = frame.sort_values(["date", "code"], kind="stable").set_index(["date", "code"])
    cal = pd.DatetimeIndex(sorted(frame.index.get_level_values(0).unique()))
    return frame, cal


@pytest.mark.parametrize("cols", [list(PIVOT_COLUMNS), ["close", "open"]])
def test_matches_legacy_per_column(cols):
    dates = pd.bdate_range("2024-01-01", periods=6)
    codes = ["000001.SZ", "000002.SZ", "600000.SH"]
    sub, cal = _prepared(_panel(dates, codes, cols))

    mats = _pivot_columns(sub, cols, cal)

    assert sorted(mats) == sorted(cols)
    for col in cols:
        pd.testing.assert_frame_equal(mats[col], _legacy_pivot(sub, col, cal),
                                      check_names=True)


def test_all_nan_column_is_dropped_per_column():
    """某代码的 am20 全 NaN：旧实现按列 dropna 丢掉，新实现必须丢得一样。

    close 侧不受影响（codes_used 由 close 决定），两列因此列集不同——
    这正是「逐列 dropna」而不是「整表如何」的原因。
    """
    dates = pd.bdate_range("2024-01-01", periods=4)
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    sub, cal = _prepared(_panel(dates, codes, ["close", "am20"]))
    sub.loc[(slice(None), "000003.SZ"), "am20"] = np.nan

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert "000003.SZ" not in mats["am20"].columns
    assert "000003.SZ" in mats["close"].columns
    for col, frame in mats.items():
        pd.testing.assert_frame_equal(frame, _legacy_pivot(sub, col, cal))


def test_all_nan_close_column_is_dropped():
    """close 全 NaN 的代码必须被丢弃——codes_used 由 close.columns 决定。"""
    dates = pd.bdate_range("2024-01-01", periods=4)
    codes = ["000001.SZ", "000002.SZ"]
    sub, cal = _prepared(_panel(dates, codes, ["close", "open"]))
    sub.loc[(slice(None), "000002.SZ"), "close"] = np.nan

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert mats["close"].columns.tolist() == ["000001.SZ"]
    pd.testing.assert_frame_equal(mats["close"], _legacy_pivot(sub, "close", cal))


def test_missing_trading_days_are_reindexed_back():
    """cal 覆盖的交易日多于 sub 实际出现的日期时，缺的行补 NaN（与旧实现同）。"""
    dates = pd.bdate_range("2024-01-01", periods=5)
    codes = ["000001.SZ", "000002.SZ"]
    frame = _panel(dates, codes, ["close"])
    frame = frame[frame["date"] != dates[2]]           # 中间整天缺失
    sub, cal = _prepared(frame)
    cal = pd.DatetimeIndex(sorted(cal.union(pd.DatetimeIndex([dates[2]]))))

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert dates[2] in mats["close"].index
    assert mats["close"].loc[dates[2]].isna().all()
    pd.testing.assert_frame_equal(mats["close"], _legacy_pivot(sub, "close", cal))


def test_absent_columns_are_skipped():
    """请求里含面板没有的列：不产键、不报错（调用方用 `"high" in sub.columns` 兜）。"""
    dates = pd.bdate_range("2024-01-01", periods=3)
    codes = ["000001.SZ"]
    sub, cal = _prepared(_panel(dates, codes, ["close"]))

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert list(mats) == ["close"]


def test_empty_column_selection_returns_empty():
    dates = pd.bdate_range("2024-01-01", periods=3)
    sub, cal = _prepared(_panel(dates, ["000001.SZ"], ["foo"]))
    assert _pivot_columns(sub, PIVOT_COLUMNS, cal) == {}


def test_duplicate_keys_keep_last_row():
    """重复 (date, code) 时保留最后一条（调用方去重后语义，与 aggfunc="last" 一致）。"""
    dates = pd.bdate_range("2024-01-01", periods=3)
    frame = _panel(dates, ["000001.SZ"], ["close"])
    extra = frame.iloc[[0]].copy()
    extra["close"] = 999.0
    sub, cal = _prepared(pd.concat([frame, extra], ignore_index=True))

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert mats["close"].iloc[0, 0] == pytest.approx(999.0)


def test_prepare_backtest_uses_single_shot_pivot():
    """结构锁：_prepare_backtest 里不许再出现逐列 Series.unstack 的 8 连调。"""
    import inspect
    import core.engine.prepare as prep

    src = inspect.getsource(prep._prepare_backtest)
    assert "mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)" in src
    # 逐列 unstack 只允许出现在 _widen 回落路径里（adjfactor 等未进 PIVOT_COLUMNS 的列）
    assert src.count("frame.unstack()") == 1
    assert "sub[col].unstack()" not in src
    assert src.count('pivot("adjfactor")') == 1
