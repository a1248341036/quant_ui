"""阶段 1 一次性 unstack 与逐列 unstack 的逐位等价性（性能改造回归）。

`core/engine/prepare.py::_pivot_columns` 把 8 列一次性展成宽表（一次因式分解），
替掉原先逐列 `sub[col].unstack()`。语义必须与旧实现逐位相同——旧实现原样留在
本文件的 `_legacy_pivot` 里当参照系。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.prepare import (
    PIVOT_COLUMNS,
    _long_to_wide_keys,
    _pivot_columns,
    _st_mask_from_panel,
)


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


def test_all_nan_column_is_dropped_per_anchor():
    """某代码的 am20 全 NaN：列集**只由 close 裁决**，所以该代码在每帧都占位（值为 NaN）。

    口径变更（2026-12-13）：改造前每列各自 `dropna(axis=1, how="all")`，列集因此逐列不同，
    再由 `_prepare_backtest` 逐列 `reindex(columns=close.columns)` 对齐回来。现在那次
    reindex 已删，`_pivot_columns` 自身必须给出同一套列位，否则下游按列号取数会错位。
    净结果与旧路径相同：旧路径「本列有值但 close 全 NaN」的代码先被保留、随后被 reindex
    丢掉，等价于现在直接散射不到（`remap = -1`）；「close 有值但本列全 NaN」旧路径本来
    就被 reindex 补成 NaN 列，现在直接是 NaN 列。
    """
    dates = pd.bdate_range("2024-01-01", periods=4)
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    sub, cal = _prepared(_panel(dates, codes, ["close", "am20"]))
    sub.loc[(slice(None), "000003.SZ"), "am20"] = np.nan

    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal)

    assert "000003.SZ" in mats["close"].columns
    assert "000003.SZ" in mats["am20"].columns
    assert mats["am20"]["000003.SZ"].isna().all()
    for col, frame in mats.items():
        # 与「legacy 逐列语义 + reindex 到 close 列」逐位相同（旧调用方的净效果）
        want = _legacy_pivot(sub, col, cal).reindex(columns=mats["close"].columns)
        pd.testing.assert_frame_equal(frame, want)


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


def test_duplicate_keys_beyond_sorted_index_keep_last():
    """numpy 散射路径：不再去重/排序也要 keep="last"（后写覆盖前写）。

    上面那条走的是 `_prepared`（已去重）的路径，覆盖不到「重复键直接进散射」这件事。
    """
    dates = pd.bdate_range("2024-01-01", periods=2)
    frame = _panel(dates, ["000001.SZ", "000002.SZ"], ["close", "open"])
    extra = frame.iloc[[1, 3]].copy()
    extra[["close", "open"]] = 1234.0
    flat = pd.concat([frame, extra], ignore_index=True)   # 交替重复、未排序
    cal = pd.DatetimeIndex(sorted(flat["date"].unique()))
    reference = _prepared(flat)[0]

    mats = _pivot_columns(flat, ["close", "open"], cal)

    for col in ("close", "open"):
        pd.testing.assert_frame_equal(mats[col], _legacy_pivot(reference, col, cal))
    # 具体到被覆盖的那两条：最后写入的值生效
    assert mats["close"].loc[dates[0], "000002.SZ"] == pytest.approx(1234.0)


def test_row_order_does_not_matter():
    """打乱行序后结果逐位不变（散射是按 (日, 代码) 定位，不依赖行序）。"""
    dates = pd.bdate_range("2024-01-01", periods=5)
    codes = ["000001.SZ", "000002.SZ", "600000.SH"]
    flat = _panel(dates, codes, list(PIVOT_COLUMNS))
    cal = pd.DatetimeIndex(sorted(flat["date"].unique()))
    baseline = _pivot_columns(flat, list(PIVOT_COLUMNS), cal)

    shuffled = flat.sample(frac=1.0, random_state=7).reset_index(drop=True)
    mats = _pivot_columns(shuffled, list(PIVOT_COLUMNS), cal)

    for col in PIVOT_COLUMNS:
        pd.testing.assert_frame_equal(mats[col], baseline[col], check_exact=True)


def test_shared_keys_are_reusable():
    """`keys` 复用（_prepare_backtest 只算一次）与内部自算必须逐位一致。"""
    dates = pd.bdate_range("2024-01-01", periods=4)
    flat = _panel(dates, ["000001.SZ", "000002.SZ"], ["close", "open"])
    cal = pd.DatetimeIndex(sorted(flat["date"].unique()))
    keys = _long_to_wide_keys(flat, cal)

    shared = _pivot_columns(flat, ["close", "open"], cal, keys)
    fresh = _pivot_columns(flat, ["close", "open"], cal)

    for col in ("close", "open"):
        pd.testing.assert_frame_equal(shared[col], fresh[col], check_exact=True)


def test_non_numeric_column_falls_back_to_unstack():
    """非数值列走 unstack 回落路径（Object dtype 不进 `mat[row, col] =`）。"""
    dates = pd.bdate_range("2024-01-01", periods=3)
    flat = _panel(dates, ["000001.SZ", "000002.SZ"], ["close"])
    flat["industry"] = ["银行", "地产", "银行", "地产", "银行", "地产"]
    cal = pd.DatetimeIndex(sorted(flat["date"].unique()))

    mats = _pivot_columns(flat, ["industry"], cal)

    assert mats["industry"].loc[dates[0], "000001.SZ"] == "银行"
    assert mats["industry"].shape == (3, 2)


def test_st_mask_built_from_flat_frame_matches_unstack():
    """`_st_mask_from_panel` 不再要求 sub 已 set_index；两种形态结果逐位相同。"""
    dates = pd.bdate_range("2024-01-01", periods=4)
    codes = ["000001.SZ", "000002.SZ", "600000.SH"]
    flat = _panel(dates, codes, ["close"])
    flat["is_st"] = [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    cal = pd.DatetimeIndex(sorted(flat["date"].unique()))
    cols = pd.Index(codes)

    from_flat = _st_mask_from_panel(flat, cal, cols)
    from_indexed = _st_mask_from_panel(
        flat.set_index(["date", "code"]), cal, cols)
    legacy = (pd.to_numeric(flat.set_index(["date", "code"])["is_st"], errors="coerce") > 0.5)
    legacy = legacy.astype(float).unstack().reindex(index=cal, columns=cols).fillna(0.0) > 0.5

    assert from_flat is not None and from_indexed is not None
    pd.testing.assert_frame_equal(from_flat, legacy, check_names=False)
    pd.testing.assert_frame_equal(from_flat, from_indexed, check_names=False)
    assert from_flat.to_numpy().dtype == bool


def test_prepare_backtest_uses_single_shot_pivot():
    """结构锁：_prepare_backtest 里不许再出现逐列 Series.unstack 的 8 连调。"""
    import inspect
    import core.engine.prepare as prep

    src = inspect.getsource(prep._prepare_backtest)
    # ① 8 列一次性展宽、且行/列号只算一次并复用（keys 同时喂 _pivot_columns 与 st_mask）
    assert "mats = _pivot_columns(sub, PIVOT_COLUMNS, cal, keys)" in src
    assert src.count("keys = _long_to_wide_keys(sub, cal)") == 1
    assert "_st_mask_from_panel(sub, cal, close.columns, keys)" in src
    # ② 逐列 unstack 已整段消失：_widen 也走 _pivot_columns（2026-12-13 改为 numpy 散射）
    assert "unstack()" not in src
    assert "_pivot_columns(sub, [name], cal, keys)[name]" in src
    assert src.count('pivot("adjfactor")') == 1
