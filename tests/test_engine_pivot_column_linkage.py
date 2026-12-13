# -*- coding: utf-8 -*-
"""`_pivot_columns` 的「列集由锚列统一裁决」改造回归（2026-12-13）。

改造前：每列各自 `dropna(axis=1, how="all")`，再由 `_prepare_backtest` 逐列
`reindex(columns=close.columns)` 对齐回来。改造后只有锚列（默认 close）判定列集，
其余列直接散射到同一套列位上，那次 reindex 整段消失。

语义不变的前提是**只有 close 能决定列集**，所以这里钉住三件事：
①close 整列全 NaN 的代码在各帧里都必须缺席（哪怕别的列有值）；
②close 有值的代码哪怕本列全 NaN 也必须占位（列序与 close 逐位相同）；
③多列一次 pivot 的结果与「逐列 unstack + dropna + reindex 到 close 列」逐位相同。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.prepare import PIVOT_COLUMNS, _long_to_wide_keys, _pivot_columns

DATES = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
CODES = ["A.SZ", "B.SZ", "C.SZ", "D.SZ"]


def _rows_to_long(rows: list[tuple]) -> pd.DataFrame:
    """[(date, code, col, value), ...] → 长表（同 (date, code, col) 只留第一条）。"""
    frame = pd.DataFrame(rows, columns=["date", "code", "col", "value"])
    frame = frame.drop_duplicates(subset=["date", "code", "col"], keep="first")
    wide = frame.pivot(index=["date", "code"], columns="col", values="value")
    wide.columns.name = None
    return wide.reset_index()


def _legacy(sub: pd.DataFrame, col: str, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """改造前的单列语义：unstack → dropna(axis=1) → reindex(cal)。"""
    out = sub.set_index(["date", "code"])[col].unstack()
    return out.dropna(axis=1, how="all").reindex(cal).sort_index()


def test_anchor_decides_column_set():
    """close 全 NaN 的代码必须从**所有**帧里消失，即使别的列有值。"""
    sub = _rows_to_long([
        # C.SZ 的 close 全 NaN，但 open / am20 有值（新上市/停牌场景）
        ("2024-01-02", "A.SZ", "close", 10.0), ("2024-01-02", "A.SZ", "open", 10.1),
        ("2024-01-02", "A.SZ", "am20", 1e8),
        ("2024-01-02", "B.SZ", "close", 20.0), ("2024-01-02", "B.SZ", "open", 20.1),
        ("2024-01-02", "B.SZ", "am20", 2e8),
        ("2024-01-02", "C.SZ", "open", 30.1), ("2024-01-02", "C.SZ", "am20", 3e8),
        ("2024-01-03", "A.SZ", "close", 11.0), ("2024-01-03", "A.SZ", "open", 11.1),
        ("2024-01-03", "A.SZ", "am20", 1.1e8),
        ("2024-01-03", "B.SZ", "close", 21.0), ("2024-01-03", "B.SZ", "open", 21.1),
        ("2024-01-03", "B.SZ", "am20", 2.1e8),
        ("2024-01-03", "C.SZ", "open", 31.1), ("2024-01-03", "C.SZ", "am20", 3.1e8),
    ])
    mats = _pivot_columns(sub, ["close", "open", "am20"], DATES)

    assert list(mats["close"].columns) == ["A.SZ", "B.SZ"]
    for name in ("close", "open", "am20"):
        assert list(mats[name].columns) == list(mats["close"].columns), name
        assert mats[name].index.equals(DATES)


def test_anchor_keeps_columns_other_columns_lack():
    """close 有值的代码必须占位；本列全 NaN 就是 NaN，不许被本列自己丢掉。"""
    sub = _rows_to_long([
        ("2024-01-02", "A.SZ", "close", 10.0), ("2024-01-02", "A.SZ", "am20", 1e8),
        ("2024-01-02", "B.SZ", "close", 20.0),               # B.SZ 没有 am20
        ("2024-01-03", "A.SZ", "close", 11.0), ("2024-01-03", "A.SZ", "am20", 1.1e8),
        ("2024-01-03", "B.SZ", "close", 21.0),
    ])
    mats = _pivot_columns(sub, ["close", "am20"], DATES)

    assert list(mats["am20"].columns) == ["A.SZ", "B.SZ"]
    assert mats["am20"]["B.SZ"].isna().all()
    assert mats["am20"].loc[["2024-01-02", "2024-01-03"], "A.SZ"].notna().all()
    # 日历上没有任何数据的交易日（01-04）：整行为 NaN，但行必须在
    assert mats["am20"].loc["2024-01-04"].isna().all()
    assert mats["close"].loc["2024-01-04"].isna().all()


def test_matches_per_column_legacy_semantics():
    """多列一次 pivot == 逐列 legacy + reindex(close 列)（含随机缺失与整列缺失）。"""
    rng = np.random.default_rng(7)
    all_codes = CODES + ["E.SZ"]
    rows = []
    for date in DATES:
        for code in all_codes:
            for col in PIVOT_COLUMNS:
                if code == "E.SZ" and col == "close":
                    continue  # E.SZ 整个窗口没有 close ⇒ 必须被锚列剔除
                if rng.random() < 0.15:
                    continue  # 随机缺失
                rows.append((date, code, col, float(rng.integers(1, 100))))
    sub = _rows_to_long(rows)

    keys = _long_to_wide_keys(sub, DATES)
    mats = _pivot_columns(sub, PIVOT_COLUMNS, DATES, keys)

    close_legacy = _legacy(sub, "close", DATES)
    assert "E.SZ" not in close_legacy.columns
    for col, frame in mats.items():
        want = _legacy(sub, col, DATES).reindex(columns=close_legacy.columns)
        assert list(frame.columns) == list(close_legacy.columns), col
        pd.testing.assert_frame_equal(frame, want, check_names=True)


def test_duplicate_keys_keep_last():
    """散射的「后写覆盖」= unstack/pivot 的 keep="last"，锚列与其它列同一个口径。"""
    sub = pd.DataFrame(
        [("2024-01-02", "A.SZ", 1.0, 1e8),
         ("2024-01-02", "A.SZ", 9.0, 9e8),      # 重复键：后者胜出
         ("2024-01-03", "A.SZ", 2.0, 2e8)],
        columns=["date", "code", "close", "am20"],
    )
    mats = _pivot_columns(sub, ["close", "am20"], DATES)
    assert mats["close"].loc["2024-01-02", "A.SZ"] == pytest.approx(9.0)
    assert mats["am20"].loc["2024-01-02", "A.SZ"] == pytest.approx(9e8)


def test_single_column_call_keeps_own_dropna():
    """单列调用（`_widen` 回落路径）没有可共享的锚列，保持自己的 dropna 语义。"""
    sub = _rows_to_long([
        ("2024-01-02", "A.SZ", "close", 10.0), ("2024-01-02", "A.SZ", "am20", 1e8),
        ("2024-01-02", "B.SZ", "close", 20.0), ("2024-01-02", "B.SZ", "am20", 2e8),
        ("2024-01-03", "A.SZ", "close", 11.0), ("2024-01-03", "B.SZ", "close", 21.0),
    ])
    only = _pivot_columns(sub, ["am20"], DATES)["am20"]
    assert list(only.columns) == ["A.SZ", "B.SZ"]  # 不因 close 的缺失集变化
    assert only.loc["2024-01-03"].isna().all()


def test_anchor_all_kept_matches_plain_scatter():
    """整列都保留时走直通散射（无 remap），列序等于 keys 的列名。"""
    sub = _rows_to_long([
        (date, code, "close", 10.0 + i + j)
        for j, date in enumerate(DATES) for i, code in enumerate(CODES)
    ])
    row, col, col_codes = _long_to_wide_keys(sub, DATES)
    mats = _pivot_columns(sub, ["close"], DATES, (row, col, col_codes))
    assert list(mats["close"].columns) == list(col_codes)
    assert int(mats["close"].isna().to_numpy().sum()) == 0
