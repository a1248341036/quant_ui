"""core.engine.prepare._st_mask_from_panel：面板 is_st → 涨跌停判定用 ST 掩码。

背景（缺陷 ED，2026-12-06）：引擎原先只从 CNE ``trading_status`` 取 ST 标记，
该数据源在当前环境整体取不到（``CneUnavailable``）⇒ 静默退化成「ST 按板块
10% 判涨跌停」，于是引擎会以为 ST 涨停还能买入、跌停还能卖出。策略 ST 持仓
权重超配约 5.7 倍，实测四窗超额因此被高估 6.0~14.5pp/年。
修复：优先用面板自带 ``is_st``（覆盖率满）；无该列再回落 CNE；两者皆无时
显式告警，不再静默。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.engine.prepare import _st_mask_from_panel


def _sub(rows: list[tuple[str, str, float | None]]) -> pd.DataFrame:
    """构造已 set_index(["date","code"]) 的面板片段。"""
    df = pd.DataFrame(rows, columns=["date", "code", "is_st"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index(["date", "code"])


def _cal() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(["2026-01-05", "2026-01-06"]))


def _cols() -> pd.Index:
    return pd.Index(["000001.SZ", "600000.SH"])


def test_mask_reflects_is_st_flag():
    sub = _sub([
        ("2026-01-05", "000001.SZ", 1.0),
        ("2026-01-05", "600000.SH", 0.0),
        ("2026-01-06", "000001.SZ", 0.0),
        ("2026-01-06", "600000.SH", 1.0),
    ])
    mask = _st_mask_from_panel(sub, _cal(), _cols())
    assert mask is not None
    assert mask.shape == (2, 2)
    assert mask.to_numpy().tolist() == [[True, False], [False, True]]


def test_missing_rows_or_codes_are_not_st():
    """缺失日/代码按非 ST 处理（不要用 fillna(True) 把整张表当成 ST）。"""
    sub = _sub([("2026-01-05", "000001.SZ", 1.0)])
    mask = _st_mask_from_panel(sub, _cal(), _cols())
    assert mask is not None
    assert mask.to_numpy().tolist() == [[True, False], [False, False]]


def test_absent_column_returns_none():
    sub = _sub([("2026-01-05", "000001.SZ", None)]).drop(columns=["is_st"])
    assert _st_mask_from_panel(sub, _cal(), _cols()) is None


def test_all_nan_column_returns_none():
    """全 NaN 等于「没有标记」，必须回落而不是当成全非 ST。"""
    sub = _sub([
        ("2026-01-05", "000001.SZ", np.nan),
        ("2026-01-06", "000001.SZ", np.nan),
    ])
    assert _st_mask_from_panel(sub, _cal(), _cols()) is None
