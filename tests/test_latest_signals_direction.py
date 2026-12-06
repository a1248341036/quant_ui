"""预览路径 ``latest_signals`` 的两个硬缺陷（缺陷 FN）。

1. `adjf.notna().any()` 在 DataFrame 上返回 **Series**，`not Series` 抛
   ``ValueError: The truth value of a Series is ambiguous`` ⇒ 只要面板带
   ``adjfactor`` 列（缺陷 EN 之后 raw 口径面板的默认形态）「最新信号」
   端点就直接崩。CI 的 smoke 用例用手搓面板（无 adjfactor）所以从没抓到。
2. 排序与取头尾不自洽：``sort_values(ascending=ascending)`` +
   ``tail() if not ascending`` ⇒ ``ascending=False``（买高）取到的是分数
   **最低**的 top_n，买高类因子的预览名单整体反向。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import latest_signals

CODES = ["000001", "000002", "000003"]


def _panel(with_adjfactor: bool = True, adjfactor_all_nan: bool = False) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    rows = []
    # 000001 稳定上涨（mom20 最高），000002 稳定下跌（mom20 最低）
    for code, slope, base in (("000001", +0.02, 10.0), ("000002", -0.02, 30.0),
                             ("000003", +0.005, 20.0)):
        path = base * np.cumprod(np.full(len(idx), 1 + slope))
        for d, c in zip(idx, path):
            row = {"date": d, "code": code, "close": c, "open": c, "high": c, "low": c,
                   "volume": 1e6, "amount": 1e8, "am20": 1e8, "turn20": 0.02,
                   "turnover": 0.02}
            if with_adjfactor:
                row["adjfactor"] = np.nan if adjfactor_all_nan else 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_no_crash_when_panel_has_adjfactor():
    sig, _ = latest_signals(_panel(), CODES, "mom20", False, top_n=2)
    assert len(sig) == 2


def test_no_crash_when_adjfactor_all_nan():
    sig, _ = latest_signals(_panel(adjfactor_all_nan=True), CODES, "mom20", False,
                            top_n=2)
    assert len(sig) == 2


def test_buy_high_picks_highest_score():
    sig, _ = latest_signals(_panel(), CODES, "mom20", False, top_n=1)
    assert sig["code"].tolist() == ["000001"]
    assert float(sig["score"].iloc[0]) > 0.4          # 20 日 +2%/日 ≈ +48.6%


def test_buy_low_picks_lowest_score():
    sig, _ = latest_signals(_panel(), CODES, "mom20", True, top_n=1)
    assert sig["code"].tolist() == ["000002"]


def test_long_short_legs_straddle_both_ends():
    sig, _ = latest_signals(_panel(), CODES, "mom20", False, top_n=1, long_short=True)
    sides = dict(zip(sig["code"], sig["side"]))
    assert sides == {"000001": "多", "000002": "空"}
