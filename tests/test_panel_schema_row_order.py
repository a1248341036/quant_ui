"""`alpha_panel_to_engine_frame` 的 am20/turn20 不许依赖输入行序（缺陷 JT）。

修前：`groupby("code").rolling(...)` 直接在传入行序上滚动 ⇒ 同一份面板换个行序
就有 45/60 格数值变化（最大相对差 2.8%），而且与
`alphaagent.factor.metrics.tradable._am20_yuan_wide`（unstack 后按日期滚动，
与行序无关）对不上。上游（stock_daily_wide 插件）不排序、调用方也不排序。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.panel_schema import (
    ROLLING_MIN_PERIODS,
    ROLLING_WINDOW,
    alpha_panel_to_engine_frame,
)


def _panel(codes=("000001.SZ", "600000.SH"), days=30, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=days)
    idx = pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"])
    n = len(idx)
    close = 10.0 + rng.random(n).cumsum() / 50.0
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "amount": 1e8 + rng.random(n) * 1e7,
            "turnover_rate": 0.4 + rng.random(n) * 0.1,
            "volume": 1e6 + rng.random(n) * 1e5,
        },
        index=idx,
    )


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index(["date", "code"]).sort_index()


def test_shuffled_rows_give_identical_am20():
    """打乱行序后 am20/turn20 逐格相同（修前 45/60 格不同）。"""
    panel = _panel()
    shuffled = panel.sample(frac=1.0, random_state=3)
    assert not shuffled.index.is_monotonic_increasing

    a = _keyed(alpha_panel_to_engine_frame(panel))
    b = _keyed(alpha_panel_to_engine_frame(shuffled))
    pd.testing.assert_series_equal(a["am20"], b["am20"], check_names=False)
    pd.testing.assert_series_equal(a["turn20"], b["turn20"], check_names=False)
    pd.testing.assert_series_equal(a["close"], b["close"], check_names=False)


def test_instrument_major_order_also_sorted():
    """按 instrument 主序（日期在内层）传入也必须得到同样的 am20。"""
    panel = _panel()
    inst_major = (
        panel.reset_index()
        .sort_values(["instrument", "datetime"], kind="stable")
        .set_index(["datetime", "instrument"])          # 层级名仍是 (datetime, instrument)
    )
    assert list(inst_major.index.names) == ["datetime", "instrument"]
    assert not inst_major.reset_index()["datetime"].is_monotonic_increasing

    a = _keyed(alpha_panel_to_engine_frame(panel))
    b = _keyed(alpha_panel_to_engine_frame(inst_major))
    pd.testing.assert_series_equal(a["am20"], b["am20"], check_names=False)


def test_unsorted_input_warns_once_on_stderr(capsys):
    """非日期升序输入必须出声（静默重排 = 静默改数）。"""
    alpha_panel_to_engine_frame(_panel().sample(frac=1.0, random_state=1))
    err = capsys.readouterr().err
    assert "行序不是日期升序" in err
    assert "缺陷 JT" in err


def test_sorted_input_stays_silent(capsys):
    alpha_panel_to_engine_frame(_panel())
    assert capsys.readouterr().err == ""


def test_matches_tradable_wide_implementation():
    """两个「同口径」实现必须逐格相等（修前在乱序输入上差 2.8%）。"""
    from alphaagent.factor.metrics.tradable import _am20_yuan_wide

    panel = _panel(codes=("000001.SZ",), days=40)
    shuffled = panel.sample(frac=1.0, random_state=11)
    wide = _am20_yuan_wide(shuffled)  # 宽表实现与行序无关

    got = alpha_panel_to_engine_frame(shuffled).set_index(["date", "code"])["am20"]
    want = wide.stack().reindex(got.index)
    valid = got.notna()
    assert valid.sum() > 0
    np.testing.assert_allclose(got[valid].to_numpy(), want[valid].to_numpy(), rtol=1e-12)


def test_min_periods_is_five_and_window_twenty():
    """口径常量：窗口 20 / 最短观测 5（与 Tushare 主链路的 15 **不同**，见常量注释）。"""
    assert (ROLLING_WINDOW, ROLLING_MIN_PERIODS) == (20, 5)
    one = alpha_panel_to_engine_frame(
        _panel(codes=("000001.SZ",), days=20)
    ).set_index("date")["am20"]
    assert int(np.argmax(one.notna().to_numpy())) == ROLLING_MIN_PERIODS - 1
    assert int(one.notna().sum()) == 20 - ROLLING_MIN_PERIODS + 1


def test_docstring_no_longer_claims_parity_with_finalize():
    """docstring 曾写「与 _finalize_stock_df 同 min_periods」，实为 5 vs 15。"""
    doc = alpha_panel_to_engine_frame.__doc__ or ""
    assert "同 min_periods" not in doc
    assert str(ROLLING_MIN_PERIODS) in doc


def test_rolling_uses_module_constants():
    """源码结构锁：不许在函数体里再写一遍 20/5。"""
    import inspect

    src = inspect.getsource(alpha_panel_to_engine_frame)
    assert "ROLLING_WINDOW" in src and "ROLLING_MIN_PERIODS" in src
    assert "rolling(20" not in src
    assert "min_periods=5)" not in src
