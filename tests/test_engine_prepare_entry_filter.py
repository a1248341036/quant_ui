"""§1.16 入口筛选顺序：先按日再按票，结果必须与「先按票再按日」逐位相同。

历史实现是 `panel[panel["code"].isin(codes)].copy()` 再按日期切一刀。真实面板
（4.34M 行 / 4,983 只票）上 `isin(codes)` 命中 **95.5%** 的行 ⇒ 白建一张 4.15M 行
的中间表，实测 isin 71ms + 取数 93ms + 按日筛 29ms = **193ms**（占整个
`run_backtest` 的 28%）；顺序倒过来只要 **47ms**。

这里不看实现，只看**行为**：同一份脏面板（含窗口外日期、池外代码、重复键），
无论先筛哪一刀，`_prepare_backtest` 的输出必须逐位相同——顺序只是性能选择，
不许改变任何口径。另外一条结构锁禁止把 isin 挪回日期筛选之前。
"""
from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core.engine.config import BacktestConfig
from core.engine.prepare import PIVOT_COLUMNS, _prepare_backtest

START = "2024-07-01"
END = "2024-07-31"
WARMUP = 5
CODES = ["000001.SZ", "000002.SZ", "600000.SH"]
EXTRA_CODES = ["000004.SZ", "830001.BJ"]


def _dirty_panel() -> pd.DataFrame:
    """窗口外日期 + 池外代码 + 重复键 + 部分 NaN/0 价，全部混在一张表里。"""
    dates = pd.bdate_range("2024-06-10", "2024-08-15")  # 两端都超出 [START-warmup, END]
    codes = CODES + EXTRA_CODES
    rng = np.random.default_rng(20261213)
    rows = [{"date": d, "code": c} for d in dates for c in codes]
    # 人为重复键：把第一行再贴一遍（keep="last" 会保留后者）
    rows.append(dict(rows[0]))
    frame = pd.DataFrame(rows)
    for col in PIVOT_COLUMNS:
        frame[col] = rng.random(len(frame)) * 100.0
    frame.loc[frame.index[:3], "open"] = 0.0        # 停牌记 0
    frame.loc[frame.index[3:6], "open"] = np.nan    # 停牌记 NaN
    frame.loc[frame.index[6:9], "close"] = np.nan
    return frame


def _cfg(panel: pd.DataFrame) -> BacktestConfig:
    return BacktestConfig(
        panel=panel, codes=list(CODES), factor="close", ascending=False,
        start=START, end=END, capital=1_000_000.0, top_n=2, warmup_days=WARMUP,
    )


def _old_order(panel: pd.DataFrame) -> pd.DataFrame:
    """修前的两刀顺序（先票后日），只用于构造对照输入。"""
    sub = panel[panel["code"].isin(CODES)].copy()
    calc_start = pd.Timestamp(START) - pd.Timedelta(days=WARMUP)
    return sub[(sub["date"] >= calc_start) & (sub["date"] <= pd.Timestamp(END))]


def _assert_same(a: dict, b: dict, tag: str) -> None:
    assert sorted(a) == sorted(b), tag
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, pd.DataFrame):
            pd.testing.assert_frame_equal(va, vb, check_names=True, obj=f"{tag}:{key}")
        elif isinstance(va, np.ndarray):
            assert va.shape == vb.shape, f"{tag}:{key} 形状不同"
            assert np.array_equal(va, vb, equal_nan=True), f"{tag}:{key} 逐位不同"
        elif isinstance(va, pd.Index):
            assert va.equals(vb), f"{tag}:{key} 索引不同"
        else:
            assert va == vb, f"{tag}:{key} 不同"


def test_dirty_panel_filter_order_is_bit_identical() -> None:
    dirty = _dirty_panel()
    got = _prepare_backtest(_cfg(dirty))
    # 对照：调用方已经把「先票后日」筛过的面板喂进来（内部再筛一次是幂等的）
    want = _prepare_backtest(_cfg(_old_order(dirty)))
    _assert_same(got, want, "dirty vs 预筛面板")
    assert got["codes_used"] == list(CODES)


def test_out_of_window_and_out_of_pool_rows_are_dropped() -> None:
    dirty = _dirty_panel()
    prep = _prepare_backtest(_cfg(dirty))
    close = prep["close"]
    assert list(close.columns) == CODES, "池外代码不许漏进来"
    assert close.index.min() >= pd.Timestamp(START) - pd.Timedelta(days=WARMUP)
    assert close.index.max() <= pd.Timestamp(END), "窗口外日期不许漏进来"


def test_empty_after_filter_raises() -> None:
    dirty = _dirty_panel()
    cfg = replace(_cfg(dirty), start="2030-01-01", end="2030-02-01")
    with pytest.raises(ValueError, match="没有数据"):
        _prepare_backtest(cfg)


def test_date_filter_stays_before_code_isin() -> None:
    """结构锁：日期掩码必须先行。若有人把 isin 挪回去，4.15M 行中间表就回来了。"""
    src = inspect.getsource(_prepare_backtest)
    i_date = src.find("date_mask = ")
    i_isin = src.find('sub["code"].isin(codes)')
    assert i_date != -1 and i_isin != -1
    assert i_date < i_isin, "日期掩码必须在 isin 之前"
    # 不许再出现「先按票取一份再按日切」的两段式
    assert 'panel[panel["code"].isin(codes)]' not in src
