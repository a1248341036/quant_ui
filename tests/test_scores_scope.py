# -*- coding: utf-8 -*-
"""§70.156 / 缺陷 GM：`scores_parquet` 口径必须落盘，不能让读的人猜。

`out_dir/scores.parquet` 有两种可能的语义——「折外 OOS 池」（每条分数都来自没见过该日的
模型）与「served-model 全面板预测」（in-sample）。两者文件名、格式、列名完全相同，
而净值差一等量级。`_scores_scope()` 把这件事写成 report 里的一个字段。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.train_ml_composite import _scores_scope


def _panel(dates: list[str], n_codes: int = 3) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(dates), [f"{i:06d}.SZ" for i in range(n_codes)]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame({"close": 1.0}, index=idx)


def _fold(dates: list[str]) -> SimpleNamespace:
    return SimpleNamespace(oos_dates=pd.DatetimeIndex(pd.to_datetime(dates)))


def test_scores_inside_folds_only_are_oos_pool() -> None:
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    panel = _panel(dates)
    values = np.full(len(panel), np.nan, dtype=np.float32)
    # 只有 01-04 / 01-05 有分数，且这两天正是折外日期
    mask = panel.index.get_level_values(0) >= pd.Timestamp("2024-01-04")
    values[np.asarray(mask)] = 0.5
    scope = _scores_scope(values, panel, [_fold(["2024-01-04", "2024-01-05"])], label_days=5)
    assert scope["fold_oos_only"] is True
    assert scope["n_days_outside_folds"] == 0
    assert scope["n_days"] == 2
    assert scope["start"] == "2024-01-04" and scope["end"] == "2024-01-05"
    assert scope["n_folds"] == 1 and scope["label_days"] == 5


def test_scores_outside_folds_mark_full_panel_prediction() -> None:
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    panel = _panel(dates)
    values = np.zeros(len(panel), dtype=np.float32)      # 全面板都有分数
    scope = _scores_scope(values, panel, [_fold(["2024-01-04"])], label_days=5)
    assert scope["fold_oos_only"] is False
    assert scope["n_days_outside_folds"] == 2
    assert scope["outside_sample"] == ["2024-01-02", "2024-01-03"]


def test_no_folds_never_claims_oos() -> None:
    """没有折信息时不能声称「折外」——「没记」与「记了且是」是两件事（纪律 163）。"""
    panel = _panel(["2024-01-02", "2024-01-03"])
    values = np.zeros(len(panel), dtype=np.float32)
    scope = _scores_scope(values, panel, [], label_days=5)
    assert scope["fold_oos_only"] is False
    assert scope["n_folds"] == 0
    assert scope["n_days_outside_folds"] == 2


def test_scope_counts_codes_not_rows() -> None:
    panel = _panel(["2024-01-02", "2024-01-03", "2024-01-04"], n_codes=4)
    values = np.ones(len(panel), dtype=np.float32)
    scope = _scores_scope(values, panel, [_fold(["2024-01-02", "2024-01-03", "2024-01-04"])],
                          label_days=1)
    assert scope["n_days"] == 3
    assert scope["n_codes"] == 4


def test_nan_rows_do_not_widen_scope() -> None:
    """部分 (票,日) 为 NaN（可交易集合过滤的产物）不该把区间撑大或缩掉可用日期。"""
    dates = ["2024-01-02", "2024-01-03"]
    panel = _panel(dates, n_codes=2)
    values = np.array([0.1, np.nan, np.nan, 0.2], dtype=np.float32)
    scope = _scores_scope(values, panel, [_fold(dates)], label_days=5)
    assert scope["n_days"] == 2
    assert scope["n_codes"] == 2
    assert scope["fold_oos_only"] is True


def test_all_nan_scores_report_empty_span() -> None:
    panel = _panel(["2024-01-02"])
    scope = _scores_scope(np.full(len(panel), np.nan), panel, [_fold(["2024-01-02"])], label_days=5)
    assert scope["n_days"] == 0 and scope["start"] is None and scope["end"] is None
    assert scope["fold_oos_only"] is False


def test_diff_tool_ignores_scores_scope_key() -> None:
    """清点表要认这个键（否则 --matrix 会对每一对报「有未归类键」）。"""
    from scripts.diff_run_caliber import IGNORED_TOP_KEYS

    assert "scores_scope" in IGNORED_TOP_KEYS


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
