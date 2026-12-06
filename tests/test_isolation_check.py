"""缺陷 FP / §70.157：自报隔离口径（eval_mode / panel_end）必须与产物交叉校验。

`fold_metrics` 的 OOS 终点、`scores.parquet` 的区间、panel 自身的右端是产物；
`report["eval_mode"]="tuning"` + `report["panel_end"]="2024-12-31"` 只是标签。
两者不一致时，下游会把**已消费**的盲测段当成「从未看过的证据」。
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.train_ml_composite import _finite_score_dates, _isolation_check, _scores_scope


def _panel(dates, codes=("000001.SZ", "000002.SZ")) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [[pd.Timestamp(d) for d in dates], list(codes)], names=["datetime", "instrument"]
    )
    return pd.DataFrame({"close": np.ones(len(idx))}, index=idx)


def _fold(*dates) -> SimpleNamespace:
    return SimpleNamespace(oos_dates=pd.DatetimeIndex([pd.Timestamp(d) for d in dates]))


def _values(panel: pd.DataFrame, fill: float = 0.5) -> np.ndarray:
    return np.full(len(panel), fill, dtype=float)


def test_clean_run_reports_ok():
    dates = ["2024-01-02", "2024-01-03", "2024-06-03"]
    panel = _panel(dates)
    out = _isolation_check(
        panel, _values(panel), [_fold("2024-01-02", "2024-01-03")], "2024-06-03", "tuning"
    )
    assert out["ok"] is True
    assert out["violations"] == {}
    assert out["folds_max"] == "2024-01-03"
    assert out["scores_max"] == "2024-06-03"
    assert out["eval_mode"] == "tuning"


def test_fold_oos_beyond_panel_end_is_flagged():
    """复现实测存量 run 20260914_123346 的形态：panel_end 说 2024-12-31，
    折的 OOS 却到 2026-09-11。"""
    panel = _panel(["2024-01-02", "2024-12-31"])
    folds = [_fold("2024-01-02", "2024-12-31"), _fold("2025-03-03", "2026-09-11")]
    out = _isolation_check(panel, _values(panel), folds, "2024-12-31", "tuning")
    assert out["ok"] is False
    assert set(out["violations"]) == {"folds"}
    assert out["violations"]["folds"]["max"] == "2026-09-11"
    assert out["violations"]["folds"]["over_days"] > 600


def test_scores_and_panel_both_flagged_when_beyond_end():
    panel = _panel(["2024-06-03", "2025-01-02"])
    out = _isolation_check(panel, _values(panel), [], "2024-12-31", "tuning")
    assert out["ok"] is False
    assert set(out["violations"]) == {"panel", "scores"}
    assert out["violations"]["scores"]["over_days"] == 2


def test_nan_scores_do_not_raise_scores_violation():
    """分数只在隔离线内，panel 却拉到了线外（例如 served 段）⇒ 只有 panel 越界。"""
    panel = _panel(["2024-06-03", "2025-01-02"])
    values = _values(panel)
    values[2:] = np.nan  # 2025-01-02 那两行没分
    out = _isolation_check(panel, values, [], "2024-12-31", "tuning")
    assert out["violations"].keys() == {"panel"}
    assert out["scores_max"] == "2024-06-03"


def test_no_folds_never_claims_clean_fold_span():
    panel = _panel(["2024-01-02"])
    out = _isolation_check(panel, _values(panel), [], "2024-01-02", "tuning")
    assert out["folds_max"] is None
    assert out["ok"] is True


def test_missing_panel_end_is_unknown_not_ok():
    """没记右端 ≠ 没问题（纪律 163）。"""
    panel = _panel(["2024-01-02"])
    out = _isolation_check(panel, _values(panel), [_fold("2024-01-02")], None, "tuning")
    assert out["ok"] is None
    assert out["panel_end"] is None
    assert out["violations"] == {}


def test_shares_date_extraction_with_scores_scope():
    """单一实现（纪律 141）：两条读数看到的日期集合必须逐位相同。"""
    panel = _panel(["2024-01-02", "2024-01-03"])
    values = _values(panel)
    values[:2] = np.nan  # 该日两只票都没分
    have = _finite_score_dates(values, panel)
    assert [str(pd.Timestamp(d).date()) for d in have] == ["2024-01-02", "2024-01-03"][1:]
    scope = _scores_scope(values, panel, [_fold("2024-01-03")], 5)
    assert scope["n_days"] == len(have)
    assert scope["start"] == "2024-01-03"
