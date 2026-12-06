"""缺陷 HG（§70.159）：pred 分数覆盖守卫必须**分两端**看，且画像随读数走。

修前只有一条「有分数日占比 < 50%」的守卫 ⇒ 实测 `pred_demo.parquet`
（2024-07-01~2026-11-27）跑 2023-05-01~2026-06-30 这个「3 年窗」时占比
484/765 = **63.3%**，一条告警都不打，而缺口全在**前 281 个交易日**——
那段组合从不建仓、净值是平线，指标仍按整窗年化。反过来推分停在旧日期时，
缺口在**尾部几天**，而那正是「本周名单」被读的几天。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.factors import (
    PRED_MAX_HEAD_GAP_DAYS,
    PRED_MAX_TAIL_GAP_DAYS,
    _inject_pred_factor,
    pred_coverage,
)


def _days(n: int, start: str = "2024-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n)


def _pred(days: pd.DatetimeIndex, codes, live: slice | None = None) -> pd.DataFrame:
    """构造 pred 矩阵：`live` 指定的行有分数，其余全 NaN。"""
    mat = pd.DataFrame(np.nan, index=days, columns=codes)
    if live is not None:
        mat.iloc[live] = np.linspace(0.0, 1.0, len(codes))
    return mat


CODES = ["000001", "000002", "000003"]


# ---------------------------------------------------------------- 画像本体


def test_coverage_reports_head_and_tail_gaps_separately():
    days = _days(20)
    cov = pred_coverage(_pred(days, CODES, live=slice(5, 15)))
    assert cov["total_days"] == 20
    assert cov["covered_days"] == 10
    assert cov["ratio"] == pytest.approx(0.5)
    assert cov["head_gap_days"] == 5
    assert cov["tail_gap_days"] == 5
    assert cov["first_covered"] == days[5]
    assert cov["last_covered"] == days[14]


def test_coverage_of_all_nan_is_zero_not_missing_keys():
    """全 NaN ⇒ 两端缺口都等于窗口长度；键必须齐（`None` 与「0 天」可区分）。"""
    days = _days(8)
    cov = pred_coverage(_pred(days, CODES))
    assert cov["covered_days"] == 0
    assert cov["ratio"] == 0.0
    assert cov["first_covered"] is None
    assert cov["head_gap_days"] == 8
    assert cov["tail_gap_days"] == 8


def test_coverage_counts_trading_days_not_calendar_days():
    """缺口是**交易日**数（年化/SE 都按交易日算，纪律 BB）。"""
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04",
                            "2024-01-05", "2024-01-08"])
    cov = pred_coverage(_pred(days, CODES, live=slice(4, 5)))
    assert cov["head_gap_days"] == 4  # 日历上是 6 天，交易日只有 4 天


def test_reading_start_excludes_warmup_from_gap():
    """预热段缺分数无害：缺口只量读数段（纪律 161：同一窗口）。

    修前守卫在 `close.index` 全段上量 ⇒ 窗口内缺 5 天会被写成「缺 20 天」。
    """
    days = _days(20)
    pred = _pred(days, CODES, live=slice(15, 20))
    full = pred_coverage(pred)
    seg = pred_coverage(pred, reading_start=days[10])
    assert full["head_gap_days"] == 15
    assert seg["warmup_excluded_days"] == 10
    assert seg["head_gap_days"] == 5      # 只算 days[10:15]
    assert seg["total_days"] == 10
    assert seg["window_start"] == days[10]


# ------------------------------------------------ 告警：占比够也必须有话说


def test_head_gap_warns_even_when_total_ratio_passes(capsys):
    """核心回归：63% 占比过 50% 线，但前段整段无信号 ⇒ 必须点名告警。"""
    days = _days(100)
    # 前 40 天无分数（40%），后 60 天有分数 ⇒ ratio = 0.60 > PRED_MIN_DAY_COVERAGE
    cov = pred_coverage(_pred(days, CODES, live=slice(40, 100)))
    assert cov["ratio"] > 0.5
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    _inject_pred_factor({}, close, "pred", None,
                        external_scores=_pred(days, CODES, live=slice(40, 100)))
    err = capsys.readouterr().err
    assert "开头缺 40 个交易日" in err
    assert "末尾" not in err


def test_tail_gap_warns_and_points_at_the_roster(capsys):
    """推分停在旧日期：尾部缺口要单独点名（那几天正是名单被读的几天）。"""
    days = _days(60)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    _inject_pred_factor({}, close, "pred", None,
                        external_scores=_pred(days, CODES, live=slice(0, 50)))
    err = capsys.readouterr().err
    assert "末尾缺 10 个交易日" in err
    assert "名单" in err


def test_edges_within_tolerance_stay_silent(capsys):
    """放假/停牌级缺口（≤ 阈值）不该刷告警。"""
    days = _days(60)
    live = slice(PRED_MAX_HEAD_GAP_DAYS, 60 - PRED_MAX_TAIL_GAP_DAYS)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    _inject_pred_factor({}, close, "pred", None,
                        external_scores=_pred(days, CODES, live=live))
    assert capsys.readouterr().err == ""


def test_all_nan_still_says_metrics_are_meaningless(capsys):
    days = _days(10)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    _inject_pred_factor({}, close, "pred", None,
                        external_scores=_pred(days, CODES))
    err = capsys.readouterr().err
    assert "没有任何一天" in err


# ------------------------------------------- 画像随读数走（纪律 79/134）


def test_coverage_written_into_out_dict_and_marks_used(capsys):
    days = _days(30)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    out: dict = {"used": False}
    _inject_pred_factor({}, close, "pred", None,
                        external_scores=_pred(days, CODES, live=slice(0, 30)),
                        coverage_out=out)
    capsys.readouterr()
    assert out["used"] is True
    assert out["ratio"] == pytest.approx(1.0)
    assert out["head_gap_days"] == 0 and out["tail_gap_days"] == 0


def test_non_pred_factor_marks_used_false_not_missing():
    """没用 pred 的读数：`used=False`，与「用了且全覆盖」可区分。"""
    days = _days(10)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    out: dict = {"used": True}
    _inject_pred_factor({}, close, "mom20", None, coverage_out=out)
    assert out["used"] is False
    assert "ratio" not in out


def test_coverage_out_is_optional():
    """不传 `coverage_out` 时行为与修前一致（只有 stderr 告警）。"""
    days = _days(10)
    close = pd.DataFrame(100.0, index=days, columns=CODES)
    factors = _inject_pred_factor({}, close, "pred", None,
                                  external_scores=_pred(days, CODES, live=slice(0, 5)))
    assert "pred" in factors
    assert factors["pred"].notna().any(axis=1).sum() == 5
