"""最终分数矩阵的覆盖画像（缺陷 JA / docs §70.161）的回归测试。

背景：`pred_coverage`（缺陷 HG）只量 **pred 素材**这一条路，而「最终分数矩阵」在
**任何**因子路径上都会整段为空——因子的滚动窗口比 `warmup_days` 长时，读数窗口
开头就有一大段全 NaN，引擎把 NaN 读作「不可选」⇒ 不建仓、净值平线。实测
`ma_cross10_500` + `warmup_days=250`（2023-05~2026-06）：有分数日占比 **56.3%**、
头缺口 **334 个交易日**、零成交日 335 天，**一条告警都不打**；同时段 `mom20` 是
100% / 0 天。这条缺陷此前完全不可见：页面上只看到「年化」和一条平线的头段。

本测试钉住六条语义：
  1. `matrix_coverage` 的两端缺口按**交易日**数、`reading_start` 之前的预热段不计缺口；
  2. DataFrame 与 (ndarray, index) 两个入口**逐位相同**（同一份实现，纪律 185）；
  3. `inf` 不算「有分数」（引擎只认有限值）；
  4. `pred_coverage` 就是 `matrix_coverage` 的 DataFrame 入口（两条路一把尺子）；
  5. 引擎真的把画像交出来，且长窗口因子/预热不足时 `head_gap_days > 0`；
  6. 页面响应与名单响应都带 `score_coverage`（只写引擎不传出去 = 空转，纪律 59）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine.factors import (
    SCORE_MAX_HEAD_GAP_DAYS,
    _warn_score_coverage,
    matrix_coverage,
    pred_coverage,
)
from core.engine import run_backtest

ROOT = Path(__file__).resolve().parents[1]


def _cal(n: int = 10) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=n)


def _df(values: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=_cal(len(values)),
                        columns=["A", "B"])


# ── 1. 两端缺口 ─────────────────────────────────────────────────────────────

def test_head_and_tail_gap_counted_in_trading_days() -> None:
    nan = np.nan
    df = _df([[nan, nan], [nan, nan], [1.0, 2.0], [1.0, 2.0], [nan, nan]])
    cov = matrix_coverage(df)
    assert cov["total_days"] == 5
    assert cov["covered_days"] == 2
    assert cov["head_gap_days"] == 2
    assert cov["tail_gap_days"] == 1
    assert cov["first_covered"] == _cal(5)[2]
    assert cov["last_covered"] == _cal(5)[3]


def test_one_finite_cell_is_enough_for_the_day() -> None:
    """只要该行有一只票有分数，这一天就算「有分数」——整行才叫没有。"""
    nan = np.nan
    cov = matrix_coverage(_df([[nan, 1.0], [2.0, nan]]))
    assert cov["covered_days"] == 2
    assert cov["ratio"] == 1.0


def test_reading_start_excludes_warmup_from_gaps() -> None:
    """预热段缺分数无害：不计缺口，只记 `warmup_excluded_days`（纪律 161）。"""
    nan = np.nan
    cal = _cal(6)
    df = _df([[nan, nan], [nan, nan], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    cov = matrix_coverage(df, reading_start=cal[2])
    assert cov["warmup_excluded_days"] == 2
    assert cov["total_days"] == 4
    assert cov["head_gap_days"] == 0
    assert cov["ratio"] == 1.0


# ── 2. 两个入口逐位相同 ────────────────────────────────────────────────────

def test_ndarray_and_dataframe_paths_agree() -> None:
    nan = np.nan
    df = _df([[nan, nan], [1.0, 2.0], [3.0, nan]])
    a = matrix_coverage(df)
    b = matrix_coverage(df.to_numpy(dtype=float), index=df.index)
    assert a == b


def test_ndarray_without_index_is_rejected() -> None:
    with pytest.raises(ValueError):
        matrix_coverage(np.zeros((3, 2)))


def test_row_count_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        matrix_coverage(np.zeros((3, 2)), index=_cal(2))


# ── 3. inf 不算有分数 ──────────────────────────────────────────────────────

def test_inf_is_not_a_score() -> None:
    cov = matrix_coverage(_df([[np.inf, np.inf], [1.0, 2.0]]))
    assert cov["covered_days"] == 1
    assert cov["head_gap_days"] == 1


# ── 4. pred 与 score 共用一把尺子 ─────────────────────────────────────────

def test_pred_coverage_delegates_to_matrix_coverage() -> None:
    nan = np.nan
    df = _df([[nan, nan], [1.0, 2.0], [1.0, 2.0]])
    assert pred_coverage(df) == matrix_coverage(df)


# ── 5. 引擎把画像交出来 ────────────────────────────────────────────────────

def _frame(n: int = 26) -> pd.DataFrame:
    """两票面板；两票都涨，`ma_cross5_10` 需要 10 行才有第一个有限值。"""
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for i, d in enumerate(dates):
        for code, base in (("AAA.SH", 10.0), ("BBB.SZ", 20.0)):
            close = base * (1.01 ** i)
            rows.append({
                "date": d, "code": code, "open": close, "high": close,
                "low": close, "close": close, "turnover": 0.05,
                "amount": 1e9, "am20": 1e9, "turn20": 0.05, "is_st": 0.0,
            })
    return pd.DataFrame(rows)


def _run(frame: pd.DataFrame, *, start: str, warmup_days: int) -> dict:
    return run_backtest(
        frame,
        codes=["AAA.SH", "BBB.SZ"],
        factor="ma_cross5_10",
        ascending=False,
        start=start,
        end=str(frame["date"].max().date()),
        capital=100_000.0,
        top_n=1,
        freq="daily",
        warmup_days=warmup_days,
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=0.0,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
    )


def _day(frame: pd.DataFrame, i: int) -> str:
    """第 i 个**交易日**（frame 是日期主序 × 两票，行号不是日期号）。"""
    return str(sorted(frame["date"].unique())[i])[:10]


def test_engine_reports_head_gap_when_warmup_is_too_short(capsys) -> None:
    frame = _frame()
    res = _run(frame, start=_day(frame, 0), warmup_days=0)
    cov = res["score_coverage"]
    assert cov is not None
    # ma_cross5_10 的 10 日窗口 ⇒ 前 9 个交易日全 NaN
    assert cov["head_gap_days"] == 9
    assert cov["covered_days"] == cov["total_days"] - 9
    assert cov["head_gap_days"] > SCORE_MAX_HEAD_GAP_DAYS
    assert "缺陷 JA" in capsys.readouterr().err


def test_engine_reports_full_coverage_when_warmup_covers_window() -> None:
    frame = _frame()
    res = _run(frame, start=_day(frame, 15), warmup_days=60)
    cov = res["score_coverage"]
    assert cov["head_gap_days"] == 0
    assert cov["tail_gap_days"] == 0
    assert cov["ratio"] == 1.0
    assert cov["warmup_excluded_days"] > 0


def test_pred_and_score_coverage_are_separate_keys() -> None:
    """两层各报各的：pred 没被用到时 `used=False`，而 score 照样有数。"""
    frame = _frame()
    res = _run(frame, start=_day(frame, 0), warmup_days=0)
    assert res["pred_coverage"]["used"] is False
    assert res["score_coverage"]["used"] is True


# ── 6. 告警文案 ────────────────────────────────────────────────────────────

def test_warn_for_empty_matrix(capsys) -> None:
    cov = matrix_coverage(_df([[np.nan, np.nan]]))
    _warn_score_coverage(cov, "demo")
    err = capsys.readouterr().err
    assert "没有任何一天" in err
    assert "demo" in err


def test_warn_is_silent_when_fully_covered(capsys) -> None:
    _warn_score_coverage(matrix_coverage(_df([[1.0, 1.0], [1.0, 1.0]])), "demo")
    assert capsys.readouterr().err == ""


# ── 7. 两条链路都要把画像传出去（纪律 59）────────────────────────────────

def test_backtest_router_payload_exposes_score_coverage() -> None:
    src = (ROOT / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    assert src.count('"score_coverage"') >= 2, \
        "主回测响应与 /signals 响应都要带 score_coverage"
    assert "score_cov_out=sig_score_cov" in src, \
        "/signals 要用独立的 score_cov_out，不能往 pred_coverage 里混写"
