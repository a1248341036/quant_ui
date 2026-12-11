# -*- coding: utf-8 -*-
"""参数敏感性表（P0-5）与 PBO 的同源约束。

这一套测试守的是两件事：
1. **敏感性表与 PBO 必须来自同一个 `(T, M)` 矩阵**——臂数不一致就直接抛，
   不许「表里 10 臂、PBO 算 14 臂」。
2. 三行（最好 / 中位 / 最差）**有唯一定义**：中位是夏普升序的第 `(M+1)//2` 个，
   零波动的臂不得冒充中位（它的夏普是 `None`，不是 0）。
"""
from __future__ import annotations

import numpy as np
import pytest

from alphaagent.factor.stacking.pbo import (
    cscv,
    format_line,
    format_sensitivity_line,
    sensitivity_table,
)


def _matrix(n_periods: int = 240, n_arms: int = 5, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0004, 0.01, size=(n_periods, 1))
    noise = rng.normal(0.0, 0.004, size=(n_periods, n_arms))
    # 每臂给不同的漂移，保证夏普有确定的排序（臂 0 最好）
    drift = np.linspace(0.0008, -0.0004, n_arms)
    return base + noise + drift


def test_n_arms_matches_pbo_by_construction():
    perf = _matrix()
    res = sensitivity_table(perf, [f"arm{i}" for i in range(perf.shape[1])])
    assert res["n_arms"] == perf.shape[1]
    assert res["n_periods"] == perf.shape[0]
    assert res["pbo"]["n_strategies"] == perf.shape[1]
    assert res["n_arms_matches_pbo"] is True
    assert res["pbo"]["n_splits"] > 0


def test_pbo_with_different_arm_count_raises():
    perf = _matrix(n_arms=4)
    other = cscv(_matrix(n_arms=6))
    assert other["n_strategies"] == 6
    with pytest.raises(ValueError, match="P0-5"):
        sensitivity_table(perf, pbo_result=other)


def test_passing_matching_pbo_result_is_kept_not_recomputed():
    perf = _matrix()
    pbo = cscv(perf)
    res = sensitivity_table(perf, pbo_result=pbo)
    assert res["pbo"] is pbo
    assert res["n_arms_matches_pbo"] is True


def test_params_length_mismatch_raises():
    perf = _matrix(n_arms=3)
    with pytest.raises(ValueError, match="一一对应"):
        sensitivity_table(perf, ["a", "b"])


def test_sharpe_rank_one_is_the_best_arm():
    perf = _matrix()
    res = sensitivity_table(perf, [f"arm{i}" for i in range(perf.shape[1])])
    ranks = {r["arm"]: r["sharpe_rank"] for r in res["arms"]}
    by_sharpe = sorted(res["arms"], key=lambda r: -r["sharpe"])
    assert by_sharpe[0]["sharpe_rank"] == 1
    assert by_sharpe[-1]["sharpe_rank"] == len(by_sharpe)
    assert set(ranks.values()) == set(range(1, perf.shape[1] + 1))
    assert res["best"]["arm"] == by_sharpe[0]["arm"]
    assert res["worst"]["arm"] == by_sharpe[-1]["arm"]


@pytest.mark.parametrize("n_arms", [4, 5, 6])
def test_median_is_lower_middle_by_sharpe(n_arms):
    perf = _matrix(n_arms=n_arms)
    res = sensitivity_table(perf, [f"arm{i}" for i in range(n_arms)])
    ascending = sorted(res["arms"], key=lambda r: r["sharpe"])
    assert res["median"]["arm"] == ascending[(n_arms + 1) // 2 - 1]["arm"]
    # 偶数臂取「偏低」的那个中位，不是偏高
    if n_arms % 2 == 0:
        assert res["median"]["sharpe"] <= ascending[n_arms // 2]["sharpe"]


def test_zero_variance_arm_has_no_sharpe_and_cannot_be_median():
    perf = _matrix(n_arms=4)
    perf[:, 2] = 0.0  # 零波动：夏普不可算
    res = sensitivity_table(perf, [f"arm{i}" for i in range(4)])
    flat = [r for r in res["arms"] if r["arm"] == "arm2"][0]
    assert flat["sharpe"] is None
    assert flat["sharpe_rank"] is None
    assert res["median"]["arm"] != "arm2"
    assert res["best"]["arm"] != "arm2"


def test_annual_return_consistent_with_total_return():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, size=(488, 1))
    res = sensitivity_table(r, periods_per_year=244.0)
    row = res["arms"][0]
    expected_total = float(np.prod(1.0 + r[:, 0]) - 1.0)
    assert row["total_return"] == pytest.approx(expected_total, rel=1e-12)
    assert row["annual_return"] == pytest.approx((1.0 + expected_total) ** (244.0 / 488.0) - 1.0,
                                                rel=1e-12)


def test_max_drawdown_measured_on_equity_curve():
    r = np.array([[0.10], [-0.20], [0.05]])
    res = sensitivity_table(r, periods_per_year=1.0)
    # equity 1 → 1.10 → 0.88 → 0.924，峰值 1.10 ⇒ 回撤 -20%
    assert res["arms"][0]["max_drawdown"] == pytest.approx(-0.20, abs=1e-12)


def test_bankrupt_arm_reports_no_annual_return():
    r = np.array([[0.05], [-1.0], [0.05]])
    res = sensitivity_table(r, periods_per_year=1.0)
    row = res["arms"][0]
    assert row["bankrupt"] is True
    assert row["total_return"] == -1.0
    assert row["annual_return"] is None


def test_single_arm_matrix_still_gives_best_row():
    r = np.full((30, 1), 0.001)
    res = sensitivity_table(r)
    assert res["n_arms"] == 1
    assert res["pbo"]["pbo"] is None           # M<2 ⇒ 没有「挑」这件事
    assert res["n_arms_matches_pbo"] is None
    assert res["best"]["arm"] == "arm0"
    assert res["median"]["arm"] == "arm0"
    assert isinstance(format_sensitivity_line(res), str)


def test_not_a_matrix_returns_blank_shell():
    res = sensitivity_table(np.zeros(10))
    assert res["n_arms"] == 0
    assert res["best"] is None
    assert "不可算" in format_sensitivity_line(res)


def test_format_line_shows_three_rows_and_selection_bias_warning():
    perf = _matrix()
    res = sensitivity_table(perf, [f"arm{i}" for i in range(perf.shape[1])])
    text = format_sensitivity_line(res)
    for token in ("最好臂", "中位臂", "最差臂", "PBO=", "选择偏差"):
        assert token in text


def test_spread_and_best_minus_median_use_sharpe():
    perf = _matrix()
    res = sensitivity_table(perf)
    vals = [r["sharpe"] for r in res["arms"]]
    assert res["sharpe_spread"] == pytest.approx(max(vals) - min(vals), rel=1e-12)
    assert res["sharpe_best_minus_median"] == pytest.approx(
        max(vals) - res["median"]["sharpe"], rel=1e-12)


def test_pbo_format_line_still_works_on_same_result():
    perf = _matrix()
    res = sensitivity_table(perf)
    assert "PBO=" in format_line(res["pbo"])

def test_duplicate_arms_are_reported_not_silently_counted():
    """参数落在同一档 ⇒ 两列逐位相同。必须报出分组（真实语料首测就撞上）。"""
    perf = _matrix(n_arms=3)
    dup = np.column_stack([perf[:, 0], perf[:, 0], perf[:, 1]])
    res = sensitivity_table(dup, ["n10_b0.20", "n10_b0.25", "n20_b0.25"])
    assert res["duplicate_arms"] == [["n10_b0.20", "n10_b0.25"]]
    line = format_sensitivity_line(res)
    assert "逐位相同" in line
    assert "2 条独立净值" in line


def test_no_duplicate_arms_key_present_and_empty():
    res = sensitivity_table(_matrix(n_arms=4), ["a", "b", "c", "d"])
    assert res["duplicate_arms"] == []
    assert "逐位相同" not in format_sensitivity_line(res)


def test_blank_shell_has_duplicate_arms_key():
    res = sensitivity_table([1.0, 2.0, 3.0])
    assert res["duplicate_arms"] == []
