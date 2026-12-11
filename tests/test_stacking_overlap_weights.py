"""训练样本重叠权重（P0-4 / docs §70.240，缺陷 ND）回归。

覆盖四件事：
1. `overlap_sample_weights` 的语义：权重 = 标签窗口内 `1/并发数` 的平均、均值归一到 1；
   **密集稳态面板上权重必然近似全等**（重叠对每一行是一样的），这是设计事实不是 bug，
   所以「独立观测数」由诊断 `n_eff_overlap` 如实报出，而不是靠权重制造出来；
   真正被区分的是窗口边缘 / 停牌 / 稀疏处 —— 那里权重必须比密集处高。
2. 输入校验（长度不一致 / horizon<1）抛错，不许静默降级。
3. `sample_weight_summary` 的读数形状（mode=none 不带读数、Kish 量尺度无关）。
4. `fit_predict_walkforward` 的接线：权重全等于同一值时**不传** `sample_weight`
   ⇒ 预测与等权**逐位相同**；权重非 flat 时真的进模型（预测改变）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.model import (
    OVERLAP_WEIGHT_MODES,
    WalkForwardFold,
    fit_predict_walkforward,
    overlap_sample_weights,
    sample_weight_summary,
)


def _dates(n_days: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n_days)


# ── 一、语义 ────────────────────────────────────────────────────────────────


def test_no_overlap_when_horizon_is_one_day():
    """horizon=1 ⇒ 标签窗口只有一天，同票任何两行都不相交 ⇒ 权重全 1。"""
    d = _dates(10)
    weights, diag = overlap_sample_weights(list(d), ["000001.SZ"] * 10, 1)
    assert np.allclose(weights, 1.0)
    assert diag["mean_concurrency"] == pytest.approx(1.0)
    assert diag["n_eff_overlap"] == pytest.approx(10.0)


def test_single_row_per_code_gets_unit_weight():
    d = _dates(20)
    codes = [f"{i:06d}.SZ" for i in range(20)]  # 每天一只不同的票
    weights, diag = overlap_sample_weights(list(d), codes, 5)
    assert np.allclose(weights, 1.0)
    assert diag["mean_concurrency"] == pytest.approx(1.0)


def test_dense_series_yields_near_flat_weights_but_honest_n_eff():
    """密集稳态：权重近似全等（这是事实），而独立观测数上界 ≈ 行数/horizon。"""
    d = _dates(200)
    weights, diag = overlap_sample_weights(list(d), ["000001.SZ"] * 200, 5)
    assert weights.mean() == pytest.approx(1.0)
    # 只有窗口两端两行并发数 < horizon，其余全等 ⇒ 权重离散度极小但不为零
    summary = sample_weight_summary(weights, "uniqueness", horizon_days=5, diagnostics=diag)
    # 差异只来自窗口两端（首/末 horizon-1 行并发数不足）⇒ 离散度小但非零
    assert summary["cv"] < 0.2
    assert summary["share_downweighted"] > 0.9
    # 起点并发数在两端不足 horizon（首 4 行 1..4、末 4 行 4..1）⇒ 平均略低于 5
    assert summary["mean_concurrency"] == pytest.approx(4.95, abs=1e-6)
    assert summary["n_eff_overlap"] == pytest.approx(200 / 4.95, abs=0.2)
    assert 0.19 < summary["n_eff_overlap_ratio"] < 0.21


def test_isolated_rows_get_heavier_weight_than_dense_rows():
    """稀疏处（停牌/断档）的行权重必须明显高于密集处 —— 这是本功能唯一的信息来源。"""
    d = _dates(12)
    dates = list(d[:10]) + [d[10], d[11]]
    codes = ["000001.SZ"] * 10 + ["600000.SH", "600000.SH"]
    weights, diag = overlap_sample_weights(dates, codes, 5)
    dense = weights[:10]
    sparse = weights[-1]
    assert sparse > dense.mean() * 1.2
    assert weights.mean() == pytest.approx(1.0)
    # 稀疏那两行的并发数各为 2（互不重叠的另一只票）
    assert diag["mean_concurrency"] < 5.0


def test_mean_is_normalised_to_one_for_mixed_input():
    rng = np.random.default_rng(20261212)
    n = 300
    d = pd.bdate_range("2024-01-01", periods=60)
    dates = [d[i] for i in rng.integers(0, len(d), size=n)]
    codes = [f"{i:06d}.SZ" for i in rng.integers(0, 15, size=n)]
    weights, diag = overlap_sample_weights(dates, codes, 5)
    assert weights.shape == (n,)
    assert weights.mean() == pytest.approx(1.0)
    assert np.all(weights > 0)
    assert diag["n_rows"] == n
    assert diag["n_eff_overlap"] <= n


def test_duplicate_rows_of_same_code_are_handled():
    """同票同日重复行（不该出现，但接口不许崩，也不许给出非有限权重）。"""
    d = _dates(5)
    dates = list(d) + [d[2]]
    codes = ["000001.SZ"] * 6
    weights, _diag = overlap_sample_weights(dates, codes, 3)
    assert np.all(np.isfinite(weights))
    assert weights.mean() == pytest.approx(1.0)


# ── 二、输入校验 ────────────────────────────────────────────────────────────


def test_horizon_below_one_raises():
    with pytest.raises(ValueError):
        overlap_sample_weights(["2024-01-01"], ["000001.SZ"], 0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        overlap_sample_weights(["2024-01-01", "2024-01-02"], ["000001.SZ"], 5)


# ── 三、摘要形状 ────────────────────────────────────────────────────────────


def test_summary_for_none_mode_has_no_readings():
    summary = sample_weight_summary(None, "none", horizon_days=5)
    assert summary["mode"] == "none"
    assert "n_rows" not in summary


def test_kish_effective_n_is_scale_invariant():
    """Kish 量只反映离散度：权重乘任何常数，n_eff 不变（所以它不能冒充「独立观测数」）。"""
    weights = np.array([0.5, 1.0, 1.0, 2.5])
    a = sample_weight_summary(weights, "uniqueness", horizon_days=5)
    b = sample_weight_summary(weights * 7.0, "uniqueness", horizon_days=5)
    assert a["n_eff_kish"] == pytest.approx(b["n_eff_kish"])


def test_summary_flat_weights_give_effective_n_equal_to_rows():
    weights = np.ones(50)
    summary = sample_weight_summary(weights, "uniqueness", horizon_days=1)
    assert summary["n_eff_kish"] == pytest.approx(50.0)
    assert summary["n_eff_kish_ratio"] == pytest.approx(1.0)
    assert summary["share_downweighted"] == 0.0


def test_weight_modes_constant_covers_none_and_uniqueness():
    assert "none" in OVERLAP_WEIGHT_MODES
    assert "uniqueness" in OVERLAP_WEIGHT_MODES


# ── 四、接线：flat 权重必须逐位等于等权 ────────────────────────────────────────


def _synthetic_case(n_days: int = 260, n_codes: int = 25, seed: int = 7):
    rng = np.random.default_rng(seed)
    d = _dates(n_days)
    dates = np.repeat(d.values, n_codes)
    codes = np.tile(np.array([f"{i:06d}.SZ" for i in range(n_codes)]), n_days)
    k = 4
    X = rng.normal(size=(dates.size, k)).astype(np.float32)
    # 标签只由前两列决定，保证权重有东西可影响
    y = (2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.1 * rng.normal(size=dates.size)).astype(np.float32)
    folds = [
        WalkForwardFold(
            train_dates=pd.DatetimeIndex(d[:180]),
            oos_dates=pd.DatetimeIndex(d[180:]),
        )
    ]
    return X, y, pd.Series(dates), codes, folds


def test_flat_sample_weight_is_bit_identical_to_unweighted():
    X, y, dates, _codes, folds = _synthetic_case()
    base, _rep, _w, _c = fit_predict_walkforward(
        X, y, dates, folds, kind="ridge", collect_diagnostics=False
    )
    flat, _rep2, _w2, _c2 = fit_predict_walkforward(
        X, y, dates, folds, kind="ridge", collect_diagnostics=False,
        sample_weight=np.ones(len(y)),
    )
    assert np.array_equal(base, flat, equal_nan=True)


def test_non_flat_weight_changes_predictions():
    X, y, dates, _codes, folds = _synthetic_case()
    base, _rep, _w, _c = fit_predict_walkforward(
        X, y, dates, folds, kind="ridge", collect_diagnostics=False
    )
    w = np.where(y > 0, 3.0, 0.2)
    weighted, rep, _w2, _c2 = fit_predict_walkforward(
        X, y, dates, folds, kind="ridge", collect_diagnostics=False,
        sample_weight=w,
    )
    assert not np.array_equal(base, weighted, equal_nan=True)
    # Kish 等效样本量必须落进逐折报告，且小于样本行数
    assert "weight_n_eff" in rep[0]
    assert rep[0]["weight_n_eff"] < rep[0]["n_train"]


def test_wrong_length_sample_weight_raises():
    X, y, dates, _codes, folds = _synthetic_case()
    with pytest.raises(ValueError):
        fit_predict_walkforward(
            X, y, dates, folds, kind="ridge", collect_diagnostics=False,
            sample_weight=np.ones(3),
        )


def test_non_finite_sample_weight_raises():
    X, y, dates, _codes, folds = _synthetic_case()
    w = np.ones(len(y))
    w[0] = np.nan
    with pytest.raises(ValueError):
        fit_predict_walkforward(
            X, y, dates, folds, kind="ridge", collect_diagnostics=False,
            sample_weight=w,
        )
