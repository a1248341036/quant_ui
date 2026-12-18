# -*- coding: utf-8 -*-
"""Task 1（2026-12-18）：ML 训练目标变换 + LightGBM huber/lambdarank 回归。

覆盖 6 类要求：
1. raw 与旧 label 逐位相等；
2. cs_excess_winsor 逐日标准化且无跨日泄漏；
3. ind_excess_winsor 行业均值平移不变；
4. cs_rank / cs_rank_gauss 保持严格单调且对极端离群稳健；
5. ST 掩码先于目标变换生效；
6. huber / lambdarank 可在合成面板跑通，raw+regression 与旧口径无差异。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.dataset import (
    FactorEntry,
    TARGET_TRANSFORMS,
    build_dataset_from_values,
    transform_train_target,
)
from alphaagent.factor.stacking.model import (
    WalkForwardFold,
    _discretize_rank_relevance,
    fit_predict_walkforward,
    make_model,
)


def _panel(n_days: int, n_names: int, industries: list[str] | None = None) -> pd.DataFrame:
    days = pd.bdate_range("2024-01-02", periods=n_days)
    idx = pd.MultiIndex.from_product(
        [days, [f"{i:06d}.SZ" for i in range(n_names)]], names=["datetime", "instrument"]
    )
    panel = pd.DataFrame(index=idx)
    if industries is not None:
        pattern = (list(industries) * (n_names // len(industries) + 1))[:n_names]
        panel["industry_sw_l1"] = np.tile(pattern, n_days)
    return panel


def test_raw_is_bitwise_identical_to_original_label():
    raw = np.array([0.1, np.nan, -0.2, np.inf, 0.3], dtype=np.float32)
    panel = _panel(1, len(raw))
    out = transform_train_target(raw, panel, mode="raw")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, raw)
    assert np.isnan(out[1]) and np.isposinf(out[3])
    with pytest.raises(ValueError):
        transform_train_target(raw, panel, mode="not_a_mode")


def test_cs_excess_winsor_daily_standardization_and_no_cross_day_leak():
    rng = np.random.default_rng(11)
    panel = _panel(2, 20, ["A", "B"])
    raw = rng.normal(size=len(panel)).astype(np.float32)
    raw[5] = np.nan
    raw[30] = np.inf
    out = transform_train_target(raw, panel, mode="cs_excess_winsor")
    assert np.isnan(out[5]) and np.isnan(out[30])
    for day in range(2):
        blk = out[day * 20:(day + 1) * 20]
        assert np.nanmean(blk) == pytest.approx(0.0, abs=1e-5)
        assert np.nanstd(blk) == pytest.approx(1.0, abs=1e-5)
    # 把第二天的某个值改成极端值：第一天的输出必须逐位不变
    raw2 = raw.copy()
    raw2[25] = 500.0
    out2 = transform_train_target(raw2, panel, mode="cs_excess_winsor")
    np.testing.assert_array_equal(out[:20], out2[:20])
    assert not np.allclose(out[20:], out2[20:], equal_nan=True)


def test_ind_excess_winsor_is_invariant_to_industry_mean_shift():
    rng = np.random.default_rng(23)
    industries = ["A"] * 10 + ["B"] * 10 + ["C"] * 10  # 每组 >=5，组内去均值
    panel = _panel(3, len(industries), industries)
    raw = rng.normal(0.05, 0.03, size=len(panel)).astype(np.float32)
    shifted = raw.copy()
    for start in range(0, len(panel), len(industries)):
        shifted[start:start + 10] += 0.10  # 行业 A 整体上移 +10 个百分点
    base = transform_train_target(raw, panel, mode="ind_excess_winsor")
    out = transform_train_target(shifted, panel, mode="ind_excess_winsor")
    np.testing.assert_allclose(out, base, rtol=1e-5, atol=1e-5, equal_nan=True)
    for day in range(3):
        blk = out[day * len(industries):(day + 1) * len(industries)]
        assert np.nanmean(blk) == pytest.approx(0.0, abs=1e-5)
        assert np.nanstd(blk) == pytest.approx(1.0, abs=1e-5)
    # 行业缺失 / 组内有效数 <5 时回退全市场均值，输出仍逐日标准化
    sparse_panel = _panel(2, 8, ["A"] * 8)
    sparse_panel.loc[sparse_panel.index.get_level_values("datetime") == sparse_panel.index.levels[0][0], "industry_sw_l1"] = np.nan
    sparse_panel.iloc[::2, sparse_panel.columns.get_loc("industry_sw_l1")] = "B"  # B 组每天仅 4 只
    sparse_raw = rng.normal(size=len(sparse_panel)).astype(np.float32)
    sparse_out = transform_train_target(sparse_raw, sparse_panel, mode="ind_excess_winsor")
    for day in range(2):
        blk = sparse_out[day * 8:(day + 1) * 8]
        assert np.isfinite(blk).all()
        assert np.nanmean(blk) == pytest.approx(0.0, abs=1e-5)


def test_rank_and_rank_gauss_are_monotone_and_outlier_robust():
    panel = _panel(2, 5, ["A"] * 5)
    raw = np.array([0.01, 0.02, -0.01, 0.005, 0.03, 9.0, np.nan, 7.0, 8.0, 10.0], dtype=np.float64)
    out_rank = transform_train_target(raw, panel, mode="cs_rank")
    out_gauss = transform_train_target(raw, panel, mode="cs_rank_gauss")
    assert np.isnan(out_rank[6]) and np.isnan(out_gauss[6])
    for day in range(2):
        sl = slice(day * 5, (day + 1) * 5)
        vals = raw[sl]
        ok = np.isfinite(vals)
        order = np.argsort(vals[ok])
        r = out_rank[sl][ok][order]
        g = out_gauss[sl][ok][order]
        assert np.all(np.diff(r) > 0)
        assert np.all(np.diff(g) > 0)
        assert np.all(out_rank[sl][ok] > -0.5) and np.all(out_rank[sl][ok] <= 0.5)
        assert np.all(np.isfinite(g))
    # 极端离群值：把已是最大值的 0.03 改成 +500%，其余股票的 rank / gauss 输出不变
    raw_ext = raw.copy()
    raw_ext[4] = 5.0
    out_rank_ext = transform_train_target(raw_ext, panel, mode="cs_rank")
    out_gauss_ext = transform_train_target(raw_ext, panel, mode="cs_rank_gauss")
    others = [0, 1, 2, 3]
    np.testing.assert_allclose(out_rank_ext[others], out_rank[others], atol=1e-7)
    np.testing.assert_allclose(out_gauss_ext[others], out_gauss[others], atol=1e-6)


def test_st_mask_applies_before_target_transform(monkeypatch):
    days = pd.bdate_range("2024-01-02", periods=3)
    names = ["A", "B", "C", "D", "E"]
    idx = pd.MultiIndex.from_product([days, names], names=["datetime", "instrument"])
    base_close = np.full((3, len(names)), 10.0)
    base_close[2, :] = [20.0, 10.2, 10.1, 9.9, 9.8]  # t+2 收盘 → 第 0 日的前向收益
    panel = pd.DataFrame(
        {"adj_close": base_close.reshape(-1), "industry_sw_l1": ["A"] * len(idx)}, index=idx
    )
    st_mask = np.zeros(len(panel), dtype=bool)
    st_mask[0] = True  # A 的第 0 日行被 ST，且它的原始前向收益高达 +100%
    monkeypatch.setattr("alphaagent.factor.metrics.st_mask.st_row_mask", lambda *a, **k: st_mask)
    entry = FactorEntry(factor_id="f1", name="f1", expr="rank(close)", library="candidate_technical")
    feat = np.linspace(-1.0, 1.0, len(panel), dtype=np.float32)

    ds1 = build_dataset_from_values(
        panel, [(entry, feat)], label_days=1, mining_end=days[0],
        size_neutral=False, target_transform="cs_excess_winsor",
    )
    # ST 行被置 NaN；非 ST 行的 train_target 必须等于「先掩码再变换」的参考值
    assert np.isnan(ds1.label[0]) and np.isnan(ds1.train_target[0])
    ref = transform_train_target(ds1.label, panel, mode="cs_excess_winsor")
    np.testing.assert_allclose(ds1.train_target[1:], ref[1:], atol=1e-6, equal_nan=True)

    # 把 ST 那只票的退出价从 20 改成 30（收益更极端）：非 ST 行目标必须逐位不变
    panel2 = panel.copy()
    panel2.iloc[2 * len(names), panel2.columns.get_loc("adj_close")] = 30.0
    ds2 = build_dataset_from_values(
        panel2, [(entry, feat)], label_days=1, mining_end=days[0],
        size_neutral=False, target_transform="cs_excess_winsor",
    )
    np.testing.assert_allclose(ds2.train_target[1:], ds1.train_target[1:], atol=1e-6, equal_nan=True)
    # raw 默认下 train_target=None（消费侧回退 label），保持旧路径
    ds_raw = build_dataset_from_values(
        panel, [(entry, feat)], label_days=1, mining_end=days[0],
        size_neutral=False, target_transform="raw",
    )
    assert ds_raw.train_target is None and ds_raw.target_transform == "raw"


def _synthetic_walkforward_panel():
    rng = np.random.default_rng(7)
    n_days, n_names, n_feat = 30, 40, 4
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    date_idx = np.repeat(dates, n_names)
    X = rng.normal(size=(n_days * n_names, n_feat)).astype(np.float32)
    signal = 0.02 * X[:, 0] - 0.01 * X[:, 1]
    label = (signal + 0.01 * rng.normal(size=len(X))).astype(np.float32)
    fold = WalkForwardFold(train_dates=dates[:20], oos_dates=dates[20:])
    return X, label, pd.Series(date_idx), fold


def test_walkforward_huber_lambdarank_and_regression_raw_parity():
    X, label, dates, fold = _synthetic_walkforward_panel()
    # 旧口径：不传 train_target、不传 lgbm_objective
    pred_old, rep_old, _, _ = fit_predict_walkforward(
        X, label, dates, [fold], kind="lgbm", n_seeds=2, collect_diagnostics=False,
    )
    pred_new, rep_new, _, _ = fit_predict_walkforward(
        X, label, dates, [fold], kind="lgbm", n_seeds=2, collect_diagnostics=False,
        train_target=None, lgbm_objective="regression",
    )
    np.testing.assert_array_equal(pred_old, pred_new)
    assert rep_old == rep_new
    assert not rep_old[0].get("skipped")
    assert np.isfinite(pred_old).sum() > 0

    # huber：合成面板完整跑通，OOS 有预测
    pred_h, rep_h, _, _ = fit_predict_walkforward(
        X, label, dates, [fold], kind="lgbm", n_seeds=1, collect_diagnostics=False,
        lgbm_objective="huber",
    )
    assert not rep_h[0].get("skipped")
    assert np.isfinite(pred_h).sum() > 0

    # lambdarank：消费每日离散相关度（cs_rank 目标）
    rank_target = transform_train_target(label, pd.DataFrame({"datetime": dates.to_numpy()}), mode="cs_rank")
    pred_rank, rep_rank, _, _ = fit_predict_walkforward(
        X, label, dates, [fold], kind="lgbm", n_seeds=1, collect_diagnostics=False,
        train_target=rank_target, lgbm_objective="lambdarank",
    )
    assert not rep_rank[0].get("skipped")
    assert np.isfinite(pred_rank).sum() > 0
    # 评估标签没被替换：report 的 OOS IC 用原始 label 与预测算
    oos = np.isin(pd.to_datetime(dates).to_numpy(), fold.oos_dates.to_numpy())
    from alphaagent.factor.stacking.dataset import daily_spearman_ic
    ic = daily_spearman_ic(pred_rank[oos], label[oos], dates[oos])
    assert rep_rank[0]["ic_mean"] == pytest.approx(float(ic.mean()), rel=1e-5)


def test_lgbm_objective_params_and_relevance_discretization():
    huber = make_model("lgbm", n_seeds=1, lgbm_objective="huber")
    assert huber.get_params()["objective"] == "huber"
    assert huber.get_params()["alpha"] == 1.5
    ranker = make_model("lgbm", n_seeds=1, lgbm_objective="lambdarank")
    assert type(ranker).__name__ == "LGBMRanker"
    with pytest.raises(ValueError):
        make_model("lgbm", n_seeds=1, lgbm_objective="bogus")

    # 25 只票的一天被保留；5 只票的异常日被跳过；相关度覆盖 0..9 且随 y 单调
    dates = np.array([np.datetime64("2024-01-02")] * 25 + [np.datetime64("2024-01-03")] * 5)
    y = np.concatenate([np.arange(25, dtype=float), np.arange(5, dtype=float)])
    order, rel, groups = _discretize_rank_relevance(y, dates, n_bins=10)
    assert groups.tolist() == [25]
    assert len(order) == 25 and len(rel) == 25
    assert rel.min() == 0 and rel.max() == 9
    assert np.all(np.diff(rel[np.argsort(y[order])]) >= 0)
