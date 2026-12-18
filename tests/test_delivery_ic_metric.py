# -*- coding: utf-8 -*-
"""Task 2A/2B/2D（2026-12-18）：评价尺子与可配置主口径 ic_metric。

覆盖：rank_icir 去重叠计算、winsor_label_ic 抗妖股厚尾、ic_metric 配置三件套
（默认/覆盖/非法值拒绝）、StageOneStats/StageOneValRetention/StageTwoStats/
BlindTestStage 在 rank 口径下放行「Rank IC 稳健但裸 Pearson 反号」的构造样本、
稀疏事件面 min_active_stocks_per_day 豁免。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.metrics import (
    cs_ic_summary,
    cross_sectional_ic,
    cross_sectional_winsor_label_ic,
    evaluate_cs_on_panel,
)
from alphaagent.factor.mining.delivery.delivery_criteria import (
    IC_METRIC_CHOICES,
    BlindTestCriteria,
    CandidateCriteria,
    DeliveryCriteria,
    ProductionCriteria,
)
from alphaagent.factor.mining.delivery.delivery_checker import (
    BlindTestStage,
    StageOneStats,
    StageOneValRetention,
    StageTwoStats,
    _select_ic_icir,
)
from alphaagent.factor.mining.research_spec import (
    default_research_spec,
    normalize_research_spec,
)


def test_rank_icir_uses_deoverlapped_rank_series():
    idx = pd.Index(pd.bdate_range("2024-01-02", periods=6), name="datetime")
    ic = pd.Series([0.10, 0.02, 0.20, 0.01, 0.30, 0.99], index=idx)
    rank = pd.Series([0.05, 0.50, 0.15, 0.90, 0.25, -0.40], index=idx)
    out = cs_ic_summary(ic, rank, holding_days=2)
    # 去重叠：rank.iloc[::2] = [0.05, 0.15, 0.25]
    expected = np.std([0.05, 0.15, 0.25], ddof=1)
    assert out["rank_ic"] == pytest.approx(0.15)
    assert out["rank_ic_std"] == pytest.approx(expected)
    assert out["rank_icir"] == pytest.approx(0.15 / expected)
    assert "rank_ic_t_nw" in out and np.isfinite(out["rank_ic_t_nw"])
    # 旧字段仍在且不受新字段影响
    assert out["ic"] == pytest.approx(np.mean([0.10, 0.20, 0.30]))
    assert out["icir"] == pytest.approx(np.mean([0.10, 0.20, 0.30]) / np.std([0.10, 0.20, 0.30], ddof=1))
    # 常数 rank 序列 std=0 → rank_icir 为 NaN（不是 inf）
    flat = cs_ic_summary(ic, pd.Series([0.1] * 6, index=idx), holding_days=2)
    assert np.isnan(flat["rank_icir"])
    # 空序列：新键存在且为 NaN
    empty = cs_ic_summary(pd.Series(dtype=float), pd.Series(dtype=float))
    for k in ("rank_icir", "rank_ic_std", "rank_ic_t_nw"):
        assert k in empty and np.isnan(empty[k])


def _winsor_panel():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=2)
    names = [f"S{i:03d}" for i in range(120)]
    idx = pd.MultiIndex.from_product([dates, names], names=["datetime", "instrument"])
    factor_vals = np.tile(np.linspace(-1.0, 1.0, 120), 2) + rng.normal(0, 0.01, 240)
    label_vals = factor_vals.copy()
    # 每天一只妖股：最高因子对应收益 -1e6，把裸 Pearson 拉翻；缩尾（n>=101 时 99% 分位
    # 不落在唯一极值上）后应恢复正相关
    for d in range(2):
        label_vals[d * 120 + 119] = -1_000_000.0
    panel = pd.DataFrame({"label_1d": label_vals}, index=idx)
    return pd.Series(factor_vals, index=idx), panel["label_1d"], panel


def test_winsor_label_ic_is_robust_to_outlier_label_while_raw_pearson_flips():
    factor, label, panel = _winsor_panel()
    raw_daily = cross_sectional_ic(factor, label, min_pairs=5)
    wins_daily = cross_sectional_winsor_label_ic(factor, label, min_pairs=5)
    assert float(raw_daily.mean()) < 0.0, "构造样本的裸 Pearson 应被妖股拉成负号"
    assert float(wins_daily.mean()) > 0.5, "标签侧缩尾后应恢复正相关"
    # 每日独立缩尾：改第二天的极端值不影响第一天 winsor IC
    label2 = label.copy()
    label2.iloc[239] = -5_000_000.0
    wins2 = cross_sectional_winsor_label_ic(factor, label2, min_pairs=5)
    assert float(wins2.iloc[0]) == pytest.approx(float(wins_daily.iloc[0]))
    # 评估入口同时落盘新旧指标，原 ic/icir/rank_ic 语义不变
    ev = evaluate_cs_on_panel(factor.to_numpy(), panel, label_col="label_1d", min_pairs=5)
    raw_eval = cross_sectional_ic(pd.Series(factor.to_numpy(), index=panel.index), panel["label_1d"], min_pairs=5)
    assert ev["ic"] == pytest.approx(float(raw_eval.mean()))
    assert ev["winsor_label_ic"] > 0.3
    assert np.isfinite(ev["winsor_label_icir"])
    assert np.isfinite(ev["rank_icir"])
    assert "rank_ic_t_nw" in ev
    with pytest.raises(ValueError):
        cross_sectional_winsor_label_ic(factor, label, lower_q=0.99, upper_q=0.01)


def test_ic_metric_config_defaults_override_and_invalid_rejected():
    assert IC_METRIC_CHOICES == ("pearson", "rank", "winsor_label")
    assert CandidateCriteria().ic_metric == "pearson"
    assert ProductionCriteria().ic_metric == "pearson"
    assert BlindTestCriteria().ic_metric == "pearson"
    assert CandidateCriteria().min_active_stocks_per_day is None
    spec = normalize_research_spec({"research_mode": "technical"})
    dp = spec["delivery_policy"]
    assert dp["candidate"]["ic_metric"] == "pearson"
    assert dp["production"]["ic_metric"] == "pearson"
    assert dp["blind_test"]["ic_metric"] == "pearson"
    assert dp["candidate"]["min_active_stocks_per_day"] is None
    assert spec["evaluation_policy"]["orthogonality_scope"] == "active_only"
    assert spec["evaluation_policy"]["allow_ortho_replacement"] is False
    assert spec["evaluation_policy"]["ortho_replacement_min_val_ratio"] == pytest.approx(1.15)

    over = normalize_research_spec({
        "research_mode": "technical",
        "delivery_policy": {
            "candidate": {"ic_metric": "rank", "min_active_stocks_per_day": 50},
            "production": {"ic_metric": "winsor_label"},
            "blind_test": {"ic_metric": "rank"},
        },
    })
    assert over["delivery_policy"]["candidate"]["ic_metric"] == "rank"
    assert over["delivery_policy"]["production"]["ic_metric"] == "winsor_label"
    assert over["delivery_policy"]["blind_test"]["ic_metric"] == "rank"
    assert over["delivery_policy"]["candidate"]["min_active_stocks_per_day"] == 50
    crit = DeliveryCriteria.from_spec(over)
    assert crit.candidate.ic_metric == "rank"
    assert crit.production.ic_metric == "winsor_label"
    assert crit.blind_test.ic_metric == "rank"
    assert crit.candidate.min_active_stocks_per_day == 50

    for bad in ("rank_ic", "spearman", "", "PEARSON"):
        with pytest.raises(ValueError):
            normalize_research_spec({"research_mode": "technical", "delivery_policy": {"candidate": {"ic_metric": bad}}})
        with pytest.raises(ValueError):
            normalize_research_spec({"research_mode": "technical", "delivery_policy": {"production": {"ic_metric": bad}}})
        with pytest.raises(ValueError):
            normalize_research_spec({"research_mode": "technical", "delivery_policy": {"blind_test": {"ic_metric": bad}}})
    for bad in (9, 2001, 50.5, True, "50"):
        with pytest.raises(ValueError):
            normalize_research_spec({"research_mode": "technical", "delivery_policy": {"candidate": {"min_active_stocks_per_day": bad}}})


def test_select_ic_icir_reads_three_calibers_and_rejects_nonfinite():
    m = {"ic": -0.002, "icir": -0.05, "rank_ic": 0.031, "rank_icir": 0.48,
         "winsor_label_ic": 0.021, "winsor_label_icir": 0.33}
    assert _select_ic_icir(m, "pearson") == (-0.002, -0.05)
    assert _select_ic_icir(m, "rank") == (0.031, 0.48)
    assert _select_ic_icir(m, "winsor_label") == (0.021, 0.33)
    bad = {"ic": float("nan"), "icir": True, "rank_ic": "oops", "rank_icir": None}
    assert _select_ic_icir(bad, "pearson") == (None, None)
    assert _select_ic_icir(bad, "rank") == (None, None)


def _rank_metrics(ic, icir, rank_ic, rank_icir, coverage=0.9):
    return {"ic": ic, "icir": icir, "rank_ic": rank_ic, "rank_icir": rank_icir,
            "coverage": coverage, "avg_daily_valid_stocks": 100}


def test_stage_one_and_blind_pass_rank_metric_where_pearson_is_wrong_sign():
    crit = DeliveryCriteria(candidate=CandidateCriteria(ic_metric="rank"))
    metrics = _rank_metrics(-0.002, -0.05, 0.031, 0.48)
    res = StageOneStats(crit).run({"metrics": metrics})
    assert res.passed is True, res.fail_reasons
    assert res.extra["ic_metric"] == "rank"
    assert res.extra["ic_used"] == pytest.approx(0.031)
    assert res.extra["pearson_ic"] == pytest.approx(-0.002)
    assert res.extra["rank_ic"] == pytest.approx(0.031)
    # 同一份 metrics 用默认 pearson 口径：IC 绝对值不足且 ICIR 不足，必拒
    old = StageOneStats(DeliveryCriteria.defaults()).run({"metrics": metrics})
    assert old.passed is False and "ic" in old.fail_reasons
    # rank 口径下 rank_icir 不足也要拒
    weak = StageOneStats(crit).run({"metrics": _rank_metrics(-0.002, -0.05, 0.031, 0.10)})
    assert weak.passed is False and "icir" in weak.fail_reasons
    assert weak.extra["ic_metric"] == "rank"

    # 盲测：train/test 的 rank IC 同为正且保留比/绝对下限达标，裸 Pearson 反号不影响
    bcrit = DeliveryCriteria(blind_test=BlindTestCriteria(ic_metric="rank"))
    train_m = {"ic": -0.04, "icir": -0.5, "rank_ic": 0.040, "rank_icir": 0.6}
    test_m = {"ic": -0.001, "icir": -0.02, "rank_ic": 0.030, "rank_icir": 0.45, "n_days": 120}
    bres = BlindTestStage(bcrit).run({"train_metrics": train_m, "test_metrics": test_m})
    assert bres.passed is True, bres.fail_reasons
    assert bres.extra["ic_metric"] == "rank"
    assert bres.extra["ic_used"] == pytest.approx(0.030)
    assert bres.extra["pearson_ic"] == pytest.approx(-0.001)
    assert bres.extra["rank_ic"] == pytest.approx(0.030)
    old_b = BlindTestStage(DeliveryCriteria.defaults()).run({"train_metrics": train_m, "test_metrics": test_m})
    assert old_b.passed is False
    # rank 口径盲测方向翻转必拦
    flipped = dict(test_m, rank_ic=-0.030)
    bf = BlindTestStage(bcrit).run({"train_metrics": train_m, "test_metrics": flipped})
    assert bf.passed is False and "blind_test_sign_flip" in bf.fail_reasons


def test_val_retention_and_stage_two_use_rank_caliber_with_trace():
    crit = DeliveryCriteria(candidate=CandidateCriteria(ic_metric="rank"), production=ProductionCriteria(ic_metric="rank"))
    train_m = _rank_metrics(-0.03, -0.4, 0.035, 0.40)
    val_m = _rank_metrics(-0.001, -0.01, 0.028, 0.36)
    val_m["val_long_excess"] = 0.05
    r = StageOneValRetention(0.5, 0.015, ic_metric="rank").run({"train_metrics": train_m, "val_metrics": val_m})
    assert r.passed is True, r.fail_reasons
    assert r.extra["ic_metric"] == "rank"
    assert r.extra["ic_used"] == pytest.approx(0.028)
    assert r.extra["pearson_ic"] == pytest.approx(-0.001)
    assert r.extra["rank_ic"] == pytest.approx(0.028)
    # Pearson 口径下 val -0.001 与 train -0.03 同号（负）但绝对值不足 → 拒
    old_r = StageOneValRetention(0.5, 0.015).run({"train_metrics": train_m, "val_metrics": val_m})
    assert old_r.passed is False and "val_abs_ic" in old_r.fail_reasons

    # StageTwo：默认 production 门槛需 train |IC|>=0.025、|ICIR|>=0.30、val |IC|>=0.015、保留比>=0.5
    # rank 值 0.035/0.40、val 0.028/0.36 全部达标；winsor_decay 缺失会拦，因此补 0.0
    train_s2 = dict(train_m, winsorized_abs_ic_decay=0.0)
    sim = {"max_abs_corr": 0.10, "basis": "unit"}
    r2 = StageTwoStats(crit).run({"train_metrics": train_s2, "val_metrics": val_m, "similarity": sim})
    # val_long_excess ok; train rank 达标；val rank 达标；保留比 0.8；decay ok；corr ok
    assert r2.passed is True, r2.fail_reasons
    assert r2.extra["ic_metric"] == "rank"
    assert r2.extra["ic_used"] == pytest.approx(0.035)
    assert r2.extra["pearson_ic"] == pytest.approx(-0.03)
    assert r2.extra["rank_ic"] == pytest.approx(0.035)


def test_sparse_event_coverage_exemption_uses_daily_valid_stocks():
    event = normalize_research_spec({"research_mode": "technical_event_monthly"})
    cand_cfg = event["delivery_policy"]["candidate"]
    assert cand_cfg["min_coverage"] == pytest.approx(0.10)
    assert cand_cfg["min_active_stocks_per_day"] == 50
    crit = DeliveryCriteria.from_spec(event)
    good = {"ic": 0.07, "icir": 0.8, "coverage": 0.20, "avg_daily_valid_stocks": 60}
    bad = {"ic": 0.07, "icir": 0.8, "coverage": 0.20, "avg_daily_valid_stocks": 40}
    r = StageOneStats(crit).run({"metrics": good})
    assert r.passed is True, r.fail_reasons
    assert r.extra["coverage_rule"] == "min_active_stocks_per_day"
    assert r.extra["avg_daily_valid_stocks"] == pytest.approx(60)
    assert r.extra["min_active_stocks_per_day"] == 50
    rb = StageOneStats(crit).run({"metrics": bad})
    assert rb.passed is False and "coverage" in rb.fail_reasons
    # min_coverage>0.25 时即便配置了 min_active_stocks_per_day 也不豁免
    strict = DeliveryCriteria(candidate=CandidateCriteria(min_coverage=0.30, min_active_stocks_per_day=50))
    rs = StageOneStats(strict).run({"metrics": good})
    assert rs.passed is False and "coverage" in rs.fail_reasons
    assert rs.extra["coverage_rule"] == "min_coverage"
    # 普通档默认不豁免：min_active=None，覆盖率 0.2 小于 0.85 → 拒
    rn = StageOneStats(DeliveryCriteria.defaults()).run({"metrics": {"ic": 0.07, "icir": 0.8, "coverage": 0.2, "avg_daily_valid_stocks": 1000}})
    assert rn.passed is False and "coverage" in rn.fail_reasons


def test_event_monthly_default_keeps_pearson_until_calibrated():
    # 未获人工确认前，fundamental / technical_monthly / technical_event_monthly 不自动切 rank
    for mode in ("fundamental", "technical_monthly", "technical_event_monthly"):
        spec = default_research_spec(mode)
        assert spec["delivery_policy"]["candidate"]["ic_metric"] == "pearson"
        assert spec["delivery_policy"]["production"]["ic_metric"] == "pearson"
        assert spec["delivery_policy"]["blind_test"]["ic_metric"] == "pearson"
