"""因子库组合层口径标注（缺陷 GP）。

背景：`_portfolio_view` 此前固定从 `quantile_portfolio`（十分位**组内**、不可交易）
取「多头年化 / 超额 / 夏普」，而研究总结（缺陷 GO 之后）走口径登记表优先级
（`engine_gate` 引擎净值优先）；同一个字段名 `annualized_excess_return` 在两个页面上
指两个量，因子库 CSV 的「超额年化」列还不带任何口径标记（纪律 78/90）。

本文件锁四件事：
1. 优先级**只从** `EXCESS_CALIBERS` / `RETURN_CALIBERS` 读（手写第二份顺序即缺陷）；
2. 值 0.0 是有效读数，不被 `or` 吃掉（AGENTS 红线 2）；
3. `topn_portfolio` 不可用时写的是 NaN ⇒ 按「没有这个口径」处理，不当 0 参与竞争；
4. 派生指标（夏普/回撤/换手）跟着**超额选中的那个来源**走（纪律 91：不许口径混装），
   前端 `metricCaliber()` 读得到值 + 来源标签。
"""

from __future__ import annotations

import math

import pytest

from alphaagent.factor.mining.memory.constants import EXCESS_CALIBERS, RETURN_CALIBERS
from backend.alphaagent_service import (
    _annotated_portfolio_calibers,
    _candidate_factor_view,
    _entry_metrics,
    _portfolio_caliber_blocks,
    _portfolio_view,
)


def _reg_metrics(**overrides):
    """最小 registry 形状：engine_gate（摊平后的 gate.metrics）+ quantile_portfolio。"""
    metrics = {
        "engine_gate": {
            "annual_return": 0.05,
            "excess_annual": -0.04,
            "sharpe": 0.30,
            "max_drawdown": -0.51,
            "daily_overlap": 0.27,
        },
        "quantile_portfolio": {
            "top_group_annualized_return": 0.32,
            "top_group_annualized_excess_return": 0.15,
            "top_group_sharpe": 1.20,
            "top_group_max_drawdown": 0.38,
            "avg_daily_side_turnover": 0.49,
        },
    }
    metrics.update(overrides)
    return metrics


# ── 1. 优先级来自登记表 ────────────────────────────────────────────────


def test_blocks_ordered_by_registry_not_handwritten():
    """块顺序必须与 EXCESS_CALIBERS 的标签顺序逐位一致（顺序即优先级）。"""
    blocks = _portfolio_caliber_blocks(_reg_metrics())
    assert list(blocks) == [label for _key, label, _sem in EXCESS_CALIBERS]


def test_engine_gate_beats_quantile_top_group():
    """两口径并存时取 engine_gate（与交付门禁、实盘名单同口径）。"""
    pv = _portfolio_view(_reg_metrics())
    assert pv["annualized_excess_return"] == pytest.approx(-0.04)
    assert pv["annualized_excess_return_source"] == "engine_gate"
    assert pv["annualized_return"] == pytest.approx(0.05)
    assert pv["annualized_return_source"] == "engine_gate"
    # 十分位组内那一档仍在，只是不再是头条（回升到 0.15 也不许赢）
    assert pv["caliber"]["portfolio_calibers"]["quantile_top_group"]["excess"] == pytest.approx(0.15)


def test_quantile_wins_when_no_engine_gate():
    metrics = _reg_metrics()
    metrics.pop("engine_gate")
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(0.15)
    assert pv["annualized_excess_return_source"] == "quantile_top_group"
    assert pv["annualized_return_source"] == "quantile_top_group"


def test_long_group_is_last_resort():
    """只有毛值十分组时也得给值并标来源（它是登记表里最后一档）。"""
    metrics = {
        "quantile_portfolio": {},
        "long_group_annual_excess_return": 0.186,
    }
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(0.186)
    assert pv["annualized_excess_return_source"] == "long_group"
    # long_group 没有绝对收益口径 ⇒ 年化留空，不借用别档（纪律 91）
    assert pv["annualized_return"] is None
    assert pv["annualized_return_source"] is None


# ── 2. 红线 2：0.0 是值，不是「没给」 ──────────────────────────────────


def test_zero_excess_is_a_value_not_missing():
    metrics = _reg_metrics()
    metrics["engine_gate"]["excess_annual"] = 0.0
    metrics["engine_gate"]["annual_return"] = 0.0
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(0.0)
    assert pv["annualized_excess_return_source"] == "engine_gate"
    assert pv["annualized_return"] == pytest.approx(0.0)
    assert pv["annualized_return_source"] == "engine_gate"


def test_zero_in_explicit_key_not_eaten_by_nested_fallback():
    """显式落库键（记忆层形状）写 0.0 时不许被嵌套字典里的正值顶掉。"""
    metrics = _reg_metrics(excess_annual_engine_gate=0.0)
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(0.0)
    assert pv["annualized_excess_return_source"] == "engine_gate"


def test_explicit_key_wins_over_nested_dict():
    metrics = _reg_metrics(excess_annual_engine_gate=-0.21, annualized_return_engine_gate=0.11)
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(-0.21)
    assert pv["annualized_return"] == pytest.approx(0.11)


# ── 3. NaN 等于「这个口径不存在」 ─────────────────────────────────────


def test_nan_topn_is_treated_as_absent():
    """`topn_portfolio` 不可用时插件写的是 NaN，不能当 0 参与优先级竞争。"""
    metrics = {
        "engine_gate": {},
        "topn_portfolio": {
            "annualized_return": float("nan"),
            "annualized_excess_return": float("nan"),
            "sharpe": float("nan"),
        },
        "quantile_portfolio": {
            "top_group_annualized_return": 0.3,
            "top_group_annualized_excess_return": 0.12,
            "top_group_sharpe": 1.1,
            "top_group_max_drawdown": 0.3,
        },
    }
    blocks = _portfolio_caliber_blocks(metrics)
    assert blocks["topn_portfolio"]["excess"] is None
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return_source"] == "quantile_top_group"
    assert pv["annualized_excess_return"] == pytest.approx(0.12)


# ── 4. 派生指标不许混装（纪律 91） ─────────────────────────────────────


def test_derived_metrics_follow_excess_source():
    pv = _portfolio_view(_reg_metrics())
    assert pv["sharpe"] == pytest.approx(0.30)
    assert pv["sharpe_source"] == "engine_gate"
    assert pv["max_drawdown"] == pytest.approx(-0.51)
    assert pv["max_drawdown_source"] == "engine_gate"
    # engine_gate 不产换手 ⇒ 换手仍来自十分位口径，但必须自报来源
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.49)
    assert pv["avg_daily_side_turnover_source"] == "quantile_top_group"


def test_derived_falls_back_to_quantile_when_primary_lacks_field():
    metrics = _reg_metrics()
    metrics["engine_gate"].pop("max_drawdown")
    pv = _portfolio_view(metrics)
    assert pv["max_drawdown"] == pytest.approx(0.38)
    assert pv["max_drawdown_source"] == "quantile_top_group"
    # 超额仍在 engine_gate ⇒ 两个字段的来源各自标注，不假装同一口径
    assert pv["annualized_excess_return_source"] == "engine_gate"


# ── 5. 标注复用记忆层那一个 annotate（含爆表 flag） ─────────────────────


def test_annotated_calibers_mark_outliers_without_clipping():
    from alphaagent.factor.mining.memory.constants import METRIC_SANITY_ABS_MAX

    blocks = _portfolio_caliber_blocks(_reg_metrics())
    blocks["engine_gate"]["excess"] = METRIC_SANITY_ABS_MAX + 1.0
    out = _annotated_portfolio_calibers(blocks)
    assert out["annualized_excess_return"] == pytest.approx(METRIC_SANITY_ABS_MAX + 1.0)  # 不裁剪
    assert out["annualized_excess_return_flag"] == "outlier"
    assert out["annualized_excess_return_source"] == "engine_gate"


def test_return_and_excess_registries_both_consumed():
    """两条登记表都要被摊平：只摊一条会漏掉另一种量的来源标签。"""
    blocks = _portfolio_caliber_blocks(_reg_metrics())
    out = _annotated_portfolio_calibers(blocks)
    for _key, label, _sem in EXCESS_CALIBERS:
        if blocks.get(label, {}).get("excess") is not None:
            assert out.get("annualized_excess_return_source")
    assert out["annualized_return_source"] in {label for _k, label, _s in RETURN_CALIBERS}


def test_empty_metrics_yield_none_not_zero():
    pv = _portfolio_view({})
    assert pv["annualized_return"] is None
    assert pv["annualized_excess_return"] is None
    assert pv["annualized_excess_return_source"] is None
    assert pv["caliber"]["portfolio_calibers"] == {}


# ── 6. 候选库视图把口径标签一起吐出去（前端 metricCaliber 直接读） ──────


def test_candidate_view_carries_caliber_into_metrics():
    entry = {
        "name": "demo_factor",
        "expr": "rank(close)",
        "metrics": _reg_metrics(),
        "review_status": "pending_review",
    }
    view = _candidate_factor_view("demo_factor", entry, category="technical")
    assert view["annualized_excess_return"] == pytest.approx(-0.04)
    assert view["metrics"]["annualized_excess_return"] == pytest.approx(-0.04)
    assert view["metrics"]["annualized_excess_return_source"] == "engine_gate"
    assert view["metrics"]["annualized_return_source"] == "engine_gate"
    assert view["metrics"]["sharpe_source"] == "engine_gate"
    assert "quantile_top_group" in view["metrics"]["portfolio_calibers"]


def test_ingest_metrics_shape_also_supported():
    """production 的 delivered registry 存的是 ingest_metrics ⇒ 走 `_entry_metrics` 同解析入口。"""
    metrics = _entry_metrics({"ingest_metrics": _reg_metrics()})
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return_source"] == "engine_gate"
    # 两条落盘形态都要能被解析（`ingest_metrics` 非空时优先，空则回落 `metrics`）
    assert _portfolio_view(_entry_metrics({"metrics": _reg_metrics()}))[
        "annualized_excess_return_source"
    ] == "engine_gate"
    assert _portfolio_view(_entry_metrics({"metrics": {}, "ingest_metrics": {}}))[
        "annualized_excess_return_source"
    ] is None


def test_nested_engine_gate_metrics_shape_supported():
    """engine_gate 的另一种落盘形态是整包 gate dict（metrics 嵌一层）。"""
    metrics = _reg_metrics()
    metrics["engine_gate"] = {"metrics": metrics["engine_gate"], "passed": True}
    pv = _portfolio_view(metrics)
    assert pv["annualized_excess_return"] == pytest.approx(-0.04)
    assert pv["annualized_excess_return_source"] == "engine_gate"
    assert not math.isnan(pv["sharpe"])
