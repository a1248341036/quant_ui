"""缺陷 DH 回归：「年化超额/年化收益」的来源口径不得混成一列。

研究总结这一列此前由 `_flatten_backtest_metrics` 的 `setdefault` 决定胜者：
quantile_portfolio（十分位组内口径）永远排第一，engine_backtest / topn 轮不到；
来源给 None 时还会占位挡住后来源。于是同一列混着三个量、且没有来源标记。
"""

from __future__ import annotations

import inspect

import pytest

from alphaagent.factor.mining.memory import advisory as advisory_mod
from alphaagent.factor.mining.memory.constants import EXCESS_CALIBERS, RETURN_CALIBERS
from alphaagent.factor.mining.memory.schema import SchemaMixin

_flatten = SchemaMixin._flatten_backtest_metrics
_compact = SchemaMixin._compact_metrics


def _profile(*, qp_excess=0.18, tp_excess=0.10, eb_excess=0.02, eb_freq="weekly"):
    """三个插件都给一份「超额」，数值刻意从高到低（十分位 > topN > 引擎）。"""
    return {
        "quantile_portfolio": {
            "top_group_annualized_return": qp_excess + 0.30,
            "top_group_annualized_excess_return": qp_excess,
            "top_group_sharpe": 1.9,
            "avg_daily_side_turnover": 0.21,
        },
        "topn_portfolio": {
            "annualized_return": tp_excess + 0.25,
            "annualized_excess_return": tp_excess,
            "sharpe": 1.4,
            "daily_overlap": 0.42,
        },
        "engine_backtest": {
            "annualized_return": eb_excess + 0.20,
            "annualized_excess_return": eb_excess,
            "sharpe": 1.1,
            "daily_overlap": 0.51,
            "headline_freq": eb_freq,
        },
    }


def test_canonical_prefers_engine_gate_net_caliber():
    """规范键取「可交易组合净值」那一档，不再被十分位毛口径占位。"""
    flat = _flatten({}, _profile())
    assert flat["annualized_excess_return"] == pytest.approx(0.02)
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert flat["annualized_return_source"] == "engine_gate"


def test_each_source_keeps_its_own_key():
    """三个来源各写显式键——手挑白名单必漏第 N+1 个，所以按登记表机械落点。"""
    flat = _flatten({}, _profile())
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.02)
    assert flat["excess_annual_topn_portfolio"] == pytest.approx(0.10)
    assert flat["excess_annual_quantile_top_group"] == pytest.approx(0.18)
    for key, _label, _note in EXCESS_CALIBERS + RETURN_CALIBERS:
        assert key in flat or key == "long_group_annual_excess_return", key


def test_priority_follows_registry_order():
    """登记表顺序 = 优先级：去掉引擎腿后落到 topN，再去掉才落到十分位。"""
    profile = _profile()
    profile.pop("engine_backtest")
    flat = _flatten({}, profile)
    assert flat["annualized_excess_return_source"] == "topn_portfolio"
    assert flat["annualized_excess_return"] == pytest.approx(0.10)
    profile.pop("topn_portfolio")
    flat = _flatten({}, profile)
    assert flat["annualized_excess_return_source"] == "quantile_top_group"
    assert flat["annualized_excess_return"] == pytest.approx(0.18)


def test_long_group_is_last_resort_and_labelled():
    """只剩 submit 的毛值十分组指标时它才当规范键，且标签说明它最乐观。"""
    flat = _flatten({"long_group_annual_excess_return": 0.05, "ic": 0.03}, {})
    assert flat["annualized_excess_return"] == pytest.approx(0.05)
    assert flat["annualized_excess_return_source"] == "long_group"
    assert flat["annualized_return_source"] if "annualized_return_source" in flat else True


def test_none_from_first_source_does_not_block_later_ones():
    """回归：来源给 None 时不得占位（旧 setdefault 的第二个坑）。"""
    profile = _profile()
    profile["engine_backtest"]["annualized_excess_return"] = None
    flat = _flatten({}, profile)
    assert flat["annualized_excess_return"] == pytest.approx(0.10)
    assert flat["annualized_excess_return_source"] == "topn_portfolio"


def test_zero_is_a_value_not_a_gap():
    """0.0 是合法读数：`or` 式判缺会把它吃掉（AGENTS 红线 2）。"""
    profile = _profile(eb_excess=0.0, tp_excess=0.10)
    flat = _flatten({}, profile)
    assert flat["annualized_excess_return"] == pytest.approx(0.0)
    assert flat["annualized_excess_return_source"] == "engine_gate"


def test_payload_value_is_kept_and_labelled():
    """上游 payload 已给规范键时不覆盖，但必须补一个「来源未知」标签。"""
    flat = _flatten({"annualized_excess_return": 0.33}, _profile())
    assert flat["annualized_excess_return"] == pytest.approx(0.33)
    assert flat["annualized_excess_return_source"] == "payload"
    # 三来源的显式键仍然落库（可追溯当时另两个口径是多少）
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.02)


def test_derived_metrics_keep_legacy_priority():
    """sharpe/回撤等派生指标不动优先级（qp → tp → eb），只修 None 占位。"""
    profile = _profile()
    profile["topn_portfolio"]["sharpe"] = None
    flat = _flatten({}, profile)
    assert flat["sharpe"] == pytest.approx(1.9)  # qp 仍第一
    profile["quantile_portfolio"]["top_group_sharpe"] = None
    flat = _flatten({}, profile)
    assert flat["sharpe"] == pytest.approx(1.1)  # tp 缺 → eb，不再被 None 挡住


def test_compact_metrics_keeps_source_label():
    """来源标签必须活过 _compact_metrics（它是字符串，`_safe_float` 会全过滤）。"""
    flat = _flatten({}, _profile())
    compact = _compact(flat)
    assert compact["annualized_excess_return_source"] == "engine_gate"
    assert compact["annualized_return_source"] == "engine_gate"
    assert compact["excess_annual_quantile_top_group"] == pytest.approx(0.18)
    assert compact["excess_annual_engine_gate"] == pytest.approx(0.02)


def test_compact_metrics_whitelist_is_derived_from_registry():
    """白名单从登记表派生：新增来源只要进表就会被落库（不需要再改第二处）。"""
    src = inspect.getsource(_compact)
    assert "EXCESS_CALIBERS" in src and "RETURN_CALIBERS" in src


def test_outlier_reading_is_flagged_not_clipped():
    """|超额| > 300%/年 只打 flag，不裁剪数值（存量 17 条属于这一类）。"""
    flat = _flatten({}, _profile(qp_excess=24.0, tp_excess=0.10, eb_excess=0.02))
    compact = _compact(flat)
    assert compact["annualized_excess_return"] == pytest.approx(0.02)  # 引擎口径，不是那个 2400%
    assert "annualized_excess_return_flag" not in compact
    # 退化读数只能从显式键读到，且自身带 flag 语义的是规范键那一层
    zero_engine = _flatten({"annualized_excess_return": 24.0}, {})
    assert zero_engine["annualized_excess_return"] == pytest.approx(24.0)  # 不裁剪
    assert zero_engine["annualized_excess_return_flag"] == "outlier"
    assert _compact(zero_engine)["annualized_excess_return_flag"] == "outlier"


def test_recent_sort_expr_covers_every_caliber():
    """服务端排序链覆盖全部来源键，且规范键排第一。"""
    expr = advisory_mod._RECENT_SORT_EXPRS["annualized_excess_return"]
    assert expr.startswith("COALESCE(")
    for key, _label, _note in EXCESS_CALIBERS:
        assert key in expr, key
    assert expr.index("'$.annualized_excess_return'") < expr.index("excess_annual_engine_gate")
