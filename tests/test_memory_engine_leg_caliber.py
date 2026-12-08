"""缺陷 KW 回归（docs §70.194）：引擎那一档「从来没被读到过」。

三件事一起修：

1. `_flatten_backtest_metrics` 找的是 `profile_metrics["engine_backtest"]`，而
   **全仓没有这个键的生产者**——提交路径写的是 `metrics["engine_gate"]`
   （`submit.py::_eg_metrics_patch` / `enriched_metrics["engine_gate"] = eb["metrics"]`），
   `engine_backtest` 只作为 **payload 顶层** 存在，ingestion 交进来的是 `result["metrics"]`。
   ⇒ `EXCESS_CALIBERS` / `RETURN_CALIBERS` 的第一优先级永远空跑，规范键只能落到
   topn / quantile。
2. `excess_annual_engine_gate` 修前还有 `flat.get("excess_annual")` 兜底，那是**门禁之前**
   （stage_one 合并窗口）的读数，却挂着 `engine_gate` 标签 ⇒ 同名量不同源（纪律 89）。
3. `sharpe` / `excess_sharpe` / `max_drawdown` / `daily_overlap` 三列混口径零标签，且
   `excess_sharpe` 连引擎腿都没写（兄弟键都有）——同一循环里漏一列。
"""

from __future__ import annotations

import pytest

from alphaagent.factor.mining.memory.schema import SchemaMixin

_flatten = SchemaMixin._flatten_backtest_metrics
_compact = SchemaMixin._compact_metrics


def _engine_gate(**over):
    """提交路径真实写进 `metrics["engine_gate"]` 的形状（`gate.run_engine_gate` 的 metrics）。"""
    base = {
        "annual_return": 0.22,
        "excess_annual": 0.02,
        "sharpe": 1.1,
        "excess_sharpe": 0.31,
        "max_drawdown": -0.18,
        "daily_overlap": 0.51,
    }
    base.update(over)
    return base


def _ports(*, qp=True, tp=True):
    profile: dict = {}
    if qp:
        profile["quantile_portfolio"] = {
            "top_group_annualized_return": 0.48,
            "top_group_annualized_excess_return": 0.18,
            "top_group_sharpe": 1.9,
            "top_group_max_drawdown": -0.12,
        }
    if tp:
        profile["topn_portfolio"] = {
            "annualized_return": 0.35,
            "annualized_excess_return": 0.10,
            "sharpe": 1.4,
            "excess_sharpe": 0.77,
            "max_drawdown": -0.15,
            "daily_overlap": 0.42,
        }
    return profile


# ---------------------------------------------------------------- 引擎腿的键名


def test_engine_gate_key_is_read_from_production_shape():
    """`engine_gate`（真生产者）必须被读到：规范键落到引擎那一档。"""
    profile = _ports()
    profile["engine_gate"] = _engine_gate()
    flat = _flatten({}, profile)
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.02)
    assert flat["annualized_return_engine_gate"] == pytest.approx(0.22)
    assert flat["annualized_excess_return"] == pytest.approx(0.02)
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert flat["annualized_return"] == pytest.approx(0.22)
    assert flat["annualized_return_source"] == "engine_gate"


def test_engine_backtest_legacy_shape_still_works():
    """历史 payload / 旧单测的 `engine_backtest` 形状不得被这次修复打死。"""
    profile = _ports()
    profile["engine_backtest"] = {"metrics": _engine_gate()}
    flat = _flatten({}, profile)
    assert flat["annualized_excess_return"] == pytest.approx(0.02)
    assert flat["annualized_excess_return_source"] == "engine_gate"


def test_engine_gate_wins_when_both_shapes_present():
    """两个键同时存在时认 `engine_gate`（生产的那个），后备不抢。"""
    profile = _ports()
    profile["engine_gate"] = _engine_gate(excess_annual=0.02)
    profile["engine_backtest"] = {"metrics": _engine_gate(excess_annual=0.99)}
    flat = _flatten({}, profile)
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.02)


def test_engine_gate_reachable_from_metrics_dict():
    """`metrics` 与 `profile_metrics` 不是同一份时也能取到（ingestion 的 summary 分支）。"""
    flat = _flatten({"engine_gate": _engine_gate()}, {})
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.02)


# ---------------------------------------------------------------- 不再拿 pre-gate 顶包


def test_pre_gate_excess_annual_is_not_labelled_engine_gate():
    """`excess_annual`（门禁前的合并窗口读数）不再冒充 `engine_gate`（纪律 89）。"""
    flat = _flatten({"excess_annual": 0.4}, {})
    assert "excess_annual_engine_gate" not in flat
    assert flat.get("annualized_excess_return_source") in (None, "payload")


def test_engine_leg_falls_back_to_annualized_excess_return_key():
    """引擎腿自己的两种键名（中文口径 / 规范名）都认。"""
    flat = _flatten({}, {"engine_gate": {"annualized_excess_return": 0.05, "annualized_return": 0.30}})
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.05)
    assert flat["annualized_return_engine_gate"] == pytest.approx(0.30)


# ---------------------------------------------------------------- 派生三列的来源标签


def test_derived_metrics_carry_source_labels():
    profile = _ports()
    profile["engine_gate"] = _engine_gate()
    flat = _flatten({}, profile)
    # 优先级不动：qp 仍第一
    assert flat["sharpe"] == pytest.approx(1.9)
    assert flat["sharpe_source"] == "quantile_top_group"
    assert flat["excess_sharpe"] == pytest.approx(0.77)
    assert flat["excess_sharpe_source"] == "topn_portfolio"
    assert flat["max_drawdown"] == pytest.approx(-0.12)
    assert flat["max_drawdown_source"] == "quantile_top_group"
    assert flat["daily_overlap"] == pytest.approx(0.42)
    assert flat["daily_overlap_source"] == "topn_portfolio"


def test_labels_follow_the_leg_that_actually_won():
    """去掉 qp/tp 后三列落到引擎腿，标签同步改口、数值取引擎那一把尺子。"""
    profile = {"engine_gate": _engine_gate()}
    flat = _flatten({}, profile)
    assert flat["sharpe"] == pytest.approx(1.1)
    assert flat["sharpe_source"] == "engine_gate"
    assert flat["excess_sharpe"] == pytest.approx(0.31)
    assert flat["excess_sharpe_source"] == "engine_gate"
    assert flat["max_drawdown"] == pytest.approx(-0.18)
    assert flat["max_drawdown_source"] == "engine_gate"


def test_excess_sharpe_gains_the_engine_leg():
    """`excess_sharpe` 修前只有 qp/tp 两条腿：两者都缺时恒为 None（兄弟键都有引擎腿）。"""
    profile = {"quantile_portfolio": {"top_group_sharpe": 1.9}}
    profile["engine_gate"] = _engine_gate(excess_sharpe=0.31)
    flat = _flatten({}, profile)
    assert flat["excess_sharpe"] == pytest.approx(0.31)
    assert flat["excess_sharpe_source"] == "engine_gate"


def test_zero_is_a_value_for_derived_metrics_too():
    """0.0 是合法读数：引擎腿给 0.0 时不得判成缺值（AGENTS 红线 2）。"""
    flat = _flatten({}, {"engine_gate": _engine_gate(excess_sharpe=0.0)})
    assert flat["excess_sharpe"] == pytest.approx(0.0)
    assert flat["excess_sharpe_source"] == "engine_gate"


def test_payload_value_keeps_its_own_label():
    """payload 已带读数时不覆盖，只标 `payload`（不猜是哪把尺子）。"""
    flat = _flatten({"sharpe": 3.3}, {"engine_gate": _engine_gate()})
    assert flat["sharpe"] == pytest.approx(3.3)
    assert flat["sharpe_source"] == "payload"


def test_no_label_invented_when_every_leg_missing():
    """三条腿全缺：既不留假标签，也不写假读数。"""
    flat = _flatten({}, {})
    for key in ("sharpe", "excess_sharpe", "max_drawdown", "daily_overlap"):
        assert f"{key}_source" not in flat
        assert key not in flat


# ---------------------------------------------------------------- 第二道门


def test_compact_metrics_keeps_the_new_source_labels():
    """新的四个来源标签必须活过 `_compact_metrics`（字符串会被 `_safe_float` 全过滤）。"""
    profile = _ports()
    profile["engine_gate"] = _engine_gate()
    compact = _compact(_flatten({}, profile))
    assert compact["sharpe_source"] == "quantile_top_group"
    assert compact["excess_sharpe_source"] == "topn_portfolio"
    assert compact["max_drawdown_source"] == "quantile_top_group"
    assert compact["daily_overlap_source"] == "topn_portfolio"
    assert compact["excess_annual_engine_gate"] == pytest.approx(0.02)
