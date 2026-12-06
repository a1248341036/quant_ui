"""缺陷 GQ 回归：「组合年换手」这一列不得把日频单边换手当年值读。

修前 `_flatten_backtest_metrics` 写的是
`("annual_turnover", qp.get("avg_daily_side_turnover"))`——键名说「年换手」，
值是**每次调仓的日频单边换手**，两者差 `244 / holding_days` 倍。
消费端全按年读：研究总结的「组合年换手」列、服务端排序
（`advisory._RECENT_SORT_EXPRS["annual_turnover"]`）、CSV 导出。
结论因此反了：费用实测 8.36%/年（单边 46 倍/年，§70.32）而表里显示 0.20，
读成「这个因子几乎不换手」。

修复口径：`TURNOVER_CALIBERS` 只收**年化**键，`DAILY_TURNOVER_CALIBERS` 收日频键
（含存量 `annual_turnover` 这个「名年实日」的历史键），规范键 `annual_turnover`
只放年化值；存量日频值原值保留但打 `annual_turnover_flag = daily_caliber`。
"""

from __future__ import annotations

import math

import pytest

from alphaagent.factor.mining.memory import advisory as advisory_mod
from alphaagent.factor.mining.memory.constants import (
    DAILY_TURNOVER_CALIBERS,
    TRADING_DAYS_PER_YEAR,
    TURNOVER_CALIBERS,
)
from alphaagent.factor.mining.memory.schema import SchemaMixin, _annual_turnover_from_rebalance

_flatten = SchemaMixin._flatten_backtest_metrics
_compact = SchemaMixin._compact_metrics


def _qp(*, rebalance_side=0.19, holding_days=5, daily_side=0.202):
    return {
        "quantile_portfolio": {
            "avg_daily_side_turnover": daily_side,
            "avg_rebalance_side_turnover": rebalance_side,
            "avg_rebalance_side_turnover_buffered_banded": rebalance_side,
            "holding_days": holding_days,
            "n_rebalances": 24,
        }
    }


# --------------------------------------------------------------------- 折算函数


def test_annual_from_rebalance_converts_daily_to_annual():
    """每次调仓单边 19% + 持有 5 天 ⇒ 19% × 244/5 ≈ 9.27 倍/年（不是 0.19）。"""
    got = _annual_turnover_from_rebalance(0.19, 5)
    assert got == pytest.approx(0.19 * TRADING_DAYS_PER_YEAR / 5, abs=1e-3)
    assert got > 8.0


def test_annual_from_rebalance_uses_holding_days_not_calendar():
    """244 交易日/年：持有 1 天与持有 244 天差 244 倍。"""
    one = _annual_turnover_from_rebalance(0.2, 1)
    year = _annual_turnover_from_rebalance(0.2, TRADING_DAYS_PER_YEAR)
    assert one == pytest.approx(0.2 * TRADING_DAYS_PER_YEAR, abs=1e-2)
    assert year == pytest.approx(0.2, abs=1e-3)


@pytest.mark.parametrize("side,hold", [
    (None, 5), (0.19, None), (0.19, 0), (0.19, -1),
    (float("nan"), 5), (0.19, float("inf")), ("x", 5), (-0.19, 5),
])
def test_annual_from_rebalance_returns_none_when_unusable(side, hold):
    """缺 holding_days 时**不许**退化成「把日频值当年值」——那是本缺陷本体。"""
    assert _annual_turnover_from_rebalance(side, hold) is None


# --------------------------------------------------------------------- 展开口径


def test_flatten_writes_annual_caliber_not_daily_value():
    """核心断言：`annual_turnover` 拿到的是年化值，日频值另立键。"""
    flat = _flatten({}, _qp())
    assert flat["annual_turnover"] == pytest.approx(0.19 * TRADING_DAYS_PER_YEAR / 5, abs=1e-3)
    assert flat["annual_turnover_source"] == "quantile_top_group"
    assert "annual_turnover_flag" not in flat
    assert flat["daily_side_turnover"] == pytest.approx(0.202)
    assert flat["annual_turnover_quantile_top_group"] == flat["annual_turnover"]


def test_flatten_does_not_fabricate_annual_without_holding_days():
    """只有日频事实、没有持有天数 ⇒ 不留年化键，只留日频键（宁可空着）。"""
    profile = _qp()
    profile["quantile_portfolio"].pop("holding_days")
    flat = _flatten({}, profile)
    assert flat.get("annual_turnover") is None
    assert flat["daily_side_turnover"] == pytest.approx(0.202)
    assert flat.get("annual_turnover_source") is None


def test_flatten_tags_legacy_payload_value_as_daily(caplog):
    """存量记录：payload 里那个 `annual_turnover` 就是日频值 ⇒ 原值保留 + 打标 + 告警。"""
    logger_name = "alphaagent.factor.mining.memory.schema"
    caplog.set_level("WARNING", logger=logger_name)
    flat = _flatten({"annual_turnover": 0.21}, {})
    assert flat["annual_turnover"] == pytest.approx(0.21)   # 不抠数据
    assert flat["annual_turnover_source"] == "legacy_daily"
    assert flat["annual_turnover_flag"] == "daily_caliber"
    assert flat["daily_side_turnover"] == pytest.approx(0.21)
    # 这个标记必须泄漏到日志里——静默降级是 GQ 的同族错误（纪律 ① return None 要喊）
    assert any("缺陷 GQ" in (rec.getMessage() or "") for rec in caplog.records)


def test_flatten_is_idempotent_on_legacy_records():
    """回放/重算会再次 flatten：标记与来源不得逐次漂移，也不许把日频升成年化。"""
    once = _flatten({"annual_turnover": 0.21}, {})
    twice = _flatten(dict(once), {})
    assert twice["annual_turnover"] == pytest.approx(0.21)
    assert twice["annual_turnover_source"] == "legacy_daily"
    assert twice["annual_turnover_flag"] == "daily_caliber"


def test_flatten_explicit_annual_wins_over_legacy_payload():
    """同一记录既有真年化来源又有历史日频键 ⇒ 规范键取年化，不取日频。"""
    profile = _qp(rebalance_side=0.19, holding_days=5)
    flat = _flatten({"annual_turnover": 0.21}, profile)
    assert flat["annual_turnover"] == pytest.approx(0.19 * TRADING_DAYS_PER_YEAR / 5, abs=1e-3)
    assert flat["annual_turnover_source"] == "quantile_top_group"
    assert "annual_turnover_flag" not in flat
    assert flat["daily_side_turnover"] == pytest.approx(0.202)


# --------------------------------------------------------------------- 落库保留


def test_compact_keeps_both_turnover_calibers_and_flag():
    """落库白名单必须同时留住年化键、日频键与两个字符串标记。"""
    flat = _flatten({"annual_turnover": 0.21}, {})
    out = _compact(flat)
    assert out["annual_turnover"] == pytest.approx(0.21)
    assert out["annual_turnover_source"] == "legacy_daily"
    assert out["annual_turnover_flag"] == "daily_caliber"
    assert out["daily_side_turnover"] == pytest.approx(0.21)


def test_compact_keeps_annual_and_daily_from_same_record():
    """同一条记录的两套单位都要在盘上，只留一个就是本缺陷的复现条件。"""
    out = _compact(_flatten({}, _qp()))
    assert out["annual_turnover"] > 8.0
    assert out["daily_side_turnover"] == pytest.approx(0.202)
    # 年化键存在时，登记表里那条显式键也必须落出来（两处消费者同一个名字）
    assert "annual_turnover_quantile_top_group" in out
    # 落库后留下的换手类键必须都在登记表里，别出现「野生键」（手挑白名单的第 N+1 个）
    registry = {key for key, _l, _n in TURNOVER_CALIBERS + DAILY_TURNOVER_CALIBERS}
    extras = {k for k in out if "turnover" in k and k not in registry
              and not k.endswith(("_source", "_flag"))}
    assert extras == set()


# --------------------------------------------------------------------- 读取/排序


def test_sort_expression_prefers_annual_key():
    """服务端排序读的必须是年化键；只有「历史日频」时才回落到旧值。"""
    expr = advisory_mod._RECENT_SORT_EXPRS["annual_turnover"]
    assert "annual_turnover_quantile_top_group" in expr
    assert "annual_turnover_source" in expr
    assert "daily_caliber" in expr or "annual_turnover_flag" in expr


def test_daily_sort_expression_has_its_own_key():
    """日频事实单列一个排序键，避免「按日频排、按年读」再犯一次。"""
    expr = advisory_mod._RECENT_SORT_EXPRS["daily_side_turnover"]
    assert "daily_side_turnover" in expr


def test_turnover_registry_is_single_source_of_truth():
    """登记表是单一真源：键与说明非空；年化表里不许有日频键，反之亦然。

    标签可以重复（`quantile_top_group` 同时是年化与日频两个键的生产者）——
    前端按标签只决定「这一格是谁给的」，单位由 key 所在的那张表决定。
    """
    for key, _label, note in TURNOVER_CALIBERS + DAILY_TURNOVER_CALIBERS:
        assert key and note, key
    assert all(key != "annual_turnover" for key, _l, _n in TURNOVER_CALIBERS)
    assert any(key == "annual_turnover" for key, _l, _n in DAILY_TURNOVER_CALIBERS)
    assert any(key == "daily_side_turnover" for key, _l, _n in DAILY_TURNOVER_CALIBERS)


def test_trading_days_constant_matches_engine():
    """244 与仓库其它地方的年化口径一致（分母用交易日，不是日历天）。"""
    assert TRADING_DAYS_PER_YEAR == 244
    assert math.isfinite(float(TRADING_DAYS_PER_YEAR))
