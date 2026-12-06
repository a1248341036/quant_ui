# -*- coding: utf-8 -*-
"""缺陷 HE（docs §70.132）：因子库同一行的四项指标必须同口径。

`_portfolio_view` 的头条优先级第一档是 `engine_gate`（可交易组合净值）。但引擎的
**换手不在** `gate.metrics` 里（那里只有收益/夏普/回撤/重叠五项），而在同级的
`engine_gate_diagnostics`；修前 `_PV_CALIBER_FIELDS["engine_gate"]["turnover"]` 是空元组
⇒ 换手**静默跨口径回落**到 `quantile_top_group`（十分位组内、无整手/拒单的宽截面），
于是同一行出现「超额＝引擎净值、换手＝十分位组内」（纪律 91 禁止的那种混表）。

本测试锁三件事：
  1. 有 diagnostics 时，四项头条的来源**全部**是 engine_gate；
  2. 换手键名按 `ENGINE_TURNOVER_CALIBERS` 的顺序取（每日 → 每次调仓），不手写第二份；
  3. 没有 diagnostics（存量记录）时，回落要**带来源标签**，不得冒充 engine_gate，
     且 0.0 是值不是缺值（红线 2 / 纪律 114）。
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.memory.constants import ENGINE_TURNOVER_CALIBERS
from backend.alphaagent_service import _PV_CALIBER_FIELDS, _portfolio_view


def _metrics(*, diag: dict | None = None, qp_turnover: float | None = 0.45) -> dict:
    """按 registry 的真实落盘形状造一条记录（engine_gate + engine_gate_diagnostics + 十分位）。"""
    m: dict = {
        "engine_gate": {
            "annual_return": 0.31,
            "excess_annual": 0.21,
            "sharpe": 1.03,
            "max_drawdown": -0.379,
            "daily_overlap": 0.138,
        },
        "quantile_portfolio": {
            "top_group_annualized_return": 0.55,
            "top_group_annualized_excess_return": 0.34,
            "top_group_sharpe": 1.9,
            "top_group_max_drawdown": -0.22,
            "avg_daily_side_turnover": qp_turnover,
        },
    }
    if diag is not None:
        m["engine_gate_diagnostics"] = diag
    return m


def test_headline_turnover_follows_engine_gate() -> None:
    pv = _portfolio_view(_metrics(diag={"avg_daily_side_turnover": 0.202,
                                        "avg_rebalance_side_turnover": 0.9}))
    assert pv["annualized_excess_return_source"] == "engine_gate"
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.202)
    assert pv["avg_daily_side_turnover_source"] == "engine_gate"
    assert pv["caliber"]["portfolio_calibers"]["engine_gate"]["turnover"] == pytest.approx(0.202)


def test_all_four_headline_sources_are_one_caliber() -> None:
    """四项派生指标必须同源（纪律 91）——修前换手会是 quantile_top_group。"""
    pv = _portfolio_view(_metrics(diag={"avg_daily_side_turnover": 0.202}))
    sources = {
        "excess": pv["annualized_excess_return_source"],
        "sharpe": pv["sharpe_source"],
        "drawdown": pv["max_drawdown_source"],
        "turnover": pv["avg_daily_side_turnover_source"],
    }
    assert set(sources.values()) == {"engine_gate"}, sources


def test_turnover_key_order_comes_from_registry() -> None:
    """只给「每次调仓」那档时用那档 —— 键名与优先级都来自登记表，不手写。"""
    keys = [k for k, _l, _n in ENGINE_TURNOVER_CALIBERS]
    assert keys[:2] == ["avg_daily_side_turnover", "avg_rebalance_side_turnover"]
    pv = _portfolio_view(_metrics(diag={"avg_rebalance_side_turnover": 0.81}))
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.81)
    assert pv["avg_daily_side_turnover_source"] == "engine_gate"


def test_reader_and_writer_agree_on_the_side_dict_key() -> None:
    """读侧登记的 `turnover_alt` 必须就是 `_gate_caliber_patch` 写出来的那个键。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    written = _gate_caliber_patch({
        "metrics": {}, "diagnostics": {"avg_daily_side_turnover": 0.2},
    })
    alt_key = _PV_CALIBER_FIELDS["engine_gate"]["turnover_alt"]
    assert alt_key in written
    # 引擎 metrics 里没有换手 ⇒ 这张表不得手写第二份键名（键名真源是登记表）
    assert _PV_CALIBER_FIELDS["engine_gate"]["turnover"] == ()


def test_missing_diagnostics_falls_back_with_label() -> None:
    """存量 133 条没有 diagnostics：回落允许，但必须带来源标签，不得冒充 engine_gate。"""
    pv = _portfolio_view(_metrics(diag=None, qp_turnover=0.45))
    assert pv["annualized_excess_return_source"] == "engine_gate"
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.45)
    assert pv["avg_daily_side_turnover_source"] == "quantile_top_group"


def test_zero_turnover_is_a_value_not_a_gap() -> None:
    """0.0 是「一分钱没换」，不是「没量到」（AGENTS 红线 2）。"""
    pv = _portfolio_view(_metrics(diag={"avg_daily_side_turnover": 0.0}))
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.0)
    assert pv["avg_daily_side_turnover_source"] == "engine_gate"


def test_nested_metrics_shape_also_reads_diagnostics() -> None:
    """registry 另有一种形态：`engine_gate.metrics` 再套一层（`_eg_metrics_patch`）。"""
    m = _metrics(diag={"avg_daily_side_turnover": 0.17})
    m["engine_gate"] = {"metrics": m["engine_gate"]}
    pv = _portfolio_view(m)
    assert pv["avg_daily_side_turnover"] == pytest.approx(0.17)
    assert pv["avg_daily_side_turnover_source"] == "engine_gate"
