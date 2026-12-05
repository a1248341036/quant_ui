"""`engine_gate.no_trade_band` 默认值 0.25 + 范围校验（docs §70.46）。

2026-12-06 改默认 0.15 → 0.25。语义（`core/engine/simulate.py:199-208`）：
调仓日 |新成员 − 老成员| / top_n ≤ band 就**整天不调**、沿用老持仓、换手记 0。
top_n=10 时 0.15 ⇒ 换名 ≤1 只免调、0.25 ⇒ ≤2 只免调。

本文件只钉三件事（判据代码与换手语义在 `test_engine_gate_buffer_band.py`）：
1. 默认值真源在 `EngineGateCriteria.no_trade_band`，且 spec 缺键时由它回落；
2. `research_spec` 的范围校验接受 [0, 1]、拒绝越界（越界的后果是静默冻结组合）；
3. 0 仍然合法（= 每天无条件调仓），后退到引擎裸默认必须可行。
"""

from __future__ import annotations

import copy

import pytest

from alphaagent.factor.mining.delivery.delivery_criteria import (
    DeliveryCriteria,
    EngineGateCriteria,
)
from alphaagent.factor.mining.research_spec import (
    build_run_research_spec,
    default_research_spec,
)


def test_default_no_trade_band_is_025():
    """默认值 = 0.25（旧值 0.15；§70.46 四窗同向为正，最长 3.1 年窗峰值在 0.25）。"""
    assert EngineGateCriteria().no_trade_band == 0.25
    assert DeliveryCriteria.defaults().engine_gate.no_trade_band == 0.25
    assert DeliveryCriteria.defaults().engine_gate_dict()["no_trade_band"] == 0.25


def test_default_spec_inherits_025():
    """默认 spec 未显式写该键时，from_spec 落到的就是 0.25（唯一真源，不物化在 spec 里）。"""
    spec = default_research_spec("technical")
    eg = spec["delivery_policy"]["production"]["engine_gate"]
    dc = DeliveryCriteria.from_spec(copy.deepcopy(spec))
    assert dc.engine_gate.no_trade_band == 0.25
    # spec 文件本身不必带这个键（真实 run 的 spec 可能很旧）
    assert eg.get("no_trade_band") in (None, 0.25)


def test_research_spec_validates_no_trade_band_range():
    """`_bounded_number(0.0, 1.0)`：越界必须报错，不能静默生效。"""
    spec = default_research_spec("technical")
    spec["delivery_policy"]["production"]["engine_gate"]["no_trade_band"] = 0.4
    built = build_run_research_spec(copy.deepcopy(spec))
    assert built["delivery_policy"]["production"]["engine_gate"]["no_trade_band"] == 0.4

    for bad in (-0.1, 1.5, 5.0):
        broken = default_research_spec("technical")
        broken["delivery_policy"]["production"]["engine_gate"]["no_trade_band"] = bad
        with pytest.raises(ValueError):
            build_run_research_spec(broken)


def test_research_spec_accepts_zero_no_trade_band():
    """0 = 每天无条件调仓，是合法值（回退到引擎裸默认的唯一途径）。"""
    spec = default_research_spec("technical")
    spec["delivery_policy"]["production"]["engine_gate"]["no_trade_band"] = 0.0
    built = build_run_research_spec(spec)
    assert built["delivery_policy"]["production"]["engine_gate"]["no_trade_band"] == 0.0
