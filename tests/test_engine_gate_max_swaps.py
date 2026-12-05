"""engine_gate 硬换手上限（max_swaps）透传与配置中心收口。

背景（docs §70.32 / 缺陷 DZ）：成本是目前唯一**符号已知**的损失项——默认口径
单边换手 46 倍/年、费用 8.36%/年、拖累超额 −3.44pp；同窗口网格里 `max_swaps=1`
把年化成本压到 0.81% 且毛超额没有可测损失。但「改默认 = 改口径」，所以默认值
仍是 0（不限），本文件锁死三件事：

1. 配置中心默认是 0（`gate_policy()` / `defaults()` 两个出口一致）；
2. research_spec 对 max_swaps 做范围校验（0 合法、负数/超上限被拒）；
3. `run_engine_gate` 真的把它透传给 `run_backtest`，且**缺键时与历史口径逐位一致**
   （不传 = max_swaps 0，不是「不传该参数」以外的另一种行为）；
4. `max_swaps=0` 显式传入必须等价于不传（0 是有意义取值，不能被 `or` 吃掉）。
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from conftest import START, END


def _mi_panel(panel):
    """把 conftest 的 (date, code) 长表转成 engine_gate 要求的 MultiIndex 面板。"""
    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    return mi


def _factors(mi):
    close = mi["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    return mom20.to_numpy(dtype=np.float64)


_BASE_POLICY = {
    "enabled": True,
    "selection_mode": "top_n",
    "top_n": 2,
    "freq": "monthly",
    "capital": 1_000_000,
    "min_excess_annual": -1.0,
    "min_excess_sharpe": -1.0,
    "max_drawdown": 1.0,
    "min_daily_overlap": 0.0,
    "min_invested_ratio": 0.0,
}


# ── 配置中心默认值 ──


def test_config_center_default_max_swaps_is_zero():
    from core import trading_config as tc

    assert tc.GATE_MAX_SWAPS == 0
    assert tc.gate_policy()["max_swaps"] == 0
    assert tc.defaults()["gate_max_swaps"] == 0


# ── research_spec 范围校验 ──


def test_research_spec_accepts_and_validates_max_swaps():
    from alphaagent.factor.mining.research_spec import build_run_research_spec, default_research_spec

    spec = default_research_spec("technical")
    spec["delivery_policy"]["production"]["engine_gate"]["max_swaps"] = 2
    built = build_run_research_spec(copy.deepcopy(spec))
    eg = built["delivery_policy"]["production"]["engine_gate"]
    assert eg["max_swaps"] == 2

    for bad in (-1, 51):
        broken = default_research_spec("technical")
        broken["delivery_policy"]["production"]["engine_gate"]["max_swaps"] = bad
        with pytest.raises(ValueError):
            build_run_research_spec(broken)

    # 0 是合法值（= 不限），不得被当成缺省或被拒
    zero = default_research_spec("technical")
    zero["delivery_policy"]["production"]["engine_gate"]["max_swaps"] = 0
    built_zero = build_run_research_spec(zero)
    assert built_zero["delivery_policy"]["production"]["engine_gate"]["max_swaps"] == 0


# ── run_engine_gate 透传 ──


def test_run_engine_gate_forwards_max_swaps(panel, monkeypatch):
    import core.engine as engine_mod

    mi = _mi_panel(panel)
    fv = _factors(mi)
    real = engine_mod.run_backtest
    captured: dict = {}

    def spy(frame, **kwargs):
        captured.update(kwargs)
        return real(frame, **kwargs)

    # engine_gate 在函数内 `from core.engine import run_backtest`（延迟 import，
    # 避免模块级循环依赖），所以必须打在 core.engine 上才拦得住。
    monkeypatch.setattr(engine_mod, "run_backtest", spy)
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    # 1) 显式传 1 ⇒ 透传 1
    run_engine_gate(
        mi, fv, val_start=START, val_end=END, direction=1,
        policy={**_BASE_POLICY, "max_swaps": 1},
    )
    assert captured["max_swaps"] == 1

    # 2) 缺键 ⇒ 回落配置中心默认 0（历史口径）
    run_engine_gate(mi, fv, val_start=START, val_end=END, direction=1,
                       policy=dict(_BASE_POLICY))
    assert captured["max_swaps"] == 0

    # 3) 显式传 0 ⇒ 仍是 0（不能因为 `or 默认` 之类被当成缺省）
    run_engine_gate(
        mi, fv, val_start=START, val_end=END, direction=1,
        policy={**_BASE_POLICY, "max_swaps": 0},
    )
    assert captured["max_swaps"] == 0


def test_run_engine_gate_max_swaps_zero_matches_no_arg(panel):
    """max_swaps=0 与「不给该键」必须同结果（向后兼容的硬保证）。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi = _mi_panel(panel)
    fv = _factors(mi)
    a = run_engine_gate(mi, fv, val_start=START, val_end=END, direction=1,
                        policy=dict(_BASE_POLICY))
    b = run_engine_gate(mi, fv, val_start=START, val_end=END, direction=1,
                        policy={**_BASE_POLICY, "max_swaps": 0})
    assert a["passed"] == b["passed"]
    assert a["metrics"].get("年化收益") == b["metrics"].get("年化收益")
    assert a["metrics"].get("最大回撤") == b["metrics"].get("最大回撤")
    assert a["fail_reasons"] == b["fail_reasons"]


def test_run_engine_gate_max_swaps_does_not_mutate_policy(panel):
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi = _mi_panel(panel)
    fv = _factors(mi)
    policy = {**_BASE_POLICY, "max_swaps": 1}
    before = dict(policy)
    run_engine_gate(mi, fv, val_start=START, val_end=END, direction=1, policy=policy)
    assert policy == before, f"policy 被就地修改: {set(policy) - set(before)}"
