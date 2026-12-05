"""超额回撤门槛（`max_excess_drawdown` / 原因串 `excess_drawdown`）。

背景（docs §70.12，缺陷 DM）：绝对回撤 `max_drawdown` 在本项目不是独立风险量——

- `metrics` 里 `max_drawdown` 与 `-年化收益/卡玛` 逐点恒等（§66，82/82）；
- 它与超额年化 Spearman +0.58（OOS）/ +0.67（val）；
- 门槛 0.30 落在支撑集内（全池 OOS 回撤 p25/p50/p75 = −0.4380 / −0.3576 / −0.3006），
  净挡 37/151，而被它单独挡下的那批**超额中位 +22.00%**，高于放行的 +19.33%。

替代量是 `diagnostics.excess_profile["超额最大回撤"]`（active_nav 的回撤，不年化、
跨窗口可比）。本文件锁四条硬保证：

1. 默认关闭：`EngineGateCriteria().max_excess_drawdown is None` 且不进 spec 字典
   （`engine_gate_dict()` 过滤 None）⇒ 现有口径逐字节不变；
2. 未配置时 `run_engine_gate` 不产生 `excess_drawdown`，但 `ruler`/`thresholds`
   记录 `None`（区分「没检查」与「检查通过」，缺陷 BQ 的教训）；
3. 配置后按 `abs(超额最大回撤) > 阈值` 判定；
4. `enforce_nav_gates=False` 时只记录不裁决（与其他收益类判据同一开关）；
5. spec 校验拒绝越界值（负值 / >10）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import END, START
from alphaagent.factor.mining.delivery.delivery_criteria import (
    DeliveryCriteria,
    EngineGateCriteria,
)


# ── 默认值与 spec 序列化 ──


def test_default_is_none_and_absent_from_spec():
    """默认 None：不启用，且不进 spec 字典（口径逐字节不变）。"""
    assert EngineGateCriteria().max_excess_drawdown is None
    eg = DeliveryCriteria.defaults().engine_gate_dict()
    assert "max_excess_drawdown" not in eg, eg.get("max_excess_drawdown")
    # 对照：已有门槛仍在（证明过滤只作用于 None，不是整字段丢失）。
    # 注：`max_drawdown`（docs §70.14）与 `min_excess_annual`/`min_excess_sharpe`
    # （docs §70.21，缺陷 DQ）自 2026-12-12 起都是 None（降级为记录量），
    # 所以这里用 `min_invested_ratio` 当「非 None 的收益/执行类判据」对照。
    assert eg["min_invested_ratio"] == EngineGateCriteria().min_invested_ratio


def test_spec_roundtrip_carries_value():
    """显式配置后能往返：spec → DeliveryCriteria → spec。"""
    crit = DeliveryCriteria.from_spec(
        {"delivery_policy": {"production": {"engine_gate": {"max_excess_drawdown": 0.18}}}}
    )
    assert crit.engine_gate.max_excess_drawdown == pytest.approx(0.18)
    assert crit.engine_gate_dict()["max_excess_drawdown"] == pytest.approx(0.18)


# ── 引擎回测口径 ──


def _nav_gate_panel(panel):
    """与 test_engine_gate_buffer_band._nav_gate_panel 同构（20 日动量因子）。"""
    mi_panel = panel.copy()
    mi_panel["datetime"] = pd.to_datetime(mi_panel["date"].values)
    mi_panel["instrument"] = mi_panel["code"]
    mi_panel = mi_panel.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi_panel["turnover_rate"] = mi_panel["turnover"] / 100.0
    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    return mi_panel, mom20.to_numpy(dtype=np.float64)


# 收益类判据全部放行，只让超额回撤这一项说话
_LENIENT_POLICY = {
    "enabled": True, "selection_mode": "top_n", "top_n": 2,
    "freq": "monthly", "capital": 1_000_000,
    "min_excess_annual": -9.0, "min_excess_sharpe": -9.0, "max_drawdown": 9.0,
    "min_daily_overlap": 0.0, "min_invested_ratio": 0.0,
}


def _run_with(panel, policy_extra: dict):
    """panel 由测试函数的 fixture 传入（fixture 不能直接进辅助函数）。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    return run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_LENIENT_POLICY, **policy_extra},
    )


def test_unconfigured_records_none_and_never_fires(panel):
    """未配置：不产生 excess_drawdown，但 ruler/thresholds 里必须是 None 而不是缺键。"""
    res = _run_with(panel, {})
    assert "excess_drawdown" not in res["fail_reasons"], res["fail_reasons"]
    assert res["thresholds"]["max_excess_drawdown"] is None
    assert res["ruler"]["max_excess_drawdown"] is None
    # 超额回撤本身必须已经量出来了（否则「没触发」可能只是「没算」）
    ep = res["diagnostics"]["excess_profile"] or {}
    assert ep.get("超额最大回撤") is not None, res["diagnostics"].get("error")


def test_fires_on_abs_excess_drawdown(panel):
    """阈值 0.0 + 实际超额回撤非零 ⇒ 必须出现 excess_drawdown（且其他门槛不参与）。"""
    res = _run_with(panel, {"max_excess_drawdown": 0.0})
    exc_dd = (res["diagnostics"]["excess_profile"] or {}).get("超额最大回撤")
    assert exc_dd is not None
    assert abs(float(exc_dd)) > 0, exc_dd  # 前提：这个 panel 有真实超额回撤
    assert "excess_drawdown" in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is False
    assert res["thresholds"]["max_excess_drawdown"] == 0.0


def test_passes_when_threshold_above_observed(panel):
    """阈值远大于实测 |超额回撤| ⇒ 不触发（证明判据是双向的，不是恒真）。"""
    probe = _run_with(panel, {})
    exc_dd = abs(float((probe["diagnostics"]["excess_profile"] or {}).get("超额最大回撤") or 0.0))
    res = _run_with(panel, {"max_excess_drawdown": exc_dd + 0.5})
    assert "excess_drawdown" not in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is True, res["fail_reasons"]


def test_enforce_nav_off_is_diagnostic_only(panel):
    """enforce_nav_gates=False：只记录阈值，不裁决（与其他收益类判据同开关）。"""
    res = _run_with(panel, {"max_excess_drawdown": 0.0, "enforce_nav_gates": False})
    assert "excess_drawdown" not in res["fail_reasons"], res["fail_reasons"]
    assert res["thresholds"]["max_excess_drawdown"] == 0.0


# ── spec 校验（配置中心三件套之②）──


@pytest.mark.parametrize("bad", [-0.1, 11.0])
def test_spec_validation_rejects_out_of_range(bad):
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    spec = {
        "delivery_policy": {
            "production": {"engine_gate": {"max_excess_drawdown": bad}},
        }
    }
    with pytest.raises(ValueError):
        build_run_research_spec(spec)
