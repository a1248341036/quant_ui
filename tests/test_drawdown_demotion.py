"""绝对回撤门槛**降级为记录量**（缺陷 DM 的最终处置，docs §70.14）。

背景（2026-12-12 用户定调 B 档）：`max_drawdown=0.30` 在两个窗口之间**没有稳定的
分位含义**——

- val（2023-01-01~2024-12-31，n=151）：`abs(max_drawdown)` 的 p5 = 0.3138 > 0.30
  ⇒ 阈值落在分布左尾之外，全池只通过 5/151（回撤先卡掉 96%）；
- OOS（2025-01-01~2026-11-30，n=151）：0.30 ≈ p25，通过 26/151。
- 被它**单独**挡下的因子两窗全部正超额（val 35 个 +22.55%、OOS 37 个 +22.00%），
  与放行组（+23.97% / +29.74%）几乎同质 ⇒ 判别力为零。
- 降级后跨窗同时通过从 3 个变成 21 个，21/21 两窗同号为正。

本文件锁五条硬保证：

1. 默认值：`EngineGateCriteria().max_drawdown is None`，且不进 spec 字典；
2. 运行时：policy 无该键 ⇒ 不产生 `max_drawdown` fail_reason，但 `thresholds`
   里**显式记 None**（区分「没检查」与「检查通过」，缺陷 BQ 的教训）；
3. 判据仍在：显式传数字（如 0.30）立刻恢复硬门，且方向正确（回撤超标才拒）；
4. prompt：默认渲染「回撤仅记录、不裁决」、不出现幻影数字；显式配置才渲染阈值；
5. spec 归一：前端表单留空回传的空串必须变成 None（不能变成 0 = 全拒）。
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
from alphaagent.factor.mining.research_spec import (
    build_run_research_spec,
    effective_research_spec,
)


# ── ① 默认值与 spec 序列化 ──


def test_default_is_none_and_absent_from_spec():
    """默认 None = 只记录；None 不进 spec 字典（engine_gate_dict 过滤 None）。"""
    assert EngineGateCriteria().max_drawdown is None
    eg = DeliveryCriteria.defaults().engine_gate_dict()
    assert "max_drawdown" not in eg, eg.get("max_drawdown")
    # 2026-12-12（缺陷 DQ，docs §70.21）：两个超额阈值同样降级为记录量 ⇒
    # 也一并不进 spec 字典。这里改成「同组仍有一项非 None 的收益类判据在」
    # 的对照，证明过滤只作用于 None，而不是整组字段丢失。
    assert "min_excess_annual" not in eg
    assert "min_excess_sharpe" not in eg
    assert eg["min_invested_ratio"] == EngineGateCriteria().min_invested_ratio


def test_effective_spec_has_no_drawdown_threshold():
    """两个现役模式的有效 spec 都不再下发回撤阈值。"""
    for mode in ("technical_weekly", "technical_daily"):
        eg = effective_research_spec(mode)["delivery_policy"]["production"]["engine_gate"]
        assert eg.get("max_drawdown") is None, (mode, eg.get("max_drawdown"))


def test_explicit_value_roundtrips():
    """显式配置后往返一致（要恢复硬门只需写回 0.30）。"""
    crit = DeliveryCriteria.from_spec(
        {"delivery_policy": {"production": {"engine_gate": {"max_drawdown": 0.30}}}}
    )
    assert crit.engine_gate.max_drawdown == pytest.approx(0.30)
    assert crit.engine_gate_dict()["max_drawdown"] == pytest.approx(0.30)


# ── ② prompt 渲染（不能给模型留幻影门槛，也不能留失效数字）──


def test_prompt_says_record_only_by_default():
    txt = DeliveryCriteria.defaults().to_prompt_text()
    assert "回撤仅记录" in txt
    assert "回撤就" not in txt
    assert "回撤 <=" not in txt, txt[txt.find("回撤") - 80:txt.find("回撤") + 120]
    # 不能渲染出 None / nan 这类魔法值
    assert "None" not in txt
    assert "nan" not in txt


def test_prompt_renders_threshold_when_configured():
    crit = DeliveryCriteria.from_spec(
        {"delivery_policy": {"production": {"engine_gate": {"max_drawdown": 0.30}}}}
    )
    txt = crit.to_prompt_text()
    assert "回撤 <= 30.0%" in txt, txt[txt.find("回撤") - 80:txt.find("回撤") + 120]
    assert "回撤仅记录" not in txt


# ── ③ spec 归一：空串 → None（前端「留空 = 仅记录」）──


def test_blank_string_normalizes_to_none():
    spec = build_run_research_spec(
        {"delivery_policy": {"production": {"engine_gate": {"max_drawdown": ""}}}}
    )
    eg = spec["delivery_policy"]["production"]["engine_gate"]
    assert eg.get("max_drawdown") is None


def test_explicit_number_still_validated():
    with pytest.raises(ValueError):
        build_run_research_spec(
            {"delivery_policy": {"production": {"engine_gate": {"max_drawdown": 11.0}}}}
        )


# ── ④ 引擎判据：默认不裁决、显式配置立刻生效 ──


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


# 其余收益类判据全部放行，只让回撤这一项可能说话
_LENIENT_POLICY = {
    "enabled": True, "selection_mode": "top_n", "top_n": 2,
    "freq": "monthly", "capital": 1_000_000,
    "min_excess_annual": -9.0, "min_excess_sharpe": -9.0,
    "min_daily_overlap": 0.0, "min_invested_ratio": 0.0,
}


def _run_with(panel, policy_extra: dict):
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    return run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_LENIENT_POLICY, **policy_extra},
    )


def test_engine_records_none_and_never_fires(panel):
    """未配置：不产生 max_drawdown 原因，thresholds 里必须是 None 而不是缺键。"""
    res = _run_with(panel, {})
    assert "max_drawdown" not in res["fail_reasons"], res["fail_reasons"]
    assert "max_drawdown" in res["thresholds"], res["thresholds"].keys()
    assert res["thresholds"]["max_drawdown"] is None
    # 回撤本身必须已量出来（否则「没触发」可能只是「没算」）
    assert res["metrics"]["max_drawdown"] is not None, res["diagnostics"].get("error")


def test_engine_fires_when_threshold_explicit(panel):
    """显式阈值 0.0 + 实际回撤非零 ⇒ 必须出现 max_drawdown（判据没被删掉）。"""
    probe = _run_with(panel, {})
    dd = abs(float(probe["metrics"]["max_drawdown"]))
    assert dd > 0, dd
    res = _run_with(panel, {"max_drawdown": 0.0})
    assert "max_drawdown" in res["fail_reasons"], res["fail_reasons"]
    assert res["thresholds"]["max_drawdown"] == 0.0


def test_engine_passes_when_threshold_above_observed(panel):
    """阈值远大于实测回撤 ⇒ 不触发（证明判据双向，不是恒真）。"""
    probe = _run_with(panel, {})
    dd = abs(float(probe["metrics"]["max_drawdown"]))
    res = _run_with(panel, {"max_drawdown": dd + 0.5})
    assert "max_drawdown" not in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is True, res["fail_reasons"]
