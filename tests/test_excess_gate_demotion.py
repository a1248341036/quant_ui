"""两个净值超额阈值**降级为记录量**（缺陷 DQ 的处置，docs §70.21）。

背景（2026-12-12 自主定调，与已批准的 DM/回撤降级同一模式）：这两个门槛的问题不是
「方向错」，而是**量的精密度不够**——阈值落在该量自身抽样误差的一个零头里：

- 裁决窗口 val 段 483 个交易日 ⇒ T = 1.98 年；
- `excess_annual`：SE ≈ 超额波动/√T；151 个因子（生产口径）超额波动中位 40~55%/年
  ⇒ SE ≈ 38pp，阈值 3% 只有 **0.08 个标准误**。全池实测中位 −11.48%、最大 +63.26%，
  整条分布躺在 ±1SE 之内。
- `excess_sharpe`：Lo(2002) SE = √((1+SR²/2)/T)，SR=0.5 时 SE = 0.754 ⇒ 阈值 0.5 只有
  **0.33 个标准误**；2SE「噪声底」= 1.508（SR=0.5）/ 1.847（SR=1.174）。而全池四个
  口径角实测最大值只有 1.358（研究 aq0/st0）、1.174（生产 aq0.2/st1）
  ⇒ **没有任何一个因子触及自身噪声底**，「19 通过 / 132 不通过」是噪声分区。
- 调阈值救不了：抬到 +20% ⇒ 全拒；降到 −20% ⇒ 全收。方向改写也不救（`abs(超额回撤)`
  与超额年化 Spearman −0.712，本质是同一件事，§70.13）。

本文件锁五条硬保证（结构与 test_drawdown_demotion.py 对称）：

1. 默认值：两个字段都是 `None`，且不进 spec 字典（`engine_gate_dict` 过滤 None）；
2. 运行时：policy 无该键 ⇒ 不产生 `excess_annual` / `excess_sharpe` fail_reason，
   但 `thresholds` 里**显式记 None**（区分「没检查」与「检查通过」，缺陷 BQ 的教训）；
3. 判据仍在：显式传数字立刻恢复硬门，且方向正确（实测值不达标才拒、达标就放行）；
4. prompt：默认渲染「仅记录、不裁决」、不出现幻影数字；显式配置才渲染阈值；
5. spec 归一：前端表单留空回传的空串必须变成 None（不能变成 0 = 「超额必须 >= 0」）。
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


def test_defaults_are_none_and_absent_from_spec():
    """默认 None = 只记录；None 不进 spec 字典。"""
    egc = EngineGateCriteria()
    assert egc.min_excess_annual is None
    assert egc.min_excess_sharpe is None
    eg = DeliveryCriteria.defaults().engine_gate_dict()
    assert "min_excess_annual" not in eg
    assert "min_excess_sharpe" not in eg
    # 对照：非 None 的执行类判据仍在（证明过滤只作用于 None，不是整字段丢失）
    assert eg["min_invested_ratio"] == EngineGateCriteria().min_invested_ratio


def test_all_modes_have_no_excess_threshold():
    """六个档位的有效 spec 都不再下发这两个阈值。"""
    for mode in (
        "technical",
        "technical_weekly",
        "technical_monthly",
        "fundamental",
        "fundamental_weekly",
        "report",
    ):
        eg = effective_research_spec(mode)["delivery_policy"]["production"]["engine_gate"]
        assert eg.get("min_excess_annual") is None, (mode, eg.get("min_excess_annual"))
        assert eg.get("min_excess_sharpe") is None, (mode, eg.get("min_excess_sharpe"))


def test_explicit_value_roundtrips():
    """显式配置后往返一致（要恢复硬门只需写回 0.03 / 0.5）。"""
    crit = DeliveryCriteria.from_spec(
        {"delivery_policy": {"production": {"engine_gate": {
            "min_excess_annual": 0.03, "min_excess_sharpe": 0.5,
        }}}}
    )
    assert crit.engine_gate.min_excess_annual == pytest.approx(0.03)
    assert crit.engine_gate.min_excess_sharpe == pytest.approx(0.5)
    eg = crit.engine_gate_dict()
    assert eg["min_excess_annual"] == pytest.approx(0.03)
    assert eg["min_excess_sharpe"] == pytest.approx(0.5)


# ── ② prompt 渲染（不能给模型留幻影门槛，也不能留失效数字）──


def test_prompt_says_record_only_by_default():
    txt = DeliveryCriteria.defaults().to_prompt_text()
    assert "净超额年化仅记录" in txt
    assert "超额夏普仅记录" in txt
    assert "净超额年化 >=" not in txt
    assert "超额夏普 >=" not in txt
    # 不能渲染出 None / nan 这类魔法值
    assert "None" not in txt
    assert "nan" not in txt


def test_prompt_renders_threshold_when_configured():
    crit = DeliveryCriteria.from_spec(
        {"delivery_policy": {"production": {"engine_gate": {
            "min_excess_annual": 0.03, "min_excess_sharpe": 0.5,
        }}}}
    )
    txt = crit.to_prompt_text()
    assert "净超额年化 >= 3.0%" in txt
    assert "超额夏普 >= 0.5" in txt
    assert "净超额年化仅记录" not in txt


# ── ③ spec 归一：空串 → None（前端「留空 = 仅记录」）──


def test_blank_string_normalizes_to_none():
    spec = build_run_research_spec(
        {"delivery_policy": {"production": {"engine_gate": {
            "min_excess_annual": "", "min_excess_sharpe": "",
        }}}}
    )
    eg = spec["delivery_policy"]["production"]["engine_gate"]
    assert eg.get("min_excess_annual") is None
    assert eg.get("min_excess_sharpe") is None


def test_explicit_number_still_validated():
    with pytest.raises(ValueError):
        build_run_research_spec(
            {"delivery_policy": {"production": {"engine_gate": {"min_excess_annual": 11.0}}}}
        )
    with pytest.raises(ValueError):
        build_run_research_spec(
            {"delivery_policy": {"production": {"engine_gate": {"min_excess_sharpe": 11.0}}}}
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


# 其余判据全部放行，只让两个超额门可能说话（回撤自 §70.14 起已是记录量）
_LENIENT_POLICY = {
    "enabled": True, "selection_mode": "top_n", "top_n": 2,
    "freq": "monthly", "capital": 1_000_000,
    "max_drawdown": None,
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
    """未配置：不产生两个超额原因，thresholds 里必须是 None 而不是缺键。"""
    res = _run_with(panel, {})
    assert "excess_annual" not in res["fail_reasons"], res["fail_reasons"]
    assert "excess_sharpe" not in res["fail_reasons"], res["fail_reasons"]
    for key in ("min_excess_annual", "min_excess_sharpe"):
        assert key in res["thresholds"], res["thresholds"].keys()
        assert res["thresholds"][key] is None
    # 两个量本身必须已算出来（否则「没触发」可能只是「没算」）
    assert res["metrics"].get("excess_annual") is not None, res["diagnostics"].get("error")
    assert res["metrics"].get("excess_sharpe") is not None, res["diagnostics"].get("error")


def test_engine_fires_when_threshold_explicit(panel):
    """显式阈值 99 / 99 + 实测值远低于它 ⇒ 两项都必须出现在 fail_reasons。"""
    probe = _run_with(panel, {})
    ea = float(probe["metrics"]["excess_annual"])
    es = float(probe["metrics"]["excess_sharpe"])
    assert ea < 99.0 and es < 99.0, (ea, es)
    res = _run_with(panel, {"min_excess_annual": 99.0, "min_excess_sharpe": 99.0})
    assert "excess_annual" in res["fail_reasons"], res["fail_reasons"]
    assert "excess_sharpe" in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is False


def test_engine_passes_when_threshold_below_observed(panel):
    """阈值远低于实测值 ⇒ 不触发（证明判据双向，不是恒真也不是恒假）。"""
    probe = _run_with(panel, {})
    ea = float(probe["metrics"]["excess_annual"])
    es = float(probe["metrics"]["excess_sharpe"])
    res = _run_with(panel, {
        "min_excess_annual": ea - 1.0, "min_excess_sharpe": es - 1.0,
    })
    assert "excess_annual" not in res["fail_reasons"], res["fail_reasons"]
    assert "excess_sharpe" not in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is True, res["fail_reasons"]


def test_noise_floor_arithmetic():
    """把「阈值淹没在抽样误差里」这个论证做成回归测试，防口径漂移。

    口径澄清（§70.22）：文献里写的「0.33 倍」是**阈值 / 2SE 噪声底**，
    「0.08 倍」是**阈值 / 1SE**。两者分母不同，本测试把两套口径分开锁死，
    避免同一个数字被两处混用。
    """
    T = 483.0 / 244.0                      # val 段 483 个交易日
    assert T == pytest.approx(1.9795, abs=1e-3)

    def se_sharpe(sr: float) -> float:
        """Lo(2002) 夏普标准误。"""
        return float(np.sqrt((1.0 + sr ** 2 / 2.0) / T))

    se_050 = se_sharpe(0.5)
    assert se_050 == pytest.approx(0.754, abs=2e-3)
    # 阈值 / 1SE：超额夏普 0.5 / 0.754 = 0.663
    assert 0.5 / se_050 == pytest.approx(0.663, abs=5e-3)
    # 阈值 / 2SE 噪声底：0.5 / 1.508 = 0.332
    assert 2 * se_050 == pytest.approx(1.508, abs=4e-3)
    assert 0.5 / (2 * se_050) == pytest.approx(0.332, abs=5e-3)
    assert 2 * se_sharpe(1.174) == pytest.approx(1.847, abs=5e-3)
    # 超额年化：阈值 3% / SE 38pp = 0.079（这一项用的是 1SE）
    assert 0.03 / 0.38 == pytest.approx(0.079, abs=2e-3)
    # 151 个因子四角实测最大 1.358 < 1.508 ⇒ 没人触及自身噪声底
    assert 1.358 < 2 * se_050
