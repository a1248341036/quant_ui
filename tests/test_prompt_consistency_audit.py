# -*- coding: utf-8 -*-
"""测试 Prompt 静态自相矛盾消除与规范对齐（对应 docs/specs/alphaagent_prompt_contradictions_repair_spec_v2.md S1~S8）。"""

import copy

import pytest
from alphaagent.factor.mining.prompts import build_system_prompt
from alphaagent.factor.mining.research_spec import default_research_spec


def test_no_multiply_in_direct_operators():
    """S2: 基础运算算子中不得将 MULTIPLY 标为语义自明直用。"""
    spec = default_research_spec("technical")
    prompt = build_system_prompt(
        include_operator_catalog=True,
        research_spec=spec,
        asset_type="stock",
    )
    # 算子列表中应该明确提示 MULTIPLY 禁用，基础四则不应裸写 MULTIPLY(df1, df2) 直用
    assert "ADD/SUBTRACT/MULTIPLY/DIVIDE(df1, df2)` 逐元素四则" not in prompt
    assert "ADD/SUBTRACT/DIVIDE(df1, df2)` 逐元素运算" in prompt
    # 实际措辞：operator 说明行写 "默认禁止特征间使用 MULTIPLY 乘法"
    assert "默认禁止特征间使用 MULTIPLY" in prompt


def test_batch_size_parameterized_in_prompt():
    """S1: 并发数量按 max_tool_calls_per_round 动态参数化渲染，不得硬编码 12~20。"""
    spec = default_research_spec("technical")
    prompt_8 = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
        max_tool_calls_per_round=8,
    )
    assert "12~20 条" not in prompt_8
    assert "12~20 次" not in prompt_8
    # 实际措辞：D 轨标题写 "若本轮提交 8 条则至少 4 条为 D 轨"
    assert "至少 4 条" in prompt_8 or "4 条" in prompt_8

    prompt_16 = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
        max_tool_calls_per_round=16,
    )
    assert "至少 8 条" in prompt_16 or "8 条" in prompt_16


def test_turnover_threshold_aligned():
    """换手口径与交付门零漂移——**两个开关状态都要验**。

    历史：S4（2026-09-22 分档版）/ 2026-10-04（label↔freq 强制一致），换手硬红线按
    `engine_gate.freq` 分档渲染（daily→0.50 / weekly→0.65）。
    2026-10-26「ML 终局口径」把 `candidate.enforce_turnover_gate` 默认置 False、
    `turnover_gate_limit` 退化为 `inf` ⇒ prompt 里**故意不再出现任何换手门槛数字**
    （幻影硬门会让模型按一条不存在的门自我审查，纯浪费算力）。
    2026-12-09 修缺陷 GT（量纲混装）：指标名从 `avg_rebalance_side_turnover`（每次调仓）
    改回 `avg_daily_side_turnover`（日频），与门槛的分档刻度同源。

    本测试原先只断言「数字在不在」，随 2026-10-26 口径变更静默失效（缺陷 DJ 存量红）。
    改为**按开关分支各自断言**：
    - 默认（门禁用）：不出现 `<= 数字` 形式的换手门；出现「不设门/已禁用」说明；
      且**不得**残留 `avg_rebalance_side_turnover <=` 这个量纲不符的判据写法。
    - 显式启用（`enforce_turnover_gate=True`，daily/weekly 两档）：渲染分档数字，
      与 `DeliveryCriteria.turnover_gate_limit` 同源。
    """
    spec = default_research_spec("technical")
    assert spec["delivery_policy"]["production"]["engine_gate"]["freq"] == "daily"
    prompt = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
    )
    # 默认口径：换手门禁用 ⇒ 不给数字
    assert "avg_daily_side_turnover <= 0.5" not in prompt
    assert "avg_rebalance_side_turnover <= 0.5" not in prompt
    assert "单因子换手门已禁用" in prompt or "不设门" in prompt
    # behavior_rules 的诊断预警线（固定 0.4，不随 freq 分档、与换手门开关无关）。
    # 禁用分支的措辞是「`0.4` **仍**为 diagnostics 诊断预警线」，故按「数值 + 语义」
    # 分别断言，不锁死连接词（锁措辞正是本测试上一版静默失效的原因）。
    assert "0.4" in prompt
    assert "diagnostics 诊断预警线" in prompt

    # 显式启用换手门：daily → 0.50、weekly → 0.65（分档，与交付门同源）
    enabled = copy.deepcopy(spec)
    enabled["delivery_policy"]["candidate"]["enforce_turnover_gate"] = True
    prompt_daily = build_system_prompt(
        include_operator_catalog=False,
        research_spec=enabled,
        asset_type="stock",
    )
    assert "avg_daily_side_turnover <= 0.5" in prompt_daily
    # 量纲守卫：判据不得写成每次调仓口径（缺陷 GT）
    assert "avg_rebalance_side_turnover <= 0.5" not in prompt_daily
    # 断在括号前的多余顿号（2026-12-05 修）：禁用/启用两条路径都不得出现
    assert "、）" not in prompt_daily

    enabled_weekly = copy.deepcopy(enabled)
    enabled_weekly["delivery_policy"]["production"]["engine_gate"]["freq"] = "weekly"
    prompt_weekly = build_system_prompt(
        include_operator_catalog=False,
        research_spec=enabled_weekly,
        asset_type="stock",
    )
    assert "avg_daily_side_turnover <= 0.65" in prompt_weekly
    assert "avg_rebalance_side_turnover <= 0.65" not in prompt_weekly
    assert "、）" not in prompt_weekly
    assert "、）" not in prompt


def test_orthogonality_tiers_clarified():
    """S3: 正交性三级阶梯说明清晰分层（0.70 / 0.50 / 0.40）。"""
    spec = default_research_spec("technical")
    prompt = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
    )
    assert "三级截面相关性阶梯" in prompt
    # 0.70 = DSL 防爆线（硬编码）；0.5/0.4 = 动态渲染 str(0.5)/str(0.4)
    assert "0.70" in prompt
    assert "0.5" in prompt
    assert "0.4" in prompt


def test_negative_ic_delivery_reversal():
    """S7: 负 IC 明确说明交付前必须顶层包裹 NEG() 翻转转正。"""
    spec = default_research_spec("technical")
    prompt = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
    )
    assert "必须在表达式顶层包裹 `NEG()`" in prompt or "必须顶层套 `NEG()`" in prompt


def test_behavior_rules_decoupled_from_layer_numbers():
    """S8: behavior_rules 解耦第一层、第二层等跨模块章节序号引用。"""
    spec = default_research_spec("technical")
    prompt = build_system_prompt(
        include_operator_catalog=False,
        research_spec=spec,
        asset_type="stock",
    )
    assert "标准见第一层" not in prompt
    assert "第二层轨道 D 的硬约束" not in prompt
