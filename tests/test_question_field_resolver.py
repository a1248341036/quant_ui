# -*- coding: utf-8 -*-
"""缺陷 GW：题面「建议基础字段」的双形态归一与字段门两向守卫。

病根：题库有两个生产者（内置 ``suggested_fields`` / 研报抽取 ``primary.spec_requirements.fields``），
消费侧各自直接读顶层那一处 ⇒ 研报题的字段全部读空 ⇒ `_question_fields_eligible` 的
``known==0 → True`` 把字段门变成**无条件放行**（196/196 空转），复现题面也从不渲染建议字段。

本文件守两头：
- 形态侧：三种落库形态都必须解析出来（含字符串形态、``$`` 前缀、去重保序）；
- 判定侧：**解析到字段之后闸门必须真的能拦**（否则「参数有值 ≠ 生效」，纪律 63）。
"""
from __future__ import annotations

from alphaagent.factor.mining.agent.question_queue import (
    _question_fields_eligible,
    classify_question_fields,
    question_suggested_fields,
)

AVAIL = {
    "close", "volume", "amount", "turnover_rate",
    "funda_ocf", "funda_net_profit",
    "rc_eps_y", "rc_pe_ttm",
}


def test_resolves_top_level_builtin_form() -> None:
    q = {"suggested_fields": ["close", "volume", "$turnover_rate"]}
    assert question_suggested_fields(q) == ["close", "volume", "turnover_rate"]


def test_resolves_report_extraction_form() -> None:
    """研报抽取题库的实际形态（primary.spec_requirements.fields，带 ``$`` 前缀）。"""
    q = {"primary": {"spec_requirements": {"fields": ["$dv_ttm", "$close"]}}}
    assert question_suggested_fields(q) == ["dv_ttm", "close"]


def test_resolves_flat_spec_requirements_and_primary_fields() -> None:
    assert question_suggested_fields({"spec_requirements": {"fields": ["$funda_ocf"]}}) == ["funda_ocf"]
    assert question_suggested_fields({"primary": {"fields": ["$close"]}}) == ["close"]


def test_top_level_wins_over_nested() -> None:
    q = {"suggested_fields": ["close"], "primary": {"spec_requirements": {"fields": ["$volume"]}}}
    assert question_suggested_fields(q) == ["close"]


def test_string_form_is_not_split_into_characters() -> None:
    """LLM 抽取侧给字符串时按整体处理（按字符迭代会让命中集恒空，纪律 84）。"""
    assert question_suggested_fields({"suggested_fields": "CS_GROUP_RANK"}) == ["CS_GROUP_RANK"]


def test_missing_and_garbage_forms() -> None:
    assert question_suggested_fields(None) == []
    assert question_suggested_fields({}) == []
    assert question_suggested_fields({"primary": "not a dict"}) == []
    assert question_suggested_fields({"primary": {"spec_requirements": {"fields": []}}}) == []
    assert question_suggested_fields({"suggested_fields": ["  ", "$"]}) == []


def test_dedup_keeps_order() -> None:
    q = {"suggested_fields": ["$close", "close", "volume", "$close"]}
    assert question_suggested_fields(q) == ["close", "volume"]


def test_report_form_fields_reach_the_gate() -> None:
    """回归本体：研报形态的字段必须进入判定，而不是被当成「题面没有字段」。"""
    q = {"primary": {"spec_requirements": {"fields": ["$funda_ocf", "$close"]}}}
    hits, missing, unknown = classify_question_fields(q, AVAIL)
    assert set(hits) == {"funda_ocf", "close"}
    assert (missing, unknown) == ([], [])


def test_gate_rejects_when_no_field_is_loaded() -> None:
    """两向守卫：字段解析到了，闸门就必须能拦（否则仍是空转）。"""
    q = {"primary": {"spec_requirements": {"fields": ["$mgn_balance", "$industry_sw_l1"]}}}
    hits, missing, _unknown = classify_question_fields(q, AVAIL)
    assert hits == [] and set(missing) == {"mgn_balance", "industry_sw_l1"}
    assert _question_fields_eligible(hits, missing, 0.5) is False


def test_gate_accepts_when_ratio_met() -> None:
    q = {"primary": {"spec_requirements": {"fields": ["$close", "$mgn_balance"]}}}
    hits, missing, _unknown = classify_question_fields(q, AVAIL)
    assert hits == ["close"] and missing == ["mgn_balance"]
    assert _question_fields_eligible(hits, missing, 0.5) is True   # 1/2 ≥ 0.5
    assert _question_fields_eligible(hits, missing, 0.8) is False  # 1/2 < 0.8


def test_unregistered_column_family_is_confirmed_by_generic_prefix() -> None:
    """手挑族清单漏掉的族（`rc_` 未登记在 `_COLUMN_FAMILY_PREFIXES`）也要能判可用。"""
    q = {"primary": {"spec_requirements": {"fields": ["$rc_eps_y_ttm"]}}}
    hits, missing, unknown = classify_question_fields(q, AVAIL)
    assert hits == ["rc_eps_y_ttm"] and (missing, unknown) == ([], [])


def test_prose_token_with_unknown_family_is_not_judged_missing() -> None:
    """散文词首段不是真实族 → 「无法判定」，不能判缺（否则词表不足会误杀好题）。"""
    q = {"suggested_fields": ["momentum_20d"]}
    _hits, missing, unknown = classify_question_fields(q, AVAIL)
    assert missing == [] and unknown == ["momentum_20d"]


def test_no_available_columns_means_no_judgement() -> None:
    """未提供可用列信息时不做任何判定（空即不判定，与 missing_fields 契约一致）。"""
    q = {"primary": {"spec_requirements": {"fields": ["$mgn_balance"]}}}
    assert classify_question_fields(q, None) == ([], [], [])
