"""评估期裁决的「裁决者」维度（缺陷 MD / §70.214）。

同一个 verdict 词由三个裁决者共用：
  ① `research_spec_metric_precheck` —— 纯规则，只会输出 revise，从不调 LLM；
  ② `agentscope_factor_reviewer`(_repaired) —— 模型裁决，唯一能输出 approve 的一档；
  ③ `reviewer_parse_guard` —— 模型没给出可解析判定时的兜底，只会输出 reject。
读侧若把它们合成一个否决率，规则的表态会被读成 reviewer 的通过率（5/896 vs 5/347）。
"""
from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
from alphaagent.factor.mining.run_metrics import (
    REVIEW_DECIDER_LLM,
    REVIEW_DECIDER_PARSE_GUARD,
    REVIEW_DECIDER_RULE,
    REVIEW_DECIDER_UNKNOWN,
    normalize_review_decider,
    reviewer_activity,
)


def _ev(source: str | None, verdict: str, novelty: str = "medium", **kw) -> dict:
    e = {"event": "factor_review", "turn": 0, "factor_name": "f",
         "verdict": verdict, "novelty": novelty}
    if source is not None:
        e["source"] = source
    e.update(kw)
    return e


# ── 1. 归一化 ────────────────────────────────────────────────────────

def test_normalize_review_decider_known_sources():
    assert normalize_review_decider("research_spec_metric_precheck") == REVIEW_DECIDER_RULE
    assert normalize_review_decider("agentscope_factor_reviewer") == REVIEW_DECIDER_LLM
    # 正则捞回来的判定仍来自模型文本 ⇒ 同属模型档
    assert normalize_review_decider("agentscope_factor_reviewer_repaired") == REVIEW_DECIDER_LLM
    assert normalize_review_decider("reviewer_parse_guard") == REVIEW_DECIDER_PARSE_GUARD


def test_normalize_review_decider_unknown_is_not_guessed():
    """缺 source / 空串 / 没见过的字符串一律 unknown——不按日期或 verdict 猜档位。"""
    for v in (None, "", "   ", "some_future_reviewer", 123):
        assert normalize_review_decider(v) == REVIEW_DECIDER_UNKNOWN


# ── 2. 分档与它的读法 ────────────────────────────────────────────────

def test_reviewer_activity_splits_three_deciders():
    events = [
        _ev("research_spec_metric_precheck", "revise"),
        _ev("research_spec_metric_precheck", "revise"),
        _ev("agentscope_factor_reviewer", "revise"),
        _ev("agentscope_factor_reviewer", "reject", novelty="low"),
        _ev("agentscope_factor_reviewer", "approve", novelty="high"),
        _ev("reviewer_parse_guard", "reject", novelty="low"),
    ]
    act = reviewer_activity(events)
    assert act["total"] == 6
    assert act["deciders"] == {
        REVIEW_DECIDER_RULE: 2, REVIEW_DECIDER_LLM: 3, REVIEW_DECIDER_PARSE_GUARD: 1}
    assert act["by_decider"][REVIEW_DECIDER_RULE] == {"revise": 2}
    assert act["by_decider"][REVIEW_DECIDER_LLM] == {"revise": 1, "reject": 1, "approve": 1}
    assert act["by_decider"][REVIEW_DECIDER_PARSE_GUARD] == {"reject": 1}


def test_llm_approve_rate_denominator_is_llm_only():
    """approve 率的分母只能是被模型裁决的那些 —— 不是全部 factor_review。"""
    events = [_ev("research_spec_metric_precheck", "revise") for _ in range(5)]
    events.append(_ev("agentscope_factor_reviewer", "approve", novelty="high"))
    act = reviewer_activity(events)
    assert act["llm_approve_n"] == 1
    assert act["llm_approve_rate"] == 1.0            # 1/1，不是 1/6
    assert act["approve_rate_all_deciders"] == round(1 / 6, 4)   # 旧读法留着对账
    assert act["rule_share"] == round(5 / 6, 4)


def test_no_llm_sample_yields_none_and_reason_not_zero():
    """只有规则预检时 approve 率是 None + 原因，绝不印 0（纪律 218）。"""
    act = reviewer_activity([_ev("research_spec_metric_precheck", "revise") for _ in range(3)])
    assert act["llm_reviewer_n"] == 0
    assert act["llm_approve_rate"] is None
    assert act["llm_approve_reason"] == "no_llm_review_sample"
    assert act["rule_share"] == 1.0


def test_llm_zero_approve_is_measured_zero_not_absent():
    """有模型样本但一条 approve 都没有 ⇒ 0.0 是实测值，reason 必须为 None。"""
    act = reviewer_activity([_ev("agentscope_factor_reviewer", "reject", novelty="low")])
    assert act["llm_approve_rate"] == 0.0
    assert act["llm_approve_reason"] is None


def test_parse_guard_is_its_own_bucket_not_a_reviewer_reject():
    act = reviewer_activity([
        _ev("agentscope_factor_reviewer", "reject", novelty="low"),
        _ev("reviewer_parse_guard", "reject", novelty="low"),
    ])
    assert act["parse_guard_n"] == 1
    assert act["by_decider"][REVIEW_DECIDER_LLM] == {"reject": 1}
    # 兜底那条不进模型档，也不进 approve 率分母
    assert act["llm_reviewer_n"] == 1


def test_unknown_decider_counted_separately():
    act = reviewer_activity([_ev(None, "revise"), _ev("agentscope_factor_reviewer", "revise")])
    assert act["decider_unknown_n"] == 1
    assert act["rule_precheck_n"] == 0
    assert sum((act["deciders"] or {}).values()) == act["total"]


def test_empty_events_all_none():
    act = reviewer_activity([])
    assert act["total"] == 0
    assert act["deciders"] == {}
    assert act["rule_share"] is None
    assert act["llm_approve_rate"] is None
    assert act["llm_approve_reason"] == "no_llm_review_sample"


def test_novelty_forced_medium_is_visible_per_decider():
    """规则预检强制 novelty=medium ⇒ 只有分档后才看得出 medium 是被造的。"""
    act = reviewer_activity([
        _ev("research_spec_metric_precheck", "revise", novelty="medium"),
        _ev("research_spec_metric_precheck", "revise", novelty="medium"),
        _ev("agentscope_factor_reviewer", "revise", novelty="low"),
    ])
    assert act["novelty_by_decider"][REVIEW_DECIDER_RULE] == {"medium": 2}
    assert act["novelty_by_decider"][REVIEW_DECIDER_LLM] == {"low": 1}


def test_non_review_events_ignored():
    act = reviewer_activity([
        {"event": "evaluate_factor", "verdict": "approve"},
        {"event": "factor_review", "verdict": "approve", "source": "agentscope_factor_reviewer"},
    ])
    assert act["total"] == 1


# ── 3. 读侧装配（extended_metrics 的 integrity 块与顶层块） ────────────

def test_extended_metrics_wires_reviewer_activity(tmp_path: Path):
    run_dir = tmp_path / "run_md"
    run_dir.mkdir()
    rows = [
        _ev("research_spec_metric_precheck", "revise"),
        _ev("agentscope_factor_reviewer", "approve", novelty="high"),
        _ev("reviewer_parse_guard", "reject", novelty="low"),
    ]
    (run_dir / "run_20261210_000000.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ext = compute_extended_metrics("md", run_dir, base_metrics={})
    ra = ext["reviewer_activity"]
    assert ra["deciders"] == {
        REVIEW_DECIDER_RULE: 1, REVIEW_DECIDER_LLM: 1, REVIEW_DECIDER_PARSE_GUARD: 1}
    integ = ext["integrity"]
    assert integ["reviewer_rule_precheck_n"] == 1
    assert integ["reviewer_llm_decided_n"] == 1
    assert integ["reviewer_llm_approve_n"] == 1
    assert integ["reviewer_llm_approve_rate"] == 1.0
    assert integ["reviewer_parse_guard_n"] == 1
    assert integ["reviewer_activity_total_n"] == 3
    assert integ["reviewer_rule_share"] == round(1 / 3, 4)
    # 缺样本时 integrity 侧同样是 None + 原因，不是 0
    empty_dir = tmp_path / "run_empty"
    empty_dir.mkdir()
    ext2 = compute_extended_metrics("mdempty", empty_dir, base_metrics={})
    assert ext2["integrity"]["reviewer_llm_approve_rate"] is None
    assert ext2["integrity"]["reviewer_llm_approve_reason"] == "no_llm_review_sample"
