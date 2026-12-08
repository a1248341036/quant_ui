"""缺陷 MM（docs §70.223）：submit 终局裁决的唯一真源 + 全链路透传回归。

修前的读数是硬的：`logs/factor_mining/ui/**/tool_results_*.json.gz` 里 461 个文件中
193 条 submit dict 回执，**178 条（92.2%）确定性拒收被记成 `eval_error`**
（stage_one 70 / blind_test 59 / 正交 49），`failure_code` 一律 `eval_failed`，
`_failure_code` 的 submit 阶段分支一次没执行；记忆层里 `rejected` 只有 86 条。

本文件锁四件事：
1. 裁决规则本身（每个退出形状 → verdict/stage，含三态：`None` 不是 `rejected`）；
2. **写入侧出口**：`FactorSubmitService.submit` 的每条退出路径都带 `verdict`；
3. 读侧三条消费面（记忆层 `_classify` / 重建 `_rebuild_conclusion` / `failure_code`）
   对同一输入给同一答案，且 `_rebuild_conclusion` 不再是副本；
4. 回执 → run 指标 → 前端标签两端的词表逐字对齐（跨语言，直接读 .js 字面量）。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

_NOW = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)

from alphaagent.factor.mining import submit_verdict as sv
from alphaagent.factor.mining.agent.loop import submit_record
from alphaagent.factor.mining.delivery.submit import FactorSubmitService
from alphaagent.factor.mining.memory import constants as mem_const
from alphaagent.factor.mining.memory.diagnostics import (
    _SUBMIT_STAGE_FAILURE_CODE,
    _failure_code,
    _rebuild_conclusion,
)
from alphaagent.factor.mining.memory.schema import SchemaMixin
from alphaagent.factor.mining.run_metrics import new_live_state, observe_event

# ── 真实回执形状（照 submit.py 各退出点逐字构造）──

STAGE_ONE_FAIL = {
    "ok": False,
    "stored": False,
    "candidate_stored": False,
    "error": "stage_one_failed:min_abs_ic=0.011<0.020",
    "error_type": "StageOneDeliveryCheckError",
    "skipped_reason": "stage_one_failed:min_abs_ic=0.011<0.020",
    "promotion_status": "not_stored",
}
BLIND_TEST_FAIL = {
    "ok": False,
    "stored": False,
    "candidate_stored": False,
    "error": "blind_test_failed:ic=-0.004",
    "error_type": "BlindTestError",
    "skipped_reason": "blind_test_failed:ic=-0.004",
    "promotion_status": "not_stored",
}
ORTHO_BLOCKED = {
    "ok": False,
    "stored": False,
    "candidate_stored": False,
    "error": "offline_orthogonality_failed:max_abs_corr=0.62>0.50",
    "error_type": "OfflineOrthogonalityError",
    "skipped_reason": "offline_orthogonality_failed:max_abs_corr=0.62>0.50",
    "promotion_status": "offline_orthogonality_blocked",
}
REVIEW_REJECT = {
    "ok": False,
    "stored": False,
    "candidate_stored": False,
    "review_verdict": "reject",
    "review_status": "reject",
    "review_stage": "agentscope_factor_reviewer",
    "error": "factor_review:reject",
    "error_type": "FactorReviewRejected",
    "skipped_reason": "factor_review:reject",
    "promotion_status": "review_rejected",
}
CANDIDATE_STORED_THEN_STAGE_TWO_FAIL = {
    "ok": False,
    "stored": False,
    "candidate_stored": True,
    "candidate_storage": "registry_only",
    "error": "stage_two_failed",
    "error_type": "StageTwoDeliveryCheckError",
    "skipped_reason": "stage_two_failed",
    "promotion_status": "stage_two_failed",
}
ENGINE_GATE_FAIL = {
    "ok": False,
    "stored": False,
    "candidate_stored": True,
    "error": "engine_gate_failed",
    "skipped_reason": "engine_gate_failed",
    "promotion_status": "engine_gate_failed",
}
INGEST_FAIL = {
    "ok": False,
    "stored": False,
    "candidate_stored": True,
    "error": "production_ingest_failed",
    "skipped_reason": "production_ingest_failed",
    "promotion_status": "production_ingest_failed",
}
SUCCESS = {
    "ok": True,
    "stored": True,
    "candidate_stored": True,
    "promotion_status": "promoted",
    "skipped_reason": None,
    "error": None,
}
# 工具层参数错：没有阶段判定 ⇒ 这才是真的「评估未产出」
ARG_ERROR = {"ok": False, "stored": False, "error": "multi_line_expr_required_non_empty_string",
             "error_type": "ToolArgumentsError"}

ALL_SHAPES = [
    ("stage_one", STAGE_ONE_FAIL, ("rejected", "stage_one")),
    ("blind_test", BLIND_TEST_FAIL, ("rejected", "blind_test")),
    ("orthogonality", ORTHO_BLOCKED, ("rejected", "orthogonality")),
    ("review", REVIEW_REJECT, ("rejected", "review")),
    ("stage_two", CANDIDATE_STORED_THEN_STAGE_TWO_FAIL, ("candidate_approved", "stage_two")),
    ("engine_gate", ENGINE_GATE_FAIL, ("candidate_approved", "engine_gate")),
    ("ingest", INGEST_FAIL, ("candidate_approved", "ingest")),
    ("success", SUCCESS, ("production_approved", None)),
    ("arg_error", ARG_ERROR, ("eval_error", None)),
]


# ── 1. 规则 ──

@pytest.mark.parametrize("label,payload,expected", ALL_SHAPES)
def test_derive_matches_exit_shape(label, payload, expected):
    assert sv.derive_submit_verdict(payload) == expected, label


def test_three_state_not_measured_is_none():
    """没有回执 / 空 dict ⇒ (None, None)，既不是通过也不是拒收（纪律 218）。"""
    assert sv.derive_submit_verdict(None) == (None, None)
    assert sv.derive_submit_verdict({}) == (None, None)
    # 只有 ok=True 而没有任何入库事实：还没出结论
    assert sv.derive_submit_verdict({"ok": True}) == (None, None)


def test_finalize_is_idempotent_and_keeps_unknown_keys():
    once = sv.finalize_submit_payload(dict(STAGE_ONE_FAIL))
    twice = sv.finalize_submit_payload(once)
    assert once["verdict"] == "rejected" and once["verdict_stage"] == "stage_one"
    assert twice["verdict"] == once["verdict"] and twice["verdict_stage"] == once["verdict_stage"]
    assert twice["error"] == once["error"]  # 原字段一个不丢


def test_explicit_verdict_wins_over_text_rules():
    """回执已带 verdict 时以它为准（写侧唯一定义，读侧不许二次推断）。"""
    payload = dict(STAGE_ONE_FAIL, verdict="eval_error")
    assert sv.derive_submit_verdict(payload)[0] == "eval_error"


def test_legacy_promotion_status_only_shape():
    """旧回执没有 skipped_reason，只有 promotion_status —— 阶段仍要认出来。"""
    got = sv.derive_submit_verdict(
        {"candidate_stored": True, "promotion_status": "offline_orthogonality_blocked"}
    )
    assert got == ("candidate_approved", "orthogonality")


def test_verdict_label_is_readable():
    assert sv.verdict_label(STAGE_ONE_FAIL) == "未通过（初筛未过）"
    assert sv.verdict_label(SUCCESS) == "正式晋升"
    assert sv.verdict_label({}) == "未出结论"


def test_stage_vocabulary_is_closed():
    """阶段与失败码两张表必须覆盖同一批阶段，加一个漏一个 = 读侧静默回落。"""
    assert set(sv.SUBMIT_STAGES) == set(_SUBMIT_STAGE_FAILURE_CODE)
    assert set(sv._SKIP_PREFIX_STAGE.values()) <= set(sv.SUBMIT_STAGES)
    for stage in sv.SUBMIT_STAGES:
        assert stage in sv.SUBMIT_STAGE_LABELS


def test_submit_verdicts_speak_memory_vocabulary():
    """裁决词必须就是记忆层词表里的字面量（两处各写一遍是刻意的：避免重依赖）。"""
    known = set(mem_const.POSITIVE_VERDICTS) | set(mem_const.NEGATIVE_VERDICTS) | {
        "validated",
        "revise_required",
        "weak",
        "eval_error",
        "rejected",
    }
    assert sv.SUBMIT_VERDICTS <= known, sv.SUBMIT_VERDICTS - known


# ── 2. 写入侧 ──

def test_submit_service_every_exit_carries_verdict():
    """公开出口 `submit` 必须给回执补 verdict——否则读侧又回到从文本猜。

    这里用 `__new__` 绕开重初始化：参数校验在 `_submit_impl` 最前面，不会碰 self 状态。
    """
    svc = FactorSubmitService.__new__(FactorSubmitService)
    out = svc.submit("sid", multi_line_expr="   ", factor_name="x", comment="y")
    assert out["error_type"] == "ToolArgumentsError"
    assert out["verdict"] == "eval_error" and out["verdict_stage"] is None
    out2 = svc.submit("sid", multi_line_expr="close", factor_name="x", comment="")
    assert out2["verdict"] == "eval_error"


def test_submit_record_passes_verdict_through():
    rec = submit_record(turn=3, arguments_raw={"multi_line_expr": "close", "factor_name": "f"}, result=STAGE_ONE_FAIL)
    assert rec["verdict"] == "rejected" and rec["verdict_stage"] == "stage_one"
    assert rec["promotion_status"] == "not_stored"
    assert rec["skipped_reason"] == STAGE_ONE_FAIL["skipped_reason"]


def test_run_metrics_last_submit_reads_verdict():
    state = new_live_state(_NOW)
    observe_event(state, "tool_results", {
        "results": [
            {"name": "submit_factor", "result": STAGE_ONE_FAIL, "elapsed_seconds": 1.0},
            {"name": "submit_factor", "result": BLIND_TEST_FAIL, "elapsed_seconds": 1.0},
        ]
    })
    last = state["last_submit"]
    assert last["verdict"] == "rejected" and last["verdict_stage"] == "blind_test"
    assert state["n_submit"] == 2


# ── 3. 读侧三条消费面 ──

@pytest.mark.parametrize("label,payload,expected", ALL_SHAPES)
def test_memory_classify_uses_verdict_not_error_text(label, payload, expected):
    verdict, conclusion = SchemaMixin._classify("submit_factor", payload, {}, str(payload.get("error") or ""))
    assert verdict == expected[0], f"{label}: {conclusion}"
    if expected[0] in {"rejected", "candidate_approved", "production_approved"}:
        assert "评估未产出" not in conclusion, f"{label} 仍被记成评估未产出：{conclusion}"


def test_rejected_conclusion_names_the_stage():
    """结论文本必须说清卡在哪一档，否则负证据无法被用于改进。"""
    _, c1 = SchemaMixin._classify("submit_factor", STAGE_ONE_FAIL, {}, STAGE_ONE_FAIL["error"])
    _, c2 = SchemaMixin._classify("submit_factor", BLIND_TEST_FAIL, {}, BLIND_TEST_FAIL["error"])
    _, c3 = SchemaMixin._classify("submit_factor", ORTHO_BLOCKED, {}, ORTHO_BLOCKED["error"])
    assert "初筛" in c1 and "盲测" in c2 and "正交" in c3


def test_wrapper_failure_still_eval_error():
    verdict, conclusion = SchemaMixin._classify("submit_factor", ARG_ERROR, {}, ARG_ERROR["error"])
    assert verdict == "eval_error" and "评估未产出" in conclusion


@pytest.mark.parametrize("label,payload,expected", ALL_SHAPES)
def test_rebuild_conclusion_is_the_same_function(label, payload, expected):
    """重建路径不再有第二份实现（缺陷 MM 的一半成因）。"""
    err = str(payload.get("error") or "")
    assert _rebuild_conclusion("submit_factor", payload, {}, err) == SchemaMixin._classify(
        "submit_factor", payload, {}, err
    ), label


@pytest.mark.parametrize("label,payload,expected", ALL_SHAPES)
def test_failure_code_reads_stage_before_eval_error_short_circuit(label, payload, expected):
    err = str(payload.get("error") or "")
    verdict, _ = SchemaMixin._classify("submit_factor", payload, {}, err)
    code = _failure_code("submit_factor", payload, err, verdict)
    want = {
        "stage_one": "stage_one_failed",
        "blind_test": "blind_test_failed",
        "orthogonality": "correlation_duplicate",
        "review": "review_rejected",
        "stage_two": "stage_two_failed",
        "engine_gate": "backtest_failed",
        "ingest": "ingest_failed",
    }.get(expected[1])
    if want is not None:
        assert code == want, f"{label}: {code}"
    elif expected[0] == "production_approved" or expected[0] == "candidate_approved":
        assert code is None, f"{label}: {code}"
    else:
        assert code == "eval_failed", f"{label}: {code}"


# ── 4. 前端词表跨语言对齐 ──

def _static_root() -> Path:
    return Path(__file__).resolve().parents[1] / "static" / "src"


def test_frontend_stage_labels_match_backend():
    js = (_static_root() / "utils" / "alphaagent.js")
    if not js.exists():  # pragma: no cover — 纯后端环境
        pytest.skip("static/src 不存在")
    text = js.read_text(encoding="utf-8")
    for stage, label in sv.SUBMIT_STAGE_LABELS.items():
        assert f"{stage}: '{label}'" in text, f"前端缺阶段标签 {stage}→{label}"


def test_frontend_verdict_words_present():
    vue = (_static_root() / "components" / "alphaagent" / "AgentThread.vue")
    if not vue.exists():  # pragma: no cover
        pytest.skip("static/src 不存在")
    text = vue.read_text(encoding="utf-8")
    for word in ("production_approved", "candidate_approved", "revise_required", "eval_error", "verdict_stage"):
        assert word in text, word
