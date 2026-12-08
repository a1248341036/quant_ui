"""submit 回执的终局裁决（verdict / stage）唯一真源。

## 为什么需要这个模块（缺陷 MM，2026-12-11）

同一件事实——「这次提交最后落在哪一档」——在仓库里曾有三套实现，且**没有一套把它写进回执**：

1. `delivery/submit.py` 的 `FactorSubmitService.submit` 用 `promotion_status` /
   `skipped_reason` / `ok` / `stored` / `candidate_stored` 五个字段**隐式**表达终局，
   从不写 `verdict`；
2. `memory/schema.py` 的 `SchemaMixin._classify`（入库路径）自己从 payload 反推 verdict；
3. `memory/diagnostics.py` 的 `_rebuild_conclusion`（重建路径）是第 2 套的**逐行副本**。

反推规则把「有 `error` 文本」一律记成 `eval_error`（"评估未产出"），而 `submit` 的
**每一条确定性拒收**都会同时写 `error` 与 `skipped_reason`（stage_one_failed /
blind_test_failed / offline_orthogonality_failed / stage_two_failed / engine_gate_failed /
production_ingest_failed）。实测（`logs/factor_mining/ui/**/tool_results_*.json.gz`，
461 个文件里的 193 条 submit dict 回执）：

- **178/193（92.2%）** 的确定性拒收被记成 `eval_error` + `failure_code=eval_failed`
  （stage_one 70 / blind_test 59 / orthogonality 49）；
- `_failure_code` 的 submit 分支（能给出 `stage_one_failed` / `stage_two_failed`）在这
  178 条上**一次都没执行**——被 `verdict == "eval_error"` 的短路先吃掉；
- 连带后果：`advisory` 的死路提醒只查 `verdict IN ('rejected','revise_required','weak')`
  ⇒ 同一个机制同构重复提交 3 次也不会提示「已累计 N 次未通过」；`VERDICT_WEIGHT`
  里 `eval_error` 是 **−0.2**、`rejected` 是 **−1.0** ⇒ 负证据强度被压 5 倍。

所以裁决只有一处写、一处读：`submit.py` 的**所有**退出路径都过
`finalize_submit_payload()`，把 `verdict` + `verdict_stage` 落进回执；记忆层、run 指标、
前端一律读这两个字段，不再从 `error` 文本猜。

## 三态纪律（与 218/221/222/243 同一套）

- `stored` → `production_approved`
- `candidate_stored` → `candidate_approved`（入库事实优先于 gate 错误文本，见 schema 注释）
- 有确定性阶段判定（`skipped_reason` 前缀或 `promotion_status`）→ `rejected` + 阶段
- `review_status == revise` → `revise_required`
- 只有技术性 `error`/`error_type`、无阶段判定 → `eval_error`（真·没算出来）
- 什么都没有 → `None`（"没测过"，不是"测了 0 分"；读者不得渲染成通过或拒收）
"""

from __future__ import annotations

from typing import Any

# ── verdict 词表：与 memory/constants.py 的 verdict 词表逐字对齐 ──
# 不 import 那边：`alphaagent.factor.mining.memory.__init__` 会拉进 .store（重依赖），
# 而 submit 处于热路径上。词表一致性由 tests/test_submit_verdict.py 对撞保证。
SUBMIT_VERDICT_PRODUCTION = "production_approved"
SUBMIT_VERDICT_CANDIDATE = "candidate_approved"
SUBMIT_VERDICT_REVISE = "revise_required"
SUBMIT_VERDICT_REJECTED = "rejected"
SUBMIT_VERDICT_EVAL_ERROR = "eval_error"

SUBMIT_VERDICTS = frozenset(
    {
        SUBMIT_VERDICT_PRODUCTION,
        SUBMIT_VERDICT_CANDIDATE,
        SUBMIT_VERDICT_REVISE,
        SUBMIT_VERDICT_REJECTED,
        SUBMIT_VERDICT_EVAL_ERROR,
    }
)
# 回执里出现这两个词 = 进过库，记忆层按正向证据记账
SUBMIT_ADMITTED_VERDICTS = frozenset({SUBMIT_VERDICT_PRODUCTION, SUBMIT_VERDICT_CANDIDATE})

# ── 阶段词表：与 submit.py 的 skipped_reason 前缀 / promotion_status 一一对应 ──
SUBMIT_STAGE_STAGE_ONE = "stage_one"
SUBMIT_STAGE_BLIND_TEST = "blind_test"
SUBMIT_STAGE_ORTHOGONALITY = "orthogonality"
SUBMIT_STAGE_REVIEW = "review"
SUBMIT_STAGE_STAGE_TWO = "stage_two"
SUBMIT_STAGE_ENGINE_GATE = "engine_gate"
SUBMIT_STAGE_INGEST = "ingest"

SUBMIT_STAGE_LABELS = {
    SUBMIT_STAGE_STAGE_ONE: "初筛未过",
    SUBMIT_STAGE_BLIND_TEST: "盲测未过",
    SUBMIT_STAGE_ORTHOGONALITY: "正交超标",
    SUBMIT_STAGE_REVIEW: "评审拒收",
    SUBMIT_STAGE_STAGE_TWO: "精筛未过",
    SUBMIT_STAGE_ENGINE_GATE: "回测未过",
    SUBMIT_STAGE_INGEST: "入库失败",
}
SUBMIT_STAGES = frozenset(SUBMIT_STAGE_LABELS)

# `skipped_reason` 的前缀（冒号前）→ 阶段
_SKIP_PREFIX_STAGE = {
    "stage_one_failed": SUBMIT_STAGE_STAGE_ONE,
    "blind_test_failed": SUBMIT_STAGE_BLIND_TEST,
    "offline_orthogonality_failed": SUBMIT_STAGE_ORTHOGONALITY,
    "factor_review": SUBMIT_STAGE_REVIEW,
    "stage_two_failed": SUBMIT_STAGE_STAGE_TWO,
    "engine_gate_failed": SUBMIT_STAGE_ENGINE_GATE,
    "production_ingest_failed": SUBMIT_STAGE_INGEST,
}
# `promotion_status` 字面量 → 阶段（stage_one/blind_test 不写 promotion_status，
# 它们的 promotion_status 是 "not_stored"，阶段只能从 skipped_reason 取）
_PROMOTION_STAGE = {
    "offline_orthogonality_blocked": SUBMIT_STAGE_ORTHOGONALITY,
    "review_rejected": SUBMIT_STAGE_REVIEW,
    "stage_two_failed": SUBMIT_STAGE_STAGE_TWO,
    "engine_gate_failed": SUBMIT_STAGE_ENGINE_GATE,
    "production_ingest_failed": SUBMIT_STAGE_INGEST,
}
_PROMOTED_STATUSES = frozenset({"promoted"})


def submit_stage_of(payload: dict[str, Any] | None) -> str | None:
    """从回执里取**确定性阶段判定**；没有实质判定返回 None。

    先看 `skipped_reason` 前缀（带具体失败项，最细），再退回 `promotion_status`。
    `error_type` 单独出现不算阶段——那是工具层异常，不是评测档位。
    """
    if not isinstance(payload, dict):
        return None
    stage = str(payload.get("verdict_stage") or "").strip()
    if stage in SUBMIT_STAGES:
        return stage
    skipped = str(payload.get("skipped_reason") or "").strip()
    if skipped:
        prefix = skipped.split(":", 1)[0].strip()
        if prefix in _SKIP_PREFIX_STAGE:
            return _SKIP_PREFIX_STAGE[prefix]
    status = str(payload.get("promotion_status") or "").strip()
    return _PROMOTION_STAGE.get(status)


def derive_submit_verdict(payload: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """(verdict, stage)。写侧与读侧唯一真源；`(None, None)` = 三态里的"没测过"。"""
    if not isinstance(payload, dict) or not payload:
        return None, None
    explicit = str(payload.get("verdict") or "").strip()
    stage = submit_stage_of(payload)
    if explicit in SUBMIT_VERDICTS:
        return explicit, stage

    # 入库事实优先：进了正式库/候选池就是正向证据，gate 的 error 文本不得掩盖
    if payload.get("stored") or str(payload.get("promotion_status") or "") in _PROMOTED_STATUSES:
        return SUBMIT_VERDICT_PRODUCTION, None
    if payload.get("candidate_stored"):
        return SUBMIT_VERDICT_CANDIDATE, stage

    review_status = str(payload.get("review_status") or "").strip().lower()
    if not review_status:
        # 旧回执没有 review_status：审阅意见嵌在 review / factor_review 里
        review = payload.get("factor_review")
        if not isinstance(review, dict):
            review = payload.get("review")
        if isinstance(review, dict):
            review_status = str(review.get("verdict") or "").strip().lower()
    if review_status.startswith("reject"):
        return SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_REVIEW
    if review_status.startswith("revise"):
        return SUBMIT_VERDICT_REVISE, stage

    if stage is not None:
        # 有确定性档位判定 = 这次评测跑完了、结论是不通过（不是"没算出来"）
        return SUBMIT_VERDICT_REJECTED, stage

    if payload.get("error") or payload.get("error_type"):
        return SUBMIT_VERDICT_EVAL_ERROR, None
    return None, None


def finalize_submit_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """给回执补上 `verdict` / `verdict_stage`（幂等）。

    **所有** submit 退出路径都必须过这里：包括成功路径与工具层参数错误路径。
    """
    if not isinstance(payload, dict):
        return payload if payload is not None else {}
    verdict, stage = derive_submit_verdict(payload)
    payload["verdict"] = verdict
    payload["verdict_stage"] = stage
    return payload


def verdict_label(payload: dict[str, Any] | None) -> str:
    """人读标签（前端 chip / 日志用）：终局 + 阶段，缺信息就说缺信息。"""
    verdict, stage = derive_submit_verdict(payload)
    if verdict in SUBMIT_ADMITTED_VERDICTS:
        return "正式晋升" if verdict == SUBMIT_VERDICT_PRODUCTION else "入候选池"
    if verdict is None:
        return "未出结论"
    base = {
        SUBMIT_VERDICT_REVISE: "需改造",
        SUBMIT_VERDICT_REJECTED: "未通过",
        SUBMIT_VERDICT_EVAL_ERROR: "评估未产出",
    }.get(verdict, verdict)
    if stage in SUBMIT_STAGE_LABELS:
        return f"{base}（{SUBMIT_STAGE_LABELS[stage]}）"
    return base


__all__ = [
    "SUBMIT_ADMITTED_VERDICTS",
    "SUBMIT_STAGES",
    "SUBMIT_STAGE_BLIND_TEST",
    "SUBMIT_STAGE_ENGINE_GATE",
    "SUBMIT_STAGE_INGEST",
    "SUBMIT_STAGE_LABELS",
    "SUBMIT_STAGE_ORTHOGONALITY",
    "SUBMIT_STAGE_REVIEW",
    "SUBMIT_STAGE_STAGE_ONE",
    "SUBMIT_STAGE_STAGE_TWO",
    "SUBMIT_VERDICTS",
    "SUBMIT_VERDICT_CANDIDATE",
    "SUBMIT_VERDICT_EVAL_ERROR",
    "SUBMIT_VERDICT_PRODUCTION",
    "SUBMIT_VERDICT_REJECTED",
    "SUBMIT_VERDICT_REVISE",
    "derive_submit_verdict",
    "finalize_submit_payload",
    "submit_stage_of",
    "verdict_label",
]
