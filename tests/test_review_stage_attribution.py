"""缺陷 MC（§70.213）：reviewer 裁决缺阶段归属，reject 桶结构性缺席。

三件事：

1. **阶段可判**：reviewer 在 `validation`（评估期建议，不阻断提交）与 `pre_submit`
   （提交期裁决，随 submit 回执进 registry）被调用，此前 verdict dict 里没有 stage，
   registry 侧 `review_status=revise` 到底是哪一次审查的结论不可判。
2. **reject 不许读成 0%**：`submit.py` 在 `write_candidate_registry` 之前就 return，
   被 reject 的候选不进任何库 ⇒ `reject` 桶恒 0 是**结构性缺席**，必须带原因输出。
3. **提交期裁决分布**：`submit.review` 是提交期裁决的唯一轨迹（`factor_review` 事件里
   绝大多数是 validation 阶段的建议），`verdict=none`（没人审/被缓存短路）与
   `revise` 必须分开计。
"""

from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.infra.registry_io import (
    REVIEW_STAGE_CANONICAL,
    load_mining_registry,
    normalize_review_stage,
    set_candidate_review,
    upsert_mining_registry,
)
from alphaagent.factor.mining.run_metrics import _parse_steps, reviewer_calibration
from alphaagent.factor.types import IngestPolicy


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


# ── 1. 阶段词表与落库 ────────────────────────────────────────────

def test_normalize_review_stage_canonical_and_aliases() -> None:
    assert set(REVIEW_STAGE_CANONICAL) == {"validation", "pre_submit"}
    assert normalize_review_stage("pre_submit") == "pre_submit"
    assert normalize_review_stage("validation") == "validation"
    assert normalize_review_stage("submit") == "pre_submit"
    assert normalize_review_stage("val") == "validation"
    # 未知/缺失不许猜（None ≠ 某个阶段）
    assert normalize_review_stage(None) is None
    assert normalize_review_stage("") is None
    assert normalize_review_stage("mystery") is None


def test_set_candidate_review_records_stage(tmp_path: Path) -> None:
    reg = tmp_path / "mining_candidate_registry.json"
    _write(reg, {"demo": {"name": "demo"}})
    set_candidate_review(
        reg,
        factor_id="demo",
        review={"verdict": "revise", "stage": "pre_submit"},
        promotion_status="candidate",
    )
    entry = load_mining_registry(reg)["demo"]
    assert entry["review_stage"] == "pre_submit"
    assert entry["review_status"] == "revise"


def test_set_candidate_review_omits_stage_when_absent(tmp_path: Path) -> None:
    """没有 stage 就不写键——留空比错标签便宜（纪律 204）。"""
    reg = tmp_path / "mining_candidate_registry.json"
    _write(reg, {"demo": {"name": "demo"}})
    set_candidate_review(
        reg, factor_id="demo", review={"verdict": "revise"}, promotion_status="candidate"
    )
    assert "review_stage" not in load_mining_registry(reg)["demo"]


def test_promotion_carries_review_stage(tmp_path: Path) -> None:
    root = tmp_path / "production_main"
    upsert_mining_registry(
        root / "mining_delivered_registry.json",
        factor_id="demo",
        name="demo",
        expr="CS_ZSCORE($close)",
        expr_dir=root / "expressions",
        repo_root=tmp_path,
        policy=IngestPolicy(),
        metrics={},
        similarity=None,
        source="submit",
        review_status="revise",
        review={"verdict": "revise", "stage": "pre_submit"},
    )
    entry = load_mining_registry(root / "mining_delivered_registry.json")["demo"]
    assert entry["review_stage"] == "pre_submit"
    assert entry["review_status"] == "revise"


# ── 2. `submit.review` 的提交期裁决分布 ──────────────────────────

def test_parse_steps_counts_submit_review_verdicts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "steps.log").write_text(
        "\n".join([
            "2026-12-09 10:00:00 |INFO| turn=1 | submit.start | a | ms=1",
            "2026-12-09 10:00:01 |INFO| turn=1 | submit.review | a | verdict=revise | source=x | ms=1",
            "2026-12-09 10:00:02 |INFO| turn=2 | submit.start | b | ms=1",
            "2026-12-09 10:00:03 |INFO| turn=2 | submit.review | b | verdict=none | ms=1",
            "2026-12-09 10:00:04 |INFO| turn=3 | submit.start | c | ms=1",
            "2026-12-09 10:00:05 |INFO| turn=3 | submit.review | c | verdict=approve | ms=1",
            "2026-12-09 10:00:06 |INFO| turn=4 | submit.start | d | ms=1",
            "2026-12-09 10:00:07 |INFO| turn=4 | submit.review | d | verdict=reject | ms=1",
        ]),
        encoding="utf-8",
    )
    stage, _, _ = _parse_steps(run_dir)
    assert stage["review_revise"] == 1
    assert stage["review_none"] == 1
    assert stage["review_approve"] == 1
    assert stage["review_reject"] == 1
    # 没有 `submit.review` 行的 run：四个键都是 0，不是缺键
    empty = tmp_path / "empty"
    empty.mkdir()
    stage2, _, _ = _parse_steps(empty)
    for key in ("review_approve", "review_revise", "review_reject", "review_none"):
        assert stage2[key] == 0


# ── 3. 校准表：阶段维度与 reject 结构性缺席 ──────────────────────

def _registry_pair(tmp_path: Path, cand: dict, prod: dict) -> tuple[Path, Path]:
    c = tmp_path / "cand.json"
    p = tmp_path / "prod.json"
    _write(c, cand)
    _write(p, prod)
    return c, p


def test_calibration_reports_stage_dimension(tmp_path: Path) -> None:
    cand, prod = _registry_pair(
        tmp_path,
        {
            "a": {"review_status": "revise", "review_stage": "pre_submit",
                  "promotion_status": "stage_two_failed"},
            "b": {"review_status": "revise", "review_stage": "validation",
                  "promotion_status": "candidate"},
        },
        {"c": {"review_status": "approve", "review_stage": "pre_submit"}},
    )
    out = reviewer_calibration(cand, prod)
    cal = out["calibration"]
    assert cal["stage_pre_submit_n"] == 2
    assert cal["stage_validation_n"] == 1
    assert cal["stage_unknown_n"] == 0
    assert out["stage_counts"] == {"pre_submit": 2, "validation": 1, "unknown": 0}
    # 阶段列进 crosstab（逐桶可读）
    assert out["crosstab"]["revise"]["stage_pre_submit"] == 1
    assert out["crosstab"]["revise"]["stage_validation"] == 1


def test_calibration_reject_bucket_is_structurally_absent(tmp_path: Path) -> None:
    """没有 reject 行时：reject_n=0 且必须带原因，不许静默读成「全死了」。"""
    cand, prod = _registry_pair(
        tmp_path,
        {"a": {"review_status": "revise", "review_stage": "pre_submit"}},
        {"c": {"review_status": "approve", "review_stage": "pre_submit"}},
    )
    cal = reviewer_calibration(cand, prod)["calibration"]
    assert cal["reject_n"] == 0
    assert cal["reject_reason"] == "reject_exits_before_store"


def test_calibration_reject_bucket_readable_when_present(tmp_path: Path) -> None:
    """假设库里真有 reject 行（例如未来写侧改成留痕）：该桶可算，且原因键为 None。

    真实链路里这一桶恒 0（写库前就 return），所以上面那条用例锁的是「0 必须带原因」；
    这条锁的是「有样本时读侧不会因为缺席假设把数字吃掉」。
    """
    cand, prod = _registry_pair(
        tmp_path,
        {"a": {"review_status": "reject", "review_stage": "pre_submit",
               "promotion_status": "stage_two_failed"}},
        {},
    )
    out = reviewer_calibration(cand, prod)
    cal = out["calibration"]
    assert cal["reject_n"] == 1
    assert cal["reject_reason"] is None
    assert out["crosstab"]["reject"]["alive_rate"] == 0.0


def test_calibration_stage_unknown_is_not_guessed(tmp_path: Path) -> None:
    """存量条目没有 `review_stage` ⇒ 归 unknown，不许按日期/来源猜。"""
    cand, prod = _registry_pair(
        tmp_path, {"a": {"review_status": "revise"}}, {"c": {"review_status": "approve"}}
    )
    out = reviewer_calibration(cand, prod)
    assert out["stage_counts"]["unknown"] == 2
    assert out["calibration"]["stage_pre_submit_n"] == 0


# ── 4. 写侧不许残留第二套词表 ────────────────────────────────────

def test_submit_uses_canonical_review_vocabulary() -> None:
    src = (
        Path(__file__).resolve().parents[1]
        / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py"
    ).read_text(encoding="utf-8")
    assert '"approve": "approved"' not in src
    assert "normalize_review_status(review_verdict)" in src
    # stage 随回执一起回流（写好侧不等于读侧能读到，这里锁死两个键）
    assert 'review_stage=review_stage' in src
    assert 'review.setdefault("stage", review_stage)' in src
