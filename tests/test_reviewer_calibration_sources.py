"""缺陷 MA（§70.212）：Reviewer 校准 Lift 的分子母体在成功路径上被删掉。

三件事必须同时成立，缺一条这个指标就永远读不出来：

1. **词表唯一**：`approve` / `approved` / `rejected` 收敛到同一套 canonical 值
   （registry 侧过去写 verdict 原值，submit payload 写 `approved`，同一个 approve
   会被数成两个桶）。
2. **正式库带结论**：晋升写正式库时 `review_status` / `review` / `reviewed_at` 必须
   跟着走。此前正式库条目只有 name/expr/metrics ⇒ 晋升成功的那批（正是 lift 的分子）
   在正式库侧一律读成 `"?"`。
3. **`None` 要能解释**：`lift` 需要 approve 与 revise 两个桶同时存在，缺一个就是
   `None`；只留一个 `None` 分不清「没有 approve 样本」「没有 revise 样本」「两个都缺」
   （纪律 221/222）。
"""

from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.infra.registry_io import (
    REVIEW_STATUS_ALIASES,
    REVIEW_STATUS_CANONICAL,
    load_mining_registry,
    normalize_review_status,
    set_candidate_review,
    upsert_mining_registry,
)
from alphaagent.factor.mining.run_metrics import reviewer_calibration
from alphaagent.factor.types import IngestPolicy


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


# ── 1. 词表归一 ─────────────────────────────────────────────────

def test_normalize_review_status_canonical_and_aliases() -> None:
    assert set(REVIEW_STATUS_CANONICAL) == {"approve", "revise", "reject", "pending_review"}
    assert normalize_review_status("approve") == "approve"
    assert normalize_review_status("APPROVED") == "approve"
    assert normalize_review_status("rejected") == "reject"
    assert normalize_review_status("revise") == "revise"
    # 未知/空值按 pending 计，且不许把别名漏进 canonical
    assert normalize_review_status(None) == "pending_review"
    assert normalize_review_status("") == "pending_review"
    assert normalize_review_status("weird-verdict") == "pending_review"
    assert all(v in REVIEW_STATUS_CANONICAL for v in REVIEW_STATUS_ALIASES.values())


def test_set_candidate_review_writes_canonical_status(tmp_path: Path) -> None:
    reg = tmp_path / "mining_candidate_registry.json"
    _write(reg, {"demo": {"name": "demo", "review_status": "pending_review"}})
    set_candidate_review(reg, factor_id="demo", review={"verdict": "approved"}, promotion_status="pending")
    entry = load_mining_registry(reg)["demo"]
    assert entry["review_status"] == "approve"
    assert entry["reviewed_at"]


# ── 2. 正式库带结论（分子母体不许在晋升路径上丢失）────────────────

def test_promotion_carries_review_status_into_production_registry(tmp_path: Path) -> None:
    root = tmp_path / "production_main"
    upsert_mining_registry(
        root / "mining_delivered_registry.json",
        factor_id="demo",
        name="demo",
        expr="CS_ZSCORE($close)",
        expr_dir=root / "expressions",
        repo_root=tmp_path,
        policy=IngestPolicy(train_start="2020-01-01", val_end="2024-12-31"),
        metrics={"ic": 0.03},
        similarity={"max_abs_corr": 0.1},
        ingest_status="production",
        review_status="approved",  # submit 侧 payload 的写法
        review={"verdict": "approve", "novelty": "high"},
    )
    entry = load_mining_registry(root / "mining_delivered_registry.json")["demo"]
    assert entry["review_status"] == "approve"  # 归一后写盘
    assert entry["review"] == {"verdict": "approve", "novelty": "high"}

    # 不传时沿用已有值（重写/复核不应把结论抹成 pending）
    upsert_mining_registry(
        root / "mining_delivered_registry.json",
        factor_id="demo",
        name="demo",
        expr="CS_ZSCORE($close)",
        expr_dir=root / "expressions",
        repo_root=tmp_path,
        policy=IngestPolicy(train_start="2020-01-01", val_end="2024-12-31"),
        metrics={"ic": 0.04},
        similarity=None,
        ingest_status="production",
    )
    assert load_mining_registry(root / "mining_delivered_registry.json")["demo"]["review_status"] == "approve"


def test_lift_computable_when_production_row_carries_verdict(tmp_path: Path) -> None:
    cand = tmp_path / "mining_candidate_registry.json"
    prod = tmp_path / "mining_delivered_registry.json"
    _write(cand, {
        "b_bad": {"review_status": "approve", "promotion_status": "engine_gate_failed"},
        "c_bad": {"review_status": "revise", "promotion_status": "stage_two_failed"},
        "d_good": {"review_status": "revise", "promotion_status": "candidate"},
    })
    _write(prod, {"f_promoted": {"review_status": "approve"}})
    cal = reviewer_calibration(cand, prod)
    assert cal["calibration"]["approve_n"] == 2
    assert cal["calibration"]["revise_n"] == 2
    assert cal["calibration"]["lift_reason"] is None
    assert cal["calibration"]["lift"] == round(0.5 - 0.5, 3)


# ── 3. 缺桶时给出原因，且不拿 0 顶包 ────────────────────────────

def test_missing_approve_bucket_explains_none_lift(tmp_path: Path) -> None:
    cand = tmp_path / "mining_candidate_registry.json"
    prod = tmp_path / "mining_delivered_registry.json"
    _write(cand, {"c_bad": {"review_status": "revise", "promotion_status": "stage_two_failed"}})
    _write(prod, {})
    cal = reviewer_calibration(cand, prod)
    assert cal["calibration"]["approve_alive_rate"] is None
    assert cal["calibration"]["approve_n"] == 0
    assert cal["calibration"]["lift"] is None
    assert cal["calibration"]["lift_reason"] == "no_approve_sample"


def test_missing_revise_bucket_explains_none_lift(tmp_path: Path) -> None:
    cand = tmp_path / "mining_candidate_registry.json"
    prod = tmp_path / "mining_delivered_registry.json"
    _write(cand, {})
    _write(prod, {"f": {"review_status": "approve"}})
    cal = reviewer_calibration(cand, prod)
    assert cal["calibration"]["lift_reason"] == "no_revise_sample"


def test_legacy_rows_without_review_status_are_counted_unknown(tmp_path: Path) -> None:
    """存量正式库条目（本次修复之前晋升）没有 review_status：归 `?`，单独计数，不猜。"""
    cand = tmp_path / "mining_candidate_registry.json"
    prod = tmp_path / "mining_delivered_registry.json"
    _write(cand, {"c": {"review_status": "revise", "promotion_status": "candidate"}})
    _write(prod, {"legacy_a": {"name": "legacy_a"}, "legacy_b": {"name": "legacy_b"}})
    cal = reviewer_calibration(cand, prod)
    assert cal["crosstab"]["?"]["n"] == 2
    assert cal["crosstab"]["?"]["promoted"] == 2
    assert cal["calibration"]["unknown_n"] == 2
    assert cal["calibration"]["lift_reason"] == "no_approve_sample"


def test_no_reviewed_rows_at_all(tmp_path: Path) -> None:
    cand = tmp_path / "mining_candidate_registry.json"
    prod = tmp_path / "mining_delivered_registry.json"
    _write(cand, {"c": {"name": "c"}})
    _write(prod, {})
    cal = reviewer_calibration(cand, prod)
    assert cal["calibration"]["lift_reason"] == "no_reviewed_sample"
    assert cal["calibration"]["unknown_n"] == 1
