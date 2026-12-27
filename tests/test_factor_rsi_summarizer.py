"""Unit tests for the deterministic RSI 3-stage MetaSummarizer."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi.meta_summarizer import (
    MetaSummarizer,
    step1_lesson_cards,
    step2_global_scratchpad,
    step3_recommendations,
)
from alphaagent.factor.mining.rsi.policy import PolicyViolation


def _records():
    return [
        {
            "name": "ready_a",
            "arm": "er_top",
            "passed": True,
            "fails": [],
            "expr": "CS_ZSCORE($close) + $amount",
            "train_ic": 0.04,
            "val_ic": 0.03,
            "train_icir": 0.60,
            "max_prod_corr": 0.20,
            "winsor_decay": 0.05,
            "coverage": 0.90,
        },
        {
            "name": "pre_bad_dollar",
            "arm": "legs_early",
            "passed": False,
            "fails": ["preflight_rejected", "未定义的名称 'close'"],
            "eval_error": "preflight_rejected",
            "expr": "TS_MEAN($close, 5)",
        },
        {
            "name": "err_clip",
            "arm": "mech_mid",
            "passed": False,
            "fails": ["未知算子 CLIP"],
            "eval_error": "CLIP not supported",
            "expr": "CLIP($close, 0.0, 1.0)",
        },
        {
            "name": "err_mul",
            "arm": "mech_mid",
            "passed": False,
            "fails": ["未定义的名称 'MUL'"],
            "eval_error": "unknown op MUL",
            "expr": "MUL($close, $amount)",
        },
        {
            "name": "near_bad_metrics",
            "arm": "er_early",
            "passed": False,
            "fails": ["max_prod_corr", "train_ic"],
            "expr": "CS_WINSORIZE($turnover, 0.02) + $close",
            "train_ic": 0.005,
            "train_icir": 0.10,
            "max_prod_corr": 0.55,
            "winsor_decay": 0.35,
            "mean_rho": 0.02,
            "coverage": 0.50,
            "eval_error": "CS_WINSORIZE arity error",
        },
        {
            "name": "weak_one",
            "arm": "er_early",
            "passed": False,
            "fails": ["train_ic"],
            "expr": "TS_MEAN($volume, 5)",
            "train_ic": 0.005,
            "train_icir": 0.05,
            "coverage": 0.40,
        },
    ]


def test_step1_lesson_cards_detects_outcomes_tags_and_cols():
    cards = step1_lesson_cards(_records())
    by_name = {c["name"]: c for c in cards}
    assert len(cards) == 6
    assert by_name["ready_a"]["outcome"] == "submit_ready"
    assert {"low_corr", "high_icir", "clean_tail", "high_cov", "oos_positive"} <= set(
        by_name["ready_a"]["strength_tags"]
    )
    assert by_name["ready_a"]["cols"] == ["amount", "close"]

    assert by_name["pre_bad_dollar"]["outcome"] == "preflight_rejected"
    assert "missing_dollar_prefix" in by_name["pre_bad_dollar"]["defect_tags"]

    assert by_name["err_clip"]["outcome"] == "eval_error"
    assert "unknown_op_CLIP" in by_name["err_clip"]["defect_tags"]
    assert by_name["err_mul"]["outcome"] == "eval_error"
    assert "unknown_op_MUL" in by_name["err_mul"]["defect_tags"]

    near = by_name["near_bad_metrics"]
    assert near["outcome"] == "eval_error"
    assert {"winsorize_arity", "low_cov", "high_wdec", "high_prod_corr", "low_mean_rho",
            "low_train_ic", "low_train_icir"} <= set(near["defect_tags"])
    assert near["cols"] == ["close", "turnover"]
    assert by_name["weak_one"]["outcome"] == "near_miss"

    # cols sorted, unique, capped at 10
    many = " + ".join(f"${c}_{i}" for i, c in enumerate(["z", "a", "m", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]))
    card = step1_lesson_cards([{"name": "many", "arm": "x", "passed": True, "expr": many}])[0]
    assert card["cols"] == sorted(card["cols"]) and len(card["cols"]) == 10


def test_step2_global_scratchpad_aggregates_and_ranks():
    cards = step1_lesson_cards(_records())
    sp = step2_global_scratchpad(cards)
    assert sp["total_cards"] == 6
    assert sp["outcome_counts"]["submit_ready"] == 1
    assert sp["outcome_counts"]["preflight_rejected"] == 1
    assert sp["outcome_counts"]["eval_error"] == 3
    assert sp["defect_counts"]["low_cov"] >= 2
    assert sp["strength_counts"]["oos_positive"] == 1
    assert sp["arm_stats"]["mech_mid"]["n"] == 2
    assert sp["arm_stats"]["mech_mid"]["n_errors"] == 2
    assert sp["arm_stats"]["er_top"]["n_ready"] == 1
    assert "max_prod_corr" in sp["arm_stats"]["er_early"]["top_defects"] or \
        "low_cov" in sp["arm_stats"]["er_early"]["top_defects"]
    assert sp["winning_cols"][0] in ("amount", "close")
    assert "turnover" in sp["risky_cols"] or "close" in sp["risky_cols"]
    assert len(sp["bottlenecks"]) == 3 and all("(" in b for b in sp["bottlenecks"])


def test_step2_incremental_merge_with_prev_memory():
    first = step2_global_scratchpad(step1_lesson_cards(_records()[:2]))
    second = step2_global_scratchpad(step1_lesson_cards(_records()[2:4]), prev_memory=first)
    assert second["total_cards"] == 4
    assert second["outcome_counts"]["submit_ready"] == 1
    assert second["outcome_counts"]["eval_error"] == 2
    assert second["arm_stats"]["mech_mid"]["n"] == 2
    assert second["defect_counts"]["missing_dollar_prefix"] == 1
    assert "close" in second["winning_cols"]


def test_step3_recommendations_cover_core_defects():
    recs = step3_recommendations({
        "defect_counts": {
            "missing_dollar_prefix": 2,
            "unknown_op_CLIP": 2,
            "unknown_op_MUL": 1,
            "winsorize_arity": 1,
            "low_cov": 3,
            "high_wdec": 2,
            "high_prod_corr": 2,
            "low_mean_rho": 1,
            "low_train_ic": 1,
            "low_train_icir": 1,
        },
        "winning_cols": ["close", "amount"],
        "risky_cols": ["turnover"],
    }, max_recs=12)
    text = "\n".join(recs)
    assert "`$`" in text
    assert "CS_WINSORIZE($x, 0.02, 0.98)" in text
    assert "MULTIPLY" in text
    assert "FILLNA(CS_ZSCORE(...), 0.0)" in text
    assert "`LOG`" in text
    assert "$close" in text
    assert len(step3_recommendations({"defect_counts": {"low_cov": 1}}, max_recs=1)) == 1
    assert len(recs) <= 12


def test_step3_empty_scratchpad_has_non_generic_fallback():
    recs = step3_recommendations({})
    assert len(recs) == 1
    assert "preflight" in recs[0].lower()


def test_update_rejects_2025_plus_eval_end():
    ms = MetaSummarizer()
    with pytest.raises(PolicyViolation):
        ms.update(_records(), eval_end="2025-01-01")
    assert ms._memory == {}


def test_persistence_roundtrip_and_incremental_merge():
    tmp_dir = Path(__file__).parent / f"_rsi_meta_{uuid.uuid4().hex[:10]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = tmp_dir / "meta_memory.json"
        ms = MetaSummarizer(path)
        mem1 = ms.update(_records()[:2], eval_end="2024-12-31")
        assert path.exists()
        raw = path.read_text(encoding="utf-8")
        assert not raw.startswith("\ufeff")
        assert json.loads(raw)["total_cards"] == 2

        fresh = MetaSummarizer(path)
        loaded = fresh.load()
        assert loaded["total_cards"] == mem1["total_cards"]
        assert loaded["scratchpad"]["outcome_counts"] == mem1["scratchpad"]["outcome_counts"]
        mem2 = fresh.update(_records()[2:], eval_end="2024-06-30")
        assert mem2["total_cards"] == 6
        assert mem2["scratchpad"]["outcome_counts"]["eval_error"] == 3
        assert fresh.load()["recommendations"] == mem2["recommendations"]

        # missing file -> empty dict
        assert MetaSummarizer(tmp_dir / "nope.json").load() == {}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_format_prompt_block_respects_max_chars_and_markers():
    ms = MetaSummarizer()
    mem = ms.update(_records(), eval_end="2024-12-31")
    block = ms.format_prompt_block(mem)
    assert block.startswith("## RSI Meta-Memory")
    assert "records=6" in block
    assert block.count("\n") >= 2
    for limit in (10, 40, 120, 300, 900):
        out = ms.format_prompt_block(mem, max_chars=limit)
        assert len(out) <= limit
        if limit > 0:
            assert out
    assert ms.format_prompt_block(mem, max_chars=0) == ""
    assert ms.format_prompt_block({}) == ""


def test_optional_llm_fn_hook_is_used_and_failure_falls_back():
    captured = {}

    def refine(prompt):
        captured["prompt"] = prompt
        return ["- Use $close only", "- Avoid CLIP"]

    ms = MetaSummarizer(llm_fn=refine)
    mem = ms.update(_records(), eval_end="2024-12-31")
    assert "low_cov" in captured["prompt"]
    assert mem["recommendations"] == ["Use $close only", "Avoid CLIP"]

    def boom(prompt):
        raise RuntimeError("offline")

    ms2 = MetaSummarizer(llm_fn=boom)
    mem2 = ms2.update(_records(), eval_end="2024-12-31")
    assert len(mem2["recommendations"]) >= 1
    assert any("$" in r for r in mem2["recommendations"])


def test_replace_mode_idempotent_and_dedups_winning_from_risky():
    tmp_dir = Path(__file__).parent / f"_rsi_meta_{uuid.uuid4().hex[:10]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        ms = MetaSummarizer(tmp_dir / "meta_memory.json")
        recs_in = _records()
        mem1 = ms.update(recs_in, eval_end="2024-12-31", replace=True)
        mem2 = ms.update(recs_in, eval_end="2024-12-31", replace=True)
        assert mem1["total_cards"] == mem2["total_cards"] == len(recs_in)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    recs = step3_recommendations({
        "defect_counts": {"high_prod_corr": 2},
        "winning_cols": ["industry_sw_l1", "close", "amount", "ret"],
        "risky_cols": ["industry_sw_l1", "mgn_balance", "bt_amt_90d"],
    })
    corr_line = recs[0]
    assert "de-emphasize $mgn_balance" in corr_line
    assert "de-emphasize $industry_sw_l1" not in corr_line
    assert corr_line.count("$industry_sw_l1") == 1
