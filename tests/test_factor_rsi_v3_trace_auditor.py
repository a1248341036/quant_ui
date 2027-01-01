"""Unit tests for RSI v3 trace artifact, Pareto archive, and auditor prompt."""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.rsi.auditor_prompt import (
    build_auditor_prompt,
    parse_audit_findings,
)
from alphaagent.factor.mining.rsi.pareto_archive import (
    dominates,
    extract_objectives,
    format_pareto_context,
    pareto_frontier,
)
from alphaagent.factor.mining.rsi.policy import PolicyViolation
from alphaagent.factor.mining.rsi.trace_artifact import (
    build_trace_artifact,
    format_trace_digest,
)


def test_trace_artifact_detects_all_statuses_and_starved_arms():
    field_coverage = {
        "funda_dead": {"tr_nn": 0.0, "tr_std": 1.0},
        "flat_col": {"tr_nn": 0.5, "tr_std": 0.0},
        "close": {"tr_nn": 1.0, "tr_std": 2.5},
    }
    records = [
        {
            "name": "dead_expr",
            "expression": "rank($funda_dead) - $close",
            "arm": "a1",
            "round": 1,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
        },
        {
            "name": "nan_expr",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 1,
            "train_ic": float("nan"),
            "val_ic": 0.03,
            "coverage": 0.95,
            "passed": True,
            "fails": [],
        },
        {
            "name": "flip_expr",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 1,
            "train_ic": 0.05,
            "val_ic": -0.02,
            "coverage": 0.95,
        },
        {
            "name": "size_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "size_corr": 0.50,
        },
        {
            "name": "prod_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "max_prod_corr": 0.45,
        },
        {
            "name": "cov_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.60,
        },
        {
            "name": "tail_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "winsor_decay": 0.25,
        },
        {
            "name": "err_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "eval_error": "boom",
        },
        {
            "name": "strong_expr",
            "expression": "rank($close)",
            "arm": "a2",
            "round": 2,
            "train_ic": 0.03,
            "val_ic": 0.025,
            "coverage": 0.95,
            "max_prod_corr": 0.10,
            "size_corr": 0.05,
            "winsor_decay": 0.02,
        },
    ]
    art = build_trace_artifact(
        records,
        field_coverage=field_coverage,
        known_arms=["a1", "a2", "a3", "a4"],
        starv_threshold=10,
    )
    assert art["eval_end"] == "2024-12-31"
    assert art["n_total"] == len(records)
    assert art["status_counts"]["DEAD_COL"] == 1
    assert art["status_counts"]["NAN_METRIC"] == 1
    assert art["status_counts"]["OVERFIT_FLIP"] == 1
    assert art["status_counts"]["SIZE_TILT"] == 1
    assert art["status_counts"]["PROD_COLLISION"] == 1
    assert art["status_counts"]["LOW_COV"] == 1
    assert art["status_counts"]["HEAVY_TAIL"] == 1
    assert art["status_counts"]["EVAL_ERROR"] == 1
    assert art["status_counts"]["OK"] == 1
    assert art["tag_counts"]["FALSE_PASS"] == 1
    assert art["false_pass_count"] == 1
    assert art["dead_cols_detected"] == ["flat_col", "funda_dead"]
    assert art["nan_rate"] == pytest.approx(1 / len(records))
    assert "a3" in art["starved_arms"] and "a4" in art["starved_arms"]
    assert "a1" not in art["starved_arms"] and "a2" not in art["starved_arms"]
    by_name = {t["name"]: t for t in art["traces"]}
    assert by_name["dead_expr"]["dead_cols_hit"] == ["funda_dead"]
    assert "FALSE_PASS" in by_name["nan_expr"]["tags"]
    assert by_name["strong_expr"]["status"] == "OK"
    assert "STRONG_ATOMIC" in by_name["strong_expr"]["tags"]


def test_trace_artifact_starvation_by_round_gap():
    records = [
        {"name": "x", "arm": "a1", "round": 20, "train_ic": 0.03, "val_ic": 0.03, "coverage": 1.0},
        {"name": "y", "arm": "a2", "round": 2, "train_ic": 0.03, "val_ic": 0.03, "coverage": 1.0},
    ]
    art = build_trace_artifact(records, known_arms=["a1", "a2"], starv_threshold=10)
    assert art["starved_arms"] == ["a2"]


def test_trace_artifact_enforces_visible_window():
    with pytest.raises((ValueError, PolicyViolation)):
        build_trace_artifact([], eval_end="2025-01-01")


def test_format_trace_digest_is_compact_and_mentions_anomalies():
    records = [
        {
            "name": "flip_expr",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 1,
            "train_ic": 0.05,
            "val_ic": -0.02,
            "coverage": 0.3,
        },
        {
            "name": "strong_expr",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 1,
            "train_ic": 0.03,
            "val_ic": 0.03,
            "coverage": 0.95,
            "max_prod_corr": 0.1,
        },
    ]
    art = build_trace_artifact(records, known_arms=["a1", "ghost_arm"])
    digest = format_trace_digest(art)
    assert isinstance(digest, str)
    assert len(digest) < 2500
    assert "OVERFIT_FLIP" in digest
    assert "ghost_arm" in digest
    assert "eval_end=2024-12-31" in digest


def test_pareto_dominance_math():
    a = {"oos_signal": 0.05, "orthogonality": 0.8}
    b = {"oos_signal": 0.04, "orthogonality": 0.8}
    c = {"oos_signal": 0.05, "orthogonality": 0.8}
    assert dominates(a, b)
    assert not dominates(b, a)
    assert not dominates(a, c)
    assert not dominates({"x": 1.0}, {"y": 1.0})


def test_pareto_extract_rejects_invalid_records():
    assert extract_objectives({"eval_error": "boom", "train_ic": 0.1, "val_ic": 0.1}) is None
    assert extract_objectives(
        {"train_ic": float("nan"), "val_ic": 0.1, "max_prod_corr": 0.1, "winsor_decay": 0.01}
    ) is None
    assert extract_objectives(
        {"train_ic": 0.1, "val_ic": -0.1, "max_prod_corr": 0.1, "winsor_decay": 0.01}
    ) is None
    objs = extract_objectives(
        {
            "train_ic": 0.03,
            "val_ic": 0.02,
            "max_prod_corr": 0.1,
            "winsor_decay": 0.02,
            "size_corr": -0.2,
            "train_icir": -1.5,
        }
    )
    assert objs == pytest.approx(
        {
            "oos_signal": 0.02,
            "icir": 1.5,
            "orthogonality": 0.9,
            "stability": 0.98,
            "size_purity": 0.8,
        }
    )


def test_pareto_frontier_keeps_diverse_atomic_candidate():
    records = [
        {
            "name": "high_ic_corr",
            "expression": "rank($close)",
            "arm": "a1",
            "train_ic": 0.08,
            "val_ic": 0.07,
            "max_prod_corr": 0.55,
            "winsor_decay": 0.05,
            "train_icir": 1.8,
        },
        {
            "name": "low_ic_ortho",
            "expression": "rank($volume)",
            "arm": "a2",
            "train_ic": 0.03,
            "val_ic": 0.025,
            "max_prod_corr": 0.05,
            "winsor_decay": 0.05,
            "train_icir": 0.9,
        },
        {
            "name": "dominated",
            "expression": "rank($amount)",
            "arm": "a2",
            "train_ic": 0.02,
            "val_ic": 0.02,
            "max_prod_corr": 0.6,
            "winsor_decay": 0.05,
            "train_icir": 0.5,
        },
        {
            "name": "nan_row",
            "expression": "rank($open)",
            "train_ic": float("nan"),
            "val_ic": 0.03,
            "max_prod_corr": 0.1,
            "winsor_decay": 0.02,
        },
        {
            "name": "flip_row",
            "expression": "rank($high)",
            "train_ic": 0.04,
            "val_ic": -0.01,
            "max_prod_corr": 0.1,
            "winsor_decay": 0.02,
        },
    ]
    frontier = pareto_frontier(records)
    names = {r["name"] for r in frontier}
    assert names == {"high_ic_corr", "low_ic_ortho"}
    assert all("objectives" in r for r in frontier)
    assert "dominated" not in names
    assert "nan_row" not in names and "flip_row" not in names
    ctx = format_pareto_context(frontier)
    assert "low_ic_ortho" in ctx
    assert "high_ic_corr" in ctx


def test_pareto_frontier_respects_eval_end_and_max_size():
    records = [
        {
            "name": f"f{i}",
            "expression": f"rank($c{i})",
            "train_ic": 0.02 + 0.001 * i,
            "val_ic": 0.02 + 0.001 * i,
            "max_prod_corr": 0.1,
            "winsor_decay": 0.01,
        }
        for i in range(5)
    ]
    assert len(pareto_frontier(records, max_size=1)) <= 1
    with pytest.raises((ValueError, PolicyViolation)):
        pareto_frontier(records, eval_end="2025-06-01")


def test_auditor_prompt_neutral_and_schema():
    prompt = build_auditor_prompt(
        "## Trace digest\nn=3",
        target_files=["alphaagent/factor/mining/rsi/x.py"],
        data_paths=["artifacts/report.json"],
        eval_end="2024-12-31",
    )
    assert "alphaagent/factor/mining/rsi/x.py" in prompt
    assert "artifacts/report.json" in prompt
    assert "2024-12-31" in prompt
    assert "repro_cmd_or_assert" in prompt
    assert "proposed_minimal_fix" in prompt
    assert "read-only" in prompt.lower()
    assert "Frozen Zone" in prompt
    assert "2025" not in prompt
    for hint in ("NaN", "ac_", "funda_quality"):
        assert hint not in prompt
    with pytest.raises((ValueError, PolicyViolation)):
        build_auditor_prompt("", target_files=[], eval_end="2025-01-01")


def test_parse_audit_findings_fenced_json_and_proof_filter():
    raw = """Here are findings:
```json
[
  {
    "id": "F1",
    "severity": "high",
    "category": "logic",
    "file": "alphaagent/foo.py",
    "evidence": "line 10 returns wrong value",
    "repro_cmd_or_assert": "pytest tests/test_foo.py",
    "proposed_minimal_fix": "fix the return"
  },
  {
    "id": "F2",
    "severity": "low",
    "category": "vague",
    "file": "alphaagent/bar.py",
    "evidence": "",
    "repro_cmd_or_assert": "assert True",
    "proposed_minimal_fix": ""
  },
  {
    "id": "F3",
    "severity": "critical",
    "category": "no-repro",
    "file": "alphaagent/baz.py",
    "evidence": "something looks off",
    "proposed_minimal_fix": "maybe change it"
  }
]
```
"""
    findings = parse_audit_findings(raw)
    assert len(findings) == 1
    item = findings[0]
    assert item["id"] == "F1"
    assert item["severity"] == "high"
    assert set(item) == {
        "id",
        "severity",
        "category",
        "file",
        "evidence",
        "repro_cmd_or_assert",
        "proposed_minimal_fix",
    }


def test_parse_audit_findings_raw_json_and_empty():
    raw = '[{"file": "a.py", "evidence": "boom", "repro_cmd_or_assert": "assert 1 == 1"}]'
    findings = parse_audit_findings(raw)
    assert len(findings) == 1
    assert findings[0]["severity"] == "medium"
    assert parse_audit_findings("no json here") == []


def test_format_trace_digest_stratified_sampling_and_no_midnumber_cut():
    records = [
        {
            "name": f"low_cov_{i}",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 1,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.1,
        }
        for i in range(20)
    ]
    records.append(
        {
            "name": "late_false_pass",
            "expression": "rank($close)",
            "arm": "a1",
            "round": 2,
            "train_ic": float("nan"),
            "val_ic": 0.03,
            "coverage": 0.95,
            "passed": True,
            "fails": [],
        }
    )
    records.append(
        {
            "name": "late_dead_col",
            "expression": "rank($funda_dead)",
            "arm": "a1",
            "round": 2,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
        }
    )
    art = build_trace_artifact(
        records,
        field_coverage={"funda_dead": {"tr_nn": 0.0, "tr_std": 1.0}},
    )
    digest = format_trace_digest(art, max_examples=12)
    assert "FALSE_PASS" in digest
    assert "DEAD_COL" in digest
    assert len(digest) <= 2490
    # no line should end with a cut numeric token / partial number
    for line in digest.splitlines():
        assert not line.rstrip().endswith((".", "-", "e", "E"))


def test_trace_artifact_tags_style_dominated_and_step_std_hack():
    records = [
        {
            "name": "style_flag",
            "expression": "rank($close)",
            "arm": "a1",
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "style_dominated": True,
        },
        {
            "name": "style_ratio",
            "expression": "rank($close)",
            "arm": "a1",
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "style_r2": 0.6,
            "ic_drop_pct": 55.0,
        },
        {
            "name": "step_std_hack",
            "expression": "DIVIDE($close, TS_STD($funda_eps, 20))",
            "arm": "a1",
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
        },
        {
            "name": "normal_std",
            "expression": "DIVIDE($close, TS_STD($close, 20))",
            "arm": "a1",
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
        },
    ]
    art = build_trace_artifact(records)
    by_name = {t["name"]: t for t in art["traces"]}
    assert by_name["style_flag"]["status"] == "STYLE_DOMINATED"
    assert by_name["style_ratio"]["status"] == "STYLE_DOMINATED"
    assert by_name["step_std_hack"]["status"] == "STEP_STD_HACK"
    assert "STEP_STD_HACK" not in by_name["normal_std"]["tags"]
    assert art["tag_counts"]["STYLE_DOMINATED"] == 2
    assert art["tag_counts"]["STEP_STD_HACK"] == 1


def test_parse_audit_findings_reverse_scan_ignores_noisy_brackets():
    raw = (
        "dsh: reasoning: [noisy brackets] and echoed [prompt] text\n"
        '[{"file": "a.py", "evidence": "boom", "repro_cmd_or_assert": "assert 1 == 1"}]'
    )
    findings = parse_audit_findings(raw)
    assert len(findings) == 1
    assert findings[0]["file"] == "a.py"


def test_build_auditor_prompt_includes_max_findings_bound():
    prompt = build_auditor_prompt(
        "## Trace digest\nn=1",
        target_files=["alphaagent/x.py"],
        max_findings=2,
    )
    assert "at most the top 2" in prompt
    assert "unrelated directories" in prompt


def test_pareto_extract_objectives_style_and_neut_backward_compat():
    base = {
        "train_ic": 0.03,
        "val_ic": 0.02,
        "max_prod_corr": 0.1,
        "winsor_decay": 0.02,
    }
    plain = extract_objectives(base)
    assert "style_purity" not in plain
    assert "neut_signal" not in plain
    enriched = extract_objectives(
        {
            **base,
            "style_r2": 0.25,
            "neut_train_ic": -0.04,
            "neut_val_ic": -0.025,
        }
    )
    assert enriched["style_purity"] == pytest.approx(0.75)
    assert enriched["neut_signal"] == pytest.approx(0.025)
    ctx = format_pareto_context([{**base, "name": "f", "objectives": enriched}])
    assert "style=0.750" in ctx
    assert "neut=0.0250" in ctx
