"""Tests for deterministic invariant probes, DGM raw-log context, meta-memory, and ACR retry loop."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi.auditor_prompt import build_auditor_prompt
from alphaagent.factor.mining.rsi.invariant_probes import (
    format_invariant_summary,
    run_invariant_probes,
    scan_raw_log_tail,
    update_meta_memory,
)
from alphaagent.factor.mining.rsi.self_heal import (
    build_retry_feedback_prompt,
    prepare_self_heal,
    verify_and_commit_self_heal,
)


def test_run_invariant_probes_clean_on_current_main():
    tmp = Path(__file__).resolve().parent / f"_inv_tmp_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        log = tmp / "overnight.log"
        log.write_text(
            "[2027-01-01] [overnight] R001 ok\n"
            "[2027-01-01] [resident_probe] prod_cached=0 warn missing file\n",
            encoding="utf-8",
        )
        rep = run_invariant_probes([], log_path=log, eval_end="2024-12-31")
        assert rep["checks_run"] >= 7
        assert rep["n_findings"] == 0
        assert rep["log_scan"]["present"] is True
        assert any("prod_cached=0" in ln for ln in rep["log_scan"]["alert_lines"])
        txt = format_invariant_summary(rep)
        assert "prod_cached=0" in txt
        assert "failures" in txt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_run_invariant_probes_catches_all_zero_prod_corr_and_false_pass():
    rows = [
        {
            "name": f"r{i}",
            "passed": True,
            "train_ic": 0.03,
            "val_ic": 0.025,
            "max_prod_corr": 0.0,
            "max_prod_name": None,
            "fails": [],
        }
        for i in range(10)
    ]
    rows.append({"name": "fp", "passed": True, "train_ic": float("nan"), "fails": []})
    rep = run_invariant_probes(rows, eval_end="2024-12-31")
    ids = {f["id"] for f in rep["findings"]}
    assert "INV-ALL-ZERO-PROD-CORR" in ids
    assert "INV-ARCHIVE-FALSE-PASS" in ids


def test_meta_memory_persists_and_deduplicates_across_audits():
    tmp = Path(__file__).resolve().parent / f"_mem_tmp_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        f = {"id": "F1", "severity": "high", "file": "scripts/rsi_overnight_step.py", "evidence": "sample bug"}
        m1 = update_meta_memory(tmp, round_idx=30, new_findings=[f])
        assert len(m1["seen_finding_keys"]) == 1
        assert len(m1["scratch_pad"]) == 1
        m2 = update_meta_memory(tmp, round_idx=60, new_findings=[f])
        assert len(m2["seen_finding_keys"]) == 1
        assert len(m2["scratch_pad"]) == 1
        assert m2["last_audit_round"] == 60
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_auditor_prompt_includes_dgm_acr_context_blocks():
    prompt = build_auditor_prompt(
        "digest",
        target_files=["a.py"],
        invariant_summary="Deterministic probes: 7 checks run, 1 failures.",
        raw_log_tail="prod_cached=0",
        recent_git_diff="resident_probe.py | 4 +-",
        meta_memory_notes="- R030 [HIGH] F1: resolved",
    )
    assert "## Deterministic invariant & differential probes" in prompt
    assert "## Raw runtime log alerts (unparsed)" in prompt
    assert "## Recent git diff" in prompt
    assert "## Persistent audit memory" in prompt
    assert "prod_cached=0" in prompt


def test_acr_retry_keep_on_fail_and_atomic_repro_commit():
    root = Path(__file__).resolve().parent / f"_acr_tmp_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "init", "-b", "rsi/auto-evolve"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@l"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=str(root), check=True, capture_output=True)
        pkg = root / "alphaagent" / "factor" / "mining" / "rsi"
        pkg.mkdir(parents=True, exist_ok=True)
        for p in (root / "alphaagent" / "__init__.py", root / "alphaagent" / "factor" / "__init__.py", root / "alphaagent" / "factor" / "mining" / "__init__.py", pkg / "__init__.py"):
            p.write_text("", encoding="utf-8")
        buggy = pkg / "calc.py"
        buggy.write_text("def div_safe(a, b):\n    return a / b\n", encoding="utf-8")
        (root / "tests").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "test_factor_rsi_calc.py").write_text(
            "from alphaagent.factor.mining.rsi.calc import div_safe\ndef test_pos(): assert div_safe(6, 2) == 3\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)

        finding = {
            "id": "DIV_ZERO",
            "severity": "high",
            "category": "num",
            "file": "alphaagent/factor/mining/rsi/calc.py",
            "evidence": "div_safe(1,0) crashes",
            "repro_cmd_or_assert": "from alphaagent.factor.mining.rsi.calc import div_safe; assert div_safe(1, 0) == 0.0",
        }
        ctx = prepare_self_heal(finding, worktree=root, python_exe=sys.executable, run_meta_bench=False)
        assert ctx["ready"] is True

        # Attempt 1: still buggy -> keep_on_fail=True returns retry_still_red without reverting
        buggy.write_text("def div_safe(a, b):\n    return a / (b if b != -999 else 1)\n", encoding="utf-8")
        r1 = verify_and_commit_self_heal(
            ctx,
            worktree=root,
            python_exe=sys.executable,
            regression_tests=("tests/test_factor_rsi_calc.py",),
            run_meta_bench=False,
            keep_on_fail=True,
        )
        assert r1["healed"] is False
        assert r1["status"] == "retry_still_red"
        retry_p = build_retry_feedback_prompt(ctx["prompt"], attempt=1, status=r1["status"], feedback=r1["reason"])
        assert "Retry Feedback" in retry_p

        # Attempt 2: proper fix -> commits fix + permanent reproducer test together
        buggy.write_text("def div_safe(a, b):\n    return 0.0 if b == 0 else a / b\n", encoding="utf-8")
        r2 = verify_and_commit_self_heal(
            ctx,
            worktree=root,
            python_exe=sys.executable,
            regression_tests=("tests/test_factor_rsi_calc.py",),
            run_meta_bench=False,
            keep_on_fail=False,
        )
        assert r2["healed"] is True
        assert r2["repro_test_file"] == "tests/test_factor_rsi_repro_div_zero.py"
        assert (root / r2["repro_test_file"]).is_file()
    finally:
        # Handle Windows read-only .git objects cleanly
        def _onerr(fn, path, _exc):
            import os, stat
            try:
                os.chmod(path, stat.S_IWRITE)
                fn(path)
            except OSError:
                pass
        shutil.rmtree(root, onerror=_onerr)
