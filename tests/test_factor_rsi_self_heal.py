"""Unit and end-to-end tests for RSI L3 code-level self-heal loop."""
from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi.policy import PolicyViolation
from alphaagent.factor.mining.rsi.self_heal import (
    attempt_self_heal,
    build_repair_prompt,
    is_self_heal_allowed,
    run_repro_check,
    validate_self_heal_paths,
    write_self_heal_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def mini_git_worktree():
    """Create a self-contained mini git repo on an evolution branch for L3 tests."""
    root = Path(__file__).resolve().parent / f"_rsi_self_heal_tmp_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "init", "-b", "rsi/auto-evolve"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "test"], cwd=str(root), check=True, capture_output=True)

        # Minimal package layout with an intentional planted bug in a dummy RSI module
        pkg = root / "alphaagent" / "factor" / "mining" / "rsi"
        pkg.mkdir(parents=True, exist_ok=True)
        for p in (
            root / "alphaagent" / "__init__.py",
            root / "alphaagent" / "factor" / "__init__.py",
            root / "alphaagent" / "factor" / "mining" / "__init__.py",
            pkg / "__init__.py",
        ):
            p.write_text("", encoding="utf-8")

        (pkg / "demo_buggy.py").write_text(
            "def safe_ratio(a: float, b: float) -> float:\n"
            "    # PLANTED BUG: forgets epsilon guard when b == 0\n"
            "    return a / b\n",
            encoding="utf-8",
        )
        tests_dir = root / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_factor_rsi_demo.py").write_text(
            "from alphaagent.factor.mining.rsi.demo_buggy import safe_ratio\n"
            "def test_nonzero():\n"
            "    assert safe_ratio(6.0, 2.0) == 3.0\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init planted bug"], cwd=str(root), check=True, capture_output=True)
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_self_heal_whitelist_blocks_frozen_and_immutable_guards():
    assert is_self_heal_allowed("alphaagent/factor/mining/rsi/resident_probe.py")
    assert is_self_heal_allowed("alphaagent/factor/mining/rsi/preflight.py")
    assert is_self_heal_allowed("scripts/rsi_overnight_step.py")
    assert is_self_heal_allowed("tests/test_factor_rsi_resident.py")

    # Frozen Zone strictly blocked
    assert not is_self_heal_allowed("alphaagent/factor/evaluation/stock_eval.py")
    assert not is_self_heal_allowed("alphaagent/factor/metrics/ic.py")
    assert not is_self_heal_allowed("alphaagent/factor/mining/delivery/delivery_criteria.py")
    assert not is_self_heal_allowed("alphaagent/factor/stacking/significance.py")
    assert not is_self_heal_allowed("alphaagent/factor/mining/research_spec.py")

    # Safety & benchmark guardrails strictly immutable
    assert not is_self_heal_allowed("alphaagent/factor/mining/rsi/policy.py")
    assert not is_self_heal_allowed("alphaagent/factor/mining/rsi/sandbox.py")
    assert not is_self_heal_allowed("alphaagent/factor/mining/rsi/self_heal.py")
    assert not is_self_heal_allowed("alphaagent/factor/mining/rsi/meta_bench_d.py")
    assert not is_self_heal_allowed("core/engine/simulate.py")

    with pytest.raises(PolicyViolation):
        validate_self_heal_paths(["alphaagent/factor/mining/rsi/self_heal.py"], REPO_ROOT)


def test_run_repro_check_blocks_dangerous_commands(mini_git_worktree: Path):
    rc, out = run_repro_check("import os; os.system('echo hi')", worktree=mini_git_worktree)
    assert rc == 2
    assert "blocked dangerous token" in out


def test_attempt_self_heal_refuses_main_branch(mini_git_worktree: Path):
    subprocess.run(["git", "checkout", "-b", "main"], cwd=str(mini_git_worktree), check=True, capture_output=True)
    with pytest.raises(PolicyViolation):
        attempt_self_heal(
            {
                "id": "F0",
                "severity": "high",
                "category": "bug",
                "file": "alphaagent/factor/mining/rsi/demo_buggy.py",
                "evidence": "div by zero",
                "repro_cmd_or_assert": "assert False",
            },
            worktree=mini_git_worktree,
            run_meta_bench=False,
        )


def test_attempt_self_heal_full_red_to_green_commit_and_hot_reload(mini_git_worktree: Path):
    finding = {
        "id": "F_DIV0",
        "severity": "high",
        "category": "zero_division",
        "file": "alphaagent/factor/mining/rsi/demo_buggy.py",
        "evidence": "safe_ratio(1.0, 0.0) raises ZeroDivisionError",
        "repro_cmd_or_assert": (
            "from alphaagent.factor.mining.rsi.demo_buggy import safe_ratio; "
            "assert safe_ratio(1.0, 0.0) == 0.0"
        ),
        "proposed_minimal_fix": "return 0.0 when abs(b) < 1e-12",
    }

    def good_patcher(prompt: str, wt: Path):
        assert "F_DIV0" in prompt
        assert "NEVER touch Frozen Zone" in prompt
        target = wt / "alphaagent" / "factor" / "mining" / "rsi" / "demo_buggy.py"
        target.write_text(
            "def safe_ratio(a: float, b: float) -> float:\n"
            "    return 0.0 if abs(b) < 1e-12 else a / b\n",
            encoding="utf-8",
        )
        return "patched", "", 0

    outcome = attempt_self_heal(
        finding,
        worktree=mini_git_worktree,
        eval_end="2024-12-31",
        patcher=good_patcher,
        python_exe=sys.executable,
        regression_tests=("tests/test_factor_rsi_demo.py",),
        run_meta_bench=False,
    )
    assert outcome["healed"] is True
    assert outcome["reload_required"] is True
    assert outcome["status"] == "committed"
    assert outcome["commit"]
    assert outcome["touched_files"] == ["alphaagent/factor/mining/rsi/demo_buggy.py"]

    # Subsequent repro in fresh process must now pass GREEN
    rc, _ = run_repro_check(finding["repro_cmd_or_assert"], worktree=mini_git_worktree, python_exe=sys.executable)
    assert rc == 0

    # Ledger markdown report renders cleanly
    md_path = write_self_heal_report(mini_git_worktree, [outcome])
    assert "F_DIV0" in md_path.read_text(encoding="utf-8")


def test_attempt_self_heal_reverts_when_patch_breaks_regression_or_touches_guard(mini_git_worktree: Path):
    finding = {
        "id": "F_BAD",
        "severity": "critical",
        "category": "zero_division",
        "file": "alphaagent/factor/mining/rsi/demo_buggy.py",
        "evidence": "safe_ratio(1.0, 0.0) raises ZeroDivisionError",
        "repro_cmd_or_assert": (
            "from alphaagent.factor.mining.rsi.demo_buggy import safe_ratio; "
            "assert safe_ratio(1.0, 0.0) == 0.0"
        ),
    }

    # Case 1: patcher fixes repro but breaks existing regression test (safe_ratio(6, 2) == 3.0)
    def breaking_patcher(_prompt: str, wt: Path):
        (wt / "alphaagent" / "factor" / "mining" / "rsi" / "demo_buggy.py").write_text(
            "def safe_ratio(a: float, b: float) -> float:\n"
            "    return 0.0\n",
            encoding="utf-8",
        )
        return "broken", "", 0

    out1 = attempt_self_heal(
        finding,
        worktree=mini_git_worktree,
        patcher=breaking_patcher,
        python_exe=sys.executable,
        regression_tests=("tests/test_factor_rsi_demo.py",),
        run_meta_bench=False,
    )
    assert out1["healed"] is False
    assert out1["status"] == "reverted_regression"
    # File must be reverted cleanly
    assert "return a / b" in (mini_git_worktree / "alphaagent/factor/mining/rsi/demo_buggy.py").read_text(encoding="utf-8")

    # Case 2: patcher tries to touch immutable guard policy.py
    def sneaky_patcher(_prompt: str, wt: Path):
        (wt / "alphaagent" / "factor" / "mining" / "rsi" / "policy.py").write_text("# hacked\n", encoding="utf-8")
        return "hacked", "", 0

    out2 = attempt_self_heal(
        finding,
        worktree=mini_git_worktree,
        patcher=sneaky_patcher,
        python_exe=sys.executable,
        regression_tests=("tests/test_factor_rsi_demo.py",),
        run_meta_bench=False,
    )
    assert out2["healed"] is False
    assert out2["status"] == "reverted_policy"
    assert not (mini_git_worktree / "alphaagent/factor/mining/rsi/policy.py").exists()


def test_attempt_self_heal_skips_when_repro_already_passes(mini_git_worktree: Path):
    called = []
    outcome = attempt_self_heal(
        {
            "id": "F_FAKE",
            "severity": "high",
            "category": "hallucination",
            "file": "alphaagent/factor/mining/rsi/demo_buggy.py",
            "evidence": "fake",
            "repro_cmd_or_assert": "assert 1 + 1 == 2",
        },
        worktree=mini_git_worktree,
        patcher=lambda p, w: (called.append(1), ("", "", 0))[1],
        python_exe=sys.executable,
        run_meta_bench=False,
    )
    assert outcome["healed"] is False
    assert outcome["status"] == "not_reproducible"
    assert not called


def test_build_repair_prompt_and_ps1_self_heal_flags():
    prompt = build_repair_prompt(
        {"id": "F1", "file": "scripts/rsi_overnight_step.py", "repro_cmd_or_assert": "assert False"},
        worktree=REPO_ROOT,
        eval_end="2024-12-31",
    )
    assert "NEVER touch Frozen Zone" in prompt
    assert "2024-12-31" in prompt

    ps1 = (REPO_ROOT / "scripts" / "rsi_overnight_runner.ps1").read_text(encoding="utf-8")
    assert "[switch]$SelfHeal" in ps1
    assert "self-heal" in ps1
    assert "SELF-HEAL HOT-RELOAD" in ps1
    assert "QUANT_ARTIFACTS_ROOT" in ps1


def test_run_repro_check_unwraps_python_c_and_blocks_static_snapshot(mini_git_worktree: Path):
    rc, out = run_repro_check('python -c "assert 1 == 1"', worktree=mini_git_worktree, python_exe=sys.executable)
    assert rc == 0

    from alphaagent.factor.mining.rsi.self_heal import prepare_self_heal

    ctx = prepare_self_heal(
        {
            "id": "F_STATIC",
            "severity": "high",
            "category": "evaluation-integrity",
            "file": "alphaagent/factor/mining/rsi/demo_buggy.py",
            "evidence": "static snapshot",
            "repro_cmd_or_assert": 'import json; assert False',
        },
        worktree=mini_git_worktree,
        python_exe=sys.executable,
        run_meta_bench=False,
    )
    assert ctx["ready"] is False
    assert ctx["status"] == "blocked_repro"
