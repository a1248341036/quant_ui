"""RSI L3 code-level self-heal loop: RED repro -> sandboxed code patch -> 4-lock gate -> commit.

Strictly isolated to a non-main git worktree branch (enforced via GitSandbox).
Never touches Frozen Zone paths or its own safety/benchmark guardrails.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from alphaagent.factor.mining.rsi.policy import (
    PolicyViolation,
    assert_visible_window,
    is_frozen,
    normalize_relpath,
)
from alphaagent.factor.mining.rsi.sandbox import GitSandbox

_IMMUTABLE_GUARDS = frozenset({
    "alphaagent/factor/mining/rsi/policy.py",
    "alphaagent/factor/mining/rsi/sandbox.py",
    "alphaagent/factor/mining/rsi/self_heal.py",
    "alphaagent/factor/mining/rsi/meta_bench.py",
    "alphaagent/factor/mining/rsi/meta_bench_d.py",
})
_ALLOWED_PREFIXES = ("alphaagent/factor/mining/rsi/",)
_ALLOWED_EXACT = frozenset({"scripts/rsi_overnight_step.py"})
_ALLOWED_TEST_RE = re.compile(r"^tests/test_factor_rsi_[a-z0-9_]+\.py$")
_DANGEROUS_REPRO_TOKENS = (
    "os.system",
    "subprocess",
    "shutil.rmtree",
    "rm -rf",
    "git push",
    "git reset",
    "unlink(",
    "rmdir(",
)
_DEFAULT_REGRESSION_TESTS = (
    "tests/test_factor_rsi_resident.py",
    "tests/test_factor_rsi_v3_trace_auditor.py",
    "tests/test_factor_rsi_self_heal.py",
)

PatcherFn = Callable[[str, Path], tuple[str, str, int]]


def is_self_heal_allowed(path: str | Path, repo_root: Path | None = None) -> bool:
    """Return True iff path is an allowed non-frozen, non-guard L3 repair target."""
    try:
        rel = normalize_relpath(path, repo_root)
    except PolicyViolation:
        return False
    low = rel.lower()
    if is_frozen(rel) or low in _IMMUTABLE_GUARDS:
        return False
    if low in _ALLOWED_EXACT:
        return True
    if any(low.startswith(p) for p in _ALLOWED_PREFIXES):
        return True
    return bool(_ALLOWED_TEST_RE.match(low))


def validate_self_heal_paths(paths: list[str], repo_root: Path) -> list[str]:
    """Validate every path against the L3 whitelist; raise PolicyViolation on any violation."""
    out: list[str] = []
    for p in paths:
        rel = normalize_relpath(p, repo_root)
        if not is_self_heal_allowed(rel, repo_root):
            raise PolicyViolation(f"L3 self-heal 拒绝修改受保护/越界路径: {rel}")
        out.append(rel)
    return out


def _git(worktree: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(worktree),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _touched_files(worktree: Path) -> list[str]:
    out = _git(worktree, "status", "--porcelain")
    files: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        raw = line[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        raw = raw.strip('"').replace("\\", "/")
        if raw and not raw.endswith("/"):
            files.append(raw)
    return sorted(set(files))


def revert_worktree(worktree: Path, snap: dict[str, Any]) -> None:
    """Atomically revert all tracked edits and newly created untracked files since snap."""
    GitSandbox(worktree).ensure_safe_branch()
    head_sha = str(snap["head_sha"])
    baseline_untracked = set(snap.get("untracked") or set())

    # Unstage and delete newly added staged files
    staged_new = _git(worktree, "diff", "--cached", "--name-only", "--diff-filter=A", head_sha)
    for rel in [x.strip().replace("\\", "/") for x in staged_new.splitlines() if x.strip()]:
        _git(worktree, "reset", "-q", "HEAD", "--", rel)
        fp = worktree / rel
        if fp.is_file() or fp.is_symlink():
            fp.unlink()

    # Delete newly created untracked files
    cur_untracked_out = _git(worktree, "ls-files", "--others", "--exclude-standard")
    cur_untracked = {
        line.strip().replace("\\", "/") for line in cur_untracked_out.splitlines() if line.strip()
    }
    for rel in sorted(cur_untracked - baseline_untracked):
        fp = worktree / rel
        if fp.is_file() or fp.is_symlink():
            fp.unlink()

    # Restore all modified/deleted tracked files
    changed = _git(worktree, "diff", "--name-only", "--diff-filter=MDRT", head_sha)
    for rel in [x.strip().replace("\\", "/") for x in changed.splitlines() if x.strip()]:
        _git(worktree, "checkout", head_sha, "--", rel)


def _worktree_env(worktree: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(worktree)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _sys_path_bootstrap(worktree: Path, main_repo_root: Path | None = None) -> str:
    wt = str(worktree.resolve())
    drop_paths = {str(p.resolve()).lower() for p in worktree.resolve().parents}
    if main_repo_root:
        drop_paths.add(str(main_repo_root.resolve()).lower())
    return (
        "import sys; "
        f"wt = {wt!r}; "
        f"drops = {sorted(drop_paths)!r}; "
        "sys.path = [wt] + [p for p in sys.path if p.lower() != wt.lower() and p.lower() not in drops]; "
    )


def run_repro_check(
    repro_cmd: str,
    *,
    worktree: Path,
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    timeout_s: int = 45,
) -> tuple[int, str]:
    """Run a proof-by-reproduction assertion/pytest command safely without shell=True."""
    raw = str(repro_cmd or "").strip()
    if not raw:
        return 2, "empty repro_cmd_or_assert"
    low = raw.lower()
    for bad in _DANGEROUS_REPRO_TOKENS:
        if bad in low:
            return 2, f"blocked dangerous token in repro command: {bad}"

    py = python_exe or sys.executable
    boot = _sys_path_bootstrap(worktree, main_repo_root)

    # Unwrap `python -c "..."` / `python3 -c "..."` so shell-wrapped snippets run cleanly.
    stripped = raw
    m_py_c = re.match(r"^(?:python3?|py)\s+-c\s+(.+)$", stripped, flags=re.S)
    if m_py_c:
        arg = m_py_c.group(1).strip()
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in ("'", '"'):
            stripped = arg[1:-1]
        else:
            try:
                toks = shlex.split(arg, posix=True)
                stripped = toks[0] if toks else arg
            except ValueError:
                stripped = arg

    # Detect pytest invocation vs Python snippet
    if stripped.startswith(("pytest ", "python -m pytest ", "python3 -m pytest ")):
        tokens = shlex.split(stripped, posix=True)
        if tokens[0].startswith("python") and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
            pytest_args = tokens[3:]
        else:
            pytest_args = tokens[1:]
        for tok in pytest_args:
            if ".." in tok.replace("\\", "/").split("/"):
                return 2, f"blocked path traversal in pytest args: {tok}"
        wt_str = str(worktree.resolve())
        cfg = str(worktree / "pytest.ini") if (worktree / "pytest.ini").is_file() else os.devnull
        code = (
            boot
            + f"import pytest; raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', '-c', {cfg!r}, '--rootdir', {wt_str!r}, '-o', 'pythonpath=' + {wt_str!r}] + {pytest_args!r}))"
        )
    else:
        code = boot + stripped

    try:
        proc = subprocess.run(
            [py, "-c", code],
            cwd=str(worktree),
            env=_worktree_env(worktree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return int(proc.returncode), out[-1200:]
    except subprocess.TimeoutExpired:
        return 124, f"repro timed out after {timeout_s}s"


def evaluate_task_d_in_worktree(
    worktree: Path,
    *,
    eval_end: str = "2024-12-31",
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    timeout_s: int = 90,
) -> float:
    """Run Task D real 2020-2024 market-replay meta-benchmark in an isolated subprocess."""
    eval_end_norm = assert_visible_window(eval_end)
    py = python_exe or sys.executable
    boot = _sys_path_bootstrap(worktree, main_repo_root)
    code = (
        boot
        + "import json; "
        + "from alphaagent.factor.mining.rsi.harness_spec import load_genome; "
        + "from alphaagent.factor.mining.rsi.meta_bench_d import evaluate_task_d; "
        + f"task, _ = evaluate_task_d(load_genome(), eval_end={eval_end_norm!r}); "
        + "print(json.dumps({'score': float(task['score'])}))"
    )
    proc = subprocess.run(
        [py, "-c", code],
        cwd=str(worktree),
        env=_worktree_env(worktree),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"meta_bench_d failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    last = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()][-1]
    return float(json.loads(last)["score"])


def run_regression_gate(
    worktree: Path,
    *,
    touched_files: list[str],
    regression_tests: tuple[str, ...] = _DEFAULT_REGRESSION_TESTS,
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    timeout_s: int = 180,
) -> tuple[bool, str]:
    """Run py_compile + pytest regression gate inside worktree."""
    py = python_exe or sys.executable
    py_files = [f for f in touched_files if f.endswith(".py") and (worktree / f).is_file()]
    if py_files:
        cp = subprocess.run(
            [py, "-m", "py_compile", *py_files],
            cwd=str(worktree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if cp.returncode != 0:
            return False, f"py_compile failed: {(cp.stderr or cp.stdout)[-600:]}"

    test_targets = [t for t in regression_tests if (worktree / t).is_file()]
    for f in touched_files:
        if f.startswith("tests/test_") and f.endswith(".py") and (worktree / f).is_file():
            if f not in test_targets:
                test_targets.append(f)
    if not test_targets:
        return True, "no regression test targets present"

    boot = _sys_path_bootstrap(worktree, main_repo_root)
    wt_str = str(worktree.resolve())
    cfg = str(worktree / "pytest.ini") if (worktree / "pytest.ini").is_file() else os.devnull
    code = (
        boot
        + f"import pytest; raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', '-c', {cfg!r}, '--rootdir', {wt_str!r}, '-o', 'pythonpath=' + {wt_str!r}] + {test_targets!r}))"
    )
    try:
        proc = subprocess.run(
            [py, "-c", code],
            cwd=str(worktree),
            env=_worktree_env(worktree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, out[-1000:]
    except subprocess.TimeoutExpired:
        return False, f"regression pytest timed out after {timeout_s}s"


def build_repair_prompt(finding: dict[str, Any], *, worktree: Path, eval_end: str = "2024-12-31") -> str:
    """Build a bounded, minimal-diff L3 code repair brief for dsh headless."""
    assert_visible_window(eval_end)
    return "\n".join([
        f"# L3 Self-Heal Code Repair Task (worktree: {worktree})",
        "",
        "You are fixing ONE verified defect inside an isolated git evolution worktree.",
        f"- Finding ID: {finding.get('id')}",
        f"- Severity: {finding.get('severity')}",
        f"- Category: {finding.get('category')}",
        f"- Target file: {finding.get('file')}",
        f"- Verified evidence: {finding.get('evidence')}",
        f"- Failing reproduction check (MUST pass after your fix): `{finding.get('repro_cmd_or_assert')}`",
        f"- Proposed minimal fix: {finding.get('proposed_minimal_fix')}",
        "",
        "## Hard Rules",
        "- Apply the SMALLEST possible root-cause fix directly in the target file.",
        "- You may also add a concise regression test in `tests/test_factor_rsi_*.py`.",
        "- NEVER touch Frozen Zone files (`alphaagent/factor/evaluation/`, `alphaagent/factor/metrics/`, `delivery_criteria.py`, `stacking/`, `research_spec.py`).",
        "- NEVER touch safety guardrails (`policy.py`, `sandbox.py`, `self_heal.py`, `meta_bench.py`, `meta_bench_d.py`).",
        f"- Visible window cutoff is strictly {eval_end}; never access 2025+ data.",
        "- Do NOT run `git commit`, `git merge`, or `git push`; the host gate verifies and commits.",
    ])


def invoke_dsh_patcher(prompt: str, worktree: Path, *, timeout_s: int = 240) -> tuple[str, str, int]:
    """Run dsh headless inside the isolated evolution worktree to apply a minimal code fix."""
    dsh_bin_js = (
        Path(os.environ.get("APPDATA", ""))
        / "npm"
        / "node_modules"
        / "@deepseek-ai"
        / "dsh"
        / "lib"
        / "bin.js"
    )
    node_exe = shutil.which("node")
    if node_exe and dsh_bin_js.is_file():
        cmd = [node_exe, str(dsh_bin_js), "headless", prompt]
    else:
        cmd = [shutil.which("dsh") or "dsh", "headless", prompt]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(worktree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.stdout or "", proc.stderr or "", int(proc.returncode)
    except subprocess.TimeoutExpired:
        return "", f"dsh patcher timeout after {timeout_s}s", 124
    except FileNotFoundError as exc:
        return "", f"dsh not found: {exc}", 127


def prepare_self_heal(
    finding: dict[str, Any],
    *,
    worktree: Path,
    eval_end: str = "2024-12-31",
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    run_meta_bench: bool = True,
) -> dict[str, Any]:
    """Stages 1-2: validate branch/target, prove RED repro, snapshot, and build repair prompt."""
    eval_end_norm = assert_visible_window(eval_end)
    wt = Path(worktree).resolve()
    sb = GitSandbox(wt)
    branch = sb.ensure_safe_branch()

    fid = str(finding.get("id") or "finding")
    target = str(finding.get("file") or "").strip()
    repro = str(finding.get("repro_cmd_or_assert") or "").strip()
    base: dict[str, Any] = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "id": fid,
        "branch": branch,
        "file": target,
        "category": str(finding.get("category") or "unknown"),
        "severity": str(finding.get("severity") or "medium"),
        "ready": False,
        "healed": False,
        "reload_required": False,
        "status": "skipped",
        "reason": "",
        "commit": None,
        "touched_files": [],
        "task_d_before": None,
        "task_d_after": None,
        "eval_end": eval_end_norm,
        "finding": dict(finding),
    }

    if not is_self_heal_allowed(target, wt):
        base["status"] = "blocked_policy"
        base["reason"] = f"disallowed target path: {target}"
        return base

    red_rc, red_out = run_repro_check(
        repro, worktree=wt, python_exe=python_exe, main_repo_root=main_repo_root
    )
    if red_rc == 0:
        base["status"] = "not_reproducible"
        base["reason"] = "repro already passed before patching (no RED light)"
        return base
    if red_rc == 2 and red_out.startswith(("blocked dangerous", "empty repro")):
        base["status"] = "blocked_repro"
        base["reason"] = red_out
        return base
    if "SyntaxError:" in red_out or "IndentationError:" in red_out:
        base["status"] = "blocked_repro"
        base["reason"] = f"malformed repro command (syntax error): {red_out[-240:]}"
        return base
    if not any(tok in repro for tok in ("from alphaagent", "import alphaagent", "from scripts", "import scripts", "pytest ")):
        base["status"] = "blocked_repro"
        base["reason"] = "repro does not import/test target Python code (static snapshot check)"
        return base

    snap = sb.snapshot()
    base["snap"] = {"head_sha": snap["head_sha"], "untracked": sorted(snap["untracked"])}
    if run_meta_bench:
        base["task_d_before"] = evaluate_task_d_in_worktree(
            wt, eval_end=eval_end_norm, python_exe=python_exe, main_repo_root=main_repo_root
        )
    base["prompt"] = build_repair_prompt(finding, worktree=wt, eval_end=eval_end_norm)
    base["ready"] = True
    base["status"] = "ready"
    return base


def _safe_repro_test_path(worktree: Path, finding_id: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", str(finding_id or "finding").lower()).strip("_")[:40] or "finding"
    return Path(worktree) / "tests" / f"test_factor_rsi_repro_{slug}.py"


def materialize_repro_test(finding: dict[str, Any], *, worktree: Path) -> str | None:
    """AutoCodeRover-style standalone reproducer_<id>.py test file for behavioral assertions.

    Returns repo-relative path if created (must stay under tests/test_factor_rsi_*.py),
    or None if the finding already uses a pytest invocation.
    """
    repro = str(finding.get("repro_cmd_or_assert") or "").strip()
    if not repro or repro.startswith(("pytest ", "python -m pytest ", "python3 -m pytest ")):
        return None
    test_path = _safe_repro_test_path(worktree, str(finding.get("id") or "finding"))
    rel = test_path.relative_to(Path(worktree).resolve()).as_posix()
    body = [
        f'"""Auto-generated L3 reproducer for finding {finding.get("id")}."""',
        "from __future__ import annotations",
        "",
        "def test_repro():",
    ]
    for ln in repro.splitlines():
        body.append(f"    {ln}")
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return rel


def build_retry_feedback_prompt(base_prompt: str, *, attempt: int, status: str, feedback: str) -> str:
    """AutoCodeRover add_feedback-style retry prompt carrying the exact gate failure traceback."""
    return (
        f"{base_prompt}\n\n"
        f"## Retry Feedback (attempt {attempt} failed: `{status}`)\n"
        "Your previous patch did not pass the verification gate. Fix the root cause below without weakening tests or touching guardrails:\n"
        "```\n"
        f"{str(feedback or '')[-1200:]}\n"
        "```\n"
    )


def verify_and_commit_self_heal(
    ctx: dict[str, Any],
    *,
    worktree: Path,
    patch_rc: int = 0,
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    regression_tests: tuple[str, ...] = _DEFAULT_REGRESSION_TESTS,
    run_meta_bench: bool = True,
    max_task_d_drop: float = 1e-4,
    keep_on_fail: bool = False,
) -> dict[str, Any]:
    """Stages 4-5: whitelist check, 4-lock gate, atomic revert on fail, or commit + hot-reload.

    When keep_on_fail=True (AutoCodeRover feedback-retry loop), policy violations still
    revert immediately, while test/RED/meta_bench failures leave edits for the next retry.
    """
    wt = Path(worktree).resolve()
    GitSandbox(wt).ensure_safe_branch()
    eval_end_norm = assert_visible_window(ctx.get("eval_end") or "2024-12-31")
    snap = ctx["snap"]
    finding = ctx["finding"]
    fid = str(ctx.get("id") or "finding")
    target = str(ctx.get("file") or "").strip()
    repro = str(finding.get("repro_cmd_or_assert") or "").strip()

    result = {k: v for k, v in ctx.items() if k not in ("snap", "prompt", "finding", "ready")}
    touched = _touched_files(wt)
    result["touched_files"] = touched
    if not touched:
        result["status"] = "no_changes"
        result["reason"] = f"patcher exited rc={patch_rc} without editing any files"
        return result

    try:
        safe_files = validate_self_heal_paths(touched, wt)
    except PolicyViolation as exc:
        revert_worktree(wt, snap)
        result["status"] = "reverted_policy"
        result["reason"] = str(exc)
        return result

    def _fail(status: str, reason: str) -> dict[str, Any]:
        if not keep_on_fail:
            revert_worktree(wt, snap)
            result["status"] = status
        else:
            result["status"] = status.replace("reverted_", "retry_")
        result["reason"] = reason
        return result

    reg_ok, reg_out = run_regression_gate(
        wt,
        touched_files=safe_files,
        regression_tests=regression_tests,
        python_exe=python_exe,
        main_repo_root=main_repo_root,
    )
    if not reg_ok:
        return _fail("reverted_regression", reg_out[-600:])

    green_rc, green_out = run_repro_check(
        repro, worktree=wt, python_exe=python_exe, main_repo_root=main_repo_root
    )
    if green_rc != 0:
        return _fail("reverted_still_red", f"repro still failed rc={green_rc}: {green_out[-500:]}")

    if run_meta_bench:
        try:
            after_d = evaluate_task_d_in_worktree(
                wt, eval_end=eval_end_norm, python_exe=python_exe, main_repo_root=main_repo_root
            )
        except Exception as exc:
            return _fail("reverted_meta_bench_error", str(exc)[-500:])
        result["task_d_after"] = after_d
        before_d = float(result["task_d_before"])
        if after_d < before_d - max_task_d_drop:
            return _fail(
                "reverted_meta_bench_regression",
                f"meta_bench_d regressed: {before_d:.4f} -> {after_d:.4f}",
            )

    repro_rel = materialize_repro_test(finding, worktree=wt)
    if repro_rel and is_self_heal_allowed(repro_rel, wt) and repro_rel not in safe_files:
        safe_files.append(repro_rel)
        result["repro_test_file"] = repro_rel

    for rel in safe_files:
        _git(wt, "add", "--", rel)
    td_tag = (
        f" task_d={result['task_d_before']:.4f}->{result['task_d_after']:.4f}"
        if result["task_d_before"] is not None and result["task_d_after"] is not None
        else ""
    )
    msg = (
        f"fix(rsi-self-heal): [{fid}] {result['category']} in {target} "
        f"(RED->GREEN{td_tag})"
    )
    _git(wt, "commit", "-m", msg, "--", *safe_files)
    sha = _git(wt, "rev-parse", "--short", "HEAD").strip()

    result["healed"] = True
    result["reload_required"] = True
    result["status"] = "committed"
    result["commit"] = sha
    result["reason"] = "passed RED->GREEN, py_compile, regression pytest, and meta_bench_d"
    return result


def attempt_self_heal(
    finding: dict[str, Any],
    *,
    worktree: Path,
    eval_end: str = "2024-12-31",
    patcher: PatcherFn | None = None,
    python_exe: str | None = None,
    main_repo_root: Path | None = None,
    regression_tests: tuple[str, ...] = _DEFAULT_REGRESSION_TESTS,
    run_meta_bench: bool = True,
    max_task_d_drop: float = 1e-4,
) -> dict[str, Any]:
    """Execute the full 5-stage proof-carrying L3 self-heal cycle for one finding."""
    ctx = prepare_self_heal(
        finding,
        worktree=worktree,
        eval_end=eval_end,
        python_exe=python_exe,
        main_repo_root=main_repo_root,
        run_meta_bench=run_meta_bench,
    )
    if not ctx.get("ready"):
        return {k: v for k, v in ctx.items() if k not in ("snap", "prompt", "finding", "ready")}

    wt = Path(worktree).resolve()
    patch_fn = patcher or invoke_dsh_patcher
    try:
        _out, _err, patch_rc = patch_fn(ctx["prompt"], wt)
    except Exception as exc:
        revert_worktree(wt, ctx["snap"])
        out = {k: v for k, v in ctx.items() if k not in ("snap", "prompt", "finding", "ready")}
        out["status"] = "patcher_error"
        out["reason"] = f"patcher exception: {exc}"
        return out

    return verify_and_commit_self_heal(
        ctx,
        worktree=wt,
        patch_rc=patch_rc,
        python_exe=python_exe,
        main_repo_root=main_repo_root,
        regression_tests=regression_tests,
        run_meta_bench=run_meta_bench,
        max_task_d_drop=max_task_d_drop,
    )


def write_self_heal_report(state_dir: Path, ledger_rows: list[dict[str, Any]]) -> Path:
    """Write a concise markdown report of all autonomous L3 self-heal attempts."""
    out = Path(state_dir) / "SELF_HEAL_REPORT.md"
    committed = [r for r in ledger_rows if r.get("healed")]
    lines = [
        "# RSI L3 代码级自修复台账（Self-Heal Ledger）",
        "",
        f"- 累计尝试：{len(ledger_rows)} 次 | 成功提交并热重载：**{len(committed)}** 次",
        "",
    ]
    if not ledger_rows:
        lines.append("（尚未触发 L3 代码级自修复。）")
    else:
        lines += [
            "| 时间 | Finding | 文件 | 状态 | Commit | Task D | 说明 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in ledger_rows[-20:]:
            td = (
                f"{r.get('task_d_before'):.4f}->{r.get('task_d_after'):.4f}"
                if r.get("task_d_before") is not None and r.get("task_d_after") is not None
                else "-"
            )
            reason = str(r.get("reason") or "").replace("|", "\\|")[:80]
            lines.append(
                f"| {r.get('ts')} | `{r.get('id')}` | `{r.get('file')}` | "
                f"`{r.get('status')}` | `{r.get('commit') or '-'}` | {td} | {reason} |"
            )
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out
