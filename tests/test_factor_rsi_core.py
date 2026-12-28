"""RSI M1 核心守卫测试：policy / sandbox / preflight / fitness。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import (
    FitnessConfig,
    GitSandbox,
    PolicyViolation,
    assert_visible_window,
    is_frozen,
    normalize_relpath,
    preflight_dsl,
    score_batch,
    should_keep,
    validate_paths,
)


# --------------------------------------------------------------------------- policy
def test_policy_frozen_case_and_backslash():
    assert is_frozen("alphaagent/factor/evaluation/x.py")
    assert is_frozen("AlphaAgent\\Factor\\Evaluation\\x.py")
    assert is_frozen("ALPHAAGENT/FACTOR/METRICS/y.py")
    with pytest.raises(PolicyViolation):
        validate_paths("AlphaAgent\\Factor\\Delivery\\delivery_criteria.py")


def test_policy_traversal_and_outside_rejected(tmp_path):
    with pytest.raises(PolicyViolation):
        normalize_relpath("alphaagent/factor/mining/rsi/../../evaluation/x.py", tmp_path)
    with pytest.raises(PolicyViolation):
        validate_paths("alphaagent/factor/mining/rsi/../../../etc/passwd")
    with pytest.raises(PolicyViolation):
        validate_paths("core/backtest.py")
    with pytest.raises(PolicyViolation):
        validate_paths(str(tmp_path.parent / "outside.py"), tmp_path)


def test_policy_evolvable_allowed(tmp_path):
    rel = normalize_relpath(
        "alphaagent\\factor\\mining\\rsi\\policy.py",
        tmp_path,
    )
    assert rel == "alphaagent/factor/mining/rsi/policy.py"
    assert validate_paths(
        ["alphaagent/factor/mining/prompt/modules/a.py"], tmp_path
    ) == ["alphaagent/factor/mining/prompt/modules/a.py"]


def test_policy_visible_window():
    assert assert_visible_window("2024-12-31") == "2024-12-31"
    for bad in ("2025-01-01", "", None, "2024-12-31foo", "  "):
        with pytest.raises(PolicyViolation):
            assert_visible_window(bad)


# --------------------------------------------------------------------------- sandbox
def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True, encoding="utf-8"
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "checkout", "-q", "-b", "feat/rsi-test")
    base = repo / "alphaagent/factor/mining/rsi"
    base.mkdir(parents=True)
    (base / "keep.py").write_text("KEEP = 1\n", encoding="utf-8")
    (base / "victim.py").write_text("VICTIM = 1\n", encoding="utf-8")
    (base / "sub").mkdir()
    (base / "sub/new.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "baseline_untracked.txt").write_text("keep me\n", encoding="utf-8")
    return repo


def test_sandbox_rejects_protected_branch(tmp_path: Path):
    repo = tmp_path / "mainrepo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "commit", "--allow-empty", "-q", "-m", "init")
    _git(repo, "branch", "-m", "main")
    sb = GitSandbox(repo)
    with pytest.raises(PolicyViolation):
        sb.ensure_safe_branch()


def test_sandbox_rejects_outside_paths(git_repo: Path):
    sb = GitSandbox(git_repo)
    with pytest.raises(PolicyViolation):
        sb.apply_and_guard(["core/backtest.py"])
    with pytest.raises(PolicyViolation):
        sb.apply_and_guard(["alphaagent/factor/evaluation/x.py"])


def test_sandbox_revert_restores_all(git_repo: Path):
    sb = GitSandbox(git_repo)
    snap = sb.snapshot()
    base = git_repo / "alphaagent/factor/mining/rsi"

    # 改 tracked
    (base / "keep.py").write_text("KEEP = 999\n", encoding="utf-8")
    # 删 tracked
    (base / "sub/new.py").unlink()
    # 新建 untracked
    (base / "untracked_new.py").write_text("NEW = 1\n", encoding="utf-8")
    # 新建并 staged
    staged_new = base / "staged_new.py"
    staged_new.write_text("STAGED = 1\n", encoding="utf-8")
    _git(git_repo, "add", "--", "alphaagent/factor/mining/rsi/staged_new.py")

    sb.revert(snap)

    assert (base / "keep.py").read_text(encoding="utf-8") == "KEEP = 1\n"
    assert (base / "sub/new.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (base / "untracked_new.py").exists()
    assert not staged_new.exists()
    assert (git_repo / "baseline_untracked.txt").exists()
    # 除保留的原有 untracked 外，工作区与 index 均回到 head
    assert _git(git_repo, "status", "--porcelain").strip() == "?? baseline_untracked.txt"


def test_sandbox_commit_only_given_paths(git_repo: Path):
    sb = GitSandbox(git_repo)
    target = "alphaagent/factor/mining/rsi/keep.py"
    (git_repo / target).write_text("KEEP = 2\n", encoding="utf-8")
    other = git_repo / "alphaagent/factor/mining/rsi/other.py"
    other.write_text("OTHER = 1\n", encoding="utf-8")
    sha = sb.commit("only keep", [target])
    files = _git(git_repo, "show", "--name-only", "--pretty=format:", sha).splitlines()
    assert [f.strip() for f in files if f.strip()] == [target]
    status = _git(git_repo, "status", "--porcelain")
    assert "other.py" in status


# --------------------------------------------------------------------------- preflight
KNOWN_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover",
    "tot_cap",
    "float_cap",
    "industry_sw_l1",
]


def test_preflight_rejects_extra_right_paren():
    res = preflight_dsl("TS_MEAN($close, 5)))", known_columns=KNOWN_COLS)
    assert res["ok"] is False
    assert res["errors"]


def test_preflight_rejects_unknown_operator():
    res = preflight_dsl("FAKE_OP($close, 5)", known_columns=KNOWN_COLS)
    assert res["ok"] is False
    assert any("未知算子" in e for e in res["errors"])


def test_preflight_rejects_unknown_field():
    res = preflight_dsl("TS_MEAN($not_a_real_field, 5)", known_columns=KNOWN_COLS)
    assert res["ok"] is False


def test_preflight_accepts_multi_leg_dsl():
    expr = (
        "NEG(TS_MEAN(CS_GROUP_ZSCORE(TS_EFFICIENCY_RATIO($close, $volume, 20), "
        "$industry_sw_l1), 5)) + REGBETA($close, $amount, 10)"
    )
    res = preflight_dsl(expr, known_columns=KNOWN_COLS)
    assert res["ok"] is True, res["errors"]


def test_preflight_warnings_passthrough(monkeypatch):
    import alphaagent.factor.mining.rsi.preflight as pf

    monkeypatch.setattr(
        pf,
        "precheck_expression",
        lambda text: {"ok": True, "result": {"risks": [{"kind": "high_turnover", "hint": "too fast"}]}},
    )
    res = pf.preflight_dsl("TS_MEAN($close, 5)", known_columns=KNOWN_COLS)
    assert res["ok"] is True
    assert any("high_turnover" in w for w in res["warnings"])


# --------------------------------------------------------------------------- fitness
def test_fitness_blocks_2025():
    with pytest.raises(PolicyViolation):
        score_batch([], eval_end="2025-01-01")
    with pytest.raises(PolicyViolation):
        score_batch([{"fails": []}], eval_end="2025-01-01")


def test_fitness_orthogonal_low_error_beats_crowded_high_error():
    good = [
        {"fails": [], "eval_error": "", "max_prod_corr": 0.05},
        {"fails": [], "eval_error": False, "max_prod_corr": 0.10},
    ]
    bad = [
        {"fails": ["ic_low"], "eval_error": "timeout", "max_prod_corr": 0.85},
        {"fails": [], "eval_error": "boom", "max_prod_corr": 0.95},
    ]
    a = score_batch(good, eval_end="2024-12-31")
    b = score_batch(bad, eval_end="2024-12-31")
    assert a["score"] > b["score"]
    assert a["n_pass"] == 2 and a["n_eval_error"] == 0
    assert b["n_eval_error"] == 2 and b["ortho_bonus"] == 0.0
    assert a["ortho_bonus"] > 0.0


def test_fitness_should_keep_boundary():
    assert should_keep(0.05, 0.04)["keep"] is True
    edge = should_keep(0.05, 0.04, config=FitnessConfig())
    assert edge["keep"] is True  # delta == 0.01
    low = should_keep(0.049, 0.04)
    assert low["keep"] is False
    assert low["delta"] == pytest.approx(0.009)
    assert "reason" in low


def test_fitness_invalid_train_ic_never_passes_or_earns_ortho_bonus():
    nan_res = score_batch(
        [{"fails": [], "train_ic": float("nan"), "max_prod_corr": 0.01}],
        eval_end="2024-12-31",
    )
    assert nan_res["n_pass"] == 0
    assert nan_res["ortho_bonus"] == 0.0
    assert nan_res["score"] == 0.0

    none_res = score_batch(
        [{"fails": [], "train_ic": None, "max_prod_corr": 0.01}],
        eval_end="2024-12-31",
    )
    assert none_res["n_pass"] == 0
    assert none_res["ortho_bonus"] == 0.0

    ok_res = score_batch(
        [{"fails": [], "train_ic": 0.02, "max_prod_corr": 0.10}],
        eval_end="2024-12-31",
    )
    assert ok_res["n_pass"] == 1
    assert ok_res["ortho_bonus"] > 0.0


def test_fitness_empty_batch():
    res = score_batch([], eval_end="2024-12-31", tokens_used=250000)
    assert res["n_total"] == 0
    assert res["pass_rate"] == 0.0
    assert res["ortho_bonus"] == 0.0
    assert res["token_penalty"] == pytest.approx(0.125)
    assert res["score"] == pytest.approx(-0.125)
