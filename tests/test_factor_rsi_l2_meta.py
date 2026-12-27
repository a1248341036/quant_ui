"""L2 meta 代码进化白名单 / 安全回滚测试。"""
from __future__ import annotations

import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import MetaArchive, is_meta_evolvable, meta_code_fingerprint
from alphaagent.factor.mining.rsi import meta_loop
from alphaagent.factor.mining.rsi.policy import META_EVOLVABLE_CODE_FILES

R = "alphaagent/factor/mining/rsi/"
GEN = R + "genome"
BASE = {"meta_score": 0.5, "spec_fp": "base", "tasks": {}, "anti_cheat": {"passed": True}}
_TMP_DIRS: list[Path] = []


def _rmtree(path: Path) -> None:
    def _on_error(func, p, exc_info):
        try:
            Path(p).chmod(stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_on_error)


@pytest.fixture(autouse=True)
def _cleanup_tmp_dirs():
    yield
    while _TMP_DIRS:
        _rmtree(_TMP_DIRS.pop())


def _tmp() -> Path:
    d = Path(tempfile.gettempdir()) / f"rsi_l2_{uuid.uuid4().hex}"
    d.mkdir(parents=True, exist_ok=True)
    _TMP_DIRS.append(d)
    return d

def _git(repo: Path, *a: str) -> str:
    p = subprocess.run(["git", *a], cwd=str(repo), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()

def _repo() -> Path:
    repo = _tmp() / "repo"
    (repo / GEN).mkdir(parents=True)
    (repo / GEN / "memory_policy.json").write_text("{}\n", encoding="utf-8")
    (repo / (R + "reducer.py")).write_text("x = 1\n", encoding="utf-8")
    (repo / (R + "meta_bench.py")).write_text("# bench\n", encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "feat/test")
    _git(repo, "config", "user.email", "t@e.com")
    _git(repo, "config", "user.name", "T")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo

def _ev(score: float):
    return lambda g, eval_end=None: {
        "meta_score": score, "spec_fp": f"fp{score}", "tasks": {},
        "anti_cheat": {"passed": True}}

def _step(repo: Path, mode: str, evaluator, safety=None):
    archive = _tmp() / "archive.jsonl"
    res = meta_loop.run_meta_step(
        repo_root=repo, genome_dir=repo / GEN, archive_path=archive,
        snap=meta_loop.GitSandbox(repo).snapshot(), baseline=BASE,
        mode=mode, evaluator=evaluator, safety_runner=safety)
    return res, MetaArchive(archive).load()

def test_is_meta_evolvable_modes():
    assert is_meta_evolvable(GEN + "/memory_policy.json", "genome")
    assert not is_meta_evolvable(META_EVOLVABLE_CODE_FILES[0], "genome")
    assert is_meta_evolvable(META_EVOLVABLE_CODE_FILES[0], "code")
    assert not is_meta_evolvable(GEN + "/memory_policy.json", "code")
    assert is_meta_evolvable(GEN + "/x.json", "auto")
    assert is_meta_evolvable(META_EVOLVABLE_CODE_FILES[1], "auto")
    bad = [R + "meta_bench.py", R + "meta_bench_d.py", R + "policy.py", R + "preflight.py",
           R + "bench_data/real_gate8_2020_2024.json",
           "alphaagent/factor/stacking/significance.py"]
    for m in ("genome", "code", "auto"):
        for p in bad:
            assert not is_meta_evolvable(p, m), (m, p)
    with pytest.raises(ValueError):
        is_meta_evolvable(GEN + "/x.json", "weird")

def test_genome_mode_rejects_reducer():
    repo = _repo()
    reducer = repo / (R + "reducer.py")
    reducer.write_text("x = 2\n", encoding="utf-8")
    res, _ = _step(repo, "genome", _ev(0.9))
    assert res["status"] == "rejected" and "paths_outside_whitelist" in res["reason"]
    assert reducer.read_text(encoding="utf-8") == "x = 1\n"

def test_code_mode_rejects_meta_bench():
    repo = _repo()
    bench = repo / (R + "meta_bench.py")
    bench.write_text("# hacked\n", encoding="utf-8")
    res, _ = _step(repo, "code", _ev(0.9))
    assert res["status"] == "rejected" and "paths_outside_whitelist" in res["reason"]
    assert bench.read_text(encoding="utf-8") == "# bench\n"

def test_code_mode_safety_failure_reverted():
    repo = _repo()
    reducer = repo / (R + "reducer.py")
    reducer.write_text("x = 2\n", encoding="utf-8")
    res, _ = _step(repo, "code", _ev(0.6),
                   safety=lambda root: {"ok": False, "rc": 1, "tail": "boom"})
    assert res["status"] == "reverted" and "safety_tests_failed" in res["reason"]
    assert reducer.read_text(encoding="utf-8") == "x = 1\n"

def test_code_mode_keep_with_safety_ok():
    repo = _repo()
    (repo / (R + "reducer.py")).write_text("x = 2\n", encoding="utf-8")
    safety = {"ok": True, "rc": 0, "tail": "ok"}
    res, rows = _step(repo, "code", _ev(0.6), safety=lambda root: safety)
    assert res["status"] == "kept" and res["commit"]
    assert _git(repo, "rev-parse", "HEAD") == res["commit"]
    row = rows[0]
    assert row["mode"] == "code" and row["safety_tests"] == safety
    assert row["code_fp"] == meta_code_fingerprint(repo)
