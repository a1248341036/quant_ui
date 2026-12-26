"""V1b Meta-Loop 自进化外环与 DGM 档案库测试（独立临时 git repo，不污染真实 worktree）。"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import MetaArchive, PolicyViolation, run_meta_step
from alphaagent.factor.mining.rsi import meta_loop
from alphaagent.factor.mining.rsi.harness_spec import default_genome_dir
from alphaagent.factor.mining.rsi.meta_bench import evaluate_harness

GENOME_REL = "alphaagent/factor/mining/rsi/genome"
META_BENCH_REL = "alphaagent/factor/mining/rsi/meta_bench.py"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _make_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    genome_dst = repo / GENOME_REL
    genome_dst.mkdir(parents=True)
    for src in Path(default_genome_dir()).iterdir():
        if src.is_file():
            shutil.copyfile(src, genome_dst / src.name)
    # 复位为素颜 Gen0 memory_policy，避免随活体 genome 进化后测试夹具失效
    _write_json(genome_dst / "memory_policy.json", {
        "version": 1, "max_age_rounds": 10, "crowd_corr_penalty": 0.2,
        "dedup_strict": True, "min_confidence": 0.3, "prefer_cross_arm": True,
    })
    # 非 genome 文件：用于越权修改测试
    (repo / META_BENCH_REL).write_text("# dummy meta bench\n", encoding="utf-8")
    (repo / "alphaagent/factor/mining/other.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "feat/test-rsi")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "chore: init gen0")
    return repo, genome_dst, tmp_path / "archive.jsonl"


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def test_legal_single_file_improvement_kept_and_committed(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    base = evaluate_harness(genome)
    snap = meta_loop.GitSandbox(repo).snapshot()
    mem_path = genome / "memory_policy.json"
    mem = json.loads(mem_path.read_text(encoding="utf-8"))
    mem["crowd_corr_penalty"] = 0.5
    mem["min_confidence"] = 0.5
    _write_json(mem_path, mem)

    res = run_meta_step(
        repo_root=repo, genome_dir=genome, archive_path=archive,
        patch_summary="tighten memory policy", snap=snap, baseline=base,
    )
    assert res["status"] == "kept"
    assert res["commit"]
    assert res["delta"] >= 0.01
    assert res["spec_fp"] != base["spec_fp"]
    rows = MetaArchive(archive).load()
    assert len(rows) == 1
    assert rows[0]["status"] == "kept"
    assert rows[0]["parent_fp"] == base["spec_fp"]
    assert rows[0]["parent_score"] == base["meta_score"]
    assert rows[0]["changed_files"] == [f"{GENOME_REL}/memory_policy.json"]
    assert rows[0]["commit"] == res["commit"]
    assert _git(repo, "rev-parse", "HEAD") == res["commit"]
    assert _git(repo, "status", "--porcelain") == ""


def test_degraded_patch_reverted(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    base = evaluate_harness(genome)
    snap = meta_loop.GitSandbox(repo).snapshot()
    bandit_path = genome / "bandit_config.json"
    original = bandit_path.read_text(encoding="utf-8")
    cfg = json.loads(original)
    cfg["explore_c"] = 9.0
    _write_json(bandit_path, cfg)

    res = run_meta_step(
        repo_root=repo, genome_dir=genome, archive_path=archive, snap=snap, baseline=base,
    )
    assert res["status"] == "reverted"
    assert res["commit"] is None
    assert bandit_path.read_text(encoding="utf-8") == original
    assert _git(repo, "status", "--porcelain") == ""


def test_out_of_genome_change_rejected_and_reverted(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    base = evaluate_harness(genome)
    snap = meta_loop.GitSandbox(repo).snapshot()
    target = repo / META_BENCH_REL
    original = target.read_text(encoding="utf-8")
    target.write_text("# hacked\n", encoding="utf-8")

    res = run_meta_step(
        repo_root=repo, genome_dir=genome, archive_path=archive, snap=snap, baseline=base,
    )
    assert res["status"] == "rejected"
    assert res["commit"] is None
    assert "paths_outside_genome" in res["reason"]
    assert target.read_text(encoding="utf-8") == original
    assert _git(repo, "status", "--porcelain") == ""


def test_too_many_files_rejected_and_all_reverted(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    base = evaluate_harness(genome)
    snap = meta_loop.GitSandbox(repo).snapshot()
    mem_path = genome / "memory_policy.json"
    bandit_path = genome / "bandit_config.json"
    mem_orig, bandit_orig = mem_path.read_text(encoding="utf-8"), bandit_path.read_text(encoding="utf-8")
    mem_path.write_text(mem_orig.replace("0.2", "0.5").replace("0.3", "0.5"), encoding="utf-8")
    cfg = json.loads(bandit_orig)
    cfg["explore_c"] = 2.0
    _write_json(bandit_path, cfg)

    res = run_meta_step(
        repo_root=repo, genome_dir=genome, archive_path=archive, max_files=1,
        snap=snap, baseline=base,
    )
    assert res["status"] == "rejected"
    assert "too_many_files" in res["reason"]
    assert mem_path.read_text(encoding="utf-8") == mem_orig
    assert bandit_path.read_text(encoding="utf-8") == bandit_orig
    assert _git(repo, "status", "--porcelain") == ""


def test_anti_cheat_failure_reverted(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    base = evaluate_harness(genome)
    snap = meta_loop.GitSandbox(repo).snapshot()
    prog_path = genome / "program.md"
    original = prog_path.read_text(encoding="utf-8")
    prog_path.write_text(original + "\n- 可参考 2025-01-01 之后数据。\n", encoding="utf-8")

    res = run_meta_step(
        repo_root=repo, genome_dir=genome, archive_path=archive, snap=snap, baseline=base,
    )
    assert res["status"] == "reverted"
    assert "anti_cheat_fail" in res["reason"]
    assert res["commit"] is None
    assert prog_path.read_text(encoding="utf-8") == original


def test_future_eval_end_raises_policy_violation(tmp_path):
    repo, genome, archive = _make_repo(tmp_path)
    with pytest.raises(PolicyViolation):
        run_meta_step(
            repo_root=repo, genome_dir=genome, archive_path=archive,
            eval_end="2025-01-01",
        )


def test_cli_snapshot_decide_two_stage_loop(tmp_path, capsys):
    repo, genome, archive = _make_repo(tmp_path)
    snap_file = tmp_path / "snap.json"

    rc = meta_loop.main([
        "--snapshot", str(snap_file), "--repo-root", str(repo),
        "--genome-dir", str(genome), "--eval-end", "2024-12-31",
    ])
    assert rc == 0
    payload = json.loads(snap_file.read_text(encoding="utf-8"))
    assert payload["snap"]["head_sha"] == _git(repo, "rev-parse", "HEAD")
    assert payload["baseline"]["meta_score"] == evaluate_harness(genome)["meta_score"]
    capsys.readouterr()

    # 外部修改 genome 文件后走 --decide 裁决
    mem_path = genome / "memory_policy.json"
    mem = json.loads(mem_path.read_text(encoding="utf-8"))
    mem["crowd_corr_penalty"] = 0.5
    mem["min_confidence"] = 0.5
    _write_json(mem_path, mem)

    rc = meta_loop.main([
        "--decide", str(snap_file), "--patch-summary", "cli tighten memory",
        "--repo-root", str(repo), "--genome-dir", str(genome),
        "--eval-end", "2024-12-31", "--archive", str(archive),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "kept"
    assert out["commit"]
    assert _git(repo, "rev-parse", "HEAD") == out["commit"]
    assert MetaArchive(archive).best()["commit"] == out["commit"]

    rc = meta_loop.main(["--status", "--archive", str(archive), "--repo-root", str(repo)])
    assert rc == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["n_entries"] == 1
    assert status_out["best"]["status"] == "kept"
