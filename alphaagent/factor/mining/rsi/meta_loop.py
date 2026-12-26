"""V1b Meta-Loop：递归自进化外环与 DGM 式血缘档案库。"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

from alphaagent.factor.mining.rsi.harness_spec import default_genome_dir
from alphaagent.factor.mining.rsi.meta_bench import evaluate_harness, format_meta_diagnosis
from alphaagent.factor.mining.rsi.policy import (
    PolicyViolation, assert_visible_window, normalize_relpath, validate_paths,
)
from alphaagent.factor.mining.rsi.sandbox import GitSandbox

class MetaArchive:
    """JSONL 持久化血缘档案。"""
    def __init__(self, path):
        self.path = Path(path)
    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return rows
    def append(self, entry: dict) -> dict:
        rec = dict(entry)
        rec.setdefault("ts", _dt.datetime.now(_dt.timezone.utc).isoformat())
        if rec.get("gen") is None:
            gens = [r.get("gen") for r in self.load() if isinstance(r.get("gen"), int)]
            rec["gen"] = max(gens) + 1 if gens else 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec
    def best(self) -> dict | None:
        rows = [r for r in self.load() if r.get("status") in ("kept", "baseline")]
        return max(rows, key=lambda r: float(r.get("meta_score") or 0.0)) if rows else None

def _genome_only_paths(changed_paths, genome_rel_prefix) -> list[str]:
    prefix = str(genome_rel_prefix or "").replace("\\", "/").strip("/")
    if not prefix:
        return list(changed_paths)
    return [p for p in changed_paths if not normalize_relpath(p).startswith(prefix + "/")]

def _changed_since_snapshot(sandbox: GitSandbox, snap: dict) -> list[str]:
    out = sandbox._git("diff", "--name-only", snap["head_sha"])
    tracked = {x.strip().replace("\\", "/") for x in out.splitlines() if x.strip()}
    baseline = {str(p).replace("\\", "/") for p in snap.get("untracked", [])}
    return sorted(tracked | (sandbox._untracked() - baseline))

def _genome_prefix(repo_root, genome_dir) -> str:
    try:
        rel = Path(genome_dir).resolve().relative_to(Path(repo_root).resolve())
    except ValueError as exc:
        raise PolicyViolation(f"genome_dir 不在仓库内: {genome_dir}") from exc
    return rel.as_posix().strip("/")

def _scores(res: dict) -> dict:
    return {k: (v or {}).get("score") for k, v in (res.get("tasks") or {}).items()}

def run_meta_step(
    *, repo_root, genome_dir, proposer=None, eval_end="2024-12-31", archive_path=None,
    min_delta=0.01, max_files=1, patch_summary="", commit_on_keep=True, snap=None, baseline=None,
) -> dict:
    assert_visible_window(eval_end)
    sandbox = GitSandbox(repo_root)
    sandbox.ensure_safe_branch()
    genome = Path(genome_dir).resolve()
    prefix = _genome_prefix(repo_root, genome)
    archive = MetaArchive(archive_path or (Path(repo_root) / "artifacts/alphaagent/rsi_meta_archive.jsonl"))
    if baseline is None:
        baseline = evaluate_harness(genome, eval_end=eval_end)
    if snap is None:
        snap = sandbox.snapshot()
    if proposer is not None:
        proposer(format_meta_diagnosis(baseline), genome)

    changed = _changed_since_snapshot(sandbox, snap)
    base_score = float(baseline.get("meta_score") or 0.0)
    candidate, commit_sha, meta_score, delta = None, None, base_score, 0.0
    spec_fp, task_scores = baseline.get("spec_fp"), _scores(baseline)
    status, reason = "noop", "no_changes"
    if changed:
        bad, violation = _genome_only_paths(changed, prefix), ""
        if bad:
            violation = f"paths_outside_genome: {bad}"
        else:
            try:
                validate_paths(changed, repo_root=repo_root)
            except PolicyViolation as exc:
                violation = f"policy_violation: {exc}"
            if not violation and len(changed) > int(max_files):
                violation = f"too_many_files: {len(changed)} > {max_files}"
        if violation:
            sandbox.revert(snap)
            status, reason = "rejected", violation
        else:
            candidate = evaluate_harness(genome, eval_end=eval_end)
            meta_score = float(candidate.get("meta_score") or 0.0)
            delta = round(meta_score - base_score, 6)
            spec_fp, task_scores = candidate.get("spec_fp"), _scores(candidate)
            ac = candidate.get("anti_cheat") or {}
            if ac.get("passed") and meta_score >= base_score + float(min_delta):
                status, reason = "kept", "score_improved"
                if commit_on_keep:
                    commit_sha = sandbox.commit(
                        f"chore(rsi-meta): gen {delta:+.4f} {patch_summary}".strip(), changed)
            else:
                sandbox.revert(snap, target_paths=changed)
                status = "reverted"
                reason = (f"anti_cheat_fail: {(ac.get('issues') or [])[:2]}" if not ac.get("passed")
                          else f"score_not_improved: delta={delta:+.4f} < min_delta={min_delta}")
    rec = archive.append({
        "parent_fp": baseline.get("spec_fp"), "spec_fp": spec_fp,
        "parent_score": base_score, "meta_score": meta_score, "delta": delta,
        "task_scores": task_scores, "status": status, "reason": reason,
        "changed_files": changed, "patch_summary": patch_summary, "commit": commit_sha,
    })
    return {**rec, "baseline": baseline, "candidate": candidate,
            "snapshot": {"head_sha": snap["head_sha"], "untracked": sorted(snap.get("untracked", []))}}

def _load_snap_file(path) -> tuple[dict, dict | None]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    snap = data.get("snap") or data
    return {"head_sha": snap["head_sha"], "untracked": set(snap.get("untracked", []))}, data.get("baseline")

def _paths(args) -> tuple[Path, Path, Path]:
    repo_root = Path(args.repo_root).resolve()
    local_genome = repo_root / "alphaagent/factor/mining/rsi/genome"
    genome_dir = (Path(args.genome_dir).resolve() if args.genome_dir
                  else (local_genome if local_genome.exists() else default_genome_dir()))
    return repo_root, genome_dir, args.archive or (repo_root / "artifacts/alphaagent/rsi_meta_archive.jsonl")

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RSI Meta-Loop CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--eval", action="store_true")
    group.add_argument("--snapshot", metavar="SNAP_JSON")
    group.add_argument("--decide", metavar="SNAP_JSON")
    group.add_argument("--status", action="store_true")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--genome-dir", default=None)
    parser.add_argument("--eval-end", default="2024-12-31")
    parser.add_argument("--archive", default=None)
    parser.add_argument("--min-delta", type=float, default=0.01)
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--patch-summary", default="")
    parser.add_argument("--no-commit", action="store_true")
    args = parser.parse_args(argv)
    repo_root, genome_dir, archive_path = _paths(args)
    if args.eval:
        print(format_meta_diagnosis(evaluate_harness(genome_dir, eval_end=args.eval_end)))
        return 0
    if args.snapshot:
        sandbox = GitSandbox(repo_root)
        sandbox.ensure_safe_branch()
        baseline = evaluate_harness(genome_dir, eval_end=args.eval_end)
        snap = sandbox.snapshot()
        target = Path(args.snapshot)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"snap": {"head_sha": snap["head_sha"], "untracked": sorted(snap["untracked"])},
                   "baseline": baseline, "eval_end": args.eval_end}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"snapshot": str(target), "meta_score": baseline.get("meta_score"),
                          "spec_fp": baseline.get("spec_fp"), "head_sha": snap["head_sha"]},
                         ensure_ascii=False))
        return 0
    if args.decide:
        snap, baseline = _load_snap_file(args.decide)
        res = run_meta_step(
            repo_root=repo_root, genome_dir=genome_dir, eval_end=args.eval_end,
            archive_path=archive_path, min_delta=args.min_delta, max_files=args.max_files,
            patch_summary=args.patch_summary, commit_on_keep=not args.no_commit,
            snap=snap, baseline=baseline)
        keys = ("gen", "status", "reason", "delta", "parent_fp", "spec_fp", "changed_files", "commit")
        print(json.dumps({k: res.get(k) for k in keys}, ensure_ascii=False))
        return 0
    archive = MetaArchive(archive_path)
    rows, keys = archive.load(), ("gen", "status", "delta", "commit", "reason")
    print(json.dumps({"n_entries": len(rows), "best": archive.best(),
                      "history": [{k: r.get(k) for k in keys} for r in rows[-10:]]}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
