"""RSI 最小闭环 runner：预检 → 评估 → 打分 → 存档/老虎机更新 → 下一轮建议。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from alphaagent.factor.mining.rsi.archive import TrajectoryArchive, dedup_key
from alphaagent.factor.mining.rsi.bandit import DEFAULT_ARMS, ArmBandit
from alphaagent.factor.mining.rsi.fitness import score_batch
from alphaagent.factor.mining.rsi.harness_spec import load_genome, spec_fingerprint
from alphaagent.factor.mining.rsi.policy import assert_visible_window
from alphaagent.factor.mining.rsi.preflight import preflight_batch


def _align(passed: list[dict], raw_results) -> list[dict]:
    if isinstance(raw_results, dict):
        raw_results = list(raw_results.values())
    raws = [dict(r) for r in (raw_results or []) if isinstance(r, dict)]
    used: set[int] = set()
    out: list[dict] = []
    for rec in passed:
        item = rec["item"]
        name = item.get("name") if isinstance(item, dict) else None
        match = None
        for i, r in enumerate(raws):
            if i in used:
                continue
            if r.get("index") == rec["index"] or (name is not None and r.get("name") == name):
                match = (i, r)
                break
        if match is None and len(raws) == len(passed):
            for i, r in enumerate(raws):
                if i not in used:
                    match = (i, r)
                    break
        if match is not None:
            used.add(match[0])
            raw = match[1]
        else:
            raw = {"passed": False, "fails": ["missing_eval_result"],
                   "eval_error": "missing_eval_result"}
        merged = dict(raw)
        merged["expr"] = merged.get("expr") or rec["expr"]
        merged.setdefault("index", rec["index"])
        if name is not None:
            merged.setdefault("name", name)
        out.append(merged)
    return out


def _dry_run_results(passed: list[dict], arm: dict) -> list[dict]:
    label = int(arm.get("label_days", 5))
    rows: list[dict] = []
    for rec in passed:
        h = int(dedup_key(rec["expr"])[:8], 16)
        ok = (h % 3) != 0
        prod_corr = round((h % 50) / 100.0, 4)
        fails = [] if ok else (["max_prod_corr"] if prod_corr >= 0.40 else ["train_ic"])
        rows.append({
            "index": rec["index"],
            "expr": rec["expr"],
            "passed": ok,
            "fails": fails,
            "train_ic": round(((h % 97) - 48) / 1000.0, 6),
            "train_icir": round(((h % 89) - 44) / 100.0, 6),
            "max_prod_corr": prod_corr,
            "winsor_decay": round((h % 30) / 100.0, 4),
            "mean_rho": round((h % 40) / 100.0, 4),
            "label_days": label,
            "dry_run": True,
        })
    return rows


def _proposals(
    archive: TrajectoryArchive,
    arm: dict,
    memory_policy: dict | None = None,
) -> list[dict]:
    rows = archive.top_k(k=20, memory_policy=memory_policy)
    proposals: list[dict] = []
    if rows:
        proposals.append({"type": "mutation", **archive.propose_mutation(rows[0])})
    by_arm: dict[str, dict] = {}
    for r in rows:
        arm_id = r.get("arm")
        if arm_id and arm_id not in by_arm:
            by_arm[arm_id] = r
    if len(by_arm) >= 2:
        prefer_cross_arm = bool(
            isinstance(memory_policy, dict) and memory_policy.get("prefer_cross_arm")
        )
        picked = list(by_arm.values())
        if prefer_cross_arm and arm.get("name") in by_arm:
            picked = [by_arm[arm["name"]]] + [r for a, r in by_arm.items() if a != arm.get("name")]
        picked = picked[:2]
        cross = archive.propose_crossover(
            picked[0], picked[1], memory_policy=memory_policy
        )
        if cross is not None:
            proposals.append({"type": "crossover", **cross})
    if not proposals:
        proposals.append({
            "type": "mutation",
            "arm": arm.get("name"),
            "actions": [{"reason": "cold_start", "action": "围绕所选臂启动首批探索"}],
        })
    return proposals


def run_rsi_round(
    *,
    candidates,
    eval_end,
    state_dir,
    arm_name=None,
    evaluator=None,
    genome_dir=None,
    use_genome: bool = True,
    known_columns=None,
    tokens_used=0,
    max_items=20,
    dry_run=False,
    config=None,
) -> dict:
    date_str = assert_visible_window(eval_end)
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    bandit_path = state / "bandit.json"
    archive_path = state / "archive.jsonl"
    ledger_path = state / "rsi_ledger.jsonl"

    genome_errors: list[str] = []
    spec_fp = None
    extra_rules: list = []
    bc: dict = {}
    mem_policy: dict = {}
    if use_genome:
        genome = load_genome(genome_dir)
        spec_fp = spec_fingerprint(genome_dir)
        genome_errors = list(genome.get("_load_errors") or [])
        if not genome_errors:
            extra_rules = (genome.get("preflight_rules") or {}).get("rules") or []
            bc = genome.get("bandit_config") or {}
            mem_policy = genome.get("memory_policy") or {}

    if bandit_path.exists():
        bandit = ArmBandit.load(bandit_path)
    else:
        bandit = ArmBandit.load(
            bandit_path,
            explore_c=bc.get("explore_c", 1.0),
            arm_priors=bc.get("arm_priors"),
        )
    arms_by_name = {a["name"]: a for a in bandit.arms}
    if arm_name is not None:
        if arm_name not in arms_by_name:
            raise KeyError(f"unknown arm: {arm_name}")
        arm = dict(arms_by_name[arm_name])
    else:
        arm = dict(bandit.select())

    items = list(candidates or [])[: max(0, int(max_items))]
    passed, rejected = preflight_batch(
        items, known_columns=known_columns, extra_rules=extra_rules
    )
    preflight_warnings_count = sum(
        len(rec["result"].get("warnings") or []) for rec in (*passed, *rejected)
    )
    all_records: list[dict] = []
    for rec in rejected:
        res = rec["result"]
        all_records.append({
            "index": rec["index"],
            "expr": rec["expr"],
            "arm": arm["name"],
            "passed": False,
            "fails": ["preflight_rejected", *res.get("errors", [])],
            "eval_error": "preflight_rejected",
            "preflight_errors": res.get("errors", []),
        })
    if passed:
        if evaluator is not None:
            raw = evaluator(passed, arm=arm, eval_end=date_str)
            eval_rows = _align(passed, raw)
        elif dry_run:
            eval_rows = _dry_run_results(passed, arm)
        else:
            raise ValueError("run_rsi_round: evaluator 为空时必须 dry_run=True")
        for row in eval_rows:
            row.setdefault("arm", arm["name"])
            all_records.append(row)
    all_records.sort(key=lambda r: r.get("index", 0))

    fitness = score_batch(all_records, eval_end=date_str, tokens_used=tokens_used, config=config)
    archive = TrajectoryArchive(archive_path)
    stored = 0
    for rec in all_records:
        row = dict(rec)
        row["arm"] = arm["name"]
        row["eval_end"] = date_str
        row.setdefault("fitness_score", fitness["score"])
        res = archive.append(row, memory_policy=mem_policy or None)
        if not res.get("skipped"):
            stored += 1
    bandit.update(arm["name"], fitness["score"])
    bandit.save(bandit_path)
    next_proposals = _proposals(archive, arm, memory_policy=mem_policy or None)
    genome_active = bool(use_genome and not genome_errors)

    summary = {
        "eval_end": date_str,
        "arm": arm,
        "n_candidates": len(items),
        "n_passed_preflight": len(passed),
        "n_rejected_preflight": len(rejected),
        "n_archived": stored,
        "fitness": fitness,
        "records": all_records,
        "next_proposals": next_proposals,
        "dry_run": bool(dry_run),
        "bandit_summary": bandit.summary(),
        "spec_fp": spec_fp,
        "genome_active": genome_active,
        "genome_errors": genome_errors,
        "preflight_warnings_count": preflight_warnings_count,
        "state": {
            "bandit": str(bandit_path),
            "archive": str(archive_path),
            "ledger": str(ledger_path),
        },
    }
    ledger_row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_end": date_str,
        "arm": arm["name"],
        "n_candidates": len(items),
        "n_passed_preflight": len(passed),
        "n_rejected_preflight": len(rejected),
        "score": fitness["score"],
        "fitness": fitness,
        "n_proposals": len(next_proposals),
        "dry_run": bool(dry_run),
        "spec_fp": spec_fp,
        "genome_active": genome_active,
        "preflight_warnings_count": preflight_warnings_count,
    }
    with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(ledger_row, ensure_ascii=False, sort_keys=True) + "\n")
    return summary


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RSI closed-loop runner")
    parser.add_argument("--eval-end", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--arm", default=None)
    parser.add_argument("--probe-results", default=None)
    parser.add_argument("--genome-dir", default=None)
    parser.add_argument("--no-genome", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-items", type=int, default=20)
    args = parser.parse_args(argv)

    cand_data = _load_json(args.candidates)
    if isinstance(cand_data, dict):
        cand_data = cand_data.get("candidates") or cand_data.get("items") or []
    if not isinstance(cand_data, list):
        parser.error("--candidates 必须是 JSON 列表")

    evaluator = None
    if args.probe_results:
        probe = _load_json(args.probe_results)
        if isinstance(probe, dict):
            probe = probe.get("results") or probe.get("items") or []
        evaluator = lambda passed, arm, eval_end: probe  # noqa: E731

    summary = run_rsi_round(
        candidates=cand_data,
        eval_end=args.eval_end,
        state_dir=args.state_dir,
        arm_name=args.arm,
        evaluator=evaluator,
        genome_dir=args.genome_dir,
        use_genome=not args.no_genome,
        max_items=args.max_items,
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "eval_end": summary["eval_end"],
        "arm": summary["arm"]["name"],
        "n_candidates": summary["n_candidates"],
        "n_passed_preflight": summary["n_passed_preflight"],
        "n_rejected_preflight": summary["n_rejected_preflight"],
        "score": summary["fitness"]["score"],
        "n_proposals": len(summary["next_proposals"]),
        "dry_run": summary["dry_run"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
