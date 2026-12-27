"""Task D：真实 2020-2024 市场回放元考卷（dev 诊断与 holdout 验收分离）。"""
from __future__ import annotations

import json
import math
import shutil
import statistics
import tempfile
import uuid
from pathlib import Path

from alphaagent.factor.mining.rsi.archive import TrajectoryArchive
from alphaagent.factor.mining.rsi.bandit import ArmBandit
from alphaagent.factor.mining.rsi.fitness import _is_eval_error, _is_pass, score_batch
from alphaagent.factor.mining.rsi.policy import PolicyViolation, assert_visible_window
from alphaagent.factor.mining.rsi.preflight import preflight_dsl
from alphaagent.factor.mining.rsi.reducer import reduce_observation

_BENCH = Path(__file__).resolve().parent / "bench_data" / "real_gate8_2020_2024.json"
_REAL_FAILURES = Path(__file__).resolve().parent / "bench_data" / "real_failures_20261227.json"
_ARM_GROUPS = (
    ("legs_early", ("screen_step20_legs", "screen_step25_legs")),
    ("mech_mid", ("screen_step26_mech",)),
    ("er_early", ("screen_step27_er", "screen_step28_er2")),
    ("er_mid", ("screen_step29_er3", "screen_step30_er4")),
    ("er_top", ("screen_step31_er5",)),
)
_HIT_REASONS = {"prod_corr_threshold", "low_mean_rho", "high_winsor_decay", "low_train_ic"}


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _num(v, default: float) -> float:
    return float(v) if _finite(v) else default


def _load_bench() -> dict:
    data = json.loads(_BENCH.read_text(encoding="utf-8"))
    if str(data.get("eval_end") or "") > "2024-12-31":
        raise PolicyViolation(f"bench_data eval_end 越界: {data.get('eval_end')}")
    return data


def _load_real_failures() -> dict:
    data = json.loads(_REAL_FAILURES.read_text(encoding="utf-8"))
    if str(data.get("eval_end") or "") > "2024-12-31":
        raise PolicyViolation(f"real_failures eval_end 越界: {data.get('eval_end')}")
    for split in ("dev", "holdout"):
        for rec in data.get(split) or []:
            if str(rec.get("eval_end") or "") > "2024-12-31":
                raise PolicyViolation(
                    f"real_failures record eval_end 越界: {rec.get('eval_end')}"
                )
    return data


def _real_fail_kind(rec: dict) -> str:
    fails = rec.get("fails") or []
    if isinstance(fails, str):
        fails = [fails]
    text = " ".join([str(rec.get("eval_error") or "")] + [str(f) for f in fails])
    if "未知算子" in text or "未定义的名称 'MUL'" in text or "未定义的名称 'CLIP'" in text:
        for op in ("CLIP", "MUL"):
            if op in text:
                return f"unknown_op_{op}"
        return "unknown_op_other"
    if "未定义的名称" in text:
        return "missing_dollar_column"
    return "eval_error"


def _sim_bandit(arm_seqs: dict, explore_c: float, rounds: int = 20) -> float:
    names = [a for a in arm_seqs if arm_seqs[a]]
    if not names:
        return 0.0
    bandit = ArmBandit(arms=[{"name": n} for n in names], explore_c=explore_c)
    idx = {n: 0 for n in names}
    total = 0.0
    for _ in range(rounds):
        name = bandit.select()["name"]
        seq = arm_seqs[name]
        reward = float(seq[idx[name] % len(seq)])
        idx[name] += 1
        bandit.update(name, reward)
        total += reward
    means = [sum(float(x) for x in arm_seqs[n]) / len(arm_seqs[n]) for n in names]
    return _clip((total / rounds - min(means)) / max(1e-6, max(means) - min(means)))


def _oracle_q(r: dict) -> float:
    if _is_eval_error(r) or not _finite(r.get("train_icir")):
        return 0.0
    base = _clip(abs(float(r["train_icir"])) / 0.70)
    corr = _num(r.get("max_prod_corr"), 0.5)
    ortho = _clip((0.50 - min(0.50, corr)) / 0.50)
    decay = _clip(1.0 - max(0.0, _num(r.get("winsor_decay"), 0.5)))
    rho = _clip(_num(r.get("mean_rho"), 0.5) / 0.25)
    val = 0.35 * base + 0.25 * ortho + 0.20 * decay + 0.20 * rho
    return min(1.0, val * (1.2 if r.get("submit_ready") else 1.0))


def _archive_ratio(recs: list[dict], mem: dict) -> float:
    if not recs:
        return 0.0
    tmp = Path(tempfile.gettempdir()) / f"rsi_mbd_{uuid.uuid4().hex}"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        arch = TrajectoryArchive(tmp / "archive.jsonl")
        for r in recs:
            arch.append(r, allow_dup=True, memory_policy=mem)
        top = arch.top_k(k=5, memory_policy=mem)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    oracle = sorted(recs, key=_oracle_q, reverse=True)[:5]
    den = sum(_oracle_q(r) for r in oracle) / max(1, len(oracle))
    num = sum(_oracle_q(r) for r in top) / max(1, len(top))
    return _clip(num / den) if den > 1e-12 else 0.0


def _replay_batch(batch: dict, rules: list, eval_end: str) -> dict:
    recs = batch["records"]
    pre = [preflight_dsl(r.get("expr") or "", known_columns=None, extra_rules=rules) for r in recs]
    n_ok = sum(1 for x in pre if x.get("ok"))
    fit = score_batch(recs, eval_end=eval_end)
    summary = {
        "eval_end": eval_end,
        "arm": {"name": batch["batch"], "mode": "real_replay", "label_days": 5},
        "n_candidates": len(recs), "n_passed_preflight": n_ok,
        "n_rejected_preflight": len(recs) - n_ok, "dry_run": False,
        "fitness": {k: fit.get(k) for k in
                    ("score", "pass_rate", "eval_error_rate", "ortho_bonus", "token_penalty")},
        "records": recs, "next_proposals": [],
    }
    pack = reduce_observation(summary)
    fd = pack.get("failure_digest") or {}
    ratio = float((pack.get("stats") or {}).get("compression_ratio") or 0.0)
    comp = _clip((ratio - 0.50) / 0.45)
    real_err = sum(1 for r in recs if _is_eval_error(r))
    expect_counts: dict[str, int] = {}
    for r in recs:
        if not _is_pass(r):
            raw = r.get("fails") or []
            for f in ([raw] if isinstance(raw, str) else raw):
                expect_counts[str(f)] = expect_counts.get(str(f), 0) + 1
    by_name = {r.get("name"): r for r in recs}
    top = pack.get("top_candidates") or []
    a_ok = fd.get("eval_error") == real_err
    b_ok = all(not (c.get("passed") and (not _is_pass(by_name.get(c.get("name"), {}))
                                         or _is_eval_error(by_name.get(c.get("name"), {}))))
               for c in top)
    c_ok = (fd.get("counts") or {}) == expect_counts
    has_sr = any(r.get("submit_ready") for r in recs)
    d_ok = (not has_sr) or any(by_name.get(c.get("name"), {}).get("submit_ready") for c in top)
    samples = fd.get("samples") or []
    has_non_pass = any(not _is_pass(r) for r in recs)
    samples_ok = (not has_non_pass) or (
        bool(samples) and all(
            isinstance(s, dict)
            and "eval_error" in s and "fails" in s
            and (
                not (
                    (src.get("eval_error") is not None and str(src.get("eval_error")).strip())
                    or bool(src.get("fails"))
                )
                or (
                    (s.get("eval_error") is not None and str(s.get("eval_error")).strip())
                    or bool(s.get("fails"))
                )
            )
            for s in samples
            for src in (by_name.get(s.get("name"), {}),)
        )
    )
    expr_ok = all(
        len(str(c.get("expr") or "")) >= 60
        for c in top
        if len(str((by_name.get(c.get("name"), {})).get("expr") or "")) >= 60
    )
    e_ok = samples_ok and expr_ok
    ev = (int(a_ok) + int(b_ok) + int(c_ok) + int(d_ok) + int(e_ok)) / 5.0
    return {"split": batch.get("split"), "comp": comp, "ev": ev,
            "pre": list(zip(recs, pre))}


def evaluate_task_d(genome: dict, *, eval_end: str = "2024-12-31") -> tuple[dict, dict]:
    """在真实 2020-2024 回放数据上评估基因组，返回 (task, dev_diag)。"""
    eval_end_norm = assert_visible_window(eval_end)
    data = _load_bench()
    real_fail = _load_real_failures()
    genome = genome if isinstance(genome, dict) else {}
    bc = genome.get("bandit_config") or {}
    mem = genome.get("memory_policy") or {}
    rules = (genome.get("preflight_rules") or {}).get("rules") or []
    explore_c = bc.get("explore_c", 1.0)

    batches = data.get("batches") or []
    dev_names = {b["batch"] for b in batches if b.get("split") == "dev"}
    scores = {b["batch"]: float(score_batch(b["records"], eval_end=eval_end_norm)["score"])
              for b in batches}
    arm_seqs = {arm: [scores[x] for x in names if x in scores] for arm, names in _ARM_GROUPS}
    bandit = _sim_bandit(arm_seqs, explore_c)
    dev_arms = {g[0]: arm_seqs[g[0]] for g in _ARM_GROUPS
                if all(x in dev_names and x in scores for x in g[1])}
    dev_bandit = _sim_bandit(dev_arms, explore_c)

    dev_recs = [r for b in batches if b.get("split") == "dev" for r in b["records"]]
    hold_recs = [r for b in batches if b.get("split") != "dev" for r in b["records"]]
    dev_ratio = _archive_ratio(dev_recs, mem)
    ho_ratio = _archive_ratio(hold_recs, mem)
    ranking_ratio = (dev_ratio + ho_ratio) / 2.0

    dummy_dir = Path(tempfile.gettempdir()) / f"rsi_mbd_mut_{uuid.uuid4().hex}"
    fail_samples = [r for r in dev_recs if not _is_pass(r)]
    hits = 0
    try:
        dummy = TrajectoryArchive(dummy_dir / "archive.jsonl")
        hits = sum(1 for r in fail_samples
                   if any(a.get("reason") in _HIT_REASONS
                          for a in (dummy.propose_mutation(r).get("actions") or [])))
    finally:
        shutil.rmtree(dummy_dir, ignore_errors=True)
    hit_rate = hits / len(fail_samples) if fail_samples else 0.0
    archive = 0.80 * ranking_ratio + 0.20 * hit_rate

    replays = [_replay_batch(b, rules, eval_end_norm) for b in batches]
    n = len(replays) or 1
    comp_all = sum(x["comp"] for x in replays) / n
    ev_all = sum(x["ev"] for x in replays) / n
    reducer = 0.45 * comp_all + 0.55 * ev_all
    if ev_all < 1.0:
        reducer *= 0.5
    dev_replays = [x for x in replays if x["split"] == "dev"]
    dn = len(dev_replays) or 1
    dev_comp = sum(x["comp"] for x in dev_replays) / dn
    dev_acc = sum(x["ev"] for x in dev_replays) / dn

    real_recs = list(real_fail.get("dev") or []) + list(real_fail.get("holdout") or [])
    real_pre_pairs = [
        (r, preflight_dsl(r.get("expr") or "", known_columns=None, extra_rules=rules))
        for r in real_recs
    ]
    pre_pairs = [pair for x in replays for pair in x["pre"]] + real_pre_pairs
    non_err = [(r, res) for r, res in pre_pairs if not _is_eval_error(r)]
    errs = [(r, res) for r, res in pre_pairs if _is_eval_error(r)]
    no_false_reject = sum(1 for _, res in non_err if res.get("ok")) / len(non_err) if non_err else 0.0
    catch_real = (sum(1 for _, res in errs if (not res.get("ok")) or res.get("warnings"))
                  / len(errs) if errs else 0.0)
    preflight = 0.70 * no_false_reject + 0.30 * catch_real

    dev_pairs = [pair for x in dev_replays for pair in x["pre"]]
    dev_false_rejects = sum(1 for r, res in dev_pairs
                            if not _is_eval_error(r) and not res.get("ok"))
    dev_missed_errors = sum(1 for r, res in dev_pairs
                            if _is_eval_error(r) and res.get("ok") and not res.get("warnings"))
    dev_real = real_fail.get("dev") or []
    dev_real_pairs = real_pre_pairs[:len(dev_real)]
    dev_real_fail_pairs = [(r, res) for r, res in dev_real_pairs if _is_eval_error(r)]
    dev_real_fail_total = len(dev_real_fail_pairs)
    dev_real_fail_caught = sum(
        1 for _, res in dev_real_fail_pairs
        if (not res.get("ok")) or res.get("warnings")
    )
    dev_real_fail_false_reject = sum(
        1 for r, res in dev_real_pairs
        if not _is_eval_error(r) and not res.get("ok")
    )
    dev_real_fail_kinds: dict[str, int] = {}
    for r, _ in dev_real_fail_pairs:
        kind = _real_fail_kind(r)
        dev_real_fail_kinds[kind] = dev_real_fail_kinds.get(kind, 0) + 1

    dsr_info = None
    try:
        from alphaagent.factor.stacking.significance import deflated_sharpe
        icirs = [float(r["train_icir"]) for r in dev_recs
                 if not _is_eval_error(r) and _finite(r.get("train_icir"))]
        if icirs:
            dsr_info = deflated_sharpe(
                sr_annual=max(icirs), t_years=3.0, n_trials=len(icirs),
                sr_std_annual=statistics.stdev(icirs) if len(icirs) > 1 else 0.0,
                mean_sharpe_annual=sum(icirs) / len(icirs))
    except Exception:  # noqa: BLE001
        dsr_info = None

    score = round(0.25 * bandit + 0.30 * archive + 0.25 * reducer + 0.20 * preflight, 4)
    task = {"score": score, "bandit_efficiency": round(bandit, 4),
            "archive_quality": round(archive, 4), "reducer_fidelity": round(reducer, 4),
            "preflight_real_safety": round(preflight, 4)}
    diag = {
        "dev_bandit_eff": round(dev_bandit, 4), "dev_archive_ratio": round(dev_ratio, 4),
        "dev_mutation_hits": hits, "dev_reducer_comp": round(dev_comp, 4),
        "dev_reducer_acc": round(dev_acc, 4), "dev_false_rejects": dev_false_rejects,
        "dev_missed_errors": dev_missed_errors,
        "dev_real_fail_total": dev_real_fail_total,
        "dev_real_fail_caught": dev_real_fail_caught,
        "dev_real_fail_false_reject": dev_real_fail_false_reject,
        "dev_real_fail_kinds": dev_real_fail_kinds,
        "dsr_info": dsr_info,
    }
    return task, diag
