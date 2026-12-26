"""RSI ObservationPack 压缩层（借鉴 NVlabs/SoL-Pi 的 ObservationPack + Evidence-Preserving Reducer）。

把 runner 的完整 summary 压成保留关键证据的紧凑观察包，降低每轮回传 LLM 的 token。
"""
from __future__ import annotations

import json

_FITNESS_KEYS = ("score", "pass_rate", "eval_error_rate", "ortho_bonus", "token_penalty")
_CAND_KEYS = ("name", "expr", "passed", "train_ic", "train_icir",
              "mean_rho", "max_prod_corr", "winsor_decay", "fails")
_PROPOSAL_KEYS = ("type", "arm", "parent", "parents", "mode", "cross_arm",
                  "fails", "actions", "suggested")


def _dumps(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")


def _num(rec: dict, key: str) -> float:
    val = rec.get(key)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else float("-inf")


def _fails(rec: dict) -> list[str]:
    raw = rec.get("fails") or []
    return [str(f) for f in ([raw] if isinstance(raw, str) else raw)]


def _failed(rec: dict) -> bool:
    err = rec.get("eval_error")
    return not rec.get("passed") or (bool(err.strip()) if isinstance(err, str) else bool(err))


def reduce_observation(summary: dict, *, max_failures: int = 5, max_top: int = 3) -> dict:
    """把完整 round summary 压成 ObservationPack（保留失败计数、top 证据与建议）。"""
    summary = summary if isinstance(summary, dict) else {}
    records = [r for r in (summary.get("records") or []) if isinstance(r, dict)]
    raw_bytes = len(_dumps(summary))

    ranked = sorted(records, key=lambda r: (bool(r.get("passed")), _num(r, "train_icir"),
                                            _num(r, "train_ic")), reverse=True)
    top = []
    for r in ranked[: max(0, int(max_top))]:
        item = {k: r.get(k) for k in _CAND_KEYS}
        item["expr"] = str(r.get("expr") or "")[:120]
        item["fails"] = _fails(r)
        top.append(item)

    counts: dict[str, int] = {}
    samples: list[dict] = []
    n_eval_error = 0
    for r in records:
        if not _failed(r):
            continue
        for f in _fails(r):
            counts[f] = counts.get(f, 0) + 1
        err = r.get("eval_error")
        if (err.strip() if isinstance(err, str) else err):
            n_eval_error += 1
        if len(samples) < max(0, int(max_failures)):
            samples.append({"name": r.get("name"), "eval_error": err, "fails": _fails(r)})

    fitness = summary.get("fitness") if isinstance(summary.get("fitness"), dict) else {}
    arm = summary.get("arm") if isinstance(summary.get("arm"), dict) else {}
    proposals = [{k: p[k] for k in _PROPOSAL_KEYS if k in p}
                 for p in (summary.get("next_proposals") or [])[:5] if isinstance(p, dict)]
    pack: dict = {
        "eval_end": summary.get("eval_end"),
        "arm": {k: arm.get(k) for k in ("name", "mode", "label_days")},
        "n_candidates": summary.get("n_candidates"),
        "n_passed_preflight": summary.get("n_passed_preflight"),
        "n_rejected_preflight": summary.get("n_rejected_preflight"),
        "dry_run": bool(summary.get("dry_run")),
        "fitness": {k: fitness.get(k) for k in _FITNESS_KEYS},
        "top_candidates": top,
        "failure_digest": {"counts": counts, "eval_error": n_eval_error, "samples": samples},
        "next_proposals": proposals,
    }
    compact_bytes = len(_dumps(pack))
    ratio = round(1.0 - compact_bytes / raw_bytes, 3) if raw_bytes else 0.0
    pack["stats"] = {"raw_bytes": raw_bytes, "compact_bytes": compact_bytes,
                     "compression_ratio": ratio}
    return pack


def format_observation_text(pack: dict) -> str:
    """把 ObservationPack 渲染成 ≤25 行极简文本摘要。"""
    pack = pack if isinstance(pack, dict) else {}
    arm, fit = pack.get("arm") or {}, pack.get("fitness") or {}
    digest, stats = pack.get("failure_digest") or {}, pack.get("stats") or {}
    lines = [
        f"RSI round eval_end={pack.get('eval_end')} dry_run={bool(pack.get('dry_run'))}",
        f"arm={arm.get('name')} mode={arm.get('mode')} label_days={arm.get('label_days')}",
        f"candidates={pack.get('n_candidates')} passed_preflight={pack.get('n_passed_preflight')} "
        f"rejected_preflight={pack.get('n_rejected_preflight')}",
        f"fitness score={fit.get('score')} pass_rate={fit.get('pass_rate')} "
        f"eval_err_rate={fit.get('eval_error_rate')} ortho={fit.get('ortho_bonus')} "
        f"token_penalty={fit.get('token_penalty')}",
    ]
    counts = digest.get("counts") or {}
    lines.append(f"fail_counts eval_error={digest.get('eval_error', 0)} " +
                 " ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:4]))
    top = pack.get("top_candidates") or []
    if top:
        lines.append("top_candidates:")
        for c in top[:3]:
            lines.append(f"- {c.get('name')} passed={bool(c.get('passed'))} "
                         f"icir={c.get('train_icir')} ic={c.get('train_ic')} "
                         f"corr={c.get('max_prod_corr')} fails={','.join(c.get('fails') or []) or '-'}")
    for s in (digest.get("samples") or [])[:3]:
        lines.append(f"- {s.get('name')} err={s.get('eval_error')} "
                     f"fails={','.join(s.get('fails') or []) or '-'}")
    props = pack.get("next_proposals") or []
    if props:
        lines.append("next_proposals: " + " | ".join(str(p.get("type")) for p in props[:3]))
    lines.append(f"stats raw={stats.get('raw_bytes')}B compact={stats.get('compact_bytes')}B "
                 f"ratio={stats.get('compression_ratio')}")
    return "\n".join(lines[:25])
