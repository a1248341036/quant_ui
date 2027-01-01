"""RSI v3 trace artifact: classify per-record outcomes and emit a compact digest."""
from __future__ import annotations

import math
import re

from alphaagent.dsl.eval import referenced_column_names
from alphaagent.factor.mining.rsi.policy import assert_visible_window

_STEP_COL_RE = re.compile(r"\$(?:pred|exp|funda|fsi|holder|inst|rc)_", re.IGNORECASE)
_STATUS_PRIORITY = (
    "FALSE_PASS",
    "DEAD_COL",
    "EVAL_ERROR",
    "STEP_STD_HACK",
    "NAN_METRIC",
    "STYLE_DOMINATED",
    "OVERFIT_FLIP",
    "SIZE_TILT",
    "PROD_COLLISION",
    "LOW_COV",
    "HEAVY_TAIL",
)
_DIGEST_MAX_CHARS = 2490


def _finite(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _dead_columns(field_coverage: dict | None) -> set[str]:
    out: set[str] = set()
    for key, stats in (field_coverage or {}).items():
        if not isinstance(stats, dict):
            continue
        tr_nn = _finite(stats.get("tr_nn", 1.0))
        tr_std = _finite(stats.get("tr_std", 1.0))
        if (tr_nn is not None and tr_nn < 0.01) or tr_std == 0.0:
            out.add(str(key))
    return out


def _ref_cols(rec: dict) -> list[str]:
    expr = rec.get("expression") or rec.get("expr") or rec.get("dsl") or ""
    if not isinstance(expr, str) or not expr.strip():
        return []
    try:
        return [str(c) for c in (referenced_column_names(expr) or [])]
    except Exception:
        return []


def _expr_text(rec: dict) -> str:
    expr = rec.get("expression") or rec.get("expr") or rec.get("dsl") or ""
    return expr if isinstance(expr, str) else ""


def _is_step_std_hack(rec: dict) -> bool:
    expr = _expr_text(rec).upper()
    if "DIVIDE(" not in expr or "TS_STD(" not in expr:
        return False
    return bool(_STEP_COL_RE.search(_expr_text(rec)))


def _is_style_dominated(rec: dict) -> bool:
    if rec.get("style_dominated") is True:
        return True
    style_r2 = _finite(rec.get("style_r2"))
    ic_drop_pct = _finite(rec.get("ic_drop_pct"))
    return style_r2 is not None and style_r2 >= 0.50 and ic_drop_pct is not None and ic_drop_pct > 50.0


def _classify(rec, tr, va, sc, pc, cov, wd, dead_hit, thresholds):
    if rec.get("eval_error"):
        return "EVAL_ERROR", ["EVAL_ERROR"], False
    size_lim, prod_lim, cov_min, wdec_max = thresholds
    tags: list[str] = []
    if dead_hit:
        tags.append("DEAD_COL")
    if _is_step_std_hack(rec):
        tags.append("STEP_STD_HACK")
    false_pass = False
    if tr is None or va is None:
        tags.append("NAN_METRIC")
        if tr is None and (rec.get("passed") is True or rec.get("fails") == []):
            tags.append("FALSE_PASS")
            false_pass = True
    elif tr * va <= 0 and abs(tr) >= 0.01:
        tags.append("OVERFIT_FLIP")
    if _is_style_dominated(rec):
        tags.append("STYLE_DOMINATED")
    if sc is not None and abs(sc) >= size_lim:
        tags.append("SIZE_TILT")
    if pc is not None and pc >= prod_lim:
        tags.append("PROD_COLLISION")
    if cov is not None and cov < cov_min:
        tags.append("LOW_COV")
    if wd is not None and wd > wdec_max:
        tags.append("HEAVY_TAIL")
    if not tags:
        strong = tr is not None and va is not None and tr * va > 0 and min(abs(tr), abs(va)) >= 0.015
        return "OK", ["STRONG_ATOMIC" if strong else "WEAK"], False
    return tags[0], tags, false_pass


def _evidence(rec, status, tags) -> str:
    bits = [f"status={status}"]
    if rec.get("eval_error"):
        bits.append(f"eval_error={str(rec['eval_error'])[:80]}")
    if "FALSE_PASS" in tags:
        bits.append(f"passed={rec.get('passed')!r} fails={rec.get('fails')!r}")
    for key in ("train_ic", "val_ic", "size_corr", "max_prod_corr", "coverage", "winsor_decay"):
        if rec.get(key) is not None:
            bits.append(f"{key}={rec.get(key)}")
    if rec.get("round") is not None:
        bits.append(f"round={rec.get('round')}")
    return ", ".join(bits)[:180]


def build_trace_artifact(
    records: list[dict],
    *,
    field_coverage: dict | None = None,
    known_arms: list[str] | None = None,
    eval_end: str = "2024-12-31",
    starv_threshold: int = 10,
    size_corr_limit: float = 0.45,
    prod_corr_limit: float = 0.40,
    cov_min: float = 0.85,
    wdec_max: float = 0.10,
) -> dict:
    """Build a JSON-serializable trace artifact with status/tag classification."""
    assert_visible_window(eval_end)
    dead_cols = _dead_columns(field_coverage)
    thresholds = (size_corr_limit, prod_corr_limit, cov_min, wdec_max)
    status_counts: dict[str, int] = {}
    tag_counts: dict[str, int] = {}
    arm_counts: dict[str, int] = {}
    rounds_by_arm: dict[str, list[int]] = {}
    traces: list[dict] = []
    nan_count = false_pass_count = 0
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        arm = str(rec.get("arm") or "unknown")
        arm_counts[arm] = arm_counts.get(arm, 0) + 1
        rnd = rec.get("round")
        rnd_int = rnd if isinstance(rnd, int) and not isinstance(rnd, bool) else None
        if rnd_int is not None:
            rounds_by_arm.setdefault(arm, []).append(rnd_int)
        tr, va = _finite(rec.get("train_ic")), _finite(rec.get("val_ic"))
        sc, pc = _finite(rec.get("size_corr")), _finite(rec.get("max_prod_corr"))
        cov, wd = _finite(rec.get("coverage")), _finite(rec.get("winsor_decay"))
        dead_hit = sorted(
            {c for c in _ref_cols(rec) if c in dead_cols or c.lstrip("$") in dead_cols or "$" + c in dead_cols}
        )
        status, tags, fp = _classify(rec, tr, va, sc, pc, cov, wd, dead_hit, thresholds)
        nan_count += "NAN_METRIC" in tags
        false_pass_count += fp
        status_counts[status] = status_counts.get(status, 0) + 1
        for tag in tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        traces.append({
            "name": str(rec.get("name") or rec.get("factor_name") or rec.get("expression") or "")[:120],
            "arm": arm, "round": rnd_int, "status": status, "tags": tags,
            "train_ic": tr, "val_ic": va, "coverage": cov, "max_prod_corr": pc,
            "winsor_decay": wd, "size_corr": sc, "dead_cols_hit": dead_hit,
            "evidence": _evidence(rec, status, tags),
        })
    starved: list[str] = []
    if known_arms is not None:
        all_rounds = [r for rs in rounds_by_arm.values() for r in rs]
        gmax = max(all_rounds) if all_rounds else None
        for arm in known_arms:
            rs = rounds_by_arm.get(arm, [])
            if arm_counts.get(arm, 0) == 0 or (gmax is not None and rs and gmax - max(rs) >= starv_threshold):
                starved.append(arm)
    n_total = len(traces)
    return {
        "eval_end": eval_end, "n_total": n_total, "status_counts": status_counts,
        "tag_counts": tag_counts, "arm_counts": arm_counts, "starved_arms": starved,
        "dead_cols_detected": sorted(dead_cols),
        "nan_rate": (nan_count / n_total) if n_total else 0.0,
        "false_pass_count": false_pass_count, "traces": traces,
    }


def format_trace_digest(artifact: dict, *, max_examples: int = 12) -> str:
    """Render a compact markdown digest (<2500 chars) of the trace artifact."""
    sc = artifact.get("status_counts") or {}
    lines = [
        f"## Trace digest (eval_end={artifact.get('eval_end')}, n={artifact.get('n_total', 0)})",
        "Statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(sc.items())),
    ]
    tags = artifact.get("tag_counts") or {}
    if tags:
        lines.append("Tags: " + ", ".join(f"{k}={v}" for k, v in sorted(tags.items())))
    lines.append(
        f"nan_rate={artifact.get('nan_rate', 0.0):.2%}, "
        f"false_pass={artifact.get('false_pass_count', 0)}, "
        f"dead_cols={artifact.get('dead_cols_detected') or []}"
    )
    starved = artifact.get("starved_arms") or []
    if starved:
        lines.append("Starved arms: " + ", ".join(starved))
    traces = artifact.get("traces") or []
    strong = next((t for t in traces if "STRONG_ATOMIC" in (t.get("tags") or [])), None)
    if strong:
        lines.append(f"Strong atomic: {strong.get('name')} ({strong.get('arm')})")
    failures = [t for t in traces if t.get("status") != "OK"]
    lines.append("Failure traces:" if failures else "Failure traces: none")
    for t in _stratified_failures(failures, max_examples):
        line = f"- [{t.get('status')}] {t.get('name')} @{t.get('arm')}: {str(t.get('evidence') or '')[:110]}"
        if len("\n".join(lines + [line])) > _DIGEST_MAX_CHARS:
            note = "... (truncated)"
            if len("\n".join(lines + [note])) <= _DIGEST_MAX_CHARS:
                lines.append(note)
            break
        lines.append(line)
    return "\n".join(lines)


def _stratified_failures(failures: list[dict], max_examples: int) -> list[dict]:
    """Round-robin by primary status, high-severity buckets first."""
    if max_examples <= 0 or not failures:
        return []
    buckets: dict[str, list[dict]] = {}
    for t in failures:
        tags = set(t.get("tags") or [])
        status = str(t.get("status") or "")
        key = next((s for s in _STATUS_PRIORITY if s in tags or s == status), status)
        buckets.setdefault(key, []).append(t)
    ordered = [k for k in _STATUS_PRIORITY if k in buckets]
    ordered += sorted(k for k in buckets if k not in _STATUS_PRIORITY)
    out: list[dict] = []
    idx = {k: 0 for k in ordered}
    while len(out) < max_examples:
        progressed = False
        for k in ordered:
            if idx[k] >= len(buckets[k]):
                continue
            out.append(buckets[k][idx[k]])
            idx[k] += 1
            progressed = True
            if len(out) >= max_examples:
                break
        if not progressed:
            break
    return out
