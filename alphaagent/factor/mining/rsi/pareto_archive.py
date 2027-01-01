"""RSI v3 Pareto archive: multi-objective frontier over factor evaluation records."""
from __future__ import annotations

import math

from alphaagent.factor.mining.rsi.policy import assert_visible_window

_EPS = 1e-12


def _finite(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def extract_objectives(rec: dict) -> dict[str, float] | None:
    """Extract Pareto objective vector; return None for errored/invalid records."""
    if not isinstance(rec, dict) or rec.get("eval_error"):
        return None
    train_ic = _finite(rec.get("train_ic"))
    val_ic = _finite(rec.get("val_ic"))
    max_prod_corr = _finite(rec.get("max_prod_corr"))
    winsor_decay = _finite(rec.get("winsor_decay"))
    if train_ic is None or val_ic is None or max_prod_corr is None or winsor_decay is None:
        return None
    if train_ic * val_ic <= 0:
        return None
    train_icir = _finite(rec.get("train_icir"))
    objs = {
        "oos_signal": min(abs(train_ic), abs(val_ic)),
        "icir": abs(train_icir) if train_icir is not None else 0.0,
        "orthogonality": max(0.0, 1.0 - max_prod_corr),
        "stability": max(0.0, 1.0 - winsor_decay),
    }
    size_corr = _finite(rec.get("size_corr"))
    if size_corr is not None:
        objs["size_purity"] = max(0.0, 1.0 - abs(size_corr))
    style_r2 = _finite(rec.get("style_r2"))
    if style_r2 is not None:
        objs["style_purity"] = max(0.0, 1.0 - style_r2)
    neut_train_ic = _finite(rec.get("neut_train_ic"))
    neut_val_ic = _finite(rec.get("neut_val_ic"))
    if (
        neut_train_ic is not None
        and neut_val_ic is not None
        and neut_train_ic * neut_val_ic > 0
    ):
        objs["neut_signal"] = min(abs(neut_train_ic), abs(neut_val_ic))
    return objs


def dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    """Pareto dominance over shared keys with a small epsilon."""
    shared = [k for k in a if k in b]
    if not shared:
        return False
    return all(a[k] >= b[k] - _EPS for k in shared) and any(a[k] > b[k] + _EPS for k in shared)


def _record_key(rec: dict) -> str:
    return str(rec.get("expression") or rec.get("expr") or rec.get("name") or id(rec))


def pareto_frontier(
    records: list[dict],
    *,
    eval_end: str = "2024-12-31",
    max_size: int = 20,
) -> list[dict]:
    """Return non-dominated records sorted by oos_signal * orthogonality."""
    assert_visible_window(eval_end)
    candidates: list[tuple[dict, dict[str, float]]] = []
    seen: set[str] = set()
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        key = _record_key(rec)
        if key in seen:
            continue
        objs = extract_objectives(rec)
        if objs is None:
            continue
        seen.add(key)
        candidates.append((rec, objs))

    frontier: list[tuple[dict, dict[str, float]]] = []
    for i, (rec, objs) in enumerate(candidates):
        dominated = False
        for j, (_, other) in enumerate(candidates):
            if i == j:
                continue
            if dominates(other, objs):
                dominated = True
                break
        if not dominated:
            frontier.append((rec, objs))

    frontier.sort(
        key=lambda item: item[1]["oos_signal"] * item[1]["orthogonality"],
        reverse=True,
    )
    out: list[dict] = []
    for rec, objs in frontier[:max_size]:
        item = dict(rec)
        item["objectives"] = objs
        out.append(item)
    return out


def format_pareto_context(frontier: list[dict], *, max_items: int = 10) -> str:
    """Render a concise text table of diverse Pareto-optimal mechanisms."""
    if not frontier:
        return "No Pareto-optimal candidates."
    lines = [
        "Pareto frontier (oos_signal | icir | orthogonality | stability | "
        "size_purity | style_purity | neut_signal):"
    ]
    for rec in frontier[:max_items]:
        objs = rec.get("objectives") or extract_objectives(rec) or {}
        name = str(rec.get("name") or rec.get("expression") or rec.get("expr") or "")[:90]
        arm = rec.get("arm") or "-"
        parts = [
            f"oos={objs.get('oos_signal', 0.0):.4f}",
            f"icir={objs.get('icir', 0.0):.3f}",
            f"ortho={objs.get('orthogonality', 0.0):.3f}",
            f"stab={objs.get('stability', 0.0):.3f}",
        ]
        if "size_purity" in objs:
            parts.append(f"size={objs['size_purity']:.3f}")
        if "style_purity" in objs:
            parts.append(f"style={objs['style_purity']:.3f}")
        if "neut_signal" in objs:
            parts.append(f"neut={objs['neut_signal']:.4f}")
        lines.append(f"- {name} [{arm}] " + " ".join(parts))
    return "\n".join(lines)
