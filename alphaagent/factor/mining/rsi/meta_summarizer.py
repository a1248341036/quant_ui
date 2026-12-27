"""3-stage ShinkaEvolve-style MetaSummarizer for RSI mining records.

Deterministic by default (zero network / API dependencies); an optional
``llm_fn`` hook allows future LLM refinement of Step 3 recommendations.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from alphaagent.factor.mining.rsi.policy import assert_visible_window

_COL_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_DOLLAR_RE = re.compile(r"未定义的名称\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)")
_ERR_TOKENS = ("error", "exception", "parse", "syntax", "未知算子", "未定义", "unknown_op")
_DEFECT_ORDER = (
    "missing_dollar_prefix", "unknown_op_CLIP", "unknown_op_MUL", "winsorize_arity",
    "low_cov", "high_wdec", "high_prod_corr", "low_mean_rho", "low_train_ic", "low_train_icir",
)
_LIMITS = {"cov_min": 0.75, "wdec_max": 0.10, "corr_max": 0.40, "rho_min": 0.10,
           "ic_min": 0.02, "icir_min": 0.30}
_RULES = {
    "missing_dollar_prefix": "Every column reference must keep its `$` prefix (`$close`, never `close`); bare names fail preflight.",
    "unknown_op_CLIP": "`CLIP` does not exist in this DSL; clip tails with 3-arg `CS_WINSORIZE($x, 0.02, 0.98)` instead.",
    "unknown_op_MUL": "`MUL` does not exist in this DSL; combine legs with `MULTIPLY($a, $b)`.",
    "winsorize_arity": "`CS_WINSORIZE` requires exactly 3 args: `CS_WINSORIZE($x, 0.02, 0.98)`.",
    "low_cov": "Low coverage: wrap the outer expression in `FILLNA(CS_ZSCORE(...), 0.0)` and avoid sparse inputs.",
    "high_wdec": "High winsorize decay: stabilize with `CS_WINSORIZE($x, 0.02, 0.98)` or compress with `LOG`.",
    "high_prod_corr": "High prod corr: avoid crowded legs and rotate to orthogonal columns such as {win}{risky}.",
    "low_mean_rho": "Low mean rho: use longer-horizon or smoother legs so cross-sectional rank persistence improves.",
    "low_train_ic": "Low train IC: strengthen the economic mechanism and test signed/negated variants or cleaner inputs.",
    "low_train_icir": "Low train ICIR: smooth signals over time and reduce turnover/noise in the expression.",
}


def _fails(rec: dict) -> list[str]:
    raw = rec.get("fails") or []
    if isinstance(raw, str):
        raw = [raw]
    return [str(x) for x in raw] if isinstance(raw, (list, tuple)) else [str(raw)]


def _fin(rec: dict, key: str) -> float | None:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    num = float(val)
    return num if math.isfinite(num) else None


def _passed(rec: dict) -> bool:
    if "passed" in rec:
        return bool(rec.get("passed"))
    if "ok" in rec:
        return bool(rec.get("ok"))
    return not _fails(rec)


def _is_preflight(rec: dict) -> bool:
    return str(rec.get("eval_error") or "").strip() == "preflight_rejected" or any(
        "preflight_rejected" in f.lower() for f in _fails(rec))


def _is_error(rec: dict) -> bool:
    err = rec.get("eval_error")
    if isinstance(err, bool):
        if err:
            return True
    elif err is not None and str(err).strip():
        return True
    text = " ".join(_fails(rec)).lower()
    return any(tok in text for tok in _ERR_TOKENS)


def _outcome(rec: dict) -> str:
    if _is_preflight(rec):
        return "preflight_rejected"
    if _is_error(rec):
        return "eval_error"
    flag = rec.get("submit_ready")
    if flag is True or (isinstance(flag, (int, float)) and not isinstance(flag, bool) and flag > 0):
        return "submit_ready"
    if _fails(rec):
        return "near_miss"
    if _passed(rec):
        return "submit_ready"
    ic, icir = _fin(rec, "train_ic"), _fin(rec, "train_icir")
    if (ic is not None and abs(ic) >= 0.01) or (icir is not None and abs(icir) >= 0.20):
        return "near_miss"
    return "weak"


def _defect_tags(rec: dict) -> list[str]:
    text = " ".join([str(rec.get("eval_error") or ""), *_fails(rec)]).lower()
    tags: list[str] = []
    dollar = "missing_dollar" in text or "dollar" in text or "缺少$" in text
    if not dollar:
        m = _DOLLAR_RE.search(text)
        dollar = bool(m and m.group(1).upper() not in ("CLIP", "MUL"))
    if dollar:
        tags.append("missing_dollar_prefix")
    err_ctx = any(k in text for k in ("unknown", "未知算子", "未定义", "not defined", "unsupported"))
    for op in ("CLIP", "MUL"):
        if re.search(rf"\b{op.lower()}\b", text) and (err_ctx or f"unknown_op_{op.lower()}" in text):
            tags.append(f"unknown_op_{op}")
    if "winsorize" in text and any(k in text for k in ("arity", "参数", "argument", "args", "3")):
        tags.append("winsorize_arity")
    cov, wdec = _fin(rec, "coverage"), _fin(rec, "winsor_decay")
    corr, rho = _fin(rec, "max_prod_corr"), _fin(rec, "mean_rho")
    ic, icir = _fin(rec, "train_ic"), _fin(rec, "train_icir")
    if "coverage" in text or "low_cov" in text or (cov is not None and cov < _LIMITS["cov_min"]):
        tags.append("low_cov")
    if "winsor_decay" in text or "high_winsor" in text or (wdec is not None and wdec > _LIMITS["wdec_max"]):
        tags.append("high_wdec")
    if "max_prod_corr" in text or "prod_corr" in text or (corr is not None and corr >= _LIMITS["corr_max"]):
        tags.append("high_prod_corr")
    if "mean_rho" in text or (rho is not None and rho < _LIMITS["rho_min"]):
        tags.append("low_mean_rho")
    if re.search(r"\btrain_ic\b", text) or (ic is not None and abs(ic) < _LIMITS["ic_min"]):
        tags.append("low_train_ic")
    if "train_icir" in text or (icir is not None and abs(icir) < _LIMITS["icir_min"]):
        tags.append("low_train_icir")
    return tags


def _strength_tags(rec: dict) -> list[str]:
    tags: list[str] = []
    corr, icir = _fin(rec, "max_prod_corr"), _fin(rec, "train_icir")
    wdec, cov = _fin(rec, "winsor_decay"), _fin(rec, "coverage")
    ic, vic = _fin(rec, "train_ic"), _fin(rec, "val_ic")
    if corr is not None and corr < _LIMITS["corr_max"]:
        tags.append("low_corr")
    if icir is not None and abs(icir) >= 0.50:
        tags.append("high_icir")
    if wdec is not None and wdec <= _LIMITS["wdec_max"]:
        tags.append("clean_tail")
    if cov is not None and cov >= _LIMITS["cov_min"]:
        tags.append("high_cov")
    if ic is not None and vic is not None and ic * vic > 0:
        tags.append("oos_positive")
    return tags


def _cols(rec: dict) -> list[str]:
    expr = rec.get("expr") or rec.get("expression") or ""
    return sorted(set(_COL_RE.findall(expr)))[:10] if isinstance(expr, str) else []


def step1_lesson_cards(records: list[dict]) -> list[dict]:
    """Extract one compact lesson card per evaluation record."""
    return [
        {"name": rec.get("name"), "arm": rec.get("arm"), "outcome": _outcome(rec),
         "defect_tags": _defect_tags(rec), "strength_tags": _strength_tags(rec), "cols": _cols(rec)}
        for rec in (records or []) if isinstance(rec, dict)
    ]


def _add_counts(dst: dict, src) -> None:
    if isinstance(src, dict):
        for key, val in src.items():
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                dst[str(key)] = dst.get(str(key), 0) + val


def _seeded(src, fallback_list) -> dict:
    out: dict = {}
    _add_counts(out, src)
    if not out and isinstance(fallback_list, list):
        for col in fallback_list:
            if isinstance(col, str) and col:
                out[col] = out.get(col, 0) + 1
    return out


def _int(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def _ranked_cols(counts: dict, limit: int = 10) -> list[str]:
    return [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def step2_global_scratchpad(cards: list[dict], prev_memory: dict | None = None) -> dict:
    """Aggregate lesson cards, merging counters from ``prev_memory`` if given."""
    prev = prev_memory if isinstance(prev_memory, dict) else {}
    scratch = prev.get("scratchpad") if isinstance(prev.get("scratchpad"), dict) else prev
    outcome_counts: dict = {}
    defect_counts: dict = {}
    strength_counts: dict = {}
    _add_counts(outcome_counts, scratch.get("outcome_counts"))
    _add_counts(defect_counts, scratch.get("defect_counts"))
    _add_counts(strength_counts, scratch.get("strength_counts"))
    arm_stats: dict = {}
    for arm, st in (scratch.get("arm_stats") or {}).items():
        if isinstance(st, dict):
            arm_stats[str(arm)] = {
                "n": _int(st.get("n")), "n_errors": _int(st.get("n_errors")),
                "n_near_miss": _int(st.get("n_near_miss")), "n_ready": _int(st.get("n_ready")),
                "defect_counts": _seeded(st.get("defect_counts"), st.get("top_defects")),
            }
    win_counts = _seeded(scratch.get("winning_col_counts"), scratch.get("winning_cols"))
    risk_counts = _seeded(scratch.get("risky_col_counts"), scratch.get("risky_cols"))
    total = _int(scratch.get("total_cards")) if isinstance(scratch.get("total_cards"), int) else sum(outcome_counts.values())
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        total += 1
        outcome = str(card.get("outcome") or "weak")
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        defects = [str(t) for t in (card.get("defect_tags") or [])]
        strengths = [str(t) for t in (card.get("strength_tags") or [])]
        for tag in defects:
            defect_counts[tag] = defect_counts.get(tag, 0) + 1
        for tag in strengths:
            strength_counts[tag] = strength_counts.get(tag, 0) + 1
        st = arm_stats.setdefault(str(card.get("arm") or "unknown"),
                                  {"n": 0, "n_errors": 0, "n_near_miss": 0, "n_ready": 0, "defect_counts": {}})
        st["n"] += 1
        st["n_errors"] += int(outcome in ("eval_error", "preflight_rejected"))
        st["n_near_miss"] += int(outcome == "near_miss")
        st["n_ready"] += int(outcome == "submit_ready")
        for tag in defects:
            st["defect_counts"][tag] = st["defect_counts"].get(tag, 0) + 1
        cols = [str(c) for c in (card.get("cols") or [])]
        if outcome in ("submit_ready", "near_miss") or "oos_positive" in strengths:
            for col in cols:
                win_counts[col] = win_counts.get(col, 0) + 1
        if outcome == "eval_error" or "low_cov" in defects:
            for col in cols:
                risk_counts[col] = risk_counts.get(col, 0) + 1
    for st in arm_stats.values():
        st["top_defects"] = [k for k, _ in sorted(st["defect_counts"].items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    ranked = sorted(defect_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    bottlenecks = [f"{t} ({c}/{total}, {c / total:.0%})" if total else f"{t} ({c})" for t, c in ranked[:3]]
    return {
        "total_cards": total, "outcome_counts": outcome_counts, "defect_counts": defect_counts,
        "strength_counts": strength_counts, "arm_stats": arm_stats,
        "winning_cols": _ranked_cols(win_counts), "winning_col_counts": win_counts,
        "risky_cols": _ranked_cols(risk_counts), "risky_col_counts": risk_counts,
        "bottlenecks": bottlenecks,
    }


def step3_recommendations(scratchpad: dict, max_recs: int = 8) -> list[str]:
    """Turn aggregated defects into concrete, executable prompt bullets."""
    sp = scratchpad if isinstance(scratchpad, dict) else {}
    defects = sp.get("defect_counts") if isinstance(sp.get("defect_counts"), dict) else {}
    win_list = list((sp.get("winning_cols") or [])[:4])
    win_set = set(win_list)
    win = "、".join("$" + c for c in win_list) or "$close"
    risky_list = [c for c in (sp.get("risky_cols") or []) if c not in win_set][:4]
    risky = "、".join("$" + c for c in risky_list)
    recs = [
        _RULES[t].format(win=win, risky=f"; de-emphasize {risky}." if risky else ".")
        for t in _DEFECT_ORDER if defects.get(t, 0) > 0
    ]
    if not defects.get("high_prod_corr") and sp.get("winning_cols"):
        recs.append(f"Lean on proven orthogonal columns: {win}.")
    if not recs:
        recs.append("No dominant defect yet: explore orthogonal mechanisms and validate preflight before submit.")
    return recs[: max(0, int(max_recs))]


class MetaSummarizer:
    """Persists a deterministic meta-memory JSON between RSI rounds."""

    def __init__(self, memory_path=None, *, llm_fn=None):
        self.memory_path = memory_path
        self.llm_fn = llm_fn
        self._memory: dict = {}

    def _path(self) -> Path | None:
        if not self.memory_path:
            return None
        path = Path(self.memory_path)
        return path if path.suffix == ".json" else path / "meta_memory.json"

    def load(self) -> dict:
        path = self._path()
        if path is None or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, memory: dict) -> None:
        path = self._path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _refine(self, scratch: dict, det_recs: list[str], max_recs: int) -> list[str]:
        if self.llm_fn is None:
            return det_recs
        prompt = ("Refine these RSI mining recommendations (return a bullet list):\n"
                  f"{json.dumps(scratch, ensure_ascii=False, sort_keys=True, default=str)}\n"
                  "Deterministic baseline:\n" + "\n".join(f"- {r}" for r in det_recs))
        try:
            out = self.llm_fn(prompt)
        except Exception:  # noqa: BLE001
            return det_recs
        items = out.splitlines() if isinstance(out, str) else list(out) if isinstance(out, (list, tuple)) else []
        cleaned = [s for s in (str(x).strip().lstrip("-*• ").strip() for x in items) if s]
        return cleaned[:max_recs] if cleaned else det_recs

    def update(self, records: list[dict], *, eval_end: str = "2024-12-31", replace: bool = False) -> dict:
        checked_end = assert_visible_window(eval_end)
        prev = None if replace else (self.load() or self._memory)
        cards = step1_lesson_cards(records or [])
        scratch = step2_global_scratchpad(cards, prev_memory=prev)
        recs = self._refine(scratch, step3_recommendations(scratch), 8)
        memory = {"schema": 1, "eval_end": checked_end, "cards": cards, "scratchpad": scratch,
                  "recommendations": recs, "total_cards": scratch["total_cards"]}
        self._memory = memory
        self._save(memory)
        return memory

    def format_prompt_block(self, memory: dict | None = None, *, max_chars: int = 900) -> str:
        if max_chars <= 0:
            return ""
        mem = memory if isinstance(memory, dict) else (self._memory or self.load())
        sp = mem.get("scratchpad") if isinstance(mem.get("scratchpad"), dict) else {}
        recs = [str(r) for r in (mem.get("recommendations") or []) if str(r).strip()]
        if not sp and not recs:
            return ""
        lines = ["## RSI Meta-Memory"]
        outcomes = sp.get("outcome_counts") if isinstance(sp.get("outcome_counts"), dict) else {}
        if outcomes:
            summary = ", ".join(f"{k}={v}" for k, v in sorted(outcomes.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
            lines.append(f"- records={sp.get('total_cards', 0)}; outcomes: {summary}")
        else:
            lines.append(f"- records={sp.get('total_cards', 0)}")
        bottlenecks = sp.get("bottlenecks") or []
        if bottlenecks:
            lines.append("- bottlenecks: " + "; ".join(str(b) for b in bottlenecks[:3]))
        if recs:
            lines.append("### Recommendations")
            lines.extend(f"{i + 1}. {r}" for i, r in enumerate(recs))
        block = "\n".join(lines)
        if len(block) <= max_chars:
            return block
        if max_chars == 1:
            return "…"
        cut = block[: max_chars - 1]
        nl = cut.rfind("\n")
        if nl > max_chars // 3:
            cut = cut[:nl]
        return cut + "…"
