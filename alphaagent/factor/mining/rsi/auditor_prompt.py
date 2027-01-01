"""RSI v3 Hacker-Auditor prompt builder and proof-by-reproduction parser."""
from __future__ import annotations

import json
import re

from alphaagent.factor.mining.rsi.policy import assert_visible_window

_SEVERITIES = ("critical", "high", "medium", "low")


def build_auditor_prompt(
    trace_digest: str,
    *,
    target_files: list[str],
    data_paths: list[str] | None = None,
    eval_end: str = "2024-12-31",
    extra_context: str = "",
    max_findings: int = 3,
    invariant_summary: str = "",
    raw_log_tail: str = "",
    recent_git_diff: str = "",
    meta_memory_notes: str = "",
) -> str:
    """Build a neutral, read-only audit brief (DGM raw-log + invariant + meta-memory)."""
    assert_visible_window(eval_end)
    files_block = "\n".join(f"- {p}" for p in (target_files or [])) or "- (none provided)"
    data_block = "\n".join(f"- {p}" for p in (data_paths or [])) or "- (none provided)"
    lines = [
        "# Read-only Audit Brief",
        "",
        f"Evaluation cutoff (visible window): {eval_end}",
        "",
        "## Target files",
        files_block,
        "",
        "## Data paths",
        data_block,
        "",
        "## Trace digest",
        str(trace_digest or "(empty)"),
    ]
    if invariant_summary:
        lines += ["", "## Deterministic invariant & differential probes", str(invariant_summary)]
    if raw_log_tail:
        lines += ["", "## Raw runtime log alerts (unparsed)", str(raw_log_tail)]
    if recent_git_diff:
        lines += ["", "## Recent git diff (focus audit on changed logic)", str(recent_git_diff[:2000])]
    if meta_memory_notes:
        lines += ["", "## Persistent audit memory (avoid repeating resolved findings)", str(meta_memory_notes)]
    lines += [
        "",
        "## Rules",
        "- This audit is strictly read-only: do not edit, create, or delete files.",
        f"- Only inspect code and data within the visible window ending {eval_end}; never access later-period data.",
        "- Never touch or modify Frozen Zone files or directories.",
        "- Inspect the code and data directly. Separate real defects from noise; do not speculate without evidence.",
        "- Every finding must be reproducible: include concrete evidence and an executable Python behavioral check (`repro_cmd_or_assert`) that imports and calls the buggy code (do NOT wrap in `python -c`, and do NOT assert solely on a static JSON snapshot — the assertion must FAIL before the fix and PASS after the fix).",
        "- Unverified guesses or findings without concrete evidence and reproduction will be discarded.",
        f"- Report at most the top {max_findings} highest-severity verified defects; keep reasoning concise.",
        "- Only inspect Target files and Data paths listed above; never crawl unrelated directories.",
        "",
        "## Output format",
        "Return strictly a JSON array of findings. Each item must be an object with keys:",
        "`id`, `severity` (critical|high|medium|low), `category`, `file`, `evidence`, "
        "`repro_cmd_or_assert`, `proposed_minimal_fix`.",
        "Return `[]` if no real defects are found. Do not wrap the array in prose.",
    ]
    if extra_context:
        lines += ["", "## Extra context", str(extra_context)]
    return "\n".join(lines)


def _extract_arrays(raw_text: str) -> list:
    text = raw_text or ""
    out: list = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I):
        try:
            data = json.loads(match.group(1).strip())
        except (ValueError, TypeError):
            continue
        if isinstance(data, list):
            out.append(data)
    if out:
        return out
    decoder = json.JSONDecoder()
    pos = len(text)
    fallback: list = []
    while True:
        idx = text.rfind("[", 0, pos)
        if idx == -1:
            break
        try:
            data, _end = decoder.raw_decode(text, idx)
        except (ValueError, TypeError):
            pos = idx
            continue
        if isinstance(data, list):
            if any(isinstance(item, dict) for item in data):
                return [data]
            if not fallback:
                fallback = [data]
        pos = idx
    return fallback


def parse_audit_findings(raw_text: str) -> list[dict]:
    """Extract findings JSON array and keep only proof-by-reproduction items."""
    findings: list[dict] = []
    for arr in _extract_arrays(raw_text):
        for item in arr:
            if not isinstance(item, dict):
                continue
            file_val = item.get("file")
            evidence = item.get("evidence")
            repro = item.get("repro_cmd_or_assert")
            if not all(
                isinstance(v, str) and v.strip() for v in (file_val, evidence, repro)
            ):
                continue
            sev = str(item.get("severity") or "medium").strip().lower()
            if sev not in _SEVERITIES:
                sev = "medium"
            findings.append(
                {
                    "id": str(item.get("id") or f"finding-{len(findings) + 1}").strip(),
                    "severity": sev,
                    "category": str(item.get("category") or "unknown").strip(),
                    "file": file_val.strip(),
                    "evidence": evidence.strip(),
                    "repro_cmd_or_assert": repro.strip(),
                    "proposed_minimal_fix": str(item.get("proposed_minimal_fix") or "").strip(),
                }
            )
    return findings
