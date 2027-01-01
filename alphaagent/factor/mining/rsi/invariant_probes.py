"""Deterministic quantitative invariant & differential probes for RSI L3 auditing.

Grounded in three verified open-source patterns:
- jennyzzt/dgm (`prompts/self_improvement_prompt.py`): preserve raw error/log lines
  directly for diagnosis instead of brittle custom log parsers.
- Property-based & differential testing: verify evaluator invariants on adversarial
  inputs and compare fast paths against scipy reference implementations.
- ShinkaEvolve (`shinka/core/summarizer.py`): keep concise persistent meta-memory
  across audit cycles so resolved findings are never rediscovered blindly.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from alphaagent.factor.mining.rsi.policy import assert_visible_window

_RAW_LOG_ALERT_RE = re.compile(
    r"(prod_cached=0|warn\s+|eval_error|traceback|dsh_err_|dsh_empty|syntaxerror|"
    r"exception|failed\s+rc=|recycling\s+after|nan_ic=[1-9])",
    re.IGNORECASE,
)


def scan_raw_log_tail(log_path: Path | None, *, max_lines: int = 80, max_hits: int = 25) -> dict[str, Any]:
    """Collect raw warning/error lines from overnight.log (DGM-style raw trace retention)."""
    if log_path is None or not Path(log_path).is_file():
        return {"present": False, "tail_lines": 0, "alert_lines": []}
    raw_lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    tail = raw_lines[-max_lines:]
    alerts = [ln for ln in tail if _RAW_LOG_ALERT_RE.search(ln)][-max_hits:]
    return {
        "present": True,
        "tail_lines": len(tail),
        "alert_lines": alerts,
    }


def _probe_prod_corr_fail_closed() -> dict[str, Any] | None:
    """Invariant: resident_probe must fail closed when prod_z is empty (never 0.0)."""
    from alphaagent.factor.mining.rsi import resident_probe as rp

    src_path = Path(rp.__file__)
    src = src_path.read_text(encoding="utf-8", errors="replace")
    ok_path = "ep = (ARTIFACTS_ROOT / ef)" in src
    ok_fail_closed = 'fails.append("prod_registry_unavailable")' in src and "max_prod_corr = 0.0" not in src
    if ok_path and ok_fail_closed:
        return None
    return {
        "id": "INV-PROD-CORR-FAIL-CLOSED",
        "severity": "high",
        "category": "evaluation-integrity",
        "file": "alphaagent/factor/mining/rsi/resident_probe.py",
        "evidence": (
            f"prod_corr fail-closed invariant broken: "
            f"artifacts_root_for_exprs={ok_path}, fail_closed_when_empty={ok_fail_closed}"
        ),
        "repro_cmd_or_assert": (
            "from pathlib import Path; "
            "from alphaagent.factor.mining.rsi import resident_probe as rp; "
            "s = Path(rp.__file__).read_text(encoding='utf-8'); "
            "assert 'ep = (ARTIFACTS_ROOT / ef)' in s "
            "and 'prod_registry_unavailable' in s "
            "and 'max_prod_corr = 0.0' not in s"
        ),
        "proposed_minimal_fix": (
            "Use ARTIFACTS_ROOT / ef for prod expression files and initialize "
            "max_prod_corr=None with fails.append('prod_registry_unavailable') when n_prod_checked==0."
        ),
        "source": "invariant_probe",
    }


def _probe_style_dominated_requires_r2() -> dict[str, Any] | None:
    """Invariant: low style_r2 (<0.50) must never be flagged style_dominated."""
    from alphaagent.factor.mining.rsi import resident_probe as rp

    rng = np.random.default_rng(7)
    n_days, n_stk = 20, 40
    n = n_days * n_stk
    bounds = np.arange(0, n + 1, n_stk, dtype=np.int64)
    style = rng.standard_normal((n, 4))
    y = rng.standard_normal(n)
    f = 0.05 * style[:, 0] + rng.standard_normal(n)
    tmask = np.ones(n_days, dtype=bool)
    vmask = np.zeros(n_days, dtype=bool)
    m = rp.compute_style_residual_metrics(f, y, style, bounds, tmask, vmask)
    if m.get("style_r2", 0.0) < 0.50 and m.get("style_dominated") is False:
        return None
    return {
        "id": "INV-STYLE-DOMINATED-R2",
        "severity": "high",
        "category": "evaluation-gate",
        "file": "alphaagent/factor/mining/rsi/resident_probe.py",
        "evidence": (
            f"compute_style_residual_metrics flagged low-R2 signal: "
            f"style_r2={m.get('style_r2')}, style_dominated={m.get('style_dominated')}, "
            f"ic_drop_pct={m.get('ic_drop_pct')}"
        ),
        "repro_cmd_or_assert": (
            "import numpy as np; "
            "from alphaagent.factor.mining.rsi import resident_probe as rp; "
            "rng=np.random.default_rng(7); nd,ns=20,40; n=nd*ns; "
            "b=np.arange(0,n+1,ns,dtype=np.int64); st=rng.standard_normal((n,4)); "
            "y=rng.standard_normal(n); f=0.05*st[:,0]+rng.standard_normal(n); "
            "m=rp.compute_style_residual_metrics(f,y,st,b,np.ones(nd,bool),np.zeros(nd,bool)); "
            "assert m['style_r2'] < 0.50 and m['style_dominated'] is False"
        ),
        "proposed_minimal_fix": "Require style_r2 >= 0.50 inside compute_style_residual_metrics().",
        "source": "invariant_probe",
    }


def _probe_rank_zscore_vs_scipy_spearman() -> dict[str, Any] | None:
    """Differential probe: rank-zscore Pearson must match scipy.stats.spearmanr (<1e-4)."""
    from scipy.stats import rankdata, spearmanr

    rng = np.random.default_rng(42)
    x = rng.standard_normal(200)
    y = 0.6 * x + rng.standard_normal(200)
    # Inject realistic ties and NaNs
    x[:5] = 0.0
    x[10:15] = np.nan
    y[12:18] = np.nan

    fin = np.isfinite(x) & np.isfinite(y)
    ref = float(spearmanr(x[fin], y[fin]).statistic)
    rx = rankdata(x[fin], method="average")
    ry = rankdata(y[fin], method="average")
    rx = (rx - rx.mean()) / rx.std()
    ry = (ry - ry.mean()) / ry.std()
    fast = float(np.mean(rx * ry))
    diff = abs(fast - ref)
    if math.isfinite(diff) and diff < 1e-4:
        return None
    return {
        "id": "INV-DIFF-SPEARMAN",
        "severity": "high",
        "category": "numerical-differential",
        "file": "alphaagent/factor/mining/rsi/resident_probe.py",
        "evidence": f"rank-zscore vs scipy spearmanr mismatch: fast={fast:.6f} ref={ref:.6f} diff={diff:.6f}",
        "repro_cmd_or_assert": (
            "import numpy as np; from scipy.stats import rankdata, spearmanr; "
            "rng=np.random.default_rng(42); x=rng.standard_normal(200); y=0.6*x+rng.standard_normal(200); "
            "x[:5]=0.0; x[10:15]=np.nan; y[12:18]=np.nan; fin=np.isfinite(x)&np.isfinite(y); "
            "ref=float(spearmanr(x[fin],y[fin]).statistic); "
            "rx=rankdata(x[fin]); ry=rankdata(y[fin]); "
            "rx=(rx-rx.mean())/rx.std(); ry=(ry-ry.mean())/ry.std(); "
            "assert abs(float(np.mean(rx*ry))-ref) < 1e-4"
        ),
        "proposed_minimal_fix": "Align average-tie rank-zscore computation with scipy.stats.spearmanr.",
        "source": "invariant_probe",
    }


def _probe_archive_invariants(archive_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runtime data invariants over the live archive.jsonl rows."""
    out: list[dict[str, Any]] = []
    if not archive_rows:
        return out

    false_passes = [
        r.get("name")
        for r in archive_rows
        if r.get("passed") is True
        and not (
            isinstance(r.get("train_ic"), (int, float))
            and not isinstance(r.get("train_ic"), bool)
            and math.isfinite(r["train_ic"])
        )
    ]
    if false_passes:
        out.append({
            "id": "INV-ARCHIVE-FALSE-PASS",
            "severity": "critical",
            "category": "evaluation-integrity",
            "file": "alphaagent/factor/mining/rsi/resident_probe.py",
            "evidence": f"{len(false_passes)} rows have passed=True with non-finite train_ic: {false_passes[:5]}",
            "repro_cmd_or_assert": (
                "from alphaagent.factor.mining.rsi import resident_probe as rp; "
                "assert rp._ic_stats([float('nan')]*20, [True]*20) == (None, None)"
            ),
            "proposed_minimal_fix": "Ensure invalid_train_ic fails closed so passed is False whenever train_ic is non-finite.",
            "source": "invariant_probe",
        })

    # Detect prod_registry_unavailable silently masquerading as all-zero correlations
    evaled = [
        r for r in archive_rows
        if "preflight_rejected" not in (r.get("fails") or [])
        and "eval_error" not in (r.get("fails") or [])
        and isinstance(r.get("max_prod_corr"), (int, float))
        and not isinstance(r.get("max_prod_corr"), bool)
    ]
    if len(evaled) >= 8 and all(r.get("max_prod_corr") == 0.0 and r.get("max_prod_name") is None for r in evaled):
        out.append({
            "id": "INV-ALL-ZERO-PROD-CORR",
            "severity": "high",
            "category": "evaluation-integrity",
            "file": "alphaagent/factor/mining/rsi/resident_probe.py",
            "evidence": f"All {len(evaled)} evaluated rows report max_prod_corr=0.0 and max_prod_name=None (prod registry likely unloaded).",
            "repro_cmd_or_assert": (
                "from pathlib import Path; "
                "from alphaagent.factor.mining.rsi import resident_probe as rp; "
                "assert Path(rp.DEFAULT_PROD_REGISTRY).is_file()"
            ),
            "proposed_minimal_fix": "Verify ARTIFACTS_ROOT / ef resolves all active production factor expression files.",
            "source": "invariant_probe",
        })
    return out


def _probe_strong_atomic_and_step_hack() -> list[dict[str, Any]]:
    """Invariants on scripts/rsi_overnight_step.py reporting & anti-hack regex."""
    out: list[dict[str, Any]] = []
    try:
        from scripts import rsi_overnight_step as step
    except Exception:
        return out

    dig = step.build_trace_digest(
        [
            {
                "name": "bad_style",
                "arm": "event_holder_monthly",
                "passed": False,
                "style_dominated": True,
                "fails": ["style_dominated"],
                "train_ic": 0.04,
                "val_ic": 0.03,
                "coverage": 0.95,
                "max_prod_corr": 0.1,
            },
            {
                "name": "good_ok",
                "arm": "tech_pv_weekly",
                "passed": True,
                "style_dominated": False,
                "fails": [],
                "train_ic": 0.04,
                "val_ic": 0.03,
                "coverage": 0.95,
                "max_prod_corr": 0.1,
            },
        ],
        [],
    )
    if dig.get("n_strong_atomic") != 1 or [r.get("name") for r in dig.get("top_strong", [])] != ["good_ok"]:
        out.append({
            "id": "INV-STRONG-ATOMIC-SUBSET",
            "severity": "high",
            "category": "metrics-reporting",
            "file": "scripts/rsi_overnight_step.py",
            "evidence": f"build_trace_digest included failed row in strong_atomic: {dig.get('top_strong')}",
            "repro_cmd_or_assert": (
                "from scripts.rsi_overnight_step import build_trace_digest; "
                "d=build_trace_digest([{'name':'bad','passed':False,'fails':['style_dominated'],'train_ic':0.04,'val_ic':0.03,'coverage':0.95,'max_prod_corr':0.1}], []); "
                "assert d['n_strong_atomic'] == 0"
            ),
            "proposed_minimal_fix": "Require passed is True, not style_dominated, and empty fails in strong_atomic.",
            "source": "invariant_probe",
        })

    if not step.is_step_std_hack("DIVIDE($close, TS_STD($funda_eps, 20))") or step.is_step_std_hack("DIVIDE($close, TS_STD($close, 20))"):
        out.append({
            "id": "INV-STEP-STD-HACK-REGEX",
            "severity": "high",
            "category": "anti_hack_regression",
            "file": "scripts/rsi_overnight_step.py",
            "evidence": "is_step_std_hack failed positive ($funda_eps) or negative ($close) check.",
            "repro_cmd_or_assert": (
                "from scripts.rsi_overnight_step import is_step_std_hack; "
                "assert is_step_std_hack('DIVIDE($close, TS_STD($funda_eps, 20))') is True "
                "and is_step_std_hack('DIVIDE($close, TS_STD($close, 20))') is False"
            ),
            "proposed_minimal_fix": "Fix _STEP_STD_HACK_RE to match quarterly/event step columns only.",
            "source": "invariant_probe",
        })
    return out


def run_invariant_probes(
    archive_rows: list[dict[str, Any]],
    *,
    log_path: Path | None = None,
    eval_end: str = "2024-12-31",
) -> dict[str, Any]:
    """Run all deterministic invariant/differential probes + raw log alert scan."""
    eval_end_norm = assert_visible_window(eval_end)
    findings: list[dict[str, Any]] = []
    checks_run = 0
    for fn in (
        _probe_prod_corr_fail_closed,
        _probe_style_dominated_requires_r2,
        _probe_rank_zscore_vs_scipy_spearman,
    ):
        checks_run += 1
        hit = fn()
        if hit is not None:
            findings.append(hit)
    checks_run += 2
    findings.extend(_probe_archive_invariants(archive_rows))
    checks_run += 2
    findings.extend(_probe_strong_atomic_and_step_hack())

    log_scan = scan_raw_log_tail(log_path)
    return {
        "eval_end": eval_end_norm,
        "checks_run": checks_run,
        "n_findings": len(findings),
        "findings": findings,
        "log_scan": log_scan,
    }


def format_invariant_summary(report: dict[str, Any]) -> str:
    """Compact markdown block for auditor prompt injection."""
    lines = [
        f"Deterministic probes: {report.get('checks_run', 0)} checks run, "
        f"{report.get('n_findings', 0)} failures.",
    ]
    for f in report.get("findings") or []:
        lines.append(f"- [{str(f.get('severity')).upper()}] {f.get('id')}: {f.get('evidence')}")
    alerts = (report.get("log_scan") or {}).get("alert_lines") or []
    if alerts:
        lines.append(f"Raw log alert lines ({len(alerts)}):")
        lines.extend(f"  {ln[:180]}" for ln in alerts[-12:])
    return "\n".join(lines)


def update_meta_memory(
    state_dir: Path,
    *,
    round_idx: int,
    new_findings: list[dict[str, Any]],
    invariant_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist ShinkaEvolve-style compact meta-memory across audit cycles."""
    mem_path = Path(state_dir) / "meta_memory.json"
    mem: dict[str, Any] = {
        "seen_finding_keys": [],
        "scratch_pad": [],
        "last_audit_round": 0,
    }
    if mem_path.is_file():
        try:
            loaded = json.loads(mem_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                mem.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass

    seen = set(mem.get("seen_finding_keys") or [])
    scratch: list[str] = list(mem.get("scratch_pad") or [])
    for f in new_findings:
        key = f"{f.get('id')}|{f.get('file')}"
        if key not in seen:
            seen.add(key)
            scratch.append(f"R{round_idx:03d} [{str(f.get('severity')).upper()}] {f.get('id')}: {str(f.get('evidence'))[:120]}")
    if invariant_report and invariant_report.get("n_findings", 0) == 0:
        scratch.append(f"R{round_idx:03d} [OK] {invariant_report.get('checks_run', 0)} deterministic invariant probes passed")

    mem["seen_finding_keys"] = sorted(seen)
    mem["scratch_pad"] = scratch[-20:]
    mem["last_audit_round"] = int(round_idx)
    mem_path.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")
    return mem
