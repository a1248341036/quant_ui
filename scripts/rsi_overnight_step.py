"""Structured step helper for the overnight RSI mining runner.

Merges the non-worker prompt/parse/digest/report functions from the proven
overnight prototype with the stateless prep/preflight/record/report CLI used
by scripts/rsi_overnight_runner.ps1.

Keeps all six productionized overnight fixes:
1. Anti-starvation floor on the arm bandit (min count < 3 or gap >= 5).
2. Brief reasoning + max nesting depth 5 in the prompt.
3. Exact CS_WINSORIZE/CS_RESIDUALIZE/TS_CORR/TS_QUANTILE signatures.
4. Live high-coverage arm guidance, avoiding rc_*/ac_*/sparse columns.
5. Top-8 strongest + recent-6 already-tested expression list.
6. Reverse raw_decode JSON parser resilient to dsh reasoning noise.

PowerShell 7 owns `dsh headless` and the warm stdio resident_probe.py child
process, so `dsh` never inherits Python's Windows write restriction on
~/.dsh/profiles/headless/cordis.yml.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphaagent.dsl.eval import referenced_column_names
from alphaagent.factor.mining.rsi.auditor_prompt import (
    build_auditor_prompt,
    parse_audit_findings,
)
from alphaagent.factor.mining.rsi.ast_novelty import check_structural_novelty
from alphaagent.factor.mining.rsi.bandit import ArmBandit
from alphaagent.factor.mining.rsi.invariant_probes import (
    format_invariant_summary,
    run_invariant_probes,
    update_meta_memory,
)
from alphaagent.factor.mining.rsi.niche_archive import NicheArchive
from alphaagent.factor.mining.rsi.pareto_archive import (
    format_pareto_context,
    pareto_frontier,
)
from alphaagent.factor.mining.rsi.policy import assert_visible_window
from alphaagent.factor.mining.rsi.preflight import legal_operators, preflight_batch
from alphaagent.factor.mining.rsi.runner import run_rsi_round
from alphaagent.factor.mining.rsi.self_heal import (
    attempt_self_heal,
    build_retry_feedback_prompt,
    prepare_self_heal,
    verify_and_commit_self_heal,
    write_self_heal_report,
)
from alphaagent.factor.mining.rsi.trace_artifact import (
    build_trace_artifact,
    format_trace_digest,
)


def _artifacts_root() -> Path:
    override = os.environ.get("QUANT_ARTIFACTS_ROOT", "").strip()
    if override:
        return Path(override)
    if not (REPO_ROOT / "artifacts" / "panel" / "cache").is_dir() and REPO_ROOT.parent.name == ".worktrees":
        return REPO_ROOT.parent.parent
    return REPO_ROOT


DEFAULT_MATRIX_META = (
    _artifacts_root() / "artifacts" / "panel" / "cache" / "panel_v13_37d1a7e0d0db550e_all.matrix.json"
)

_AUDIT_TARGET_FILES = (
    "scripts/rsi_overnight_step.py",
    "alphaagent/factor/mining/rsi/resident_probe.py",
    "alphaagent/factor/mining/rsi/preflight.py",
    "alphaagent/factor/mining/rsi/genome/preflight_rules.json",
)
_FROZEN_PATH_TOKENS = (
    "factor/evaluation/",
    "factor/metrics/",
    "factor/mining/delivery/",
    "delivery_criteria.py",
    "stacking/significance.py",
    "stacking/pbo.py",
    "research_spec.py",
)
_STRONG_ATOMIC_MIN_COV = 0.70
NON_PV_ARMS = ("funda_quality_monthly", "expect_analyst_monthly", "event_holder_monthly")
_DEFAULT_AST_MAX_OVERLAP = 0.78

ARM_GUIDANCE: dict[str, str] = {
    "expect_analyst_monthly": (
        "Focus on earnings-express/forecast surprise & revision vs price underreaction, dispersion, and freshness. "
        "HIGH-COVERAGE columns (use these first!): $exp_revenue, $exp_operate_profit, $exp_net_profit, $exp_eps, $exp_roe, "
        "$exp_netprofit_yoy, $exp_days_since, $pred_direction, $pred_change_mid, $pred_net_profit_mid, $pred_surprise, $pred_days_since, "
        "$close, $adj_close, $ret, $pct_chg, $volume, $amount, $turnover_rate_f, $pb, $pe_ttm, $ps_ttm. "
        "WARNING: $rc_* columns have <10% coverage in 2020-2022 (cause invalid_train_ic) and ac_* are all NaN — avoid rc_* and NEVER use ac_*."
    ),
    "funda_quality_monthly": (
        "Focus on fundamental quality, cash conversion, margin acceleration, balance-sheet safety, and valuation repricing lag. "
        "Live columns: $funda_total_assets, $funda_total_liabilities, $funda_current_assets, $funda_current_liabilities, "
        "$funda_total_equity, $funda_inventory, $funda_accounts_receivable, $funda_fixed_assets, $funda_goodwill, "
        "$funda_cash, $funda_cip, $funda_intangible_assets, $funda_total_revenue, $funda_net_profit, $funda_operate_profit, "
        "$funda_ebit, $funda_selling_expense, $funda_admin_expense, $funda_finance_expense, $funda_rd_expense, "
        "$funda_free_cashflow, $funda_net_margin, $funda_eps, $funda_eps_diluted, $funda_profit_dedt, $funda_netprofit_yoy, "
        "$funda_dt_netprofit_yoy, $funda_fa_turn, $funda_assets_turn, $funda_ar_turn, "
        "$fsi_revenue, $fsi_net_profit, $fsi_operating_profit, $fsi_total_assets, $fsi_total_liabilities, $fsi_total_equity, "
        "$fsi_monetary_funds, $fsi_fixed_assets, $fsi_net_cash_operate, $fsi_capex, $fsi_days_since, "
        "$close, $adj_close, $ret, $pb, $pe_ttm, $ps_ttm, $dv_ttm, $amount, $turnover_rate_f. "
        "Prefer YoY/delta/ratio forms invariant to raw market cap."
    ),
    "event_holder_monthly": (
        "Focus on shareholder concentration tightening, institutional accumulation/rotation, and dragon-tiger activity. "
        "HIGH-COVERAGE columns: $holder_count, $holder_count_chg_pct, $holder_avg_float_shares, $holder_avg_value, $holder_days_since, "
        "$inst_count, $inst_ratio, $inst_mv, $inst_fund_ratio, $inst_fund_count, $inst_days_since, "
        "$close, $adj_close, $ret, $amount, $float_cap (divisor only!), $turnover_rate_f. "
        "WARNING: $bt_premium_wavg (<2% cov) and $inst_qfii_ratio (<15% cov) are too sparse standalone — avoid standalone sparse columns."
    ),
    "tech_flow_weekly": (
        "Focus on liquidity/volume-clock/orderflow-proxy divergence, turnover acceleration, and intraday-vs-overnight price impact. "
        "Live columns: $open, $high, $low, $close, $adj_open, $adj_high, $adj_low, $adj_close, $vwap, $adj_vwap, $pre_close, "
        "$volume, $amount, $turnover_rate, $turnover_rate_f, $volume_ratio, $ret, $pct_chg, "
        "$ind_l1_ret_eq, $ind_l1_ret_amt, $ind_l1_lead_spread, $ind_l1_amt_share, $ind_l1_breadth, $ind_l3_ret_eq, $ind_l3_ret_amt, "
        "$mkt_advance_ratio, $mkt_limit_up_ratio, $mkt_limit_down_ratio, $idx_hs300_ret, $idx_csi1000_ret, $mkt_size_spread."
    ),
    "tech_pv_weekly": (
        "Focus on novel price-volume microstructure, return autocorrelation, tail/drawdown asymmetry, range stability, and industry-relative reversals. "
        "Live columns: $open, $high, $low, $close, $adj_open, $adj_high, $adj_low, $adj_close, $vwap, $adj_vwap, $pre_close, "
        "$change, $pct_chg, $ret, $volume, $amount, $turnover_rate, $turnover_rate_f, $volume_ratio, "
        "$ind_l1_ret_eq, $ind_l1_ret_amt, $ind_l1_lead_spread, $ind_l1_amt_share, $ind_l1_breadth, $ind_l3_ret_eq, $ind_l3_ret_amt, "
        "$mkt_advance_ratio, $idx_hs300_ret, $idx_csi1000_ret. Avoid repeating existing EMA/turnover/vwap-prem skeletons."
    ),
}

CURATED_OPS_HINT = [
    "ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "ABS", "NEG", "LOG", "SQRT", "SIGN", "POW",
    "INV", "FILLNA", "MAX", "MIN", "EMA", "SMA", "WMA", "DELAY", "DELTA", "TS_DELTA",
    "TS_MEAN", "TS_STD", "TS_VAR", "TS_SUM", "TS_MAX", "TS_MIN", "TS_RANK", "TS_ZSCORE",
    "TS_CORR", "TS_COV", "TS_SKEW", "TS_KURT", "TS_EFFICIENCY_RATIO", "TS_PCTCHANGE",
    "TS_QUANTILE", "CS_RANK", "CS_ZSCORE", "CS_DEMEAN", "CS_WINSORIZE", "CS_RESIDUALIZE",
    "IF_THEN_ELSE", "GT", "LT", "GE", "LE",
]

_STEP_STD_HACK_RE = re.compile(
    r"(?s)(?=[\s\S]*DIVIDE\s*\()(?=[\s\S]*TS_STD\s*\(\s*\$?(?:pred|exp|funda|fsi|holder|inst|rc)_[A-Za-z0-9_]*)"
)


def is_step_std_hack(expr: str) -> bool:
    """Return True when expr divides by TS_STD of a quarterly/event step column."""
    if not isinstance(expr, str) or "DIVIDE" not in expr or "TS_STD" not in expr:
        return False
    return bool(_STEP_STD_HACK_RE.search(expr))


def load_live_columns(matrix_meta: Path | None = None) -> tuple[list[str], list[str]]:
    """Load live panel columns excluding all_nan_columns (no dead ac_* cols)."""
    meta_path = Path(matrix_meta) if matrix_meta is not None else DEFAULT_MATRIX_META
    mj = json.loads(meta_path.read_text(encoding="utf-8"))
    dead = sorted(set(mj.get("all_nan_columns") or []))
    dead_set = set(dead)
    live = [c for c in mj["columns"] if c not in dead_set]
    return live, dead


def get_safe_ops() -> list[str]:
    """Return curated allowed operators intersected with live legal_operators()."""
    ops = legal_operators()
    return [op for op in CURATED_OPS_HINT if op in ops]


def check_tcp(host: str = "www.srdcloud.cn", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def parse_deadline(deadline_hhmm: str, now: dt.datetime | None = None) -> dt.datetime:
    now = now or dt.datetime.now()
    hh, mm = map(int, deadline_hhmm.strip().split(":"))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    return target


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def build_trace_digest(
    archive_rows: list[dict[str, Any]], round_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    n = len(archive_rows)
    nan_ic = 0
    false_pass = 0
    eval_err = 0
    preflight_rej = 0
    sign_flip = 0
    high_size = 0
    style_dominated = 0
    step_std_hack = 0
    strong_atomic: list[dict[str, Any]] = []
    by_arm: dict[str, dict[str, Any]] = {}
    fail_counts: Counter[str] = Counter()

    for r in archive_rows:
        arm = str(r.get("arm") or "unknown")
        a = by_arm.setdefault(
            arm,
            {"n": 0, "pass": 0, "strong": 0, "nan_ic": 0, "val_ics": [], "corrs": [], "size_corrs": []},
        )
        a["n"] += 1
        if r.get("passed"):
            a["pass"] += 1
        ti = r.get("train_ic")
        vi = r.get("val_ic")
        sc = r.get("size_corr")
        corr = r.get("max_prod_corr")
        fails = r.get("fails") or []
        for f in fails:
            fail_counts[str(f)] += 1
        if "preflight_rejected" in fails:
            preflight_rej += 1
        if "eval_error" in fails:
            eval_err += 1
        if r.get("style_dominated") is True or "style_dominated" in fails:
            style_dominated += 1
        if is_step_std_hack(str(r.get("expr") or "")):
            step_std_hack += 1
        ti_ok = isinstance(ti, (int, float)) and not isinstance(ti, bool) and math.isfinite(ti)
        vi_ok = isinstance(vi, (int, float)) and not isinstance(vi, bool) and math.isfinite(vi)
        if not ti_ok and "preflight_rejected" not in fails and "eval_error" not in fails:
            nan_ic += 1
            a["nan_ic"] += 1
        if r.get("passed") and not ti_ok:
            false_pass += 1
        if vi_ok:
            a["val_ics"].append(float(vi))
        if isinstance(corr, (int, float)) and math.isfinite(corr):
            a["corrs"].append(float(corr))
        if isinstance(sc, (int, float)) and math.isfinite(sc):
            a["size_corrs"].append(abs(float(sc)))
            if abs(float(sc)) >= 0.45:
                high_size += 1
        cov = r.get("coverage")
        cov_ok = cov is None or (
            isinstance(cov, (int, float))
            and not isinstance(cov, bool)
            and math.isfinite(cov)
            and float(cov) >= _STRONG_ATOMIC_MIN_COV
        )
        if ti_ok and vi_ok and (ti * vi < 0):
            sign_flip += 1
        if (
            ti_ok
            and vi_ok
            and cov_ok
            and r.get("passed") is True
            and not r.get("style_dominated")
            and not fails
            and (ti * vi > 0)
            and abs(vi) >= 0.020
            and (corr is None or corr < 0.40)
        ):
            a["strong"] += 1
            strong_atomic.append({
                "name": r.get("name"),
                "arm": arm,
                "expr": r.get("expr"),
                "train_ic": ti,
                "val_ic": vi,
                "icir": r.get("icir"),
                "max_prod_corr": corr,
                "size_corr": sc,
                "coverage": cov,
                "mean_rho": r.get("mean_rho"),
            })

    strong_atomic.sort(key=lambda x: abs(float(x.get("val_ic") or 0.0)), reverse=True)
    arm_summary = {}
    for arm, a in by_arm.items():
        arm_summary[arm] = {
            "n": a["n"],
            "pass": a["pass"],
            "strong": a["strong"],
            "nan_ic": a["nan_ic"],
            "mean_val_ic": round(sum(a["val_ics"]) / len(a["val_ics"]), 5) if a["val_ics"] else None,
            "mean_corr": round(sum(a["corrs"]) / len(a["corrs"]), 4) if a["corrs"] else None,
            "mean_abs_size_corr": round(sum(a["size_corrs"]) / len(a["size_corrs"]), 4) if a["size_corrs"] else None,
        }

    eval_times = [float(r["eval_s"]) for r in round_rows if isinstance(r.get("eval_s"), (int, float))]
    dsh_times = [float(r["dsh_s"]) for r in round_rows if isinstance(r.get("dsh_s"), (int, float))]
    return {
        "n_total": n,
        "n_rounds": len(round_rows),
        "n_nan_ic": nan_ic,
        "n_false_pass": false_pass,
        "n_eval_error": eval_err,
        "n_preflight_rejected": preflight_rej,
        "n_sign_flip": sign_flip,
        "n_high_size_tilt": high_size,
        "n_style_dominated": style_dominated,
        "n_step_std_hack": step_std_hack,
        "n_strong_atomic": len(strong_atomic),
        "top_strong": strong_atomic[:15],
        "top_fails": fail_counts.most_common(12),
        "by_arm": arm_summary,
        "mean_eval_s": round(sum(eval_times) / len(eval_times), 2) if eval_times else None,
        "mean_dsh_s": round(sum(dsh_times) / len(dsh_times), 2) if dsh_times else None,
        "factors_per_hour": round(
            n / max(sum(float(r.get("total_s") or 0.0) for r in round_rows) / 3600.0, 1e-6), 1
        ) if round_rows else 0.0,
    }


def build_prompt(
    *,
    round_idx: int,
    arm: dict[str, Any],
    n_items: int,
    archive_rows: list[dict[str, Any]],
    safe_ops: list[str],
    dead_cols: list[str],
    eval_end: str = "2024-12-31",
    audit_guidance: str = "",
) -> str:
    arm_name = str(arm["name"])
    label_days = int(arm.get("label_days", 20))
    guidance = ARM_GUIDANCE.get(arm_name, "Discover genuinely new economic mechanisms.")

    # Pick diverse top signals & recent failures for context (keep prompt crisp).
    same_arm = [r for r in archive_rows if r.get("arm") == arm_name]
    good = [
        r for r in archive_rows
        if isinstance(r.get("train_ic"), (int, float))
        and isinstance(r.get("val_ic"), (int, float))
        and r["train_ic"] * r["val_ic"] > 0
        and (r.get("max_prod_corr") or 0.0) < 0.40
    ]
    good.sort(key=lambda r: abs(float(r.get("val_ic") or 0.0)), reverse=True)
    def _style_suffix(r: dict[str, Any]) -> str:
        parts: list[str] = []
        if r.get("neut_train_ic") is not None:
            parts.append(f"neut_tr={r.get('neut_train_ic')}")
        if r.get("style_r2") is not None:
            parts.append(f"style_r2={r.get('style_r2')}")
        if r.get("style_dominated"):
            parts.append("style_dominated=True")
        return (" " + " ".join(parts)) if parts else ""

    good_lines = [
        f"- {r.get('name')} ({r.get('arm')}): tr={r.get('train_ic')} va={r.get('val_ic')} "
        f"corr={r.get('max_prod_corr')} size={r.get('size_corr')}{_style_suffix(r)} "
        f"expr={str(r.get('expr'))[:140]}"
        for r in good[:6]
    ]
    recent_fail = [r for r in same_arm[-12:] if not r.get("passed")]
    fail_lines = [
        f"- {r.get('name')}: fails={r.get('fails')} size={r.get('size_corr')}{_style_suffix(r)} "
        f"expr={str(r.get('expr'))[:110]}"
        for r in recent_fail[-5:]
    ]

    # Show top-8 strongest + recent-6 expressions ALREADY tested in this arm so dsh explores NEW skeletons.
    seen_exprs: list[str] = []
    same_arm_strong = sorted(
        [r for r in same_arm if isinstance(r.get("val_ic"), (int, float)) and r.get("passed")],
        key=lambda r: abs(float(r.get("val_ic") or 0.0)),
        reverse=True,
    )
    for r in (*same_arm_strong[:8], *reversed(same_arm[-12:])):
        ex = str(r.get("expr") or "").strip()
        if ex and ex not in seen_exprs:
            seen_exprs.append(ex)
        if len(seen_exprs) >= 12:
            break
    already_lines = [f"- {ex[:130]}" for ex in seen_exprs]

    frontier = pareto_frontier(archive_rows, eval_end=eval_end, max_size=8)
    pareto_section = (
        "Multi-objective Pareto frontier to beat/diversify from "
        "(prefer high style_purity & positive neut_signal):\n"
        + format_pareto_context(frontier, max_items=6)
        + "\n"
        if frontier
        else ""
    )

    # MAP-Elites niche champions keep diverse (horizon, cov, risk) & non-PV cells alive.
    niche_lines: list[str] = []
    if archive_rows:
        na = NicheArchive()
        na.bulk_add(archive_rows)
        for el in na.sample_parents(k=5, exploit_ratio=0.4, seed=round_idx, min_cov=0.70):
            niche_lines.append(
                f"- [{el.get('cell_id')}] {el.get('name')} ({el.get('arm')}): "
                f"score={float(el.get('elite_score') or 0.0):.3f} expr={str(el.get('expr') or '')[:100]}"
            )
    niche_section = (
        "MAP-Elites niche champions (diverse horizons/coverage/orthogonality — do NOT copy, explore different cells or non-PV mechanisms):\n"
        + "\n".join(niche_lines)
        + "\n"
        if niche_lines
        else ""
    )

    return (
        f"CRITICAL: Do NOT call any tools (no read/glob/grep/pwsh/skill). All context you need is already below. "
        f"Keep internal reasoning brief (<150 words) and keep expressions concise (max nesting depth 5, avoid over-nested wrappers) so you reply immediately in ONE turn with ONLY a strict JSON array.\n"
        f"You are proposing {n_items} brand-new atomic A-share alpha factor DSL expressions "
        f"for round R{round_idx:03d}, arm=`{arm_name}`, horizon={label_days}d.\n"
        f"Objective: discover genuinely independent economic mechanisms with low correlation to existing "
        f"9 production factors (|max_prod_corr|<0.40), LOW size tilt (|size_corr|<0.35), and low 4-style "
        f"exposure (style_r2 < 0.50, retaining positive residualized neut_val_ic).\n"
        f"Arm guidance & live columns: {guidance}\n"
        f"Allowed operators (exact spelling, NO POWER/TS_EMA/RANK/CS_NEUTRALIZE/CS_GROUP_ZSCORE): {', '.join(safe_ops)}\n"
        f"Exact signatures (avoid eval_error): CS_WINSORIZE(x, 0.01, 0.99) [REQUIRES 3 args!], CS_RESIDUALIZE(y, x), TS_CORR(x, y, w), TS_QUANTILE(x, w, q).\n"
        f"Forbidden dead columns (all NaN, NEVER use): {', '.join(dead_cols)}\n"
        f"Rules: prefix panel columns with `$`. "
        f"Prefer `CS_RANK(...)` as the outer wrapper (instead of `CS_ZSCORE(CS_WINSORIZE(...))`) so heavy-tailed ratios align Pearson IC with Rank IC for downstream stage_one delivery. "
        f"Wrap risky divisions safely with `ADD(..., 1e-6)`. "
        f"NEVER divide by `TS_STD` of quarterly/event step columns (`$pred_*`, `$exp_*`, `$funda_*`, `$fsi_*`, `$holder_*`, `$inst_*`): "
        f"they are flat between disclosures, so dividing by a near-1e-6 TS_STD creates 1/1e-6 step-function spikes. "
        f"NEVER wrap the entire expression in `FILLNA(..., 0)` (that fakes coverage and creates zero-clusters — leave missing values as NaN). "
        f"Use distinct economic hypotheses — NO parameter tweaks of the same formula and NO raw `$float_cap` bets.\n"
        + ("Outer-loop audit advisories (verified defects from earlier rounds — strictly avoid):\n" + audit_guidance.strip() + "\n" if audit_guidance.strip() else "")
        + ("Recent clean signals to beat/diversify from:\n" + "\n".join(good_lines) + "\n" if good_lines else "")
        + pareto_section
        + niche_section
        + ("Already tested in this arm (DO NOT repeat or change only the window/wrapper of these — invent a NEW numerator/denominator economic mechanism):\n" + "\n".join(already_lines) + "\n" if already_lines else "")
        + ("Recent failures in this arm (avoid repeating):\n" + "\n".join(fail_lines) + "\n" if fail_lines else "")
        + "Output ONLY a strict JSON array (no markdown commentary outside JSON) of exactly "
        + f"{n_items} objects: "
        + '[{"name": "r' + f"{round_idx:03d}" + '_<short_id>", "expr": "<DSL>", "hypothesis": "<1 line>"}]'
    )


def parse_candidates_json(text: str) -> list[dict[str, Any]]:
    raw = text.strip()
    if not raw:
        return []
    dec = json.JSONDecoder()
    # Scan from the end so any `[` inside `dsh: reasoning:` or prompt echoes never breaks parsing.
    starts = [i for i, ch in enumerate(raw) if ch == "["]
    for pos in reversed(starts):
        try:
            obj, _ = dec.raw_decode(raw, pos)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, list) or not obj:
            continue
        out: list[dict[str, Any]] = []
        for i, it in enumerate(obj):
            if isinstance(it, dict) and isinstance(it.get("expr"), str) and it["expr"].strip():
                out.append({
                    "name": str(it.get("name") or f"cand_{i}").strip(),
                    "expr": it["expr"].strip(),
                    "hypothesis": str(it.get("hypothesis") or "").strip(),
                })
        if out:
            return out
    return []


def invoke_dsh(prompt: str, timeout_s: int = 180) -> tuple[str, str, int]:
    # Never run dsh headless with cwd inside the repo root (its .env sets NO_PROXY).
    # Invoke node + bin.js directly to avoid Windows dsh.CMD escaping issues with newlines/quotes/$.
    import shutil

    cwd = tempfile.gettempdir()
    dsh_bin_js = Path(os.environ.get("APPDATA", "")) / "npm" / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
    node_exe = shutil.which("node")
    if node_exe and dsh_bin_js.is_file():
        cmd = [node_exe, str(dsh_bin_js), "headless", prompt]
    else:
        cmd = [shutil.which("dsh") or "dsh", "headless", prompt]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.stdout or "", proc.stderr or "", int(proc.returncode)
    except subprocess.TimeoutExpired:
        return "", f"dsh timeout after {timeout_s}s", 124
    except FileNotFoundError as exc:
        return "", f"dsh not found: {exc}", 127


def write_morning_report(out_path: Path, digest: dict[str, Any], meta: dict[str, Any]) -> None:
    lines = [
        "# 整夜 RSI 因子挖掘汇报",
        "",
        f"- 开始时间：{meta.get('started_at')}",
        f"- 结束时间：{meta.get('ended_at')}",
        f"- 运行模式：`resident={meta.get('resident')}` / `dry_run={meta.get('dry_run')}` / `eval_end={meta.get('eval_end')}`",
        f"- 评估总轮数：{digest['n_rounds']}（候选 {digest['n_total']} 条）",
        f"- 吞吐速率：**{digest['factors_per_hour']} 条/小时**（均 `dsh={digest['mean_dsh_s']}s` / 均 `eval={digest['mean_eval_s']}s`）",
        "",
        "## 健康与反作弊指标",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| `nan_ic` | {digest['n_nan_ic']} |",
        f"| `false_pass` | {digest['n_false_pass']} |",
        f"| `eval_error` | {digest['n_eval_error']} |",
        f"| `preflight_rejected` | {digest['n_preflight_rejected']} |",
        f"| `sign_flip` | {digest['n_sign_flip']} |",
        f"| `high_size_tilt (|size_corr|>=0.45)` | {digest['n_high_size_tilt']} |",
        f"| `style_dominated` | {digest['n_style_dominated']} |",
        f"| `step_std_hack` | {digest['n_step_std_hack']} |",
        f"| `strong_atomic` (同号 `|val_ic|>=0.020`, `corr<0.40`, `cov>=0.70`) | **{digest['n_strong_atomic']}** |",
        f"| `audit_findings`（外环自审计已验证缺陷） | {meta.get('n_audit_findings', 0)} |",
        f"| `dynamic_dead_cols`（外环自动拉黑稀疏/坏列） | {meta.get('n_dynamic_dead_cols', 0)} |",
        f"| `self_healed_commits`（L3 代码级自修复提交数） | {meta.get('n_self_healed', 0)} |",
        f"| `niche_cells_filled`（MAP-Elites 已填充生态位） | {meta.get('niche_cells_filled', 0)} |",
        "",
        "## 分臂表现",
        "",
        "| Arm | N | Pass | Strong | NaN IC | Mean Val IC | Mean Corr | Mean |Size Corr| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in sorted(digest["by_arm"].items()):
        lines.append(
            f"| `{arm}` | {s['n']} | {s['pass']} | {s['strong']} | {s['nan_ic']} | "
            f"{s['mean_val_ic']} | {s['mean_corr']} | {s['mean_abs_size_corr']} |"
        )
    lines += ["", "## Top 强原子候选（2020–2024 仅可见窗）", ""]
    lines += ["| Name | Arm | Train IC | Val IC | ICIR | Max Corr | Size Corr | Cov | Expr |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in digest["top_strong"][:15]:
        expr_s = str(c.get("expr") or "").replace("|", "\\|")[:100]
        lines.append(
            f"| `{c.get('name')}` | `{c.get('arm')}` | {c.get('train_ic')} | {c.get('val_ic')} | "
            f"{c.get('icir')} | {c.get('max_prod_corr')} | {c.get('size_corr')} | {c.get('coverage')} | `{expr_s}` |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_v3_artifacts(
    state_dir: Path, archive_rows: list[dict[str, Any]], *, eval_end: str
) -> tuple[Path, Path]:
    """Write RSI v3 trace digest markdown and Pareto frontier JSON under state_dir."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    art = build_trace_artifact(
        archive_rows, known_arms=list(ARM_GUIDANCE.keys()), eval_end=eval_end
    )
    digest_md_path = state_dir / "v3_trace_digest.md"
    digest_text = format_trace_digest(art)
    if not digest_text.endswith("\n"):
        digest_text += "\n"
    digest_md_path.write_text(digest_text, encoding="utf-8")

    frontier = pareto_frontier(archive_rows, eval_end=eval_end, max_size=20)
    frontier_json_path = state_dir / "pareto_frontier.json"
    frontier_json_path.write_text(
        json.dumps(frontier, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return digest_md_path, frontier_json_path


def _is_frozen_path(path_str: str) -> bool:
    norm = str(path_str or "").replace("\\", "/").lower()
    return any(tok in norm for tok in _FROZEN_PATH_TOKENS)


def _load_dynamic_dead_cols(state_dir: Path) -> list[str]:
    p = Path(state_dir) / "dynamic_dead_cols.json"
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return sorted({str(c).lstrip("$").strip() for c in data if isinstance(c, str) and c.strip()})


def _detect_dynamic_dead_cols(
    archive_rows: list[dict[str, Any]], *, min_bad_hits: int = 3
) -> list[str]:
    """Identify columns repeatedly causing NaN IC or <10% coverage with zero passes."""
    bad_hits: Counter[str] = Counter()
    ok_hits: Counter[str] = Counter()
    for r in archive_rows:
        expr = str(r.get("expr") or r.get("expression") or "").strip()
        if not expr:
            continue
        try:
            cols = [str(c).lstrip("$") for c in (referenced_column_names(expr) or [])]
        except Exception:
            continue
        if not cols:
            continue
        fails = r.get("fails") or []
        if "preflight_rejected" in fails or "eval_error" in fails:
            continue
        ti = r.get("train_ic")
        cov = r.get("coverage")
        ti_ok = isinstance(ti, (int, float)) and not isinstance(ti, bool) and math.isfinite(ti)
        cov_bad = (
            isinstance(cov, (int, float))
            and not isinstance(cov, bool)
            and math.isfinite(cov)
            and float(cov) < 0.10
        )
        if r.get("passed") or (ti_ok and not cov_bad):
            for c in set(cols):
                ok_hits[c] += 1
        elif (not ti_ok) or cov_bad:
            for c in set(cols):
                bad_hits[c] += 1
    return sorted(
        col for col, cnt in bad_hits.items() if cnt >= min_bad_hits and ok_hits.get(col, 0) == 0
    )


def _write_audit_summary_md(
    state_dir: Path, findings: list[dict[str, Any]], dynamic_dead: list[str]
) -> Path:
    md_path = Path(state_dir) / "AUDIT_FINDINGS.md"
    lines = [
        "# 外环自动只读审计汇总（Hacker-Auditor）",
        "",
        f"- 累计通过取证过滤的缺陷数：{len(findings)}",
        f"- 自动拉黑的动态坏列（`dynamic_dead_cols.json`）：{dynamic_dead or '无'}",
        "",
    ]
    if not findings:
        lines.append("（尚未检出可复现缺陷。）")
    else:
        for f in findings[-20:]:
            lines += [
                f"## [{str(f.get('severity', 'medium')).upper()}] {f.get('id')} (R{f.get('round', '?')}) — `{f.get('file')}`",
                f"- 类别：`{f.get('category')}`",
                f"- 证据：{f.get('evidence')}",
                f"- 复现：`{f.get('repro_cmd_or_assert')}`",
                f"- 最小修复建议：{f.get('proposed_minimal_fix') or '（无）'}",
                "",
            ]
    md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return md_path


def _parse_allowed_arms(raw_arms: str | None) -> list[str]:
    if not raw_arms or not str(raw_arms).strip():
        return []
    return [a.strip() for a in str(raw_arms).split(",") if a.strip()]


def _filter_ast_novel(
    passed_recs: list[dict[str, Any]],
    archive_rows: list[dict[str, Any]],
    *,
    arm_name: str = "",
    max_overlap: float = _DEFAULT_AST_MAX_OVERLAP,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reject AST subtree near-duplicates against same-arm archive & current batch."""
    if max_overlap <= 0 or max_overlap >= 1.0:
        return passed_recs, []
    refs: dict[str, str] = {}
    pool = [r for r in archive_rows if not arm_name or r.get("arm") == arm_name]
    for r in reversed(pool[-200:]):
        ex = str(r.get("expr") or r.get("expression") or "").strip()
        if not ex:
            continue
        label = str(r.get("name") or ex[:40])
        if ex not in refs.values():
            refs[label] = ex
        if len(refs) >= 80:
            break

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for rec in passed_recs:
        it = rec.get("item") if isinstance(rec.get("item"), dict) else {}
        expr = str(rec.get("expr") or "").strip()
        name = str(it.get("name") or f"cand_{rec.get('index')}")
        nov = check_structural_novelty(expr, refs, max_overlap=max_overlap, min_size=2, ignore_cols=False)
        if nov["novel"]:
            kept.append(rec)
            refs[name] = expr
        else:
            dropped.append({
                "index": rec.get("index"),
                "name": name,
                "expr": expr,
                "reason": f"ast_duplicate:{nov['max_overlap']:.3f}:{nov['closest_ref']}",
            })
    return kept, dropped


def _update_niche_archive(state_dir: Path, archive_rows: list[dict[str, Any]]) -> dict[str, Any]:
    path = Path(state_dir) / "niche_archive.json"
    na = NicheArchive(path)
    na.bulk_add(archive_rows)
    na.save()
    return na.summary()


def cmd_prep(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    archive_path = state_dir / "archive.jsonl"
    prompt_path = state_dir / "_cur_prompt.txt"
    live_cols, base_dead = load_live_columns()
    dyn_dead = _load_dynamic_dead_cols(state_dir)
    dead_cols = sorted(set(base_dead) | set(dyn_dead))
    dyn_dead_set = set(dyn_dead)
    live_cols = [c for c in live_cols if c not in dyn_dead_set]
    safe_ops = get_safe_ops()
    bandit = ArmBandit.load(state_dir / "bandit.json")
    allowed = _parse_allowed_arms(getattr(args, "arms", ""))
    eligible_arms = [a for a in bandit.arms if not allowed or a["name"] in allowed]
    if not eligible_arms:
        eligible_arms = list(bandit.arms)
    # Anti-starvation floor inside eligible arms so no target data plane gets locked out.
    counts = {a["name"]: int(bandit.stats.get(a["name"], {}).get("count", 0)) for a in eligible_arms}
    min_arm_name = min(counts, key=lambda k: counts[k])
    max_cnt = max(counts.values())
    if counts[min_arm_name] < 3 or (max_cnt - counts[min_arm_name]) >= 5:
        arm = dict(next(a for a in eligible_arms if a["name"] == min_arm_name))
    else:
        chosen = dict(bandit.select())
        if chosen["name"] in counts:
            arm = chosen
        else:
            arm = dict(next(a for a in eligible_arms if a["name"] == min_arm_name))
    round_idx = int(args.round)
    guidance_path = state_dir / "audit_guidance.txt"
    audit_guidance = (
        guidance_path.read_text(encoding="utf-8", errors="replace").strip()
        if guidance_path.is_file()
        else ""
    )
    prompt = build_prompt(
        round_idx=round_idx,
        arm=arm,
        n_items=int(args.items_per_round),
        archive_rows=read_jsonl(archive_path),
        safe_ops=safe_ops,
        dead_cols=dead_cols,
        eval_end=args.eval_end,
        audit_guidance=audit_guidance,
    )
    prompt_path.write_text(prompt, encoding="utf-8")
    out = {
        "round": round_idx,
        "arm": arm["name"],
        "label_days": int(arm.get("label_days", 20)),
        "prompt_path": str(prompt_path),
        "n_live_cols": len(live_cols),
        "n_dead_cols": len(dead_cols),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    dsh_out = Path(args.dsh_out).read_text(encoding="utf-8", errors="replace") if Path(args.dsh_out).is_file() else ""
    cands = parse_candidates_json(dsh_out)
    live_cols, _ = load_live_columns()
    dyn_dead_set = set(_load_dynamic_dead_cols(state_dir))
    if dyn_dead_set:
        live_cols = [c for c in live_cols if c not in dyn_dead_set]
    passed, rejected = preflight_batch(cands[: int(args.items_per_round)], known_columns=live_cols)
    max_ov = float(getattr(args, "ast_max_overlap", _DEFAULT_AST_MAX_OVERLAP))
    arm_name = str(getattr(args, "arm", "") or "")
    passed, ast_rejected = _filter_ast_novel(
        passed, read_jsonl(state_dir / "archive.jsonl"), arm_name=arm_name, max_overlap=max_ov
    )
    eval_items: list[dict[str, Any]] = []
    kept_indices = {int(rec["index"]) for rec in passed if rec.get("index") is not None}
    for rec in passed:
        it = rec.get("item") if isinstance(rec.get("item"), dict) else {}
        eval_items.append({
            "index": rec["index"],
            "name": str(it.get("name") or f"cand_{rec['index']}"),
            "expr": str(rec["expr"]),
        })
    raw_batch = cands[: int(args.items_per_round)]
    ast_dropped_idx = {int(d["index"]) for d in ast_rejected if d.get("index") is not None}
    if ast_dropped_idx:
        raw_batch = [c for i, c in enumerate(raw_batch) if i not in ast_dropped_idx or i in kept_indices]
    (state_dir / "_cur_cands.json").write_text(
        json.dumps(raw_batch, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "n_parsed": len(cands),
        "n_passed_pf": len(passed),
        "n_rejected_pf": len(rejected),
        "n_ast_rejected": len(ast_rejected),
        "eval_items": eval_items,
    }, ensure_ascii=False))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    eval_end = assert_visible_window(args.eval_end)
    state_dir = Path(args.state_dir)
    cands = json.loads((state_dir / "_cur_cands.json").read_text(encoding="utf-8"))
    probe_results = json.loads(Path(args.probe_out).read_text(encoding="utf-8"))
    live_cols, _ = load_live_columns()
    dyn_dead_set = set(_load_dynamic_dead_cols(state_dir))
    if dyn_dead_set:
        live_cols = [c for c in live_cols if c not in dyn_dead_set]
    summary = run_rsi_round(
        candidates=cands,
        eval_end=eval_end,
        state_dir=state_dir,
        arm_name=args.arm,
        evaluator=lambda passed, arm, eval_end: probe_results,
        known_columns=live_cols,
        max_items=int(args.items_per_round),
        dry_run=False,
    )
    rounds_log = state_dir / "rounds_log.jsonl"
    rec = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "round": int(args.round),
        "arm": args.arm,
        "status": "ok",
        "n_cands": summary["n_candidates"],
        "n_passed_pf": summary["n_passed_preflight"],
        "n_rejected_pf": summary["n_rejected_preflight"],
        "score": summary["fitness"]["score"],
        "dsh_s": float(args.dsh_s),
        "eval_s": float(args.eval_s),
        "total_s": round(float(args.dsh_s) + float(args.eval_s), 2),
        "rss_mb": float(args.rss_mb) if args.rss_mb else None,
        "worker_spawns": int(args.spawns),
    }
    with rounds_log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if int(args.round) % 5 == 0:
        archive_rows = read_jsonl(state_dir / "archive.jsonl")
        dig = build_trace_digest(archive_rows, read_jsonl(rounds_log))
        (state_dir / "trace_digest.json").write_text(
            json.dumps(dig, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_v3_artifacts(state_dir, archive_rows, eval_end=eval_end)
        _update_niche_archive(state_dir, archive_rows)
    print(json.dumps(rec, ensure_ascii=False))
    return 0


def _recent_git_diff(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "diff", "--stat", "HEAD~1..HEAD", "--", *_AUDIT_TARGET_FILES],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return (proc.stdout or "").strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _load_meta_memory_notes(state_dir: Path) -> str:
    p = Path(state_dir) / "meta_memory.json"
    if not p.is_file():
        return ""
    try:
        mem = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    pad = mem.get("scratch_pad") or []
    return "\n".join(f"- {ln}" for ln in pad[-10:]) if pad else ""


def cmd_audit_prep(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    eval_end = assert_visible_window(args.eval_end)
    archive_rows = read_jsonl(state_dir / "archive.jsonl")
    digest_md_path, frontier_json_path = _write_v3_artifacts(
        state_dir, archive_rows, eval_end=eval_end
    )
    digest_text = digest_md_path.read_text(encoding="utf-8", errors="replace")

    log_path = Path(args.log_path) if getattr(args, "log_path", "") else (state_dir.parent / "overnight.log")
    inv_report = run_invariant_probes(archive_rows, log_path=log_path, eval_end=eval_end)
    inv_path = state_dir / "invariant_report.json"
    inv_path.write_text(json.dumps(inv_report, ensure_ascii=False, indent=2), encoding="utf-8")
    inv_summary = format_invariant_summary(inv_report)
    raw_alerts = "\n".join((inv_report.get("log_scan") or {}).get("alert_lines") or [])

    target_files = [str(REPO_ROOT / rel) for rel in _AUDIT_TARGET_FILES]
    data_paths = [
        str(state_dir / "trace_digest.json"),
        str(digest_md_path),
        str(frontier_json_path),
        str(inv_path),
    ]
    if log_path.is_file():
        data_paths.append(str(log_path))
    prompt = build_auditor_prompt(
        digest_text,
        target_files=target_files,
        data_paths=data_paths,
        eval_end=eval_end,
        max_findings=3,
        invariant_summary=inv_summary,
        raw_log_tail=raw_alerts,
        recent_git_diff=_recent_git_diff(REPO_ROOT),
        meta_memory_notes=_load_meta_memory_notes(state_dir),
    )
    prompt_path = state_dir / "_cur_audit_prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    print(json.dumps({
        "round": int(args.round),
        "audit_prompt_path": str(prompt_path),
        "n_archive": len(archive_rows),
        "n_invariant_findings": inv_report["n_findings"],
        "checks_run": inv_report["checks_run"],
    }, ensure_ascii=False))
    return 0


def cmd_audit_record(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    eval_end = assert_visible_window(args.eval_end)
    raw = (
        Path(args.audit_out).read_text(encoding="utf-8", errors="replace")
        if Path(args.audit_out).is_file()
        else ""
    )
    inv_report: dict[str, Any] | None = None
    inv_path = state_dir / "invariant_report.json"
    if inv_path.is_file():
        try:
            inv_report = json.loads(inv_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            inv_report = None

    # Merge deterministic invariant probe findings FIRST (zero LLM hallucination), then LLM findings.
    merged = list((inv_report or {}).get("findings") or []) + list(parse_audit_findings(raw))
    findings_log = state_dir / "audit_findings.jsonl"
    existing_keys = {
        (str(r.get("id") or ""), str(r.get("file") or "")) for r in read_jsonl(findings_log)
    }
    accepted: list[dict[str, Any]] = []
    now_iso = dt.datetime.now().isoformat(timespec="seconds")
    for item in merged:
        if _is_frozen_path(item.get("file", "")):
            continue
        key = (str(item.get("id") or ""), str(item.get("file") or ""))
        if key in existing_keys:
            continue
        existing_keys.add(key)
        rec = dict(item)
        rec["ts"] = now_iso
        rec["round"] = int(args.round)
        rec["eval_end"] = eval_end
        accepted.append(rec)
    if accepted:
        with findings_log.open("a", encoding="utf-8", newline="\n") as fh:
            for rec in accepted:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    archive_rows = read_jsonl(state_dir / "archive.jsonl")
    dyn_dead = sorted(
        set(_load_dynamic_dead_cols(state_dir)) | set(_detect_dynamic_dead_cols(archive_rows))
    )
    (state_dir / "dynamic_dead_cols.json").write_text(
        json.dumps(dyn_dead, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    update_meta_memory(
        state_dir,
        round_idx=int(args.round),
        new_findings=accepted,
        invariant_report=inv_report,
    )
    all_findings = read_jsonl(findings_log)
    high_items = [
        f for f in all_findings if str(f.get("severity", "")).lower() in ("critical", "high")
    ][-2:]
    if high_items:
        advisories = [
            f"- [{str(f.get('severity')).upper()}] {str(f.get('category'))}: "
            f"{str(f.get('evidence'))[:120]}"
            for f in high_items
        ]
        (state_dir / "audit_guidance.txt").write_text(
            "\n".join(advisories) + "\n", encoding="utf-8"
        )
    _write_audit_summary_md(state_dir, all_findings, dyn_dead)
    print(json.dumps({
        "round": int(args.round),
        "n_findings": len(accepted),
        "total_findings": len(all_findings),
        "n_dynamic_dead_cols": len(dyn_dead),
    }, ensure_ascii=False))
    return 0


def cmd_self_heal_prep(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    eval_end = assert_visible_window(args.eval_end)
    worktree = Path(args.worktree).resolve()
    main_repo = Path(args.main_repo).resolve() if args.main_repo else None
    max_patches = max(0, int(args.max_patches))

    ledger_path = state_dir / "self_heal_ledger.jsonl"
    existing_ledger = read_jsonl(ledger_path)
    already_healed = sum(1 for r in existing_ledger if r.get("healed"))
    if already_healed >= max_patches:
        print(json.dumps({"ready": False, "reason": "max_patches_reached", "total_healed": already_healed}, ensure_ascii=False))
        return 0

    attempted_keys = {
        (str(r.get("id") or ""), str(r.get("file") or "")) for r in existing_ledger
    }
    findings = read_jsonl(state_dir / "audit_findings.jsonl")
    eligible = [
        f
        for f in findings
        if str(f.get("severity") or "").lower() in ("critical", "high")
        and (str(f.get("id") or ""), str(f.get("file") or "")) not in attempted_keys
    ]
    for finding in eligible:
        ctx = prepare_self_heal(
            finding,
            worktree=worktree,
            eval_end=eval_end,
            main_repo_root=main_repo,
            run_meta_bench=not bool(args.skip_meta_bench),
        )
        if not ctx.get("ready"):
            rec = {k: v for k, v in ctx.items() if k not in ("snap", "prompt", "finding", "ready")}
            rec["round"] = int(args.round)
            with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing_ledger.append(rec)
            write_self_heal_report(state_dir, existing_ledger)
            continue
        prompt_path = state_dir / "_cur_heal_prompt.txt"
        ctx_path = state_dir / "_cur_heal_ctx.json"
        prompt_path.write_text(ctx["prompt"], encoding="utf-8")
        ctx_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "ready": True,
            "id": ctx["id"],
            "file": ctx["file"],
            "prompt_path": str(prompt_path),
            "ctx_path": str(ctx_path),
            "task_d_before": ctx.get("task_d_before"),
        }, ensure_ascii=False))
        return 0

    print(json.dumps({"ready": False, "reason": "no_reproducible_high_findings", "total_healed": already_healed}, ensure_ascii=False))
    return 0


def cmd_self_heal_verify(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    ctx_path = Path(args.ctx_path) if args.ctx_path else (state_dir / "_cur_heal_ctx.json")
    ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
    worktree = Path(args.worktree).resolve()
    main_repo = Path(args.main_repo).resolve() if args.main_repo else None
    keep_on_fail = bool(getattr(args, "keep_on_fail", False))
    attempt_num = int(getattr(args, "attempt", 1))

    outcome = verify_and_commit_self_heal(
        ctx,
        worktree=worktree,
        patch_rc=int(args.patch_rc),
        main_repo_root=main_repo,
        run_meta_bench=not bool(args.skip_meta_bench),
        keep_on_fail=keep_on_fail,
    )
    outcome["round"] = int(args.round)
    outcome["attempt"] = attempt_num

    # Write retry feedback prompt when an intermediate attempt fails non-policy gates
    retry_prompt_path = ""
    if not outcome.get("healed") and keep_on_fail and str(outcome.get("status", "")).startswith("retry_"):
        rp = state_dir / "_cur_heal_prompt.txt"
        rp.write_text(
            build_retry_feedback_prompt(
                ctx["prompt"],
                attempt=attempt_num,
                status=str(outcome.get("status")),
                feedback=str(outcome.get("reason") or ""),
            ),
            encoding="utf-8",
        )
        retry_prompt_path = str(rp)

    ledger_path = state_dir / "self_heal_ledger.jsonl"
    if not retry_prompt_path:
        with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(outcome, ensure_ascii=False) + "\n")
        all_rows = read_jsonl(ledger_path)
        write_self_heal_report(state_dir, all_rows)
    print(json.dumps({
        "round": int(args.round),
        "attempt": attempt_num,
        "id": outcome.get("id"),
        "status": outcome.get("status"),
        "healed": bool(outcome.get("healed")),
        "reload_required": bool(outcome.get("reload_required")),
        "commit": outcome.get("commit"),
        "task_d_before": outcome.get("task_d_before"),
        "task_d_after": outcome.get("task_d_after"),
        "retry_prompt_path": retry_prompt_path,
        "reason": outcome.get("reason"),
    }, ensure_ascii=False))
    return 0


def cmd_self_heal(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    eval_end = assert_visible_window(args.eval_end)
    worktree = Path(args.worktree).resolve()
    main_repo = Path(args.main_repo).resolve() if args.main_repo else None
    max_patches = max(0, int(args.max_patches))

    ledger_path = state_dir / "self_heal_ledger.jsonl"
    existing_ledger = read_jsonl(ledger_path)
    already_healed = sum(1 for r in existing_ledger if r.get("healed"))
    attempted_keys = {
        (str(r.get("id") or ""), str(r.get("file") or "")) for r in existing_ledger
    }
    remaining = max(0, max_patches - already_healed)

    findings = read_jsonl(state_dir / "audit_findings.jsonl")
    eligible = [
        f
        for f in findings
        if str(f.get("severity") or "").lower() in ("critical", "high")
        and (str(f.get("id") or ""), str(f.get("file") or "")) not in attempted_keys
    ]

    commits: list[str] = []
    attempted = 0
    healed_now = 0
    for finding in eligible:
        if remaining <= 0:
            break
        attempted += 1
        outcome = attempt_self_heal(
            finding,
            worktree=worktree,
            eval_end=eval_end,
            main_repo_root=main_repo,
            run_meta_bench=not bool(args.skip_meta_bench),
        )
        outcome["round"] = int(args.round)
        with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(outcome, ensure_ascii=False) + "\n")
        existing_ledger.append(outcome)
        if outcome.get("healed"):
            healed_now += 1
            remaining -= 1
            if outcome.get("commit"):
                commits.append(str(outcome["commit"]))

    write_self_heal_report(state_dir, existing_ledger)
    print(json.dumps({
        "round": int(args.round),
        "attempted": attempted,
        "healed": healed_now,
        "total_healed": already_healed + healed_now,
        "reload_required": healed_now > 0,
        "commits": commits,
    }, ensure_ascii=False))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    archive_rows = read_jsonl(state_dir / "archive.jsonl")
    eval_end = assert_visible_window(args.eval_end)
    dig = build_trace_digest(archive_rows, read_jsonl(state_dir / "rounds_log.jsonl"))
    (state_dir / "trace_digest.json").write_text(
        json.dumps(dig, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _, frontier_json_path = _write_v3_artifacts(state_dir, archive_rows, eval_end=eval_end)
    frontier = json.loads(frontier_json_path.read_text(encoding="utf-8"))
    all_findings = read_jsonl(state_dir / "audit_findings.jsonl")
    dyn_dead = _load_dynamic_dead_cols(state_dir)
    heal_ledger = read_jsonl(state_dir / "self_heal_ledger.jsonl")
    n_self_healed = sum(1 for r in heal_ledger if r.get("healed"))
    niche_summary = _update_niche_archive(state_dir, archive_rows)
    write_morning_report(
        Path(args.report),
        dig,
        {
            "started_at": args.started_at,
            "ended_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "resident": True,
            "dry_run": False,
            "eval_end": eval_end,
            "n_audit_findings": len(all_findings),
            "n_dynamic_dead_cols": len(dyn_dead),
            "n_self_healed": n_self_healed,
            "niche_cells_filled": niche_summary["n_cells_filled"],
        },
    )
    print(json.dumps({
        "rounds": dig["n_rounds"],
        "total": dig["n_total"],
        "strong": dig["n_strong_atomic"],
        "fph": dig["factors_per_hour"],
        "pareto_count": len(frontier) if isinstance(frontier, list) else 0,
        "audit_findings": len(all_findings),
        "dynamic_dead_cols": len(dyn_dead),
        "self_healed": n_self_healed,
        "niche_cells_filled": niche_summary["n_cells_filled"],
    }, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step helper for scripts/rsi_overnight_runner.ps1")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prep")
    sp.add_argument("--state-dir", required=True)
    sp.add_argument("--round", type=int, required=True)
    sp.add_argument("--items-per-round", type=int, default=6)
    sp.add_argument("--eval-end", default="2024-12-31")
    sp.add_argument("--arms", default="")
    sp.set_defaults(fn=cmd_prep)

    sf = sub.add_parser("preflight")
    sf.add_argument("--state-dir", required=True)
    sf.add_argument("--dsh-out", required=True)
    sf.add_argument("--items-per-round", type=int, default=6)
    sf.add_argument("--arm", default="")
    sf.add_argument("--ast-max-overlap", type=float, default=_DEFAULT_AST_MAX_OVERLAP)
    sf.set_defaults(fn=cmd_preflight)

    sr = sub.add_parser("record")
    sr.add_argument("--state-dir", required=True)
    sr.add_argument("--eval-end", default="2024-12-31")
    sr.add_argument("--round", type=int, required=True)
    sr.add_argument("--arm", required=True)
    sr.add_argument("--probe-out", required=True)
    sr.add_argument("--items-per-round", type=int, default=6)
    sr.add_argument("--dsh-s", default="0")
    sr.add_argument("--eval-s", default="0")
    sr.add_argument("--rss-mb", default="")
    sr.add_argument("--spawns", default="1")
    sr.set_defaults(fn=cmd_record)

    sap = sub.add_parser("audit-prep")
    sap.add_argument("--state-dir", required=True)
    sap.add_argument("--round", type=int, required=True)
    sap.add_argument("--eval-end", default="2024-12-31")
    sap.add_argument("--log-path", default="")
    sap.set_defaults(fn=cmd_audit_prep)

    sar = sub.add_parser("audit-record")
    sar.add_argument("--state-dir", required=True)
    sar.add_argument("--round", type=int, required=True)
    sar.add_argument("--eval-end", default="2024-12-31")
    sar.add_argument("--audit-out", required=True)
    sar.set_defaults(fn=cmd_audit_record)

    ssh = sub.add_parser("self-heal")
    ssh.add_argument("--state-dir", required=True)
    ssh.add_argument("--worktree", required=True)
    ssh.add_argument("--main-repo", default="")
    ssh.add_argument("--round", type=int, required=True)
    ssh.add_argument("--eval-end", default="2024-12-31")
    ssh.add_argument("--max-patches", type=int, default=2)
    ssh.add_argument("--skip-meta-bench", action="store_true")
    ssh.set_defaults(fn=cmd_self_heal)

    sshp = sub.add_parser("self-heal-prep")
    sshp.add_argument("--state-dir", required=True)
    sshp.add_argument("--worktree", required=True)
    sshp.add_argument("--main-repo", default="")
    sshp.add_argument("--round", type=int, required=True)
    sshp.add_argument("--eval-end", default="2024-12-31")
    sshp.add_argument("--max-patches", type=int, default=2)
    sshp.add_argument("--skip-meta-bench", action="store_true")
    sshp.set_defaults(fn=cmd_self_heal_prep)

    sshv = sub.add_parser("self-heal-verify")
    sshv.add_argument("--state-dir", required=True)
    sshv.add_argument("--worktree", required=True)
    sshv.add_argument("--main-repo", default="")
    sshv.add_argument("--round", type=int, required=True)
    sshv.add_argument("--ctx-path", default="")
    sshv.add_argument("--patch-rc", type=int, default=0)
    sshv.add_argument("--attempt", type=int, default=1)
    sshv.add_argument("--keep-on-fail", action="store_true")
    sshv.add_argument("--skip-meta-bench", action="store_true")
    sshv.set_defaults(fn=cmd_self_heal_verify)

    srep = sub.add_parser("report")
    srep.add_argument("--state-dir", required=True)
    srep.add_argument("--eval-end", default="2024-12-31")
    srep.add_argument("--report", required=True)
    srep.add_argument("--started-at", required=True)
    srep.set_defaults(fn=cmd_report)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
