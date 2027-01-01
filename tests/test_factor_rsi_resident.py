"""Fast protocol + runner tests for the graduated RSI resident evaluator.

Zero panel RAM: only dry-run protocol / mocked metadata are exercised here.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphaagent.factor.mining.rsi.resident_client import ResidentProbeClient
import scripts.rsi_overnight_step as step
from alphaagent.factor.mining.rsi.resident_probe import compute_style_residual_metrics


@pytest.fixture
def work_tmp():
    root = Path(__file__).resolve().parent / "_rsi_resident_test_tmp"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_dry_run_ping_eval_and_clean_close():
    with ResidentProbeClient(eval_end="2024-12-31", dry_run_protocol=True, max_batches=5) as c:
        pong = c.ping()
        assert pong["ok"] is True and pong["pong"] is True and pong["loaded"] is False
        res = c.eval_batch([
            {"index": 0, "name": "f0", "expr": "ADD($close, $open)"},
            {"index": 1, "name": "f1", "expr": "DIVIDE($close, ADD($amount, 1e-6))"},
        ], label_days=20)
        assert len(res) == 2
        assert {
            "train_ic", "val_ic", "max_prod_corr", "size_corr", "coverage", "mean_rho",
            "neut_train_ic", "neut_val_ic", "neut_icir", "style_r2", "ic_drop_pct",
            "style_dominated",
        } <= set(res[0])
        assert c.spawn_count == 1
    assert c.spawn_count == 1
    assert c._proc is None


def test_worker_recycles_on_max_batches():
    with ResidentProbeClient(eval_end="2024-12-31", dry_run_protocol=True, max_batches=2) as c:
        c.eval_batch([{"index": 0, "name": "a", "expr": "$close"}], label_days=20)
        assert c.spawn_count == 1
        c.eval_batch([{"index": 0, "name": "b", "expr": "$open"}], label_days=20)
        # Worker signaled recycle=true and client closed it cleanly.
        assert c._proc is None
        c.eval_batch([{"index": 0, "name": "c", "expr": "$high"}], label_days=20)
        assert c.spawn_count == 2


def test_visible_window_rejects_2025():
    from alphaagent.factor.mining.rsi.policy import PolicyViolation

    with pytest.raises(PolicyViolation):
        ResidentProbeClient(eval_end="2025-01-02", dry_run_protocol=True)


def test_live_columns_exclude_all_nan_and_ops_valid(work_tmp: Path, monkeypatch):
    meta = work_tmp / "matrix.json"
    cols = [f"col_{i}" for i in range(250)] + ["close", "ac_target_price"]
    dead = ["ac_target_price", "ac_eps_fy"]
    meta.write_text(
        json.dumps({"columns": cols, "all_nan_columns": dead}),
        encoding="utf-8",
    )
    monkeypatch.setattr(step, "DEFAULT_MATRIX_META", meta)
    live, dead_out = step.load_live_columns()
    assert len(live) > 200
    assert "ac_target_price" in dead_out
    assert "ac_target_price" not in live
    assert "ac_eps_fy" in dead_out and "ac_eps_fy" not in live
    ops = step.get_safe_ops()
    assert "POW" in ops and "EMA" in ops
    assert "POWER" not in ops and "TS_EMA" not in ops
    assert set(ops) <= set(step.legal_operators())


def test_parse_candidates_json_handles_fences_and_noise():
    raw = (
        'dsh: reasoning:\nEcho prompt: [{"name": "ignored"}] and more [brackets]\n'
        '```json\n[{"name":"x1","expr":"$close","hypothesis":"h"}]\n```\nDone.'
    )
    got = step.parse_candidates_json(raw)
    assert len(got) == 1 and got[0]["name"] == "x1" and got[0]["expr"] == "$close"


def test_build_trace_digest_flags_nan_and_size_tilt():
    arch = [
        {"name": "ok1", "arm": "funda_quality_monthly", "passed": True, "train_ic": 0.03, "val_ic": 0.025, "max_prod_corr": 0.1, "size_corr": 0.12},
        {"name": "bad_nan", "arm": "expect_analyst_monthly", "passed": True, "train_ic": None, "val_ic": None, "max_prod_corr": 0.05},
        {"name": "tilt", "arm": "event_holder_monthly", "passed": True, "train_ic": 0.04, "val_ic": 0.03, "max_prod_corr": 0.2, "size_corr": -0.55},
    ]
    rnds = [{"round": 1, "eval_s": 5.0, "dsh_s": 30.0, "total_s": 35.0}]
    d = step.build_trace_digest(arch, rnds)
    assert d["n_nan_ic"] == 1
    assert d["n_false_pass"] == 1
    assert d["n_high_size_tilt"] == 1
    assert d["n_strong_atomic"] == 2


def test_dry_run_smoke_step_helper_prep_preflight_record_report(work_tmp: Path, monkeypatch):
    meta = work_tmp / "matrix.json"
    cols = [f"col_{i}" for i in range(250)] + ["close", "open", "amount", "ac_target_price"]
    dead = ["ac_target_price"]
    meta.write_text(
        json.dumps({"columns": cols, "all_nan_columns": dead}),
        encoding="utf-8",
    )
    monkeypatch.setattr(step, "DEFAULT_MATRIX_META", meta)

    state = work_tmp / "state"
    state.mkdir()

    # prep
    rc = step.main(["prep", "--state-dir", str(state), "--round", "1", "--items-per-round", "3"])
    assert rc == 0
    assert (state / "_cur_prompt.txt").is_file()
    prompt_text = (state / "_cur_prompt.txt").read_text(encoding="utf-8")
    assert "CS_WINSORIZE(x, 0.01, 0.99)" in prompt_text
    assert "max nesting depth 5" in prompt_text
    assert "ac_target_price" in prompt_text

    # preflight from noisy dsh output
    dsh_out = work_tmp / "dsh_out.txt"
    dsh_out.write_text(
        'dsh: reasoning: echoes [not json]\n'
        '```json\n[{"name":"r001_a","expr":"ADD($close, $open)","hypothesis":"h1"},'
        '{"name":"r001_bad","expr":"POWER($close, 2)","hypothesis":"h2"}]\n```\n',
        encoding="utf-8",
    )
    rc = step.main([
        "preflight", "--state-dir", str(state), "--dsh-out", str(dsh_out), "--items-per-round", "3",
    ])
    assert rc == 0
    assert (state / "_cur_cands.json").is_file()
    pf_json = json.loads(
        (state / "_cur_cands.json").read_text(encoding="utf-8")
    )
    assert len(pf_json) == 2

    # record using dry-run probe results
    probe = work_tmp / "probe.json"
    probe.write_text(
        json.dumps([
            {
                "index": 0,
                "name": "r001_a",
                "expr": "ADD($close, $open)",
                "label_days": 20,
                "passed": True,
                "fails": [],
                "train_ic": 0.03,
                "val_ic": 0.02,
                "train_icir": 0.5,
                "val_icir": 0.4,
                "icir": 0.5,
                "max_prod_corr": 0.1,
                "size_corr": 0.2,
                "coverage": 0.95,
                "mean_rho": 0.3,
                "winsor_decay": 0.05,
            }
        ]),
        encoding="utf-8",
    )
    rc = step.main([
        "record",
        "--state-dir", str(state),
        "--eval-end", "2024-12-31",
        "--round", "1",
        "--arm", "tech_pv_weekly",
        "--probe-out", str(probe),
        "--items-per-round", "3",
        "--dsh-s", "1.0",
        "--eval-s", "2.0",
        "--rss-mb", "100",
        "--spawns", "1",
    ])
    assert rc == 0
    assert (state / "rounds_log.jsonl").is_file()
    assert (state / "archive.jsonl").is_file()
    assert (state / "bandit.json").is_file()

    report = work_tmp / "report.md"
    rc = step.main([
        "report",
        "--state-dir", str(state),
        "--eval-end", "2024-12-31",
        "--report", str(report),
        "--started-at", "2027-01-01 00:00:00",
    ])
    assert rc == 0
    assert (state / "trace_digest.json").is_file()
    assert report.is_file()
    dig = json.loads((state / "trace_digest.json").read_text(encoding="utf-8"))
    assert dig["n_total"] >= 1


def _synthetic_style_panel(n_days: int = 20, n_stocks: int = 120, seed: int = 7):
    import numpy as np

    rng = np.random.default_rng(seed)
    n = n_days * n_stocks
    styles = rng.standard_normal((n, 2))
    # Daily cross-sectional standardization per style column.
    for d in range(n_days):
        seg = styles[d * n_stocks:(d + 1) * n_stocks]
        seg -= seg.mean(axis=0, keepdims=True)
        seg /= seg.std(axis=0, keepdims=True)
    style_z = styles.astype(np.float32)
    bounds = np.arange(0, n + 1, n_stocks, dtype=np.int64)
    train_mask = np.zeros(n_days, dtype=bool)
    train_mask[: n_days * 3 // 5] = True
    val_mask = ~train_mask
    return rng, styles, style_z, bounds, train_mask, val_mask


def test_compute_style_residual_metrics_pure_style():
    rng, styles, style_z, bounds, train_mask, val_mask = _synthetic_style_panel()
    n = len(styles)
    f = styles[:, 0] + 0.01 * rng.standard_normal(n)
    y = styles[:, 0] + 0.1 * rng.standard_normal(n)
    got = compute_style_residual_metrics(f, y, style_z, bounds, train_mask, val_mask)
    assert got["style_r2"] > 0.90
    assert got["neut_train_ic"] is not None and abs(got["neut_train_ic"]) < 0.05
    assert got["ic_drop_pct"] is not None and got["ic_drop_pct"] > 50.0
    assert got["style_dominated"] is True


def test_compute_style_residual_metrics_pure_alpha():
    rng, styles, style_z, bounds, train_mask, val_mask = _synthetic_style_panel(seed=11)
    n = len(styles)
    alpha = rng.standard_normal(n)
    f = alpha
    y = alpha + 0.5 * rng.standard_normal(n)
    got = compute_style_residual_metrics(f, y, style_z, bounds, train_mask, val_mask)
    assert got["style_r2"] < 0.10
    assert got["neut_train_ic"] is not None and got["neut_train_ic"] > 0.30
    assert got["style_dominated"] is False


def test_is_step_std_hack_catches_step_columns_only():
    hack = "DIVIDE(ABS($pred_net_profit_mid), ADD(TS_STD($pred_net_profit_mid, 20), 1e-6))"
    clean = "DIVIDE($ret, ADD(TS_STD($ret, 20), 1e-6))"
    assert step.is_step_std_hack(hack) is True
    assert step.is_step_std_hack(clean) is False


def test_preflight_rules_include_step_col_div_ts_std():
    from alphaagent.factor.mining.rsi import load_genome, preflight_dsl, validate_genome

    genome = load_genome()
    assert validate_genome(genome) == []
    rules = (genome.get("preflight_rules") or {}).get("rules") or []
    rule = next((r for r in rules if r.get("id") == "step_col_div_ts_std"), None)
    assert rule is not None
    assert rule.get("severity") == "warn"
    cols = ["pred_net_profit_mid", "ret"]
    hack = "DIVIDE(ABS($pred_net_profit_mid), ADD(TS_STD($pred_net_profit_mid, 20), 1e-6))"
    res = preflight_dsl(hack, known_columns=cols, extra_rules=[rule])
    assert any("step_col_div_ts_std" in w for w in res["warnings"])
    clean = "DIVIDE($ret, ADD(TS_STD($ret, 20), 1e-6))"
    res_clean = preflight_dsl(clean, known_columns=cols, extra_rules=[rule])
    assert not any("step_col_div_ts_std" in w for w in res_clean["warnings"])


def test_reject_style_dominated_client_dry_run_wiring():
    with ResidentProbeClient(
        eval_end="2024-12-31",
        dry_run_protocol=True,
        reject_style_dominated=True,
        max_batches=5,
    ) as c:
        c.ping()
        assert c.last_meta.get("reject_style_dominated") is True
        cands = [
            {"index": i, "name": f"c{i}", "expr": f"ADD($close, {i})"}
            for i in range(24)
        ]
        res = c.eval_batch(cands, label_days=20)
    dominated = [r for r in res if r.get("style_dominated")]
    assert dominated, "expected at least one dry-run style_dominated record"
    assert all("style_dominated" in r["fails"] and r["passed"] is False for r in dominated)

    with ResidentProbeClient(
        eval_end="2024-12-31",
        dry_run_protocol=True,
        reject_style_dominated=False,
        max_batches=5,
    ) as c2:
        res2 = c2.eval_batch(cands, label_days=20)
    dominated2 = [r for r in res2 if r.get("style_dominated")]
    assert dominated2
    assert all("style_dominated" not in r["fails"] for r in dominated2)


def test_overnight_step_prompt_includes_pareto_frontier_with_style_metrics():
    rows = [
        {
            "name": "pareto_a",
            "arm": "tech_pv_weekly",
            "expr": "ADD($close, $open)",
            "passed": True,
            "train_ic": 0.04,
            "val_ic": 0.03,
            "train_icir": 0.6,
            "max_prod_corr": 0.10,
            "size_corr": 0.15,
            "winsor_decay": 0.02,
            "style_r2": 0.20,
            "neut_train_ic": 0.03,
            "neut_val_ic": 0.025,
        },
        {
            "name": "pareto_b",
            "arm": "funda_quality_monthly",
            "expr": "ADD($ret, $volume)",
            "passed": True,
            "train_ic": 0.03,
            "val_ic": 0.02,
            "train_icir": 0.5,
            "max_prod_corr": 0.20,
            "size_corr": 0.25,
            "winsor_decay": 0.05,
            "style_r2": 0.30,
            "neut_train_ic": 0.02,
            "neut_val_ic": 0.018,
        },
    ]
    prompt = step.build_prompt(
        round_idx=1,
        arm={"name": "tech_pv_weekly", "label_days": 20},
        n_items=3,
        archive_rows=rows,
        safe_ops=["ADD"],
        dead_cols=["ac_dead"],
        eval_end="2024-12-31",
    )
    assert "Multi-objective Pareto frontier to beat/diversify from" in prompt
    assert "Pareto frontier" in prompt
    assert "style=" in prompt
    assert "neut=" in prompt
    assert "style_r2 < 0.50" in prompt


def test_overnight_step_report_emits_v3_trace_digest_and_pareto_json(work_tmp: Path):
    state = work_tmp / "state"
    state.mkdir()
    rows = [
        {
            "name": "ok_alpha",
            "arm": "funda_quality_monthly",
            "expr": "ADD($close, $open)",
            "passed": True,
            "train_ic": 0.03,
            "val_ic": 0.025,
            "train_icir": 0.5,
            "max_prod_corr": 0.10,
            "size_corr": 0.12,
            "coverage": 0.95,
            "winsor_decay": 0.03,
            "style_r2": 0.10,
            "neut_train_ic": 0.025,
            "neut_val_ic": 0.020,
        },
        {
            "name": "style_only",
            "arm": "event_holder_monthly",
            "expr": "ADD($ret, $volume)",
            "passed": False,
            "train_ic": 0.05,
            "val_ic": 0.04,
            "max_prod_corr": 0.15,
            "size_corr": 0.20,
            "coverage": 0.95,
            "winsor_decay": 0.04,
            "style_r2": 0.85,
            "style_dominated": True,
            "fails": ["style_dominated"],
        },
    ]
    (state / "archive.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    (state / "rounds_log.jsonl").write_text(
        json.dumps({"round": 1, "eval_s": 2.0, "dsh_s": 10.0, "total_s": 12.0}) + "\n",
        encoding="utf-8",
    )
    report = work_tmp / "MORNING_METRICS_REPORT.md"
    rc = step.main([
        "report",
        "--state-dir", str(state),
        "--eval-end", "2024-12-31",
        "--report", str(report),
        "--started-at", "2027-01-01 00:00:00",
    ])
    assert rc == 0
    trace_digest = state / "trace_digest.json"
    digest_md = state / "v3_trace_digest.md"
    frontier_json = state / "pareto_frontier.json"
    assert trace_digest.is_file()
    assert digest_md.is_file()
    assert len(digest_md.read_text(encoding="utf-8")) < 2500
    digest_text = digest_md.read_text(encoding="utf-8")
    assert ("STYLE_DOMINATED" in digest_text) or ("STEP_STD_HACK" in digest_text)
    assert frontier_json.is_file()
    frontier = json.loads(frontier_json.read_text(encoding="utf-8"))
    assert isinstance(frontier, list) and len(frontier) >= 1
    assert report.is_file() and "整夜 RSI 因子挖掘汇报" in report.read_text(encoding="utf-8")


def test_overnight_runner_ps1_exposes_reject_style_and_run_dir():
    ps1 = (REPO_ROOT / "scripts" / "rsi_overnight_runner.ps1").read_text(encoding="utf-8")
    assert "[switch]" in ps1
    assert "--reject-style-dominated" in ps1
    assert "[string]" in ps1
    assert "$RunDir" in ps1
    assert "--eval-end $EvalEnd" in ps1
    assert "[int]$AuditEvery" in ps1
    assert "audit-prep" in ps1
    assert "audit-record" in ps1


def test_style_dominated_requires_high_style_r2():
    import numpy as np
    import alphaagent.factor.mining.rsi.resident_probe as rp

    rng = np.random.default_rng(7)
    n_days, n_stk = 20, 40
    n = n_days * n_stk
    bounds = np.arange(0, n + 1, n_stk, dtype=np.int64)
    # Build near-zero signal unrelated to style (low R2) that flips sign slightly after resid
    style = rng.standard_normal((n, 4))
    y = rng.standard_normal(n)
    # Tiny correlation with style so R2 is small (~0.02-0.10), not >= 0.50
    f = 0.05 * style[:, 0] + rng.standard_normal(n)
    tmask = np.ones(n_days, dtype=bool)
    vmask = np.zeros(n_days, dtype=bool)
    m = rp.compute_style_residual_metrics(f, y, style, bounds, tmask, vmask)
    assert m["style_r2"] < 0.50
    assert m["style_dominated"] is False


def test_resident_probe_uses_artifacts_root_for_prod_exprs():
    src = (REPO_ROOT / "alphaagent" / "factor" / "mining" / "rsi" / "resident_probe.py").read_text(encoding="utf-8")
    assert "ep = (ARTIFACTS_ROOT / ef)" in src
    assert 'fails.append("prod_registry_unavailable")' in src


def test_strong_atomic_excludes_failed_candidates():
    rows = [
        {
            "name": "failed_style",
            "arm": "event_holder_monthly",
            "passed": False,
            "style_dominated": True,
            "fails": ["style_dominated"],
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.99,
            "max_prod_corr": 0.1,
        },
        {
            "name": "clean_pass",
            "arm": "tech_pv_weekly",
            "passed": True,
            "style_dominated": False,
            "fails": [],
            "train_ic": 0.04,
            "val_ic": 0.03,
            "coverage": 0.95,
            "max_prod_corr": 0.1,
        },
    ]
    dig = step.build_trace_digest(rows, [])
    assert dig["n_strong_atomic"] == 1
    assert [r["name"] for r in dig["top_strong"]] == ["clean_pass"]


def test_lazy_column_cache_matches_eager_and_evicts_lru(work_tmp: Path):
    import numpy as np
    import pandas as pd
    import alphaagent.factor.mining.rsi.resident_probe as rp

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2022-01-03", periods=45)
    # Include dates after eval_end=2024-12-31 to exercise _row_mask
    dates = dates.append(pd.bdate_range("2025-01-02", periods=3))
    codes = [f"0000{i:02d}.SZ" for i in range(40)]
    rows = []
    for d in dates:
        for c in codes:
            rows.append({
                "datetime": d,
                "instrument": c,
                "is_trade": 1.0,
                "not_st": 1.0,
                "float_cap": float(1000.0 + rng.uniform(0, 500)),
                "amount": float(1e6 + rng.uniform(0, 1e5)),
                "ret": float(rng.normal(0, 0.02)),
                "turnover_rate_f": float(rng.uniform(0.5, 5.0)),
                "close": float(10.0 + rng.uniform(-2, 2)),
                "volume": float(1e5 + rng.uniform(0, 1e4)),
                "pb": float(1.0 + rng.uniform(0, 3)),
                "pe_ttm": float(10.0 + rng.uniform(0, 20)),
                "label_5d_close_to_close": float(rng.normal(0, 0.03)),
            })
    # Deliberately shuffle rows to exercise _sort_perm alignment!
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=7).reset_index(drop=True)
    pq_path = work_tmp / "mini_panel.parquet"
    df.to_parquet(pq_path, index=False)

    reg_expr = work_tmp / "prod_p1.txt"
    reg_expr.write_text("CS_RANK($close)", encoding="utf-8")
    reg_path = work_tmp / "reg.json"
    reg_path.write_text(json.dumps({"p1": {"expression_file": str(reg_expr)}}), encoding="utf-8")
    meta_path = work_tmp / "meta.json"
    meta_path.write_text(json.dumps({"all_nan_columns": []}), encoding="utf-8")

    # Point ARTIFACTS_ROOT so relative path isn't needed; use monkeypatch-free absolute path?
    # Note: resident_probe resolves ep = ARTIFACTS_ROOT / ef; Path('/abs') / '/abs2' == '/abs2' on Windows!
    cands = [
        {"index": 0, "name": "c0", "expr": "CS_RANK($volume)"},
        {"index": 1, "name": "c1", "expr": "CS_RANK($pb)"},
        {"index": 2, "name": "c2", "expr": "CS_RANK($pe_ttm)"},
        {"index": 3, "name": "c3", "expr": "CS_RANK($volume)"},
    ]
    ctx_eager = rp.ResidentContext("2024-12-31", pq_path, meta_path, reg_path, max_cached_cols=0)
    ctx_lazy = rp.ResidentContext("2024-12-31", pq_path, meta_path, reg_path, max_cached_cols=2)
    r_eager = ctx_eager.eval_batch(cands, label_days=5)
    r_lazy = ctx_lazy.eval_batch(cands, label_days=5)

    for a, b in zip(r_eager, r_lazy):
        assert a["passed"] == b["passed"]
        assert a["fails"] == b["fails"]
        assert a["train_ic"] == b["train_ic"]
        assert a["val_ic"] == b["val_ic"]
        assert a["max_prod_corr"] == b["max_prod_corr"]
        assert a["size_corr"] == b["size_corr"]
        assert a["style_r2"] == b["style_r2"]

    assert len(ctx_lazy._col_cache) <= 2
    assert ctx_lazy.cache_evictions >= 1
    assert ctx_lazy.cache_misses >= 3
    assert ctx_lazy.panel is None


def test_runner_ps1_passes_max_cached_cols():
    ps1 = (REPO_ROOT / "scripts" / "rsi_overnight_runner.ps1").read_text(encoding="utf-8")
    assert "$MaxCachedCols" in ps1
    assert "--max-cached-cols $MaxCachedCols" in ps1


def test_build_trace_digest_filters_low_coverage_from_strong_atomic():
    rows = [
        {
            "name": "tiny_cov_fake_strong",
            "arm": "expect_analyst_monthly",
            "expr": "CS_RANK($pred_surprise)",
            "passed": True,
            "train_ic": 0.073,
            "val_ic": 0.132,
            "max_prod_corr": 0.05,
            "size_corr": 0.04,
            "coverage": 0.0031,
        },
        {
            "name": "clean_strong",
            "arm": "funda_quality_monthly",
            "expr": "CS_RANK($funda_eps)",
            "passed": True,
            "train_ic": 0.04,
            "val_ic": 0.035,
            "max_prod_corr": 0.15,
            "size_corr": 0.10,
            "coverage": 0.88,
        },
    ]
    dig = step.build_trace_digest(rows, [])
    assert dig["n_strong_atomic"] == 1
    assert [c["name"] for c in dig["top_strong"]] == ["clean_strong"]


def test_build_prompt_prefers_cs_rank_and_injects_audit_guidance():
    prompt = step.build_prompt(
        round_idx=30,
        arm={"name": "funda_quality_monthly", "label_days": 20},
        n_items=4,
        archive_rows=[],
        safe_ops=["CS_RANK", "DIVIDE"],
        dead_cols=["ac_dead"],
        eval_end="2024-12-31",
        audit_guidance="- [HIGH] sparse_col: avoid $rc_foo (<10% cov)",
    )
    assert "CS_RANK(...)" in prompt
    assert "Pearson IC with Rank IC" in prompt
    assert "Outer-loop audit advisories" in prompt
    assert "$rc_foo" in prompt


def test_outer_loop_audit_prep_record_blocks_frozen_and_bans_bad_cols(work_tmp: Path, monkeypatch):
    state = work_tmp / "state"
    state.mkdir()
    archive_rows = [
        {
            "name": f"bad_{i}",
            "arm": "expect_analyst_monthly",
            "expr": f"CS_RANK(TS_MEAN($rc_sparse_col, {5 + i}))",
            "passed": False,
            "train_ic": None,
            "val_ic": None,
            "coverage": 0.03,
            "fails": ["invalid_train_ic"],
        }
        for i in range(3)
    ] + [
        {
            "name": "good_0",
            "arm": "tech_pv_weekly",
            "expr": "CS_RANK($close)",
            "passed": True,
            "train_ic": 0.03,
            "val_ic": 0.025,
            "max_prod_corr": 0.1,
            "winsor_decay": 0.01,
            "coverage": 0.99,
            "fails": [],
        }
    ]
    (state / "archive.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in archive_rows) + "\n",
        encoding="utf-8",
    )

    rc_prep = step.main(["audit-prep", "--state-dir", str(state), "--round", "30", "--eval-end", "2024-12-31"])
    assert rc_prep == 0
    audit_prompt = (state / "_cur_audit_prompt.txt").read_text(encoding="utf-8")
    assert "Read-only Audit Brief" in audit_prompt
    assert "2024-12-31" in audit_prompt
    assert "resident_probe.py" in audit_prompt

    audit_out = state / "_cur_audit_out.txt"
    audit_out.write_text(
        "dsh: reasoning: [noisy brackets]\n"
        + json.dumps([
            {
                "id": "F1",
                "severity": "high",
                "category": "sparse_col",
                "file": "scripts/rsi_overnight_step.py",
                "evidence": "$rc_sparse_col has <5% coverage in 2020-2022",
                "repro_cmd_or_assert": "assert cov < 0.10",
                "proposed_minimal_fix": "ban $rc_sparse_col in dynamic_dead_cols",
            },
            {
                "id": "F_FROZEN",
                "severity": "critical",
                "category": "illegal",
                "file": "alphaagent/factor/mining/delivery/delivery_criteria.py",
                "evidence": "attempt to alter frozen zone",
                "repro_cmd_or_assert": "assert True",
                "proposed_minimal_fix": "lower threshold",
            },
        ]),
        encoding="utf-8",
    )
    rc_rec = step.main([
        "audit-record",
        "--state-dir", str(state),
        "--round", "30",
        "--eval-end", "2024-12-31",
        "--audit-out", str(audit_out),
    ])
    assert rc_rec == 0

    logged = step.read_jsonl(state / "audit_findings.jsonl")
    assert len(logged) == 1
    assert logged[0]["id"] == "F1"

    dyn_dead = json.loads((state / "dynamic_dead_cols.json").read_text(encoding="utf-8"))
    assert "rc_sparse_col" in dyn_dead
    assert "close" not in dyn_dead

    assert "sparse_col" in (state / "audit_guidance.txt").read_text(encoding="utf-8")
    assert "F1" in (state / "AUDIT_FINDINGS.md").read_text(encoding="utf-8")

    # Subsequent preflight must reject expressions using dynamically banned rc_sparse_col.
    monkeypatch.setattr(step, "load_live_columns", lambda: (["close", "rc_sparse_col"], ["ac_dead"]))
    dsh_out = state / "_cur_dsh_out.txt"
    dsh_out.write_text(
        json.dumps([
            {"name": "uses_banned", "expr": "CS_RANK($rc_sparse_col)"},
            {"name": "uses_live", "expr": "CS_RANK($close)"},
        ]),
        encoding="utf-8",
    )
    rc_pf = step.main(["preflight", "--state-dir", str(state), "--dsh-out", str(dsh_out), "--items-per-round", "2"])
    assert rc_pf == 0
    # Verify via direct preflight_batch equivalent: dynamic dead excluded from live_cols
    dyn_set = set(step._load_dynamic_dead_cols(state))
    passed, rejected = step.preflight_batch(
        [{"name": "uses_banned", "expr": "CS_RANK($rc_sparse_col)"}],
        known_columns=[c for c in ["close", "rc_sparse_col"] if c not in dyn_set],
    )
    assert len(passed) == 0 and len(rejected) == 1
