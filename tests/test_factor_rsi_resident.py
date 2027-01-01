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
