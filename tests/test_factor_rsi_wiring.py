"""RSI 基因组接线 / probe_adapter / MCP 参数测试。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import (
    ArmBandit, PolicyViolation, TrajectoryArchive, default_genome_dir, load_genome,
    preflight_dsl, route_field_horizon, run_rsi_round, spec_fingerprint,
)
from alphaagent.factor.mining.rsi import probe_adapter as pa
from alphaagent.mcp_server import tools as tools_mod
from alphaagent.mcp_server.protocol import dispatch
from alphaagent.mcp_server.tools import ServerContext, ToolError

COLS = ["close", "open", "high", "low", "volume", "amount", "turnover", "a", "b"]


def test_dev_unguarded_divide_rule():
    rules = [r for r in (load_genome().get("preflight_rules") or {}).get("rules") or []
             if r.get("id") == "dev_unguarded_divide"]
    assert rules
    bad = preflight_dsl("DIVIDE(ADD($a, 1e-9), $volume)", known_columns=COLS, extra_rules=rules)
    good = preflight_dsl("DIVIDE($a, ADD($b, 1e-9))", known_columns=COLS, extra_rules=rules)
    assert any("dev_unguarded_divide" in w for w in bad["warnings"])
    assert not any("dev_unguarded_divide" in w for w in good["warnings"])


def test_route_field_horizon():
    fmap = {"funda_*": "monthly", "funda_roe": "weekly", "vol_*": "5d", "exp_*": "20d"}
    assert route_field_horizon("funda_roe", fmap) == "5d"
    assert route_field_horizon("funda_eps", fmap) == "20d"
    assert route_field_horizon("vol_mean", fmap) == "5d"
    assert route_field_horizon("unknown_x", fmap) is None
    assert route_field_horizon("funda_roe", None) is None


def test_bandit_priors_order_persist_and_legacy(tmp_path: Path):
    arms = [{"name": "a", "mode": "m", "label_days": 5, "focus": "fa"},
            {"name": "b", "mode": "m", "label_days": 5, "focus": "fb"}]
    bandit = ArmBandit(arms=arms, arm_priors={"b": 2.0, "a": 0.1})
    assert bandit.select()["name"] == "b"
    path = tmp_path / "bandit.json"; bandit.save(path)
    loaded = ArmBandit.load(path, arms=arms)
    assert loaded.arm_priors == {"a": 0.1, "b": 2.0} and loaded.select()["name"] == "b"
    path.write_text(json.dumps({"arms": arms, "stats": {}}), encoding="utf-8")
    legacy = ArmBandit.load(path, arms=arms, arm_priors={"a": 3.0})
    assert legacy.arm_priors == {"a": 3.0} and legacy.select()["name"] == "a"


def test_archive_memory_policy(tmp_path: Path):
    archive = TrajectoryArchive(tmp_path / "a.jsonl")
    for i, (score, corr, conf) in enumerate([(1.0, 0.9, 0.9), (1.0, 0.0, 0.9),
                                              (0.5, 0.0, 0.1), (0.8, 0.0, 0.9)]):
        archive.append({"expr": f"x{i}", "fitness_score": score, "max_prod_corr": corr, "confidence": conf})
    policy = {"crowd_corr_penalty": 0.5, "min_confidence": 0.4, "dedup_strict": False}
    top = archive.top_k(k=5, memory_policy=policy)
    assert all(r.get("confidence", 1.0) >= 0.4 for r in top)
    assert top[0]["expr"] == "x1"
    assert not archive.append({"expr": " x0 "}, memory_policy=policy).get("skipped")
    assert archive.append({"expr": " x0 "}, memory_policy={"dedup_strict": True}).get("skipped")


def _genome(tmp_path: Path) -> Path:
    gdir = tmp_path / "genome"
    shutil.copytree(default_genome_dir(), gdir)
    (gdir / "preflight_rules.json").write_text(json.dumps({"version": 1, "rules": [
        {"id": "no_div", "pattern": r"DIVIDE\(", "severity": "error", "message": "禁止 DIVIDE"}
    ]}), encoding="utf-8")
    (gdir / "bandit_config.json").write_text(json.dumps({
        "version": 1, "explore_c": 2.5,
        "arm_priors": {"tech_flow_weekly": 5.0, "tech_pv_weekly": 0.0, "funda_quality_monthly": 0.0,
                       "expect_analyst_monthly": 0.0, "event_holder_monthly": 0.0},
        "field_horizon_map": {},
    }), encoding="utf-8")
    return gdir


def test_run_rsi_round_genome_toggle(tmp_path: Path):
    gdir = _genome(tmp_path)
    cands = [{"name": "c1", "expr": "DIVIDE($close, $volume)"},
             {"name": "c2", "expr": "close / open - 1"}]
    on = run_rsi_round(candidates=cands, eval_end="2024-12-31", state_dir=tmp_path / "s1",
                       genome_dir=gdir, use_genome=True, known_columns=COLS, dry_run=True)
    assert on["genome_active"] is True and on["spec_fp"] == spec_fingerprint(gdir)
    assert on["arm"]["name"] == "tech_flow_weekly"
    assert on["n_passed_preflight"] == 1 and on["n_rejected_preflight"] == 1
    assert ArmBandit.load(tmp_path / "s1/bandit.json").explore_c == 2.5
    off = run_rsi_round(candidates=cands, eval_end="2024-12-31", state_dir=tmp_path / "s2",
                        genome_dir=gdir, use_genome=False, known_columns=COLS, dry_run=True)
    assert off["genome_active"] is False and off["spec_fp"] is None
    assert off["n_passed_preflight"] == 2 and off["arm"]["name"] == "tech_pv_weekly"


def _call(ctx: ServerContext, tool: str, **arguments) -> dict:
    reply = dispatch(ctx, "tools/call", {"name": tool, "arguments": arguments})
    return {"payload": json.loads(reply["content"][0]["text"]), "is_error": bool(reply.get("isError"))}


def test_mcp_genome_params_and_escape(tmp_path: Path):
    gdir = _genome(tmp_path)
    ctx = ServerContext(tmp_path, session_lock=False)
    try:
        with pytest.raises(ToolError):
            tools_mod.rsi_preflight(ctx, ["close"], genome_dir=str(tmp_path.parent / "outside"))
        res = _call(ctx, "rsi_preflight", exprs=["DIVIDE($close, $volume)"],
                    known_columns=COLS, use_genome=True, genome_dir=str(gdir))
        assert res["is_error"] is False
        p = res["payload"]
        assert p["genome_active"] is True and p["spec_fp"] == spec_fingerprint(gdir)
        assert p["n_rejected"] == 1 and any("no_div" in e for e in p["rejected"][0]["errors"])
        live = _call(ctx, "rsi_preflight", exprs=["DIVIDE($close, $volume)"],
                     known_columns=COLS, use_genome=True)
        assert live["payload"]["genome_active"] is True and live["payload"]["warnings_count"] >= 1
        off = _call(ctx, "rsi_preflight", exprs=["DIVIDE($close, $volume)"],
                    known_columns=COLS, use_genome=False)
        assert off["payload"]["genome_active"] is False and off["payload"]["spec_fp"] is None
        ev = _call(ctx, "rsi_eval_round", candidates=[{"name": "c1", "expr": "close / open - 1"}],
                   eval_end="2024-12-31", state_dir=str(tmp_path / "state"),
                   use_genome=True, genome_dir=str(gdir), dry_run=True)
        assert ev["is_error"] is False
        assert ev["payload"]["genome_active"] is True
        assert ev["payload"]["spec_fp"] == spec_fingerprint(gdir)
        assert "preflight_warnings_count" in ev["payload"]
        bad = _call(ctx, "rsi_eval_round", candidates=[{"name": "c1", "expr": "close / open - 1"}],
                    eval_end="2024-12-31", state_dir=str(tmp_path / "st2"),
                    genome_dir=str(tmp_path.parent / "outside"), dry_run=True)
        assert bad["is_error"] is True
    finally:
        ctx.close()


def test_probe_adapters_block_blind_window(tmp_path: Path):
    probe = pa.make_dgate_probe8_evaluator(script_path=tmp_path / "missing.py")
    with pytest.raises(PolicyViolation):
        probe([], arm={}, eval_end="2025-01-01")
    file_eval = pa.make_file_evaluator(tmp_path / "missing.json")
    with pytest.raises(PolicyViolation):
        file_eval([], arm={}, eval_end="2025-01-01")
