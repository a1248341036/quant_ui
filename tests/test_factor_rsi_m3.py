"""RSI M3 测试：ObservationPack reducer / MCP 工具接入 / M2 验收小修。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import (
    ArmBandit,
    TrajectoryArchive,
    format_observation_text,
    reduce_observation,
    run_rsi_round,
)
from alphaagent.factor.mining.rsi import runner as runner_mod
from alphaagent.mcp_server.catalog import DESCRIPTORS, HANDLERS
from alphaagent.mcp_server.protocol import dispatch
from alphaagent.mcp_server.tools import ServerContext

COLUMNS = ["close", "open", "high", "low", "volume", "amount", "turnover"]
GOOD = "close / open - 1"


# ── M2 验收小修 ───────────────────────────────────────────────────────
def test_align_missing_result_never_passes():
    passed = [{"index": 0, "item": {"name": "c1"}, "expr": GOOD}]
    out = runner_mod._align(passed, [])
    assert len(out) == 1
    assert out[0]["passed"] is False
    assert out[0]["fails"] == ["missing_eval_result"]
    assert out[0]["eval_error"] == "missing_eval_result"
    assert not hasattr(runner_mod, "_expr_of")


def test_runner_archives_fitness_score(tmp_path: Path):
    state = tmp_path / "state"
    summary = run_rsi_round(
        candidates=[{"name": "c1", "expr": GOOD}],
        eval_end="2024-12-31",
        state_dir=state,
        known_columns=COLUMNS,
        dry_run=True,
    )
    rows = TrajectoryArchive(state / "archive.jsonl").load()
    assert rows and rows[0]["fitness_score"] == summary["fitness"]["score"]


def test_bandit_load_preserves_explore_c(tmp_path: Path):
    path = tmp_path / "bandit.json"
    ArmBandit(explore_c=2.5).save(path)
    assert ArmBandit.load(path).explore_c == 2.5
    assert ArmBandit.load(path, explore_c=0.5).explore_c == 0.5
    assert ArmBandit.load(tmp_path / "missing.json").explore_c == 1.0


# ── reducer ───────────────────────────────────────────────────────────
def _big_summary() -> dict:
    records = []
    for i in range(20):
        ok = i % 4 == 0
        records.append({
            "index": i, "name": f"c{i}", "expr": f"TS_MEAN($close, {i + 3}) / $open - 1",
            "passed": ok, "fails": [] if ok else ["train_ic", "max_prod_corr"],
            "eval_error": None if ok else ("timeout" if i % 8 == 1 else None),
            "train_ic": 0.01 * (i + 1), "train_icir": 0.02 * i, "mean_rho": 0.1,
            "max_prod_corr": 0.5, "winsor_decay": 0.05, "label_days": 5,
            "padding": "x" * 200,
        })
    return {
        "eval_end": "2024-12-31",
        "arm": {"name": "tech_pv_weekly", "mode": "technical_weekly", "label_days": 5,
                "focus": "量价/微观结构"},
        "n_candidates": 25, "n_passed_preflight": 20, "n_rejected_preflight": 5,
        "n_archived": 20, "dry_run": True,
        "fitness": {"score": 0.3, "pass_rate": 0.25, "eval_error_rate": 0.15,
                    "ortho_bonus": 0.2, "token_penalty": 0.0, "n_total": 20},
        "records": records,
        "next_proposals": [{"type": "mutation", "arm": "tech_pv_weekly",
                            "actions": [{"reason": "low_train_ic", "action": "换臂"}],
                            "parent": "abc", "extra": "y" * 100}],
    }


def test_reduce_observation_compresses_and_preserves_evidence():
    summary = _big_summary()
    pack = reduce_observation(summary)
    stats = pack["stats"]
    assert stats["raw_bytes"] > stats["compact_bytes"]
    assert stats["compact_bytes"] < stats["raw_bytes"]
    assert 0.0 < stats["compression_ratio"] < 1.0
    assert set(pack["arm"]) == {"name", "mode", "label_days"}
    assert set(pack["fitness"]) == {"score", "pass_rate", "eval_error_rate",
                                   "ortho_bonus", "token_penalty"}
    assert len(pack["top_candidates"]) == 3
    assert pack["top_candidates"][0]["passed"] is True
    assert pack["top_candidates"][0]["name"] == "c16"  # 通过中 train_icir 最高
    digest = pack["failure_digest"]
    assert digest["counts"]["train_ic"] == 15
    assert digest["counts"]["max_prod_corr"] == 15
    assert digest["eval_error"] == 3  # i=1,9,17
    assert len(digest["samples"]) == 5
    assert pack["next_proposals"][0]["type"] == "mutation"
    assert "extra" not in pack["next_proposals"][0]
    text = format_observation_text(pack)
    assert len(text.splitlines()) <= 25
    assert "tech_pv_weekly" in text


def test_reduce_observation_dgate_probe8_records_without_passed_key():
    passed_rec = {"name": "dgate_pass", "expr": GOOD, "fails": [], "eval_error": None,
                  "train_ic": 0.03, "train_icir": 0.5, "max_prod_corr": 0.2}
    failed_rec = {"name": "dgate_fail", "expr": "close / low - 1",
                  "fails": ["prod_corr"], "eval_error": None,
                  "train_ic": 0.02, "train_icir": 0.4, "max_prod_corr": 0.5}
    err_rec = {"name": "dgate_err", "expr": "volume / amount - 1",
               "fails": [], "eval_error": "parse_error",
               "train_ic": 0.01, "train_icir": 0.3, "max_prod_corr": 0.1}
    assert "passed" not in passed_rec
    pack = reduce_observation({"eval_end": "2024-12-31",
                               "records": [failed_rec, err_rec, passed_rec]})
    assert pack["top_candidates"][0]["name"] == "dgate_pass"
    assert pack["top_candidates"][0]["passed"] is True
    digest = pack["failure_digest"]
    assert digest["eval_error"] == 1
    assert digest["counts"] == {"prod_corr": 1}
    names = [s["name"] for s in digest["samples"]]
    assert "dgate_pass" not in names
    assert set(names) == {"dgate_fail", "dgate_err"}


# ── MCP catalog ───────────────────────────────────────────────────────
def test_catalog_has_new_rsi_tools_and_old_ones_intact():
    names = {d["name"] for d in DESCRIPTORS}
    assert {"rsi_status", "rsi_preflight", "rsi_eval_round"} <= names
    old = {
        "get_thresholds", "release_session", "list_fields", "describe_operator",
        "precheck_expression", "list_runs", "run_summary", "memory_search",
        "ov_memory_search", "memory_stats", "eval_batch", "eval_val",
        "library_similarity", "dry_run_delivery", "submit_factor", "memory_record",
    }
    assert old <= names
    assert len(names) == len(DESCRIPTORS) == 19
    assert names == set(HANDLERS)
    for d in DESCRIPTORS:
        assert d["inputSchema"]["type"] == "object"
        assert d["inputSchema"].get("additionalProperties") is False


# ── MCP dispatch ──────────────────────────────────────────────────────
@pytest.fixture()
def ctx(tmp_path: Path):
    c = ServerContext(tmp_path, session_lock=False)
    yield c
    c.close()


def _call(ctx: ServerContext, tool: str, **arguments) -> dict:
    reply = dispatch(ctx, "tools/call", {"name": tool, "arguments": arguments})
    payload = json.loads(reply["content"][0]["text"])
    return {"payload": payload, "is_error": bool(reply.get("isError"))}


def test_dispatch_rsi_preflight(ctx: ServerContext):
    res = _call(ctx, "rsi_preflight", exprs=[
        {"name": "ok", "expr": GOOD},
        {"name": "paren", "expr": "TS_MEAN($close, 5)))"},
        {"name": "unknown", "expr": "FAKE_OP($close, 5)"},
    ], known_columns=COLUMNS)
    assert res["is_error"] is False
    p = res["payload"]
    assert p["n_total"] == 3 and p["n_passed"] == 1 and p["n_rejected"] == 2
    assert p["passed_exprs"] == [GOOD]
    errs = " ".join(e for r in p["rejected"] for e in r["errors"])
    assert "括号" in errs and "未知算子" in errs


def test_dispatch_rsi_eval_round_rejects_blind_window(ctx: ServerContext, tmp_path: Path):
    res = _call(ctx, "rsi_eval_round",
                candidates=[{"name": "c1", "expr": GOOD}],
                eval_end="2025-01-01", state_dir=str(tmp_path / "state"), dry_run=True)
    assert res["is_error"] is True
    assert not (tmp_path / "state").exists()


def test_dispatch_rsi_eval_round_dry_run_returns_pack(ctx: ServerContext, tmp_path: Path):
    state = tmp_path / "state"
    res = _call(ctx, "rsi_eval_round",
                candidates=[{"name": "c1", "expr": GOOD},
                            {"name": "bad", "expr": "FAKE_OP($close)"}],
                eval_end="2024-12-31", state_dir=str(state), dry_run=True)
    assert res["is_error"] is False
    pack = res["payload"]
    assert pack["dry_run"] is True
    assert pack["eval_end"] == "2024-12-31"
    assert pack["stats"]["compact_bytes"] < pack["stats"]["raw_bytes"]
    assert pack["failure_digest"]["counts"].get("preflight_rejected") == 1
    assert (state / "archive.jsonl").exists()


def test_dispatch_rsi_status_and_path_escape(ctx: ServerContext, tmp_path: Path):
    state = tmp_path / "state"
    _call(ctx, "rsi_eval_round", candidates=[{"name": "c1", "expr": GOOD}],
          eval_end="2024-12-31", state_dir=str(state), dry_run=True)
    ok = _call(ctx, "rsi_status", state_dir=str(state))
    assert ok["is_error"] is False
    payload = ok["payload"]
    assert payload["archive_count"] == 1
    assert len(payload["top3"]) == 1
    assert len(payload["latest_ledger"]) == 1
    assert payload["bandit_summary"]

    bad = _call(ctx, "rsi_status", state_dir=str(tmp_path.parent / "outside"))
    assert bad["is_error"] is True
    rel_bad = _call(ctx, "rsi_status", state_dir="../escape")
    assert rel_bad["is_error"] is True
