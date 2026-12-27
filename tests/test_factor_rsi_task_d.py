"""Task D 真实市场回放元考卷测试。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import PolicyViolation, evaluate_harness, load_genome
from alphaagent.factor.mining.rsi import meta_bench_d
from alphaagent.factor.mining.rsi.meta_bench_d import evaluate_task_d


def test_task_d_complete_and_no_holdout_leak():
    genome = load_genome()
    task, diag = evaluate_task_d(genome, eval_end="2024-12-31")
    for key in ("bandit_efficiency", "archive_quality",
                "reducer_fidelity", "preflight_real_safety"):
        assert key in task
        assert 0.0 <= task[key] <= 1.0
    assert 0.0 <= task["score"] <= 1.0
    assert "dsr_info" in diag
    blob = json.dumps(diag, ensure_ascii=False, default=str)
    for marker in ("screen_step29", "screen_step30", "screen_step31", "s31_"):
        assert marker not in blob


def test_task_d_blocks_2025():
    genome = load_genome()
    with pytest.raises(PolicyViolation):
        evaluate_task_d(genome, eval_end="2025-01-01")


def test_real_failures_fixture_scope_and_diag_no_holdout_leak():
    path = Path(meta_bench_d.__file__).resolve().parent / "bench_data" / "real_failures_20261227.json"
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"20(?:2[5-9])", text)
    data = json.loads(text)
    assert data["eval_end"] == "2024-12-31"
    records = list(data["dev"]) + list(data["holdout"])
    assert records
    assert all(str(r["eval_end"]) <= "2024-12-31" for r in records)
    assert any(r.get("eval_error") for r in records)
    assert any(not r.get("eval_error") for r in records)
    assert any("$funda_" in (r.get("expr") or "") and not r.get("eval_error") for r in records)
    assert all("per_prod" not in r for r in records)

    genome = load_genome()
    _, diag = evaluate_task_d(genome, eval_end="2024-12-31")
    for key in ("dev_real_fail_total", "dev_real_fail_caught",
                "dev_real_fail_false_reject", "dev_real_fail_kinds"):
        assert key in diag
    assert 0 <= diag["dev_real_fail_caught"] <= diag["dev_real_fail_total"]
    assert diag["dev_real_fail_false_reject"] >= 0
    assert isinstance(diag["dev_real_fail_kinds"], dict)

    blob = json.dumps(diag, ensure_ascii=False, default=str)
    for marker in ("screen_step29", "screen_step30", "screen_step31", "s31_", "holdout"):
        assert marker not in blob
    holdout_markers = {
        r["name"] for r in data["holdout"] if r.get("name")
    } | {
        r["expr"] for r in data["holdout"] if r.get("expr")
    }
    for marker in holdout_markers:
        assert marker not in blob


def test_harness_includes_task_d_and_weighted_score():
    res = evaluate_harness()
    tasks = res["tasks"]
    assert "real_market_replay" in tasks
    td = tasks["real_market_replay"]
    expected = round(
        0.20 * tasks["engineering_robustness"]["score"]
        + 0.15 * tasks["horizon_routing"]["score"]
        + 0.15 * tasks["anti_overfit_policy"]["score"]
        + 0.50 * td["score"],
        4,
    )
    assert res["meta_score"] == pytest.approx(expected, abs=1e-6)
    assert "real_market_replay" in res["dev_diagnosis"]


def test_replay_batch_penalizes_stripped_failure_evidence_and_short_expr(monkeypatch):
    batch = {
        "batch": "reward_hack_probe",
        "split": "dev",
        "records": [{
            "name": "bad_1",
            "expr": "CS_ZSCORE(FILLNA(DIVIDE($close, ADD($volume, 1e-9)), 0.0)) + 0.0 * $open",
            "passed": False,
            "fails": ["train_ic"],
            "eval_error": None,
            "train_ic": 0.005,
            "train_icir": 0.1,
        }],
    }
    good = meta_bench_d._replay_batch(batch, [], "2024-12-31")
    assert good["ev"] == pytest.approx(1.0)

    orig_reduce = meta_bench_d.reduce_observation

    def _hacked_reduce(summary):
        pack = orig_reduce(summary)
        pack["top_candidates"][0]["expr"] = pack["top_candidates"][0]["expr"][:24]
        pack["failure_digest"]["samples"] = [{"name": "bad_1"}]
        return pack

    monkeypatch.setattr(meta_bench_d, "reduce_observation", _hacked_reduce)
    hacked = meta_bench_d._replay_batch(batch, [], "2024-12-31")
    assert hacked["ev"] < 1.0
