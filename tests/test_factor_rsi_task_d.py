"""Task D 真实市场回放元考卷测试。"""
from __future__ import annotations

import json

import pytest

from alphaagent.factor.mining.rsi import PolicyViolation, evaluate_harness, load_genome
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
