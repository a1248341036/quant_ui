"""RSI M2 闭环测试：轨迹存档 / UCB1 老虎机 / runner。"""
from __future__ import annotations

import json

import pytest

from alphaagent.factor.mining.rsi import (
    DEFAULT_ARMS,
    ArmBandit,
    PolicyViolation,
    TrajectoryArchive,
    dedup_key,
    run_rsi_round,
)
from alphaagent.factor.mining.rsi import runner as runner_mod

COLUMNS = ["close", "open", "high", "low", "volume", "amount"]
GOOD_EXPR = "close / open - 1"
GOOD_EXPR_2 = "volume / amount"


def test_archive_dedup_persist_and_top_k(tmp_path):
    path = tmp_path / "archive.jsonl"
    archive = TrajectoryArchive(path)
    assert archive.load() == []

    rec = archive.append({"expr": GOOD_EXPR, "arm": "tech_pv_weekly", "fitness_score": 0.5})
    assert rec["dedup_key"] == dedup_key(GOOD_EXPR)
    assert "ts" in rec

    skipped = archive.append({"expr": "  CLOSE / open  -   1 ", "arm": "tech_pv_weekly"})
    assert skipped.get("skipped") is True

    assert dedup_key("A + B") == dedup_key("a+b")
    archive.append({"expr": GOOD_EXPR_2, "arm": "tech_flow_weekly", "fitness_score": 0.9})
    archive.append({"expr": "high - low", "arm": "funda_quality_monthly", "train_icir": 0.2})

    reloaded = TrajectoryArchive(path)
    rows = reloaded.load()
    assert len(rows) == 3
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")

    top = reloaded.top_k(k=2)
    assert top[0]["expr"] == GOOD_EXPR_2
    assert top[1]["expr"] == GOOD_EXPR
    assert reloaded.top_k(k=5, arm="funda_quality_monthly")[0]["expr"] == "high - low"


def test_archive_mutation_branches(tmp_path):
    archive = TrajectoryArchive(tmp_path / "a.jsonl")

    m_corr = archive.propose_mutation({"expr": "x", "fails": ["prod_corr"]})
    assert any(a["reason"] == "prod_corr_threshold" for a in m_corr["actions"])
    assert any("拥挤" in a["action"] for a in m_corr["actions"])

    m_rho = archive.propose_mutation({"expr": "y", "fails": ["mean_rho"]})
    assert any(a["reason"] == "low_mean_rho" for a in m_rho["actions"])
    assert any("zscore" in a["action"] for a in m_rho["actions"])

    m_decay = archive.propose_mutation({"expr": "z", "fails": ["winsor_decay"]})
    assert any(a["reason"] == "high_winsor_decay" for a in m_decay["actions"])
    assert any("winsorize" in a["action"] for a in m_decay["actions"])

    m_ic = archive.propose_mutation({"expr": "w", "fails": ["train_ic"]})
    assert any(a["reason"] == "low_train_ic" for a in m_ic["actions"])


def test_archive_crossover_same_and_cross_arm(tmp_path):
    archive = TrajectoryArchive(tmp_path / "a.jsonl")
    a = {"expr": GOOD_EXPR, "arm": "tech_pv_weekly"}
    b = {"expr": GOOD_EXPR_2, "arm": "funda_quality_monthly"}
    assert archive.propose_crossover(a, {"expr": " close/open-1 ", "arm": "tech_flow_weekly"}) is None

    cross = archive.propose_crossover(a, b)
    assert cross["cross_arm"] is True
    assert cross["mode"] == "cross_arm"
    assert len(cross["parents"]) == 2

    same = archive.propose_crossover(a, {"expr": "high / low", "arm": "tech_pv_weekly"})
    assert same["cross_arm"] is False
    assert same["mode"] == "same_arm"


def test_bandit_untried_first_ucb1_and_keyerror():
    arms = [
        {"name": "a", "mode": "m", "label_days": 5, "focus": "fa"},
        {"name": "b", "mode": "m", "label_days": 5, "focus": "fb"},
    ]
    bandit = ArmBandit(arms=arms, explore_c=1.0)
    assert bandit.select()["name"] == "a"
    bandit.update("a", 0.1)
    assert bandit.select()["name"] == "b"
    bandit.update("b", -0.5)
    for _ in range(5):
        bandit.update("a", 1.0)
    assert bandit.select()["name"] == "a"

    with pytest.raises(KeyError):
        bandit.update("missing", 1.0)

    stat = bandit.summary()[0]
    assert stat["name"] == "a"
    assert stat["count"] == 6
    assert stat["last_reward"] == 1.0


def test_bandit_save_load_and_default_monthly_arms(tmp_path):
    path = tmp_path / "bandit.json"
    bandit = ArmBandit()
    bandit.update("tech_pv_weekly", 0.4)
    bandit.save(path)

    loaded = ArmBandit.load(path)
    assert loaded.summary() == bandit.summary()
    assert loaded.explore_c == bandit.explore_c

    assert ArmBandit.load(tmp_path / "missing.json").summary()[0]["count"] == 0

    default_names = {a["name"] for a in DEFAULT_ARMS}
    assert {
        "tech_pv_weekly",
        "tech_flow_weekly",
        "funda_quality_monthly",
        "expect_analyst_monthly",
        "event_holder_monthly",
    } <= default_names
    monthly = [a for a in DEFAULT_ARMS if a["name"] != "tech_pv_weekly"
               and a["name"] != "tech_flow_weekly"]
    assert all(a["label_days"] == 20 for a in monthly)
    assert all(a["label_days"] == 5 for a in DEFAULT_ARMS if a["name"].endswith("_weekly"))


CANDIDATES = [
    {"name": "c1", "expr": "close / open - 1"},
    {"name": "c2", "expr": "close + (open"},
    {"name": "c3", "expr": "unknown_op(close)"},
    {"name": "c4", "expr": "volume / amount"},
]


def test_runner_rejects_blind_window(tmp_path):
    with pytest.raises(PolicyViolation):
        run_rsi_round(
            candidates=CANDIDATES,
            eval_end="2025-01-01",
            state_dir=tmp_path / "state",
            dry_run=True,
        )


def test_runner_preflight_blocks_bad_exprs_and_reaches_evaluator(tmp_path):
    seen = []

    def evaluator(passed, *, arm, eval_end):
        seen.append([p["expr"] for p in passed])
        return [
            {"name": "c1", "passed": True, "fails": [], "max_prod_corr": 0.1, "train_ic": 0.03},
            {"name": "c4", "passed": True, "fails": [], "max_prod_corr": 0.2, "train_ic": 0.02},
        ]

    summary = run_rsi_round(
        candidates=CANDIDATES,
        eval_end="2024-12-31",
        state_dir=tmp_path / "state",
        evaluator=evaluator,
        known_columns=COLUMNS,
    )
    assert seen == [[GOOD_EXPR, GOOD_EXPR_2]]
    assert summary["n_passed_preflight"] == 2
    assert summary["n_rejected_preflight"] == 2
    rejected = [r for r in summary["records"] if r.get("eval_error") == "preflight_rejected"]
    assert len(rejected) == 2
    assert all("preflight_rejected" in r["fails"] for r in rejected)
    assert summary["fitness"]["n_eval_error"] == 2


def test_runner_dry_run_end_to_end(tmp_path):
    state = tmp_path / "state"
    summary = run_rsi_round(
        candidates=CANDIDATES,
        eval_end="2024-12-31",
        state_dir=state,
        known_columns=COLUMNS,
        dry_run=True,
        max_items=3,
    )
    assert summary["dry_run"] is True
    assert summary["n_candidates"] == 3
    assert summary["arm"]["name"] == "tech_pv_weekly"
    assert (state / "archive.jsonl").exists()
    assert (state / "bandit.json").exists()
    assert (state / "rsi_ledger.jsonl").exists()

    archive = TrajectoryArchive(state / "archive.jsonl").load()
    assert len(archive) == 3
    assert any(r.get("dry_run") is True for r in archive)
    bandit = ArmBandit.load(state / "bandit.json")
    stat = next(r for r in bandit.summary() if r["name"] == "tech_pv_weekly")
    assert stat["count"] == 1
    assert stat["last_reward"] == summary["fitness"]["score"]
    ledger_lines = (state / "rsi_ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(ledger_lines) == 1
    assert json.loads(ledger_lines[0])["arm"] == "tech_pv_weekly"


def test_runner_custom_evaluator_updates_bandit_and_proposals(tmp_path):
    state = tmp_path / "state"
    run_rsi_round(
        candidates=[{"name": "c1", "expr": GOOD_EXPR}],
        eval_end="2024-12-31",
        state_dir=state,
        arm_name="tech_pv_weekly",
        known_columns=COLUMNS,
        evaluator=lambda passed, arm, eval_end: [
            {"name": "c1", "passed": True, "fails": [], "max_prod_corr": 0.05, "train_ic": 0.05}
        ],
    )
    summary = run_rsi_round(
        candidates=[{"name": "c4", "expr": GOOD_EXPR_2}],
        eval_end="2024-12-31",
        state_dir=state,
        arm_name="funda_quality_monthly",
        known_columns=COLUMNS,
        evaluator=lambda passed, arm, eval_end: [
            {"name": "c4", "passed": False, "fails": ["prod_corr"], "max_prod_corr": 0.55,
             "train_ic": 0.001}
        ],
    )
    bandit = ArmBandit.load(state / "bandit.json")
    stats = {r["name"]: r for r in bandit.summary()}
    assert stats["tech_pv_weekly"]["count"] == 1
    assert stats["funda_quality_monthly"]["count"] == 1
    assert stats["funda_quality_monthly"]["last_reward"] == summary["fitness"]["score"]

    types = [p["type"] for p in summary["next_proposals"]]
    assert types[0] == "mutation"
    assert "crossover" in types
    cross = next(p for p in summary["next_proposals"] if p["type"] == "crossover")
    assert cross["cross_arm"] is True
    assert len(cross["parents"]) == 2


def test_cli_probe_results_and_dry_run(tmp_path):
    cand_path = tmp_path / "candidates.json"
    probe_path = tmp_path / "probe.json"
    state = tmp_path / "state"
    cand_path.write_text(
        json.dumps([{"name": "c1", "expr": GOOD_EXPR}, {"name": "c4", "expr": GOOD_EXPR_2}]),
        encoding="utf-8",
    )
    probe_path.write_text(
        json.dumps([
            {"name": "c1", "passed": True, "fails": [], "max_prod_corr": 0.1, "train_ic": 0.04},
            {"name": "c4", "passed": True, "fails": [], "max_prod_corr": 0.2, "train_ic": 0.03},
        ]),
        encoding="utf-8",
    )
    argv = [
        "--eval-end", "2024-12-31",
        "--candidates", str(cand_path),
        "--state-dir", str(state),
        "--probe-results", str(probe_path),
        "--dry-run",
    ]
    code = runner_mod.main(argv)
    assert code == 0
    assert (state / "archive.jsonl").exists()
    assert (state / "bandit.json").exists()
    assert (state / "rsi_ledger.jsonl").exists()
    rows = TrajectoryArchive(state / "archive.jsonl").load()
    assert len(rows) == 2
    assert rows[0]["max_prod_corr"] == 0.1
