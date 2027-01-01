"""Tests for MAP-Elites niche archive, AST structural novelty gate, and non-PV arm filter."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from scripts import rsi_overnight_step as step


def test_build_prompt_injects_map_elites_niche_champions():
    archive = [
        {
            "name": "funda_champion",
            "arm": "funda_quality_monthly",
            "label_days": 20,
            "expr": "CS_RANK(TS_PCTCHANGE($funda_fa_turn, 60))",
            "train_ic": 0.04,
            "train_icir": 0.72,
            "val_ic": 0.035,
            "coverage": 0.90,
            "max_prod_corr": 0.12,
            "winsor_decay": 0.02,
            "mean_rho": 0.92,
        },
        {
            "name": "holder_champion",
            "arm": "event_holder_monthly",
            "label_days": 20,
            "expr": "CS_RANK(NEG($holder_count_chg_pct))",
            "train_ic": 0.035,
            "train_icir": 0.65,
            "val_ic": 0.030,
            "coverage": 0.96,
            "max_prod_corr": 0.18,
            "winsor_decay": 0.03,
            "mean_rho": 0.94,
        },
    ]
    prompt = step.build_prompt(
        round_idx=5,
        arm={"name": "funda_quality_monthly", "label_days": 20},
        n_items=4,
        archive_rows=archive,
        safe_ops=["CS_RANK", "TS_PCTCHANGE", "NEG"],
        dead_cols=["ac_dead"],
        eval_end="2024-12-31",
    )
    assert "MAP-Elites niche champions" in prompt
    assert "funda_champion" in prompt
    assert "holder_champion" in prompt


def test_ast_novelty_blocks_duplicate_skeletons_in_same_arm_and_batch():
    archive = [
        {
            "name": "old_fa",
            "arm": "funda_quality_monthly",
            "expr": "CS_RANK(TS_PCTCHANGE($funda_fa_turn, 60))",
        }
    ]
    passed = [
        {"index": 0, "expr": "CS_RANK(TS_PCTCHANGE($funda_fa_turn, 60))", "item": {"name": "dup_old"}},
        {"index": 1, "expr": "CS_RANK(DIVIDE($funda_free_cashflow, ADD(ABS($funda_net_profit), 1e-6)))", "item": {"name": "new_fcf"}},
        {"index": 2, "expr": "CS_RANK(DIVIDE($funda_free_cashflow, ADD(ABS($funda_net_profit), 1e-6)))", "item": {"name": "dup_batch"}},
    ]
    kept, dropped = step._filter_ast_novel(passed, archive, arm_name="funda_quality_monthly", max_overlap=0.78)
    assert [r["item"]["name"] for r in kept] == ["new_fcf"]
    assert {d["name"] for d in dropped} == {"dup_old", "dup_batch"}


def test_cmd_prep_arms_filter_restricts_to_non_pv_only(capsys):
    tmp = Path(__file__).resolve().parent / f"_div_tmp_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        rc = step.main([
            "prep",
            "--state-dir", str(tmp),
            "--round", "1",
            "--items-per-round", "4",
            "--arms", ",".join(step.NON_PV_ARMS),
        ])
        assert rc == 0
        out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out["arm"] in step.NON_PV_ARMS
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_update_niche_archive_persists_json_and_runner_exposes_non_pv_switch():
    tmp = Path(__file__).resolve().parent / f"_niche_tmp_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        summary = step._update_niche_archive(tmp, [
            {
                "name": "fcf_q",
                "arm": "funda_quality_monthly",
                "label_days": 20,
                "expr": "CS_RANK($funda_free_cashflow)",
                "train_icir": 0.6,
                "coverage": 0.90,
                "max_prod_corr": 0.1,
                "winsor_decay": 0.02,
            }
        ])
        assert summary["n_cells_filled"] == 1
        assert (tmp / "niche_archive.json").is_file()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    ps1 = (Path(__file__).resolve().parents[1] / "scripts" / "rsi_overnight_runner.ps1").read_text(encoding="utf-8")
    assert "[switch]$NonPvOnly" in ps1
    assert "funda_quality_monthly,expect_analyst_monthly,event_holder_monthly" in ps1
    assert "--ast-max-overlap $AstMaxOverlap" in ps1
