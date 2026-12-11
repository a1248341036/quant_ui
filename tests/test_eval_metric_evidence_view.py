# -*- coding: utf-8 -*-
"""缺陷 MW / §70.233 回归：评估指标读侧只有一个真源，缺值不得变成 0。

覆盖三件事：
1. `eval_evidence.eval_metric_view` / `eval_metric_num` 的形状规则（summary / metrics /
   cross_sectional_core 归并、顶层优先、bool 与非数值串不算数）；
2. `FactorReviewer._precheck_summary` 与视图**恒等**（纪律 269：两个出口调同一个函数）；
3. `extended_metrics` 读侧不再把「没测到 IC」写成 `0.0`——`best_so_far_curve[*].max_abs_ic`
   与 `long_horizon_decay.*.mean_abs_ic` 都只对真有 IC 的那几份求值，母体随读数走。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from alphaagent.factor.mining.agent.factor_reviewer import FactorReviewer
from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
from alphaagent.factor.mining.eval_evidence import eval_metric_num, eval_metric_view

# ── 1. 视图规则 ───────────────────────────────────────────────────────────────


def test_view_prefers_flat_summary():
    payload = {"summary": {"ic": 0.031, "icir": 0.42}}
    assert eval_metric_view(payload) == {"ic": 0.031, "icir": 0.42}
    assert eval_metric_num(payload, "ic") == pytest.approx(0.031)


def test_view_falls_back_to_metrics_when_summary_empty():
    payload = {"summary": {}, "metrics": {"ic": 0.02}}
    assert eval_metric_view(payload)["ic"] == pytest.approx(0.02)


def test_view_descends_into_cross_sectional_core():
    payload = {"summary": {}, "metrics": {"cross_sectional_core": {"ic": 0.025, "icir": 0.3}}}
    view = eval_metric_view(payload)
    assert view["ic"] == pytest.approx(0.025)
    assert view["icir"] == pytest.approx(0.3)


def test_view_merges_sibling_blocks_and_keeps_top_level_priority():
    payload = {
        "metrics": {
            "cross_sectional_core": {"ic": 0.02, "n_days": 480},
            "size_neutral_decay": {"ic": 0.5},
            "ic": 0.09,
        }
    }
    view = eval_metric_view(payload)
    # core 展开进同一层，但顶层已有的同名键优先（§70.217 定的口径）
    assert view["ic"] == pytest.approx(0.09)
    assert view["n_days"] == 480
    assert "cross_sectional_core" not in view


def test_view_tolerates_non_dict_and_absent_keys():
    assert eval_metric_view(None) == {}
    assert eval_metric_view({"summary": "oops"}) == {}
    assert eval_metric_view({"metrics": {"cross_sectional_core": "oops"}}) == {
        "cross_sectional_core": "oops"
    }
    assert eval_metric_num({"summary": {}}, "ic") is None


def test_num_rejects_bool_and_non_numeric():
    assert eval_metric_num({"summary": {"ic": True}}, "ic") is None
    assert eval_metric_num({"summary": {"ic": None}}, "ic") is None
    assert eval_metric_num({"summary": {"ic": "n/a"}}, "ic") is None
    assert eval_metric_num({"summary": {"ic": "0.04"}}, "ic") == pytest.approx(0.04)


# ── 2. 两个出口恒等 ───────────────────────────────────────────────────────────

_SHAPES: list[dict[str, Any]] = [
    {"summary": {"ic": 0.02, "icir": 0.1}},
    {"summary": {}, "metrics": {"cross_sectional_core": {"ic": 0.03}}},
    {"metrics": {"cross_sectional_core": {"ic": 0.03}, "ic": 0.05}},
    {"summary": "bad"},
    {},
    {"summary": {}, "metrics": {"cross_sectional_core": {"icir": 0.2}}},
]


@pytest.mark.parametrize("payload", _SHAPES)
def test_precheck_summary_is_identical_to_view(payload: dict[str, Any]):
    # 纪律 269：两边必须是同一个函数的两种写法，不是两份规则
    assert FactorReviewer._precheck_summary(payload) == eval_metric_view(payload)


# ── 3. extended_metrics 端到端 ───────────────────────────────────────────────


def _mk_run(tmp_path: Path, name: str, turns: list[list[dict[str, Any]]]) -> tuple[Path, list[dict]]:
    run_id = name
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps({"run_id": run_id, "created_at": "2026-09-25T10:00:00+00:00"}, ensure_ascii=False),
        encoding="utf-8",
    )
    events: list[dict[str, Any]] = [
        {"ts": "2026-09-25T10:00:00+00:00", "event": "session_start", "turn": 0},
    ]
    n = 0
    for turn, evals in enumerate(turns):
        results = []
        for ev in evals:
            results.append({
                "name": "evaluate_factor",
                "elapsed_seconds": 1.0,
                "arguments_raw": json.dumps({
                    "factor_name": f"f{n}",
                    "multi_line_expr": f"a{n} = TS_MEAN($close, {5 + n})\nCS_ZSCORE(a{n})",
                }),
                "result": ev,
            })
            n += 1
        events.append({
            "ts": "2026-09-25T10:01:00+00:00", "event": "tool_results", "turn": turn, "results": results,
        })
    events.append({"ts": "2026-09-25T10:10:00+00:00", "event": "session_end", "turn": len(turns) - 1})
    return run_dir, events


def _dyn(tmp_path: Path, name: str, turns: list[list[dict[str, Any]]]) -> dict[str, Any]:
    run_dir, events = _mk_run(tmp_path, name, turns)
    ext = compute_extended_metrics(
        name, run_dir,
        base_metrics={"run_id": name, "wall_minutes": 1.0, "funnel": {}},
        events=events,
    )
    return ext["dynamics"]


def test_ic_hidden_in_core_is_read_not_zeroed(tmp_path: Path):
    dyn = _dyn(tmp_path, "run_core", [
        [{"ok": True, "metrics": {"cross_sectional_core": {"ic": 0.03, "icir": 0.2}}}],
    ])
    assert dyn["best_so_far_curve"][-1]["max_abs_ic"] == pytest.approx(0.03)
    assert dyn["ic_measured_n"] == {"eval_attempts": 1, "ic_measured": 1}


def test_missing_ic_yields_none_not_zero(tmp_path: Path):
    dyn = _dyn(tmp_path, "run_empty", [
        [{"ok": True, "summary": {"factor_coverage": 0.9}}],
        [{"ok": True, "summary": {}}],
    ])
    assert [p["max_abs_ic"] for p in dyn["best_so_far_curve"]] == [None, None]
    assert dyn["long_horizon_decay"]["early"]["mean_abs_ic"] is None
    assert dyn["long_horizon_decay"]["late"]["mean_abs_ic"] is None
    assert dyn["long_horizon_decay"]["early"]["n_ic_measured"] == 0
    assert dyn["saturation_turn"] is None  # 不抛，也不因 None 判定饱和
    assert dyn["ic_measured_n"] == {"eval_attempts": 2, "ic_measured": 0}


def test_mean_abs_ic_divides_by_measured_only(tmp_path: Path):
    # 修前：缺失被写成 0.0 ⇒ 均值被稀释成 0.01；修后：只对真有 IC 的那一份求均值。
    # 4 轮 ⇒ early={turn0}、late={turn3}（`total_turns_cnt >= 3` 才切后段）。
    dyn = _dyn(tmp_path, "run_mixed", [
        [{"ok": True, "summary": {}}],
        [{"ok": True, "summary": {"ic": 0.05}}],
        [{"ok": True, "summary": {}}],
        [{"ok": True, "summary": {"ic": 0.02}}, {"ok": True, "summary": {}}],
    ])
    block = dyn["long_horizon_decay"]["late"]
    assert block["mean_abs_ic"] == pytest.approx(0.02)
    assert block["n_ic_measured"] == 1
    assert block["n_evals"] == 2
    assert dyn["long_horizon_decay"]["early"]["mean_abs_ic"] is None
    assert dyn["best_so_far_curve"][-1]["max_abs_ic"] == pytest.approx(0.05)
    # turn0 之前一次 IC 都没测到 ⇒ 曲线首点必须是 None（修前印 0.0）
    assert dyn["best_so_far_curve"][0]["max_abs_ic"] is None
    assert dyn["best_so_far_curve"][1]["max_abs_ic"] == pytest.approx(0.05)


def test_negative_ic_keeps_abs_semantics(tmp_path: Path):
    dyn = _dyn(tmp_path, "run_neg", [
        [{"ok": True, "metrics": {"cross_sectional_core": {"ic": -0.04}}}],
    ])
    assert dyn["best_so_far_curve"][-1]["max_abs_ic"] == pytest.approx(0.04)
