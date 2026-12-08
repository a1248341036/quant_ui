"""缺陷 MK（§70.221）：同一个字段名「海选过线率」不许有两把尺子。

三件事一起守：
1. 落盘的 `funnel.stage_one_yield_pct` / `gate_survival_pct` 与 `compute_run_metrics`
   的 `m["funnel"]`（该阶段 pass÷(pass+fail)）**同源同义**——`scripts/finalize_run.py`
   与 `scripts/bench.py` 读的是落盘那把，两把尺子会让同一批 run 出三个数。
2. 分母缺失时不许造 `max(1, n_eval)`（84/306 份存量 scorecard 落到分母 = 1）。
3. 旧口径（入库候选 ÷ 评过表达式）换名成 `candidate_store_rate_pct` 保留，
   `prod/cand` 换名成 `candidate_to_production_pct`。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from alphaagent.factor.mining.run_metrics import compute_run_metrics, generate_scorecard


def _run(tmp_path: Path, steps: list[str], summary: dict | None = None) -> tuple[dict, dict, Path]:
    run_dir = tmp_path / "run_mk"
    run_dir.mkdir()
    (run_dir / "steps.log").write_text("\n".join(steps) + "\n", encoding="utf-8")
    (run_dir / "run_1.jsonl").write_text(
        json.dumps({"ts": "2026-12-10T00:00:00Z", "event": "usage_total", "input_tokens": 100, "output_tokens": 10}) + "\n",
        encoding="utf-8",
    )
    m = compute_run_metrics("run_mk", run_dir)
    sc = generate_scorecard("run_mk", run_dir, summary_dict=summary or {})
    return m, sc, run_dir


_MIXED_STEPS = [
    "submit.stage_one | passed=True",
    "submit.stage_one | passed=False fail=['ic_below']",
    "submit.stage_one | passed=False fail=['ic_below']",
    "submit.engine_gate | passed=False fail=['excess_annual']",
]


def test_funnel_rates_come_from_the_stage_block(tmp_path):
    """落盘的率必须等于阶段计数折算值（1 过 / 3 次判定 ⇒ 33.33%），不是候选比。"""
    m, sc, _ = _run(tmp_path, _MIXED_STEPS, {"candidate_funnel": {"candidate_stored": 1, "production_stored": 0}})
    stage = m["funnel"]
    assert stage["stage_one_pass"] == 1 and stage["stage_one_fail"] == 2
    assert sc["funnel"]["stage_one_yield_pct"] == stage["stage_one_yield_pct"] == 33.33
    # 母体随读数走
    assert sc["funnel"]["stage_one_pass"] == 1
    assert sc["funnel"]["stage_one_fail"] == 2
    assert sc["funnel"]["gate_pass"] == 0 and sc["funnel"]["gate_fail"] == 1
    assert sc["funnel"]["gate_survival_pct"] == 0.0  # 真的跑过门判且全失败 ⇒ 真实的 0


def test_old_cross_population_rate_survives_under_its_own_name(tmp_path):
    """旧量（1/335 = 0.3%）保留为 `candidate_store_rate_pct`，与 33.33% 明确不同。"""
    summary = {"candidate_funnel": {"unique_train_evaluated": 335, "candidate_stored": 1}}
    m, sc, _ = _run(tmp_path, _MIXED_STEPS, summary)
    assert sc["funnel"]["unique_train_evaluated"] == 335
    assert sc["funnel"]["candidate_store_rate_pct"] == round(1 / 335 * 100, 2)
    assert sc["funnel"]["stage_one_yield_pct"] != sc["funnel"]["candidate_store_rate_pct"]


def test_missing_mother_is_absent_not_one(tmp_path):
    """没有分母 ⇒ None + `absent`，不许再拿 `max(1, n_eval)` 造一个 1。"""
    m, sc, _ = _run(tmp_path, ["submit.stage_one | passed=False fail=['ic_below']"])
    assert m.get("unique_train_exprs_count") in (0, None)
    assert sc["funnel"]["unique_train_evaluated"] is None
    assert sc["funnel"]["unique_train_source"] == "absent"
    assert sc["funnel"]["candidate_store_rate_pct"] is None


def test_zero_candidate_over_real_denominator_is_a_true_zero(tmp_path):
    """分母真实存在、候选为 0 ⇒ 0.0 是实测值，不是缺值。"""
    m, sc, _ = _run(
        tmp_path,
        ["submit.stage_one | passed=False fail=['ic_below']"],
        {"candidate_funnel": {"unique_train_evaluated": 70, "candidate_stored": 0}},
    )
    assert sc["funnel"]["unique_train_source"] == "summary"
    assert sc["funnel"]["candidate_store_rate_pct"] == 0.0


def test_no_gate_attempt_means_none_even_if_something_was_stored(tmp_path):
    """`prod/cand` 属于另一条母体：门判一次没跑时 `gate_survival_pct` 必须是 None。"""
    _, sc, _ = _run(
        tmp_path,
        ["submit.stage_one | passed=True"],
        {"candidate_funnel": {"unique_train_evaluated": 10, "candidate_stored": 1, "production_stored": 1}},
    )
    assert sc["funnel"]["gate_survival_pct"] is None
    assert sc["funnel"]["candidate_to_production_pct"] == 100.0


def test_offline_denominator_wins_over_summary(tmp_path):
    """离线轨迹去重优先于 summary（历史 bug 2026-09-15 的反向）。"""
    run_dir = tmp_path / "run_off"
    run_dir.mkdir()
    ev = {
        "ts": "2026-12-10T00:00:00Z",
        "event": "tool_results",
        "results": [
            {"name": "evaluate_factor", "elapsed_seconds": 1.0,
             "result": {"ok": True, "expression": f"rank(close,{i})"}}
            for i in (5, 10, 20)
        ],
    }
    (run_dir / "run_1.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
    m = compute_run_metrics("run_off", run_dir)
    sc = generate_scorecard("run_off", run_dir, summary_dict={"candidate_funnel": {"unique_train_evaluated": 1}})
    if m.get("unique_train_exprs_count"):
        assert sc["funnel"]["unique_train_source"] == "offline"
        assert sc["funnel"]["unique_train_evaluated"] == m["unique_train_exprs_count"]


def test_no_max_one_fabricated_denominator_in_source():
    """源码锁：`max(1, n_eval)` 这一形状不许再回到分母上（假零的结构成因）。"""
    src = Path(__file__).resolve().parents[1] / "alphaagent" / "factor" / "mining" / "run_metrics.py"
    text = src.read_text(encoding="utf-8")
    assert not re.search(r"unique_train\s*=\s*[^\n]*max\(1,\s*n_eval\)", text)
    # 旧局部变量已删除（改名保留为两个新键）
    assert "stage_one_yield = round(" not in text
    assert "gate_survival = round(" not in text


@pytest.mark.parametrize("stored,fail", [(0, 0), (1, 0), (0, 3), (2, 1)])
def test_stage_one_rate_stays_inside_unit_interval(tmp_path, stored, fail):
    """值域由构造保证在 [0,1]（纪律 252）：分子分母都来自同一次阶段判定的计数。"""
    steps = ["submit.stage_one | passed=True"] * stored + ["submit.stage_one | passed=False fail=['x']"] * fail
    _, sc, _ = _run(tmp_path, steps or ["submit.stage_one | passed=False fail=['x']"])
    val = sc["funnel"]["stage_one_yield_pct"]
    if val is None:
        assert not steps
        return
    assert 0.0 <= val <= 100.0
