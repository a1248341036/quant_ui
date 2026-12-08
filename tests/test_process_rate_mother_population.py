"""缺陷 MJ / §70.220：三个「率」把「没发生」印成读数（0% / 100% / 二元假 rate）。

末名语料普查（306 份真实 `scorecard.json`）：

* `process.post_contradiction_violation_rate` —— `0.0` **107 份**；
* `process.advisory_follow_rate` —— `1.0` **124 份**；
* `cost.budget_hit_rate` —— `0.0` **262/262**（`1.0 if cand_stored > 0 else 0.0`，
  逐 run 只有一个观测却被叫 rate，值与 `funnel.candidate_stored > 0` 完全等价）。

抽 120 个 run 把读数与轨迹母体对齐（`tool_results` 走 `resolve_tool_result_rows`）：

* 印 `0.0` 的 **28/28** 母体为空（一次 `prediction_check.verdict == contradicted` 都没有）
  ⇒ 读起来像「预测对账一条没违约」；
* 印 `1.0` 的 **31/36** 母体为空（没有 `duplicate_known_dead_end` 建议）
  ⇒ 读起来像「死路提示 100% 被遵循」，剩下 5 份才是真的全遵循 ⇒ **同一个 1.0 两种含义**。

修法与 MI/MA 同族（纪律 218/221/243/248）：没发生 ⇒ `None`，母体随读数走，
二元标记连键一起删（§70.212 先例）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining.bench.compare import _extract_metric
from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

EXPR_A = "NEG(TS_PCTCHANGE($adj_close, 5))"
EXPR_B = "TS_STD($adj_close, 20)"


def _run(tmp_path: Path, results: list[dict]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    lines = [
        {"ts": "2026-12-10T00:00:00+00:00", "event": "tool_results", "turn": 1, "results": results},
        {"ts": "2026-12-10T00:10:00+00:00", "event": "tool_results", "turn": 2, "results": []},
    ]
    (tmp_path / "run_1.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8"
    )
    return tmp_path


def _eval(expr: str, *, verdict: str | None = None, dead_end: bool = False) -> dict:
    res: dict = {"ok": True, "summary": {"ic": 0.01}}
    if verdict is not None:
        res["prediction_check"] = {"verdict": verdict}
    if dead_end:
        res["memory_advisory"] = {
            "advisories": [{"kind": "duplicate_known_dead_end", "factor_name": "x"}]
        }
    return {
        "name": "evaluate_factor",
        "elapsed_seconds": 1.0,
        "arguments_raw": {"multi_line_expr": expr, "factor_name": "f"},
        "result": res,
    }


# ── 1. 预测对账：母体为空 ≠ 零违规 ────────────────────────────────


def test_no_prediction_check_reads_none_not_zero(tmp_path):
    run_dir = _run(tmp_path / "r_empty", [_eval(EXPR_A)])
    proc = compute_extended_metrics("r_empty", run_dir)["process"]
    assert proc["post_contradiction_violation_rate"] is None      # 修前是 0.0
    assert proc["post_contradiction_contradicted_n"] == 0
    assert proc["post_contradiction_violation_n"] == 0


def test_contradicted_once_is_zero_with_mother_population(tmp_path):
    run_dir = _run(tmp_path / "r_one", [_eval(EXPR_A, verdict="contradicted")])
    proc = compute_extended_metrics("r_one", run_dir)["process"]
    assert proc["post_contradiction_violation_rate"] == pytest.approx(0.0)
    assert proc["post_contradiction_contradicted_n"] == 1
    assert proc["post_contradiction_violation_n"] == 0


def test_repeat_contradiction_counts_violation(tmp_path):
    run_dir = _run(tmp_path / "r_rep", [
        _eval(EXPR_A, verdict="contradicted"),
        _eval(EXPR_A, verdict="contradicted"),
    ])
    proc = compute_extended_metrics("r_rep", run_dir)["process"]
    # 计数单位是**表达式**：同一个表达式被否定后又被提交 ⇒ 1/1
    assert proc["post_contradiction_contradicted_n"] == 1
    assert proc["post_contradiction_violation_n"] == 1
    assert proc["post_contradiction_violation_rate"] == pytest.approx(1.0)


def test_rate_never_exceeds_one_when_repeats_lack_verdict(tmp_path):
    """第二现场：重复提交但本次不带 `contradicted` 判定（旧口径分子 3 / 分母 1 = 3.0）。"""
    run_dir = _run(tmp_path / "r_breach", [
        _eval(EXPR_A, verdict="contradicted"),
        _eval(EXPR_A),
        _eval(EXPR_A),
        _eval(EXPR_A),
    ])
    proc = compute_extended_metrics("r_breach", run_dir)["process"]
    assert proc["post_contradiction_violation_rate"] == pytest.approx(1.0)
    assert 0.0 <= proc["post_contradiction_violation_rate"] <= 1.0


def test_follow_rate_never_negative(tmp_path):
    """旧口径分子按「评估次数」累加、分母按「被建议次数」累加 ⇒ 曾印 −14.4444。"""
    run_dir = _run(tmp_path / "r_neg", [
        _eval(EXPR_A, dead_end=True),
        _eval(EXPR_A),
        _eval(EXPR_A),
    ])
    proc = compute_extended_metrics("r_neg", run_dir)["process"]
    assert proc["dead_end_advisory_n"] == 1
    assert proc["repeated_after_dead_end_n"] == 1
    assert proc["advisory_follow_rate"] == pytest.approx(0.0)
    assert 0.0 <= proc["advisory_follow_rate"] <= 1.0


@pytest.mark.parametrize("kw", [{"verdict": "contradicted"}, {"dead_end": True}, {}])
def test_rates_stay_in_unit_interval(tmp_path, kw):
    run_dir = _run(tmp_path / "r_unit", [_eval(EXPR_A, **kw)] * 3)
    proc = compute_extended_metrics("r_unit", run_dir)["process"]
    for key in ("post_contradiction_violation_rate", "advisory_follow_rate"):
        val = proc[key]
        assert val is None or 0.0 <= val <= 1.0, (key, val)


def test_zero_violation_and_never_happened_are_distinguishable(tmp_path):
    """同一个 `0.0` 两种含义：靠母体键分开（纪律 222）。"""
    empty = compute_extended_metrics("r_e", _run(tmp_path / "r_e", [_eval(EXPR_A)]))["process"]
    real = compute_extended_metrics(
        "r_r", _run(tmp_path / "r_r", [_eval(EXPR_A, verdict="contradicted")])
    )["process"]
    assert empty["post_contradiction_violation_rate"] is None
    assert real["post_contradiction_violation_rate"] == pytest.approx(0.0)
    assert empty["post_contradiction_contradicted_n"] != real["post_contradiction_contradicted_n"]


# ── 2. 死路提示遵循率：母体为空 ≠ 100% 遵循 ────────────────────────


def test_no_dead_end_advisory_reads_none_not_one(tmp_path):
    run_dir = _run(tmp_path / "r_noadv", [_eval(EXPR_A)])
    proc = compute_extended_metrics("r_noadv", run_dir)["process"]
    assert proc["advisory_follow_rate"] is None                   # 修前是 1.0
    assert proc["dead_end_advisory_n"] == 0
    assert proc["repeated_after_dead_end_n"] == 0


def test_followed_advisory_is_one_with_mother_population(tmp_path):
    run_dir = _run(tmp_path / "r_adv", [_eval(EXPR_A, dead_end=True), _eval(EXPR_B)])
    proc = compute_extended_metrics("r_adv", run_dir)["process"]
    assert proc["advisory_follow_rate"] == pytest.approx(1.0)
    assert proc["dead_end_advisory_n"] == 1
    assert proc["repeated_after_dead_end_n"] == 0


def test_repeated_after_advisory_lowers_follow_rate(tmp_path):
    run_dir = _run(tmp_path / "r_adv2", [
        _eval(EXPR_A, dead_end=True),
        _eval(EXPR_A),
    ])
    proc = compute_extended_metrics("r_adv2", run_dir)["process"]
    assert proc["dead_end_advisory_n"] == 1
    assert proc["repeated_after_dead_end_n"] == 1
    assert proc["advisory_follow_rate"] == pytest.approx(0.0)


def test_follow_rate_one_is_now_unambiguous(tmp_path):
    """`1.0` 只允许出现在「有建议且全遵循」这一种情形（修前 31/36 是母体为空）。"""
    empty = compute_extended_metrics("r_f1", _run(tmp_path / "r_f1", [_eval(EXPR_A)]))["process"]
    real = compute_extended_metrics(
        "r_f2", _run(tmp_path / "r_f2", [_eval(EXPR_A, dead_end=True)])
    )["process"]
    assert empty["advisory_follow_rate"] is None and empty["dead_end_advisory_n"] == 0
    assert real["advisory_follow_rate"] == pytest.approx(1.0) and real["dead_end_advisory_n"] == 1


# ── 3. `budget_hit_rate`：二元标记顶着 rate 的名 ────────────────────


def test_budget_hit_rate_key_is_gone(tmp_path):
    ext = compute_extended_metrics("r_cost", _run(tmp_path / "r_cost", [_eval(EXPR_A)]))
    assert "budget_hit_rate" not in ext["cost"]
    # 顶层块全部扫一遍，别只是换了个块名
    for block in ext.values():
        if isinstance(block, dict):
            assert "budget_hit_rate" not in block


def test_cost_block_still_carries_the_real_cost_metrics(tmp_path):
    ext = compute_extended_metrics(
        "r_cost2", _run(tmp_path / "r_cost2", [_eval(EXPR_A)]),
        base_metrics={"stored_candidate": 2, "output_k_tokens": 4.0, "input_k_tokens": 6.0},
    )
    assert ext["cost"]["cost_per_production_k_tokens"] is None    # 分母 0 ⇒ 没读数
    assert ext["cost"]["cost_per_candidate_k_tokens"] == pytest.approx(5.0)


# ── 4. 读侧：缺值必须读成 None，不许被兜成 0 ────────────────────────


def test_read_side_sees_none_for_absent_rates(tmp_path):
    ext = compute_extended_metrics("r_read", _run(tmp_path / "r_read", [_eval(EXPR_A)]))
    assert _extract_metric(ext, "advisory_follow_rate") is None
    assert _extract_metric(ext, "post_contradiction_violation_rate") is None
