"""缺陷 MP / §70.226：探索与过程块的六个「率」用 `max(1, 母体)` 造分母。

修前 `extended_metrics` 里 `total_evals = max(1, len(eval_attempts))`、
`structure_variety = … / max(1, unique_expr_count)`：一次评估都没发生的 run 也能算出
「率」，且六个键同时落在最刺眼的那一端——`effective_novelty_rate=0.0`（读成「一个
新颖式都没有」）、`repeat_attempt_rate=1.0`（读成「100% 都在重复」，而它
`higher_is_better: False` + `det: True` ⇒ 假值还会被计进「变坏」栏）、
`structure_variety=0.0`、`no_interaction_rate=0.0`、`family_concentration=0.0`、
`prediction_coverage=0.0`。实测 263 份可用 scorecard 里 **84 份（31.9%）母体为空**，
84/84 全印这套假值。

本文件锁三件事：
1. 母体为空 ⇒ `None` + 母体计数（纪律 218/222/251）；
2. 母体非空时**数值一字不变**（这是换分母，不是调阈值）；
3. 真 0 / 真 1 仍然是数字（`None` 只承接「没测过」，不许顺手把测量结果也吞掉）。
"""
from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.bench.compare import (
    METRIC_SPECS,
    _extract_metric,
    compare_scorecards,
)
from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

# 母体为空时必须一起变 None 的六个键（前五在 exploration，最后一个在 process）
ZERO_MOTHER_RATES = (
    "effective_novelty_rate",
    "repeat_attempt_rate",
    "structure_variety",
    "no_interaction_rate",
    "family_concentration",
)


def _write_run(run_dir: Path, results: list[dict]) -> Path:
    """最小轨迹：一条 `tool_results` 事件 + 一条空事件（与仓库现有夹具同形）。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        {"ts": "2026-12-11T00:00:00+00:00", "event": "tool_results", "turn": 1, "results": results},
        {"ts": "2026-12-11T00:10:00+00:00", "event": "tool_results", "turn": 2, "results": []},
    ]
    (run_dir / "run_1.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8"
    )
    return run_dir


def _eval(expr: str, *, prediction: bool = False) -> dict:
    args: dict = {"multi_line_expr": expr}
    if prediction:
        args["prediction"] = {"claim": "高波动组里反转更强"}
    return {
        "name": "evaluate_factor",
        "elapsed_seconds": 1.0,
        "arguments_raw": args,
        "result": {"ok": True, "summary": {"ic": 0.02, "rank_ic": 0.03}, "passed": True},
    }


def _run_with_no_eval(tmp_path: Path) -> dict:
    # 只有 `submit_factor`，一次 `evaluate_factor` 都没有 ⇒ 母体为空
    run_dir = _write_run(tmp_path / "run_no_eval", [
        {"name": "submit_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": "x = NEG($adj_close)"},
         "result": {"ok": True, "candidate_stored": False}},
    ])
    return compute_extended_metrics("run_no_eval", run_dir)


# ── 1. 母体为空：六个率一起 None，母体计数一起 0 ────────────────────

def test_zero_eval_run_rates_are_none(tmp_path):
    ext = _run_with_no_eval(tmp_path)
    exp = ext["exploration"]
    for key in ZERO_MOTHER_RATES:
        assert exp[key] is None, key
    assert ext["process"]["prediction_coverage"] is None


def test_zero_eval_run_never_reads_as_100pct_repeat(tmp_path):
    """最贵的一格：`1.0` 在「100% 重复」与「一次没评估」之间不可分辨。"""
    exp = _run_with_no_eval(tmp_path)["exploration"]
    assert exp["repeat_attempt_rate"] != 1.0
    assert exp["repeat_attempt_rate"] != 0.0
    assert exp["effective_novelty_rate"] != 0.0


def test_zero_eval_run_reports_mother_counts(tmp_path):
    ext = _run_with_no_eval(tmp_path)
    exp = ext["exploration"]
    assert exp["eval_attempts_n"] == 0
    assert exp["unique_expr_n"] == 0
    assert exp["fingerprint_n"] == 0
    proc = ext["process"]
    assert proc["prediction_eval_n"] == 0
    assert proc["prediction_checked_n"] == 0


def test_zero_eval_mother_keys_present_not_absent(tmp_path):
    """母体键必须「在」，缺键与零是两件事（纪律 246/251）。"""
    exp = _run_with_no_eval(tmp_path)["exploration"]
    for key in ("eval_attempts_n", "unique_expr_n", "fingerprint_n"):
        assert key in exp


# ── 2. 母体非空：数值一字不变（换分母，不是调阈值）─────────────────

def test_two_distinct_expressions_novelty_full(tmp_path):
    run_dir = _write_run(tmp_path / "run_distinct", [
        _eval("x = NEG($adj_close)"),
        _eval("y = TS_MEAN($vol20, 5)"),
    ])
    exp = compute_extended_metrics("run_distinct", run_dir)["exploration"]
    assert exp["eval_attempts_n"] == 2
    assert exp["unique_expr_n"] == 2
    assert exp["effective_novelty_rate"] == 1.0
    assert exp["repeat_attempt_rate"] == 0.0


def test_duplicate_expression_repeat_rate_is_half(tmp_path):
    run_dir = _write_run(tmp_path / "run_dup", [
        _eval("x = NEG($adj_close)"),
        _eval("x = NEG($adj_close)"),
    ])
    exp = compute_extended_metrics("run_dup", run_dir)["exploration"]
    assert exp["eval_attempts_n"] == 2
    assert exp["unique_expr_n"] == 1
    assert exp["effective_novelty_rate"] == 0.5
    assert exp["repeat_attempt_rate"] == 0.5


def test_structure_variety_denominator_is_expressions(tmp_path):
    """3 次评估只碰 1 个表达式 ⇒ 分母是 1（不是 3，也不是 `max(1, ·)` 兜底出来的 1）。"""
    run_dir = _write_run(tmp_path / "run_same_expr", [
        _eval("x = NEG($adj_close)"),
        _eval("x = NEG($adj_close)"),
        _eval("x = NEG($adj_close)"),
    ])
    exp = compute_extended_metrics("run_same_expr", run_dir)["exploration"]
    assert exp["eval_attempts_n"] == 3
    assert exp["unique_expr_n"] == 1
    assert exp["structure_variety"] == 1.0


def test_no_interaction_rate_counts_over_evals(tmp_path):
    run_dir = _write_run(tmp_path / "run_plain_eval", [_eval("x = NEG($adj_close)")])
    exp = compute_extended_metrics("run_plain_eval", run_dir)["exploration"]
    assert exp["eval_attempts_n"] == 1
    assert exp["no_interaction_rate"] == 1.0


def test_family_concentration_is_number_when_measured(tmp_path):
    run_dir = _write_run(tmp_path / "run_one_eval", [_eval("x = NEG($adj_close)")])
    exp = compute_extended_metrics("run_one_eval", run_dir)["exploration"]
    assert exp["family_concentration"] is not None
    assert 0.0 < exp["family_concentration"] <= 1.0


# ── 3. 真 0 / 真 1 不许被 `None` 顺手吞掉 ──────────────────────────

def test_prediction_coverage_zero_when_evaluated_without_prediction(tmp_path):
    run_dir = _write_run(tmp_path / "run_no_pred", [_eval("x = NEG($adj_close)")])
    proc = compute_extended_metrics("run_no_pred", run_dir)["process"]
    assert proc["prediction_coverage"] == 0.0   # 真测量出来的 0
    assert proc["prediction_eval_n"] == 1
    assert proc["prediction_checked_n"] == 0


def test_prediction_coverage_full_when_prediction_present(tmp_path):
    run_dir = _write_run(tmp_path / "run_pred", [_eval("x = NEG($adj_close)", prediction=True)])
    proc = compute_extended_metrics("run_pred", run_dir)["process"]
    assert proc["prediction_coverage"] == 1.0
    assert proc["prediction_checked_n"] == 1


# ── 4. 读侧：`None` 不许被读成 0.0，也不许被计成「变坏」一票 ────────

def _sc(novelty, repeat, *, spec: str = "abc123") -> dict:
    return {
        "time_meta": {"research_spec_hash": spec, "research_mode": "report"},
        "exploration": {
            "effective_novelty_rate": novelty,
            "repeat_attempt_rate": repeat,
        },
    }


def test_extract_metric_keeps_none():
    assert _extract_metric(_sc(None, None), "effective_novelty_rate") is None
    assert _extract_metric(_sc(0.0, 1.0), "effective_novelty_rate") == 0.0


def test_compare_skips_cell_when_one_side_unknown():
    """旧台账里是假的 `1.0`、新 run 是 `None` ⇒ 这一格不判、也不投票。"""
    base, curr = _sc(0.4, 0.0), _sc(None, None)
    out = compare_scorecards(curr, base)
    keys = {it["key"]: it for it in out["deterministic_metrics"]}
    item = keys["repeat_attempt_rate"]
    assert item["curr_val"] is None
    assert item["delta"] is None
    # 一侧缺读数 ⇒ 判不了，印 `-`；§70.229（缺陷 MS）把旧默认 `[=]` 改掉：母体闸门让
    # 「一次评估都没发生」的对侧从 `0.0` 变成 `None`，沿用 `[=]` 会把这些格印成「无变化」。
    assert item["verdict"] == "-"
    assert out["regressed_count"] == 0


def test_compare_does_not_count_phantom_repeat_as_regression():
    """修前：母体为空的 run 印 `repeat_attempt_rate=1.0`，对比时被算成「变坏」一票。"""
    old_fake = _sc(0.9, 1.0)     # 母体为空时的假值
    real = _sc(None, None)       # 修后：同一种 run 是 None
    out = compare_scorecards(real, old_fake)
    assert out["regressed_count"] == 0
    assert out["improved_count"] == 0
    assert out["overall"] == "NO_CLEAR_CHANGE"


def test_repeat_attempt_rate_is_det_and_lower_is_better():
    """这条形状没变——正因为它 `det` + 越低越好，假 1.0 才会被计成退步。"""
    spec = METRIC_SPECS["repeat_attempt_rate"]
    assert spec["det"] is True
    assert spec["higher_is_better"] is False
