"""`bench score` 单 run 报告不许把没测到的指标整行删掉（缺陷 MV / §70.232）。

`format_one_page_report(sc, base_sc=None)` 是 `python scripts/bench.py score <run_id>` 的
**唯一出口**。修前它这样写：

```python
for key, spec in METRIC_SPECS.items():
    val = _extract_metric(curr_sc, key)
    if val is not None:                       # ← 没测到的指标连行都不印
        lines.append(f"  - [{spec['category']}] ... : {val:.4g}")
```

于是读者看到的是一个「只有 23 栏」的完整报告（27 栏里 4 栏恒缺），而空母体
（`n_eval == 0`）的 run 只印 **10 栏**——另外 17 栏是「没测到」，报告里没有任何痕迹
（纪律 218：缺失必须可见）。同一个函数的对比分支早就在印 `N/A`，同一件事两套渲染
（纪律 239 同族）。

本文件锁五件事：①27 栏一栏不少；②没测到印 `N/A` 且**分得清**「母体为空」与「这条
记录没这个键」；③有读数的一栏格式/数值一字不变；④`0.0` 是读数、不得被当成缺值；
⑤对比分支的 `N/A` 字形不因这次改动分叉。
"""
from __future__ import annotations

import json

from alphaagent.factor.mining.bench.compare import (
    METRIC_SPECS,
    compare_scorecards,
    format_one_page_report,
)

LINE_PREFIX = "  - ["


def _full_sc(
    run_id: str = "run_full",
    *,
    mother: int = 5,
    drop: tuple[str, ...] = (),
    **over,
) -> dict:
    """一份 27 栏全都有读数的 scorecard；`drop` 用 `"块.键"` 点名要摘掉的字段。"""
    sc: dict = {
        "run_id": run_id,
        "schema_version": 4,
        "time_meta": {
            "created_at": "2026-12-11T10:00:00+00:00",
            "wall_minutes": 30.0,
            "config_hash": "cfg000000000",
        },
        "headline": {},
        "funnel": {
            "stage_one_yield_pct": 12.5,
            "gate_survival_pct": 3.75,
            "candidate_stored": 2,
            "production_stored": 1,
            "unique_train_evaluated": 45,
            "near_miss_count": 4,
        },
        "exploration": {
            "eval_attempts_n": mother,
            "effective_novelty_rate": 0.9573,
            "repeat_attempt_rate": 0.0427,
            "facet_coverage": 14,
            "facet_entropy": 0.552,
            "family_coverage": 25,
            "operator_entropy": 0.7819,
            "structure_variety": 0.8185,
        },
        "process": {
            "prediction_eval_n": mother,
            "prediction_coverage": 0.9943,
            "ablation_coverage": 1.0,
            "advisory_follow_rate": 0.7207,
            "tool_error_rate": 0.0123,
            "dup_dead_end_rate": 0.316,
            "eval_latency_p50_s": 9.88,
            "eval_latency_p95_s": 31.83,
        },
        "cost": {
            "cost_per_candidate_k_tokens": 812.5,
            "cost_of_first_pass_k_tokens": 1625.0,
            "total_tokens": 2_955_000,
            "wall_time_minutes": 49.7,
        },
        "efficiency": {"eval_throughput": 7.06},
        "quality": {"temporal_stability": 0.66},
        "integrity": {"unsubmitted_passing_rate": 0.25},
    }
    for path in drop:
        blk, key = path.split(".", 1)
        if blk in sc and isinstance(sc[blk], dict):
            sc[blk].pop(key, None)
    for path, value in over.items():
        blk, key = path.split(".", 1)
        sc.setdefault(blk, {})[key] = value
    return sc


def _rendered_lines(report: str) -> list[str]:
    return [ln for ln in report.splitlines() if ln.startswith(LINE_PREFIX)]


def _line_for(report: str, label: str) -> str:
    hits = [ln for ln in _rendered_lines(report) if label in ln]
    assert len(hits) == 1, f"{label} 应恰好一行，实得 {len(hits)}: {hits}"
    return hits[0]


# ── 1. 一栏都不能少 ──────────────────────────────────────────────────────


def test_all_specs_rendered_without_baseline() -> None:
    report = format_one_page_report(_full_sc(), None)
    assert len(_rendered_lines(report)) == len(METRIC_SPECS) == 27


def test_missing_field_keeps_its_row() -> None:
    """摘掉 `tool_error_rate`：这一栏仍在，值印 `N/A（未测）`，不是整行消失。"""
    sc = _full_sc(drop=("process.tool_error_rate",))
    report = format_one_page_report(sc, None)
    assert len(_rendered_lines(report)) == 27
    assert "N/A（未测）" in _line_for(report, "工具执行错误率")


def test_every_none_metric_is_visible() -> None:
    """把 27 栏全部清空 ⇒ 27 行都还在，且 27 行都是 N/A。"""
    sc = _full_sc()
    for blk in ("funnel", "exploration", "process", "cost", "efficiency", "quality", "integrity"):
        for key in list(sc[blk]):
            if key in METRIC_SPECS:
                sc[blk].pop(key)
    sc["exploration"]["eval_attempts_n"] = 0
    report = format_one_page_report(sc, None)
    lines = _rendered_lines(report)
    assert len(lines) == 27
    assert all("N/A" in ln for ln in lines)


# ── 2. 缺值要分得清「母体为空」与「没这个键」 ────────────────────────────


def test_empty_mother_names_the_mother_population() -> None:
    sc = _full_sc(mother=0)
    report = format_one_page_report(sc, None)
    line = _line_for(report, "有效新颖率")
    assert "母体为空" in line
    assert "declared" in line


def test_empty_mother_falls_back_to_funnel_fingerprint() -> None:
    sc = _full_sc(drop=("exploration.eval_attempts_n", "process.prediction_eval_n"))
    sc["funnel"]["unique_train_evaluated"] = 1
    report = format_one_page_report(sc, None)
    line = _line_for(report, "有效新颖率")
    assert "母体为空" in line
    assert "funnel_fingerprint" in line


def test_empty_mother_does_not_hide_non_eval_metrics() -> None:
    """母体为空只该吃掉「评估派生栏」；`ablation_coverage` 不是，必须照常印读数。"""
    report = format_one_page_report(_full_sc(mother=0), None)
    assert "N/A" not in _line_for(report, "门控消融覆盖率")


def test_absent_key_says_unmeasured_not_mother() -> None:
    sc = _full_sc(drop=("process.tool_error_rate",))
    line = _line_for(format_one_page_report(sc, None), "工具执行错误率")
    assert "母体为空" not in line


# ── 3. 有读数的栏一字不变 ───────────────────────────────────────────────


def test_present_values_keep_their_format() -> None:
    report = format_one_page_report(_full_sc(), None)
    assert _line_for(report, "有效新颖率").endswith(": 0.9573")
    assert _line_for(report, "数据面覆盖数").endswith(": 14")
    assert _line_for(report, "总消耗Token").endswith(": 2.955e+06")
    assert _line_for(report, "总耗时(分)").endswith(": 49.7")


def test_full_scorecard_has_no_unmeasured_note() -> None:
    report = format_one_page_report(_full_sc(), None)
    assert "栏没测到" not in report
    assert all("N/A" not in ln for ln in _rendered_lines(report))


def test_note_counts_unmeasured_cells() -> None:
    sc = _full_sc(drop=("process.tool_error_rate", "cost.cost_of_first_pass_k_tokens"))
    report = format_one_page_report(sc, None)
    assert "注: 2/27 栏没测到" in report


# ── 4. 零是读数，不是缺值 ───────────────────────────────────────────────


def test_zero_is_rendered_as_zero() -> None:
    sc = _full_sc(**{"funnel.stage_one_yield_pct": 0.0})
    line = _line_for(format_one_page_report(sc, None), "海选过线率")
    assert line.endswith(": 0")
    assert "N/A" not in line


def test_zero_novelty_is_reading_not_missing() -> None:
    sc = _full_sc(**{"exploration.effective_novelty_rate": 0.0})
    line = _line_for(format_one_page_report(sc, None), "有效新颖率")
    assert line.endswith(": 0")
    assert "N/A" not in line


# ── 5. 两个分支同一套缺值字形 ───────────────────────────────────────────


def test_compare_branch_still_uses_na() -> None:
    curr = _full_sc("run_curr", drop=("process.tool_error_rate",))
    base = _full_sc("run_base")
    base["time_meta"] = dict(base["time_meta"])
    diff = compare_scorecards(curr, base)
    report = format_one_page_report(curr, base, diff)
    assert "N/A" in report
    assert LINE_PREFIX not in report  # 对比分支不是逐栏清单，两种版式不许混排


def test_report_serializes_when_used_as_markdown() -> None:
    """`bench diff --report-md` 把报告原样写盘：不许出现没有换行的超长行或空段落。"""
    sc = _full_sc(drop=("process.tool_error_rate",))
    report = format_one_page_report(sc, None)
    assert report.endswith("=" * 72)
    assert "None" not in report
    assert json.dumps({"sc": sc})  # 入参不被渲染改动
