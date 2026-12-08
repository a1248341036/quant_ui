"""缺陷 MO（§70.225）：容差带的**量纲**必须与量的值域匹配——0~1 的「率」不许套百分点带。

旧标注把 `prediction_coverage` / `ablation_coverage` 写成 `is_pp: True`，而两者的值是
`[0, 1]` 的率（写侧 `preds_count/total_evals`、`covered/required`）。绝对百分点带
`abs_tol_pp=1.5` 比整条值域（1.0）还宽 ⇒ `|Δ| <= 1.5` 恒真 ⇒ 这两栏在对比表里
**结构上永远 `[=]`**，一次都进不了变好/变坏计数。实测 263 份 scorecard：
34,191 个可比格里 `|Δ| > 1.5` 的 0 个；1532 对口径可比的对里 `prediction_coverage`
有差异的 1037 格**全判 `[=]`**、`ablation_coverage` 9/9 同样；`0.0 → 1.0`（从没对账过
→ 每次都对账）读作「无变化」。回归锁死：率的满幅变化必须能越过带、必须被计数。
"""
from __future__ import annotations

import itertools

import pytest

from alphaagent.factor.mining.bench import compare as C

MIRROR = {"[+]": "[-]", "[-]": "[+]", "[=]": "[=]"}

#: 值域 `[0, 1]` 的「率」类指标（写侧是分子/分母同源的两个计数）。
#: 新增率类指标时把键名加进来——它会自动被满幅变化用例覆盖。
RATE_METRICS = {
    "effective_novelty_rate": "exploration",
    "repeat_attempt_rate": "exploration",
    "structure_variety": "exploration",
    "prediction_coverage": "process",
    "ablation_coverage": "process",
    "advisory_follow_rate": "process",
    "tool_error_rate": "process",
    "dup_dead_end_rate": "process",
    "unsubmitted_passing_rate": "integrity",
}

#: 真以「百分点」记的指标（值域 0~100）：只有这两栏配得上绝对百分点带。
PCT_METRICS = {"stage_one_yield_pct", "gate_survival_pct"}


def _sc(blk: str, key: str, val, run_id: str = "r") -> dict:
    return {"run_id": run_id, blk: {key: val}}


def _item(res: dict, key: str) -> dict:
    for it in res["deterministic_metrics"] + res["reference_metrics"]:
        if it["key"] == key:
            return it
    raise AssertionError(f"指标 {key} 未出现在对比结果里")


# ── 1. 量纲守卫：百分点带只许贴给 0~100 的量 ─────────────────────────────


def test_pp_band_only_on_percent_scale_metrics() -> None:
    """`is_pp` 的键集合必须**恰好**是百分点量，率的键一个都不许在里面。"""
    pp_keys = {k for k, spec in C.METRIC_SPECS.items() if spec.get("is_pp")}
    assert pp_keys == PCT_METRICS, pp_keys


@pytest.mark.parametrize("key, blk", sorted(RATE_METRICS.items()))
def test_rate_metric_full_swing_is_out_of_band(key: str, blk: str) -> None:
    """率类指标的满幅变化（0 ↔ 1）必须越过容差带——带宽不许比值域还宽。

    这是 MO 的结构性判据：`is_pp=True` 时 `abs_tol_pp=1.5 > 1.0`，
    连 0 → 1 都在「带内」，该栏永远不可能被计数。
    """
    up = C.compare_scorecards(_sc(blk, key, 1.0, "curr"), _sc(blk, key, 0.0, "base"))
    it_up = _item(up, key)
    assert it_up["verdict"] != "[=]", (key, it_up)
    assert it_up["rel_delta"] == 1.0

    down = C.compare_scorecards(_sc(blk, key, 0.0, "curr"), _sc(blk, key, 1.0, "base"))
    it_dn = _item(down, key)
    assert it_dn["verdict"] == MIRROR[it_up["verdict"]], (key, it_up, it_dn)


# ── 2. 两个曾失明的栏：满幅变化要同时进计数与总评 ────────────────────────


def test_prediction_coverage_full_swing_is_counted_and_improves() -> None:
    """预测对账覆盖率 0 → 1（从没对账过 → 每次都对账）是真改善，不许印成「无变化」。"""
    res = C.compare_scorecards(
        _sc("process", "prediction_coverage", 1.0, "curr"),
        _sc("process", "prediction_coverage", 0.0, "base"),
    )
    it = _item(res, "prediction_coverage")
    assert it["verdict"] == "[+]", it
    assert it["delta"] == 1.0
    assert (res["improved_count"], res["regressed_count"]) == (1, 0)
    assert res["overall"] == "IMPROVED", res["overall"]


def test_ablation_coverage_regression_is_counted() -> None:
    """门控消融覆盖率 1 → 0（本来每次都消融 → 一次都不消融）是真回归。"""
    res = C.compare_scorecards(
        _sc("process", "ablation_coverage", 0.0, "curr"),
        _sc("process", "ablation_coverage", 1.0, "base"),
    )
    it = _item(res, "ablation_coverage")
    assert it["verdict"] == "[-]", it
    assert (res["improved_count"], res["regressed_count"]) == (0, 1)
    assert res["overall"] == "REGRESSED", res["overall"]


def test_rate_metric_small_change_stays_in_band() -> None:
    """率类指标不是「一律灵敏」：0.99 → 0.95 只有 4.0% 相对变化，仍在 10% 带内。"""
    res = C.compare_scorecards(
        _sc("process", "prediction_coverage", 0.95, "curr"),
        _sc("process", "prediction_coverage", 0.99, "base"),
    )
    it = _item(res, "prediction_coverage")
    assert it["verdict"] == "[=]", it
    assert it["rel_delta"] == pytest.approx(-0.040404, abs=1e-5)


# ── 3. 反对称性在这两栏上也成立（纪律 259 的网格不变量，覆盖到本缺陷） ────

_VALUES = (0.0, 0.02, 0.25, 0.5, 0.75, 0.98, 1.0)


@pytest.mark.parametrize("key, blk", sorted((k, b) for k, b in RATE_METRICS.items() if k in ("prediction_coverage", "ablation_coverage")))
def test_rate_metric_comparison_is_antisymmetric(key: str, blk: str) -> None:
    for a, b in itertools.combinations(_VALUES, 2):
        fwd = C.compare_scorecards(_sc(blk, key, a, "a"), _sc(blk, key, b, "b"))
        bwd = C.compare_scorecards(_sc(blk, key, b, "b"), _sc(blk, key, a, "a"))
        it_f, it_b = _item(fwd, key), _item(bwd, key)
        assert it_f["verdict"] == MIRROR[it_b["verdict"]], (key, a, b, it_f, it_b)
        assert it_f["rel_delta"] == pytest.approx(-it_b["rel_delta"], abs=1e-9), (key, a, b)


# ── 4. 百分点栏保持绝对带（改动不许波及） ────────────────────────────────


def test_percent_metric_keeps_absolute_band() -> None:
    """`stage_one_yield_pct` 的 1.4pp 在带内、1.6pp 出带，与基线大小无关（老口径不变）。"""
    for base_v, curr_v, want in ((10.0, 11.4, "[=]"), (10.0, 11.6, "[+]"), (90.0, 88.6, "[=]"), (90.0, 88.4, "[-]")):
        res = C.compare_scorecards(
            _sc("funnel", "stage_one_yield_pct", curr_v, "curr"),
            _sc("funnel", "stage_one_yield_pct", base_v, "base"),
        )
        assert _item(res, "stage_one_yield_pct")["verdict"] == want, (base_v, curr_v)


# ── 5. 端到端：报告行的判定与总评必须跟着变 ───────────────────────────────


def test_report_row_shows_counted_verdict() -> None:
    """一页报告里这两栏的行必须印出方向标记，总评一起翻（旧实现在这里恒 `[=]`）。"""
    curr = _sc("process", "prediction_coverage", 1.0, "curr")
    base = _sc("process", "prediction_coverage", 0.0, "base")
    res = C.compare_scorecards(curr, base)
    text = C.format_one_page_report(curr, base, res)
    row = next(ln for ln in text.splitlines() if "预测对账覆盖率" in ln)
    assert "[+]" in row and "[=]" not in row, row
    assert "+1" in row, row
    assert "总评: IMPROVED" in text, text
