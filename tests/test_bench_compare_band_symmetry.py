"""缺陷 MN（§70.224）：bench 对比的相对容差必须对称，零基线不许把「变了」读成「没变」。"""
from __future__ import annotations

import itertools

import pytest

from alphaagent.factor.mining.bench import compare as C

MIRROR = {"[+]": "[-]", "[-]": "[+]", "[=]": "[=]"}


def _sc(blk: str, key: str, val, run_id: str = "r") -> dict:
    """一份最小 scorecard：只有一个指标块一个键（其余键缺值 ⇒ 不参与判定）。"""
    return {"run_id": run_id, blk: {key: val}}


def _item(res: dict, key: str) -> dict:
    for it in res["deterministic_metrics"] + res["reference_metrics"]:
        if it["key"] == key:
            return it
    raise AssertionError(f"指标 {key} 未出现在对比结果里")


# ── 1. 零基线不再吞掉变化 ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "key, blk",
    [("dup_dead_end_rate", "cognition"), ("effective_novelty_rate", "exploration"), ("advisory_follow_rate", "process")],
)
def test_zero_baseline_change_is_counted(key: str, blk: str) -> None:
    """基线 0 → 本次 0.42 必须判成变化，且方向按 higher_is_better 走。"""
    base = _sc(blk, key, 0.0, "base")
    curr = _sc(blk, key, 0.42, "curr")
    res = C.compare_scorecards(curr, base)
    it = _item(res, key)
    higher_good = C.METRIC_SPECS[key]["higher_is_better"]
    assert it["verdict"] == ("[+]" if higher_good else "[-]"), it
    counted = (res["improved_count"] if higher_good else res["regressed_count"])
    assert counted >= 1, res


def test_zero_baseline_regression_flips_overall_to_regressed() -> None:
    """`dup_dead_end_rate` 是 lower_is_better：0 → 0.6 是真回归，总评不得留在 NO_CLEAR_CHANGE。"""
    base = _sc("cognition", "dup_dead_end_rate", 0.0, "base")
    curr = _sc("cognition", "dup_dead_end_rate", 0.6, "curr")
    res = C.compare_scorecards(curr, base)
    assert _item(res, "dup_dead_end_rate")["verdict"] == "[-]"
    assert res["regressed_count"] == 1 and res["improved_count"] == 0
    assert res["overall"] == "REGRESSED", res["overall"]


def test_both_zero_is_really_no_change() -> None:
    """两侧都是零 ⇒ 相对变化率无定义，判「无变化」（不是「没测过」，两者都非 None）。"""
    base = _sc("cognition", "dup_dead_end_rate", 0.0, "base")
    curr = _sc("cognition", "dup_dead_end_rate", 0.0, "curr")
    res = C.compare_scorecards(curr, base)
    it = _item(res, "dup_dead_end_rate")
    assert it["verdict"] == "[=]"
    assert it["rel_delta"] == 0.0
    assert res["overall"] == "NO_CLEAR_CHANGE"


def test_rel_delta_denominator_is_symmetric() -> None:
    """`rel_delta` 的分母是 `max(|base|,|curr|)` ⇒ 0 → 0.42 是 +100%，反向是 −100%。"""
    res = C.compare_scorecards(
        _sc("cognition", "dup_dead_end_rate", 0.42, "curr"),
        _sc("cognition", "dup_dead_end_rate", 0.0, "base"),
    )
    assert _item(res, "dup_dead_end_rate")["rel_delta"] == 1.0
    res_rev = C.compare_scorecards(
        _sc("cognition", "dup_dead_end_rate", 0.0, "curr"),
        _sc("cognition", "dup_dead_end_rate", 0.42, "base"),
    )
    assert _item(res_rev, "dup_dead_end_rate")["rel_delta"] == -1.0


# ── 2. 反对称性（本次修复的核心不变量） ────────────────────────────────

_VALUES = (0.0, 1e-12, 1e-4, 0.02, 0.05, 0.2, 0.5, 1.0, 2.0, 10.0, 100.0, -0.3)
# 率栏的值域由构造保证在 `[0,1]`（纪律 252）：越界的一侧读侧直接判「读数不可用」
# （缺陷 MZ / §70.236），两侧都不可比 ⇒ 这里只在域内谈反对称性。
_VALUES_RATE = tuple(v for v in _VALUES if 0.0 <= v <= 1.0)


@pytest.mark.parametrize("key", ["dup_dead_end_rate", "facet_coverage", "stage_one_yield_pct", "eval_latency_p50_s"])
def test_comparison_is_antisymmetric(key: str) -> None:
    """同两个值不论谁当基线，判定必须互为镜像、相对幅度绝对值相等。"""
    spec = C.METRIC_SPECS[key]
    blk = "funnel" if spec["is_pp"] else "cognition"
    values = _VALUES_RATE if key in C.RATE_DOMAIN_METRICS else _VALUES
    for a, b in itertools.combinations(values, 2):
        fwd = C.compare_scorecards(_sc(blk, key, a, "a"), _sc(blk, key, b, "b"))
        bwd = C.compare_scorecards(_sc(blk, key, b, "b"), _sc(blk, key, a, "a"))
        it_f, it_b = _item(fwd, key), _item(bwd, key)
        assert it_f["verdict"] == MIRROR[it_b["verdict"]], (key, a, b, it_f, it_b)
        assert it_f["rel_delta"] == pytest.approx(-it_b["rel_delta"], abs=1e-9), (key, a, b)


def test_improved_and_regressed_counts_are_antisymmetric() -> None:
    """总评计数也要镜像：A 相对 B 有 k 项改善 ⇔ B 相对 A 有 k 项项回归。"""
    a = {
        "run_id": "a",
        "cognition": {"dup_dead_end_rate": 0.0},
        "exploration": {"facet_coverage": 4.0},
        "funnel": {"stage_one_yield_pct": 22.0},
    }
    b = {
        "run_id": "b",
        "cognition": {"dup_dead_end_rate": 0.3},
        "exploration": {"facet_coverage": 1.0},
        "funnel": {"stage_one_yield_pct": 10.0},
    }
    fwd = C.compare_scorecards(a, b)
    bwd = C.compare_scorecards(b, a)
    assert (fwd["improved_count"], fwd["regressed_count"]) == (bwd["regressed_count"], bwd["improved_count"])
    assert fwd["overall"] == "IMPROVED" and bwd["overall"] == "REGRESSED"


# ── 3. pp 栏不变（绝对带本来就对称，改动不许波及） ──────────────────────


def test_pp_metric_keeps_absolute_band() -> None:
    """`is_pp` 的指标仍按 `abs_tol_pp` 判：1.4pp 在带内、1.6pp 出带，与基线大小无关。"""
    for base_v, curr_v, want in ((0.0, 1.4, "[=]"), (0.0, 1.6, "[+]"), (30.0, 31.4, "[=]"), (0.05, 1.7, "[+]")):
        res = C.compare_scorecards(
            _sc("funnel", "stage_one_yield_pct", curr_v, "curr"),
            _sc("funnel", "stage_one_yield_pct", base_v, "base"),
        )
        assert _item(res, "stage_one_yield_pct")["verdict"] == want, (base_v, curr_v)


def test_non_pp_band_scales_with_larger_side() -> None:
    """非 pp 栏：10% 相对带按**较大一侧**取尺度，两侧判定一致。"""
    # 0.5 -> 0.55：|Δ|/max = 0.0909 < 0.10 ⇒ 带内（两个值都在率的值域内，§70.236）
    res = C.compare_scorecards(
        _sc("cognition", "dup_dead_end_rate", 0.55, "curr"),
        _sc("cognition", "dup_dead_end_rate", 0.5, "base"),
    )
    assert _item(res, "dup_dead_end_rate")["verdict"] == "[=]"
    # 0 -> 0.05：|Δ|/max = 1.0 > 0.10 ⇒ 出带（对称性的必然代价，写进文档）
    res2 = C.compare_scorecards(
        _sc("cognition", "dup_dead_end_rate", 0.05, "curr"),
        _sc("cognition", "dup_dead_end_rate", 0.0, "base"),
    )
    assert _item(res2, "dup_dead_end_rate")["verdict"] == "[-]"


# ── 4. 缺值仍是缺值（三态不许被这次改动搅浑） ──────────────────────────


@pytest.mark.parametrize(
    "base_v, curr_v, listed, has_delta",
    [(None, 0.3, True, False), (0.3, None, True, False), (None, None, False, False)],
)
def test_missing_values_never_become_zero(base_v, curr_v, listed, has_delta) -> None:
    """单侧缺值 ⇒ 照旧列在表里但没有 Δ、不参与计数；两侧都缺 ⇒ 整行不出现。

    关键约束（缺陷 MN 的邻域）：缺值不许被这次改动顺手变成 0.0 参与对比
    —— 那会凭空造一个「从 0 涨到 0.3」的假改善。
    """
    res = C.compare_scorecards(
        _sc("cognition", "dup_dead_end_rate", curr_v, "curr"),
        _sc("cognition", "dup_dead_end_rate", base_v, "base"),
    )
    keys = [it["key"] for it in res["deterministic_metrics"] + res["reference_metrics"]]
    assert ("dup_dead_end_rate" in keys) is listed
    if listed:
        it = _item(res, "dup_dead_end_rate")
        assert (it["delta"] is not None) is has_delta
        # 单侧缺读数 ⇒ `-`（不是 `[=]`）。§70.229（缺陷 MS）改掉旧默认：母体闸门让
        # 「一次评估都没发生」的一侧从 `0.0` 变成 `None`，沿用 `[=]` 会印成片的「无变化」。
        assert it["verdict"] == "-"
    assert res["improved_count"] == 0 and res["regressed_count"] == 0


# ── 5. 报告层：Δ 与判定同源，不许一个说变一个说没变 ────────────────────


def test_report_line_never_shows_delta_with_equal_verdict() -> None:
    """带外变化会印出非零 Δ，判定绝不能同时是 `[=]`（旧实现在零基线上正是这样自相矛盾）。"""
    base = _sc("cognition", "dup_dead_end_rate", 0.0, "base")
    curr = _sc("cognition", "dup_dead_end_rate", 0.6, "curr")
    diff = C.compare_scorecards(curr, base)
    text = C.format_one_page_report(curr, base, diff)
    row = [ln for ln in text.splitlines() if "撞已知死路率" in ln]
    assert row, text
    assert "+0.6" in row[0] and "[-]" in row[0], row[0]
