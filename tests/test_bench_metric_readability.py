"""缺陷 MH / §70.218：注册了的指标必须真的读得到。

三类现场（全部来自 306 份真实 `scorecard.json` 的普查）：

1. `cognition.dup_dead_end_rate` —— 306/306 份都有值，但 `_extract_metric` 的分组白名单
   没写 `cognition` ⇒ 这个**可判定**指标（`det: True`，参与变好/变坏计数）在
   compare / trend / 报告里一格都没有。与此同时 `benchmark_agent_run.py`、
   `finalize_run.py` 却在直接 `sc["cognition"]` 读同一个值 ⇒ 「CLI 有人话读数、
   指标表里整列不存在」。
2. `tool_error_rate` —— `METRIC_SPECS` 里也是可判定栏，但 **306/306 份全空**：
   值早就在 `run_metrics.compute_run_metrics` 的 `bm["tool_error_rate"]` 里算好了，
   `extended_metrics.process_block` 从来没透传。
3. `duplicate_known_dead_end / max(1, n_eval + n_submit)` + `m.get(...) or 0.0`
   —— 一次评估都没有时印「撞死路率 0.0」（纪律 218：缺值 ≠ 实测零）。

回归要点不是「改成 0.068 能不能读到」，而是：
- 读侧不再依赖**手写块清单**（纪律 208），未来加块不会又静默整列消失；
- 写侧每个注册栏都有生产者，且母体为 0 时给 `None` 而不是 `0.0`（纪律 218/222）。
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.bench.compare import (
    METRIC_SPECS,
    RATE_DOMAIN_METRICS,
    _extract_metric,
    _group_names,
    compare_scorecards,
)
from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
from alphaagent.factor.mining.bench.trend import immediate_scorecard
from alphaagent.factor.mining.run_metrics import compute_run_metrics, generate_scorecard


# ── 读侧：任何顶层指标块里的键都要读得到 ──────────────────────────────


@pytest.mark.parametrize("key", list(METRIC_SPECS))
def test_registered_metric_readable_from_cognition_block(key):
    """`cognition` 是真实存在的顶层块，里面的键必须可读（缺陷 MH 主现场）。"""
    sc = {"run_id": "r", "cognition": {key: 0.068}}
    assert _extract_metric(sc, key) == pytest.approx(0.068)


@pytest.mark.parametrize("key", list(METRIC_SPECS))
def test_registered_metric_readable_from_unknown_future_block(key):
    """未来新增的块也必须可读——白名单按定义会漏（纪律 208）。

    值取**域内**的：率栏的越界值现在会被读侧闸门判成「读数不可用」（缺陷 MZ / §70.236），
    那属于值域纪律，与本条要锁的「块名不在白名单里也读得到」是两件事。
    """
    val = 0.5 if key in RATE_DOMAIN_METRICS else 3.5
    sc = {"run_id": "r", "some_future_block": {key: val}}
    assert _extract_metric(sc, key) == pytest.approx(val)


def test_headline_wins_over_detail_block():
    sc = {"headline": {"facet_coverage": 11.0}, "quality": {"facet_coverage": 22.0}}
    assert _extract_metric(sc, "facet_coverage") == pytest.approx(11.0)


def test_null_in_earlier_block_falls_through_to_later_block():
    sc = {"headline": {"temporal_stability": None}, "quality": {"temporal_stability": 0.62}}
    assert _extract_metric(sc, "temporal_stability") == pytest.approx(0.62)


def test_zero_is_a_reading_not_missing():
    """纪律 243：`0.0` 是实测零，必须与「没有读数」分开。"""
    sc = {"process": {"tool_error_rate": 0.0}}
    assert _extract_metric(sc, "tool_error_rate") == 0.0


@pytest.mark.parametrize("bad", [{"nested": 1.0}, "0.5", [1, 2], object()])
def test_non_numeric_value_does_not_raise(bad):
    sc = {"cognition": {"dup_dead_end_rate": bad}, "process": {"dup_dead_end_rate": 0.25}}
    # 非数值不可读 ⇒ 继续往下找；都不可读则 None，但**不许抛**
    out = _extract_metric(sc, "dup_dead_end_rate")
    assert out is None or isinstance(out, float)


def test_meta_blocks_are_not_metric_blocks():
    """身份/元数据块不参与指标查找（`time_meta` 里同名字段不许被当成指标）。"""
    sc = {"time_meta": {"dup_dead_end_rate": 0.99}, "cognition": {"dup_dead_end_rate": 0.068}}
    assert _extract_metric(sc, "dup_dead_end_rate") == pytest.approx(0.068)
    assert _extract_metric({"time_meta": {"dup_dead_end_rate": 0.99}}, "dup_dead_end_rate") is None


def test_group_names_covers_every_dict_block_but_meta():
    sc = {
        "run_id": "r", "schema_version": 4,
        "headline": {}, "funnel": {}, "summary": {}, "exploration": {}, "dynamics": {},
        "quality": {}, "cost": {}, "process": {}, "integrity": {}, "cognition": {},
        "oos_retention": {}, "time_meta": {}, "gate_failure_reasons": {},
    }
    names = _group_names(sc)
    assert "cognition" in names and "oos_retention" in names
    assert "time_meta" not in names and "gate_failure_reasons" not in names
    # 优先级块排在前面，其余按字母序
    assert names[:2] == ["funnel", "summary"]
    assert names == names[:9] + sorted(names[9:])


def test_compare_counts_cognition_metric():
    """`dup_dead_end_rate` 的 `higher_is_better=False`：变高必须计成考退步。"""
    base = {"cognition": {"dup_dead_end_rate": 0.05}, "time_meta": {}}
    curr = {"cognition": {"dup_dead_end_rate": 0.20}, "time_meta": {}}
    out = compare_scorecards(curr, base)
    items = out["deterministic_metrics"] + out["reference_metrics"]
    item = next(i for i in items if i["key"] == "dup_dead_end_rate")
    assert item["base_val"] == pytest.approx(0.05)
    assert item["curr_val"] == pytest.approx(0.20)
    assert item["verdict"] == "[-]"
    assert out["regressed_count"] >= 1


# ── 写侧：注册的栏必须有生产者，母体为 0 时给 None ────────────────────


def test_tool_error_rate_reaches_scorecard(tmp_path):
    ext = compute_extended_metrics(
        "run_mh", tmp_path,
        base_metrics={"tool_error_rate": 0.25, "n_tool_results": 40},
        events=[],
    )
    assert ext["process"]["tool_error_rate"] == pytest.approx(0.25)
    assert ext["process"]["tool_error_result_n"] == 40
    assert _extract_metric(ext, "tool_error_rate") == pytest.approx(0.25)


def test_tool_error_rate_is_none_when_no_tool_results(tmp_path):
    ext = compute_extended_metrics("run_mh2", tmp_path, base_metrics={"n_tool_results": 0}, events=[])
    assert ext["process"]["tool_error_rate"] is None       # 不是 0.0
    assert _extract_metric(ext, "tool_error_rate") is None


def test_dup_dead_end_rate_none_when_no_attempts(tmp_path):
    m = compute_run_metrics("run_mh3", tmp_path)
    assert m["n_eval"] == 0 and m["n_submit"] == 0
    assert m["dup_dead_end_rate"] is None                  # 修前是 0.0


def test_cognition_keeps_none_instead_of_zero(tmp_path):
    sc = generate_scorecard("run_mh4", tmp_path, summary_dict={})
    assert sc["cognition"]["dup_dead_end_rate"] is None    # 修前被 `or 0.0` 兜成 0.0
    assert _extract_metric(sc, "dup_dead_end_rate") is None


def test_immediate_scorecard_keeps_all_blocks():
    """trend 的即时计算路径也不许手列块清单（同一处白名单的第二份）。"""
    ext = {"time_meta": {"created_at": "x"}, "headline": {}, "cognition": {"dup_dead_end_rate": 0.07}}
    sc = immediate_scorecard("run_mh5", {"n_eval": 3}, ext)
    assert sc["run_id"] == "run_mh5" and sc["summary"] == {"n_eval": 3}
    assert sc["cognition"]["dup_dead_end_rate"] == pytest.approx(0.07)
    assert _extract_metric(sc, "dup_dead_end_rate") == pytest.approx(0.07)
