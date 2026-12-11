"""缺陷 MZ / §70.236：率域闸门只在面板一个出口，CLI 把破界率印成人话读数。

被锁死的事
----------
读同一批指标有四个出口：逐 run 指标块（面板走 `gate_metric_blocks`）与对比表 / 趋势表 /
单 run 报告（都走 `_extract_metric`）。修前**母体闸门只在 `_extract_metric`、率域闸门只在
面板** ⇒ 同一个 `advisory_follow_rate = -14.4444`：面板印 `-`，`bench score` 印
`死路提示遵循率: -14.44`（真实语料 `bc0090d8255b`、`1bcda380c469`）。

本文件锁四件事：
1. `metric_gate_reason` 是**唯一判据**，两条轴（母体为空 / 率越界）都对；
2. 两个出口对同一格**恒等**（不是源码级防腐，是逐格对撞）；
3. 刻意不纳入的键（`min_gap` / `tool_time_ratio` / 百分点档）在两个出口都保持原值；
4. 渲染层分得清「母体为空」「读数越界」「没测到」三种字形（纪律 218/271）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaagent.factor.mining.bench.compare import (
    EVAL_SCOPED_METRICS,
    GATE_MOTHER_EMPTY,
    GATE_OUT_OF_DOMAIN,
    RATE_DOMAIN_METRICS,
    _extract_metric,
    _lookup_metric,
    format_one_page_report,
    gate_metric_blocks,
    metric_gate_reason,
    metric_gate_reason_for,
)

REPO = Path(__file__).resolve().parents[1]

# 真实语料里的三个破界值 + 两端的合法值。
BROKEN = (-14.4444, -0.0748, 1.3252, 1.0001, -1e-6)
VALID = (0.0, 0.5, 1.0)


def _sc(value, *, key="advisory_follow_rate", block="process", mother=40, ute=None):
    """一份最小 scorecard：`mother` 走 `declared` 轴（`exploration.eval_attempts_n`）。"""
    sc = {
        "schema_version": 4,
        "run_id": f"synthetic_{key}",
        "time_meta": {"created_at": "2026-12-11T00:00:00Z"},
        "exploration": {"eval_attempts_n": mother},
        block: {key: value},
    }
    if ute is not None:
        sc["funnel"] = {"unique_train_evaluated": ute}
    return sc


def _other_blocks(sc):
    """把除 `time_meta` 之外的字典块浅拷贝出来（面板出口就是这么准备的）。"""
    return {
        name: dict(blk)
        for name, blk in sc.items()
        if isinstance(blk, dict) and name != "time_meta"
    }


# ── 1. 判据本体 ────────────────────────────────────────────────────────────


def test_predicate_mother_axis():
    assert metric_gate_reason("prediction_coverage", 0.0, 0) == GATE_MOTHER_EMPTY
    assert metric_gate_reason("prediction_coverage", 0.0, 40) is None
    # 未知母体按「不知道」放行（纪律 240）
    assert metric_gate_reason("prediction_coverage", 0.0, None) is None
    # 非评估派生键不受母体影响
    assert metric_gate_reason("advisory_follow_rate", 0.5, 0) is None


@pytest.mark.parametrize("val", BROKEN)
def test_predicate_domain_axis_rejects(val):
    assert metric_gate_reason("advisory_follow_rate", val, None) == GATE_OUT_OF_DOMAIN


@pytest.mark.parametrize("val", VALID)
def test_predicate_domain_axis_accepts(val):
    assert metric_gate_reason("advisory_follow_rate", val, None) is None


def test_predicate_ignores_non_numeric_and_bool():
    assert metric_gate_reason("advisory_follow_rate", True, None) is None
    assert metric_gate_reason("advisory_follow_rate", "n/a", None) is None
    assert metric_gate_reason("advisory_follow_rate", None, None) is None


def test_predicate_does_not_touch_excluded_keys():
    # 差距率可以 >1、并行工具耗时比可以 >1、百分点档是 0~100
    assert metric_gate_reason("min_gap", 1.75, None) is None
    assert metric_gate_reason("tool_time_ratio", 2.542, None) is None
    assert metric_gate_reason("stage_one_yield_pct", 100.0, 0) is None
    assert metric_gate_reason("gate_survival_pct", 88.9, 0) is None


def test_domain_set_only_holds_declared_keys():
    """集合本身是显式声明（纪律 274）：不许从观测范围反推，也不许空。"""
    assert RATE_DOMAIN_METRICS
    assert "min_gap" not in RATE_DOMAIN_METRICS
    assert "tool_time_ratio" not in RATE_DOMAIN_METRICS
    assert "stage_one_yield_pct" not in RATE_DOMAIN_METRICS


# ── 2. 两个出口恒等 ────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", sorted(RATE_DOMAIN_METRICS))
@pytest.mark.parametrize("val", BROKEN + VALID)
def test_both_exits_agree_on_every_rate_key(key, val):
    sc = _sc(val, key=key, mother=40)
    via_extract = _extract_metric(sc, key)
    blocks = _other_blocks(sc)
    reasons = gate_metric_blocks(sc, blocks)
    via_panel = blocks["process"].get(key)
    assert (via_extract is None) == (via_panel is None), f"{key}={val!r} 两个出口不一致"
    if via_extract is None:
        assert reasons.get(key) == GATE_OUT_OF_DOMAIN
    else:
        assert via_extract == pytest.approx(val)


@pytest.mark.parametrize("key", sorted(EVAL_SCOPED_METRICS))
@pytest.mark.parametrize("mother", [0, None, 40])
def test_both_exits_agree_on_every_mother_scoped_key(key, mother):
    sc = _sc(0.0, key=key, mother=mother)
    via_extract = _extract_metric(sc, key)
    blocks = _other_blocks(sc)
    reasons = gate_metric_blocks(sc, blocks)
    via_panel = blocks["process"].get(key)
    assert (via_extract is None) == (via_panel is None)
    assert (reasons.get(key) == GATE_MOTHER_EMPTY) == (mother == 0)


def test_funnel_fingerprint_path_agrees_across_exits():
    sc = _sc(0.0, key="prediction_coverage", mother=None, ute=1)
    assert _extract_metric(sc, "prediction_coverage") is None
    blocks = _other_blocks(sc)
    gate_metric_blocks(sc, blocks)
    assert blocks["process"]["prediction_coverage"] is None


def test_lookup_metric_stays_pure():
    """取证入口保持纯取值：闸门的唯一实现是 `metric_gate_reason`，不是取值函数。"""
    sc = _sc(-14.4444)
    assert _lookup_metric(sc, "advisory_follow_rate") == pytest.approx(-14.4444)
    assert _extract_metric(sc, "advisory_follow_rate") is None


# ── 3. 渲染层三种字形 ──────────────────────────────────────────────────────


def _report_line(sc, needle):
    text = format_one_page_report(sc, None)
    hits = [ln for ln in text.splitlines() if needle in ln]
    assert hits, f"报告里找不到含 {needle} 的行"
    return hits[0]


def test_report_glyph_out_of_domain():
    line = _report_line(_sc(-14.4444), "死路提示遵循率")
    assert "读数越界" in line
    assert "-14.44" not in line


def test_report_glyph_mother_empty():
    line = _report_line(_sc(0.0, key="prediction_coverage", mother=0), "预测对账覆盖率")
    assert "母体为空" in line


def test_report_glyph_plain_missing():
    sc = _sc(0.5)
    line = _report_line(sc, "预测对账覆盖率")
    assert "N/A（未测）" in line


def test_report_keeps_keys_whose_domain_is_not_the_unit_interval():
    # `facet_coverage` 是计数（实测最高 59），不许被当越界
    line = _report_line(_sc(59, key="facet_coverage"), "数据面覆盖数")
    assert "59" in line
    # 百分点档同理（0~100）
    line = _report_line(_sc(88.9, key="stage_one_yield_pct"), "海选过线率")
    assert "88.9" in line


def test_gate_reason_for_is_none_when_no_value():
    assert metric_gate_reason_for(_sc(0.5), "ablation_coverage") is None
    assert metric_gate_reason_for(_sc(-14.4444), "advisory_follow_rate") == GATE_OUT_OF_DOMAIN


# ── 4. 源码级防腐：判据不许被复制回任一个出口 ─────────────────────────────


def _func_body(src: str, name: str) -> str:
    start = src.index(f"def {name}(")
    end = src.index("\ndef ", start + 1)
    return src[start:end]


def test_single_implementation_wiring():
    src = (REPO / "alphaagent" / "factor" / "mining" / "bench" / "compare.py").read_text(
        encoding="utf-8"
    )
    extract = _func_body(src, "_extract_metric")
    panel = _func_body(src, "gate_metric_blocks")
    predicate = _func_body(src, "metric_gate_reason")
    assert "metric_gate_reason(" in extract
    assert "metric_gate_reason(" in panel
    # 旧入口不许在取值函数里再判一次母体（否则又是两份判据）
    assert "_mother_blocks(" not in extract
    # 判据本体不许自己再长出第二个实现：只有它持有两条轴的字面量
    assert "GATE_MOTHER_EMPTY" in predicate and "GATE_OUT_OF_DOMAIN" in predicate
    assert "GATE_OUT_OF_DOMAIN" not in extract
    assert "GATE_MOTHER_EMPTY" not in panel
