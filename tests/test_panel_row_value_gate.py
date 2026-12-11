"""缺陷 MY / §70.235：逐 run 行的指标块是母体闸门的**第四个读侧出口**。

`_extract_metric`（对比表 / 趋势表 / 单 run 报告）与 `_v4_series`（面板聚合）早就走
`run_eval_mother` 的母体闸门，但 `backend/routers/alphaagent.py::metrics_overview` 把
scorecard 的七个 v4 块**原样引用**塞进 `runs[]`，而前端 `MetricsPanel.vue` 的每张卡片、
每个迷你走势图逐 run 读的就是这些块 ⇒ 写侧 §70.226 修好之后，存量 84 份空母体 run 的
假零/假一与 2 格破界率（`advisory_follow_rate` = `-14.4444` / `-0.0748`）仍在面板上。
实测 284 行 × 24 张卡片：**673 格**（空母体 671 / 越界 2）本该印 `-`。
"""
from __future__ import annotations

from pathlib import Path

from alphaagent.factor.mining.bench.compare import (
    EVAL_SCOPED_METRICS,
    GATE_MOTHER_EMPTY,
    GATE_OUT_OF_DOMAIN,
    RATE_DOMAIN_METRICS,
    _extract_metric,
    gate_metric_blocks,
    run_eval_mother,
)

REPO = Path(__file__).resolve().parents[1]


def _sc(**blocks):
    """造一份 scorecard 形状的 dict：`_sc(headline={...}, funnel={...})`。"""
    return dict(blocks)


def _blocks(**by_block):
    """造 `metrics_overview` 里 `m["v4"]` 的形状（块名 → 键值）。"""
    return {name: dict(vals) for name, vals in by_block.items()}


# ─────────────────────────────────────────────────────────────
# 一、母体为空 ⇒ 评估派生栏一律剔掉
# ─────────────────────────────────────────────────────────────
def test_empty_mother_nulled_via_declared_key():
    """`exploration.eval_attempts_n == 0` ⇒ 六个评估派生栏全部变 `None`。"""
    sc = _sc(exploration={"eval_attempts_n": 0, "facet_coverage": 0.0},
             headline={"effective_novelty_rate": 0.0},
             process={"prediction_coverage": 0.0})
    blocks = _blocks(exploration={"facet_coverage": 0.0},
                     headline={"effective_novelty_rate": 0.0},
                     process={"prediction_coverage": 0.0})
    reasons = gate_metric_blocks(sc, blocks)
    assert blocks["exploration"]["facet_coverage"] is None
    assert blocks["headline"]["effective_novelty_rate"] is None
    assert blocks["process"]["prediction_coverage"] is None
    assert reasons == {
        "facet_coverage": GATE_MOTHER_EMPTY,
        "effective_novelty_rate": GATE_MOTHER_EMPTY,
        "prediction_coverage": GATE_MOTHER_EMPTY,
    }


def test_empty_mother_nulled_via_funnel_fingerprint():
    """历史 84 份的指纹 `funnel.unique_train_evaluated == 1` 也判空母体（存量假零就在这里）。"""
    sc = _sc(funnel={"unique_train_evaluated": 1},
             exploration={"family_coverage": 0.0, "operator_entropy": 0.0})
    assert run_eval_mother(sc) == (0, "funnel_fingerprint")
    blocks = _blocks(exploration={"family_coverage": 0.0, "operator_entropy": 0.0})
    gate_metric_blocks(sc, blocks)
    assert blocks["exploration"] == {"family_coverage": None, "operator_entropy": None}


def test_non_eval_scoped_keys_survive_empty_mother():
    """闸门只删评估派生栏：同一份空母体 scorecard 的 `wall_minutes` / 计数不许跟着没。"""
    sc = _sc(funnel={"unique_train_evaluated": 1})
    blocks = _blocks(cost={"wall_minutes": 0.0}, funnellike={"n_eval": 0})
    reasons = gate_metric_blocks(sc, blocks)
    assert blocks["cost"]["wall_minutes"] == 0.0
    assert reasons == {}


# ─────────────────────────────────────────────────────────────
# 二、「母体未知」不是「母体为空」（纪律 240）
# ─────────────────────────────────────────────────────────────
def test_unknown_mother_keeps_readings():
    """没有任何母体证据 ⇒ `run_eval_mother` 返回 `None` ⇒ 读数照给（不许把「不知道」当「零」）。"""
    sc = _sc(headline={"effective_novelty_rate": 0.0})
    assert run_eval_mother(sc) == (None, "absent")
    blocks = _blocks(headline={"effective_novelty_rate": 0.0})
    reasons = gate_metric_blocks(sc, blocks)
    assert blocks["headline"]["effective_novelty_rate"] == 0.0
    assert reasons == {}


def test_nonzero_mother_keeps_real_zero():
    """母体非空时，`0.0` 是**真读数**（一次评估都没新颖）。"""
    sc = _sc(exploration={"eval_attempts_n": 7},
             headline={"effective_novelty_rate": 0.0})
    blocks = _blocks(headline={"effective_novelty_rate": 0.0})
    assert gate_metric_blocks(sc, blocks) == {}
    assert blocks["headline"]["effective_novelty_rate"] == 0.0


# ─────────────────────────────────────────────────────────────
# 三、值域越界的「率」是可证伪的坏值（纪律 252）
# ─────────────────────────────────────────────────────────────
def test_out_of_domain_rates_are_nulled():
    """真语料的两格：`advisory_follow_rate` = −14.4444 / −0.0748、`post_contradiction…` = 1.3252。"""
    sc = _sc(process={"prediction_eval_n": 5})
    blocks = _blocks(process={"advisory_follow_rate": -14.4444},
                     integrity={"post_contradiction_violation_rate": 1.3252})
    reasons = gate_metric_blocks(sc, blocks)
    assert blocks["process"]["advisory_follow_rate"] is None
    assert blocks["integrity"]["post_contradiction_violation_rate"] is None
    assert reasons["advisory_follow_rate"] == GATE_OUT_OF_DOMAIN
    assert reasons["post_contradiction_violation_rate"] == GATE_OUT_OF_DOMAIN


def test_in_domain_rates_and_boundaries_kept():
    """`0.0` / `1.0` 在值域内 ⇒ 保留（边界值本身不是坏值）。"""
    sc = _sc(process={"prediction_eval_n": 5})
    blocks = _blocks(process={"prediction_coverage": 0.0, "advisory_follow_rate": 1.0,
                              "dup_dead_end_rate": 0.42})
    assert gate_metric_blocks(sc, blocks) == {}
    assert blocks["process"]["prediction_coverage"] == 0.0
    assert blocks["process"]["advisory_follow_rate"] == 1.0


def test_keys_whose_domain_is_not_unit_interval_are_untouched():
    """`min_gap`（差距率可 >1）、`tool_time_ratio`（并行工具调用可 >1）、两个百分点栏都不在域集里。"""
    assert "min_gap" not in RATE_DOMAIN_METRICS
    assert "tool_time_ratio" not in RATE_DOMAIN_METRICS
    assert "stage_one_yield_pct" not in RATE_DOMAIN_METRICS
    assert "gate_survival_pct" not in RATE_DOMAIN_METRICS
    sc = _sc(process={"prediction_eval_n": 5})
    blocks = _blocks(process={"near_miss_progress": {"min_gap": 1.75}},
                     cost={"tool_time_ratio": 2.542},
                     funnellike={"stage_one_yield_pct": 100.0})
    assert gate_metric_blocks(sc, blocks) == {}
    assert blocks["process"]["near_miss_progress"]["min_gap"] == 1.75
    assert blocks["cost"]["tool_time_ratio"] == 2.542


def test_non_numeric_values_are_not_touched_by_domain_gate():
    """`bool` / 字符串不是数值，`True` 不许被当成 `1`、也不许被当成越界。"""
    sc = _sc(process={"prediction_eval_n": 5})
    blocks = _blocks(process={"advisory_follow_rate": True, "prediction_coverage": "0.7"})
    assert gate_metric_blocks(sc, blocks) == {}
    assert blocks["process"]["advisory_follow_rate"] is True
    assert blocks["process"]["prediction_coverage"] == "0.7"


# ─────────────────────────────────────────────────────────────
# 四、绝不改 scorecard（调用方传进来的是浅拷贝）
# ─────────────────────────────────────────────────────────────
def test_gate_mutates_only_passed_blocks():
    sc = _sc(funnel={"unique_train_evaluated": 1},
             headline={"effective_novelty_rate": 0.0})
    snapshot = repr(sc)
    blocks = _blocks(headline={"effective_novelty_rate": 0.0})
    gate_metric_blocks(sc, blocks)
    assert repr(sc) == snapshot, "闸门不许改 scorecard 本身"
    assert blocks["headline"]["effective_novelty_rate"] is None


# ─────────────────────────────────────────────────────────────
# 五、两个读侧出口必须恒等（纪律 269）
# ─────────────────────────────────────────────────────────────
def test_row_gate_agrees_with_extract_metric_on_empty_mother():
    """空母体上：闸门剔掉的评估派生栏，`_extract_metric` 也必须读不到（同一个判据两个出口）。"""
    sc = _sc(funnel={"unique_train_evaluated": 1})
    for key in EVAL_SCOPED_METRICS:
        sc.setdefault("process", {})[key] = 1.0
        assert _extract_metric(sc, key) is None, key
        blocks = _blocks(process={key: 1.0})
        gate_metric_blocks(sc, blocks)
        assert blocks["process"][key] is None, key
        del sc["process"][key]


# ─────────────────────────────────────────────────────────────
# 六、接线（源码级锁定，防回退到「原样引用 scorecard」）
# ─────────────────────────────────────────────────────────────
def test_router_consumes_the_gate_in_both_branches():
    src = (REPO / "backend" / "routers" / "alphaagent.py").read_text(encoding="utf-8")
    body = src[src.index("def metrics_overview"):src.index('summary["v4_aggregates"] = v4_agg')]
    # 两条分支（落盘 scorecard 与活算扩展指标）都要过闸门
    assert body.count("gate_metric_blocks(") == 2, body.count("gate_metric_blocks(")
    assert 'm["v4_read_gate"] = gate_metric_blocks(sc, m["v4"])' in body
    assert 'gate_metric_blocks(ext, m["v4"])' in body
    # v4 块必须是浅拷贝，不许再把 scorecard 的块对象直接挂到行上
    assert '"headline": dict(sc.get("headline") or {})' in body
    assert '"headline": sc.get("headline") or {}' not in body
