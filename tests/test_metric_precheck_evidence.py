# 回归：审查规则层的「统计预检」必须按证据表态（缺陷 MG，§70.217）
#
# 修前 `_metric_precheck` 用 `float(x.get(k) or 0)` 读证据：这条评估**没算出**某个量，
# 与「该量恰好等于 0」在下面每个比较里完全等价 ⇒ 一次 val 评估最多凭空伪造 5 条
# 「未达标 / 方向不一致」理由与一个 revise；同一个缺值在「保留比」处还取**相反**默认
# （分母 1e-12 ⇒ 恒通过）。规则层另外硬写 `novelty="medium"`，那个被造出来的值随后
# 又被 `review()` 拿去和 `minimum_novelty` 比较。
from collections import defaultdict
import re

import pytest

from alphaagent.factor.mining.factor_reviewer import FactorReviewer

GOOD_TRAIN = {"ic": 0.041, "icir": 0.62, "factor_coverage": 0.97}
GOOD_VAL = {"ic": 0.033}


class _Cfg:
    def __init__(self, research_spec: dict | None = None) -> None:
        self.research_spec = research_spec if research_spec is not None else {}


def _mk(research_spec: dict | None = None) -> FactorReviewer:
    r = FactorReviewer.__new__(FactorReviewer)
    r.config = _Cfg(research_spec)
    r.evaluations = defaultdict(lambda: defaultdict(list))
    r.eval_expr_head = {}
    r.reviews = {}
    r.emit = lambda *a, **k: None
    return r


def _feed(r: FactorReviewer, train: dict | None, val: dict | None) -> str:
    """塞一对 train/val 证据，返回表达式。`None` 表示该侧根本没记录。"""
    expr = "CS_ZSCORE($close/TS_MEAN($close,20))"
    key = re.sub(r"\s+", "", expr)
    if train is not None:
        r.evaluations[key]["train"].append({"summary": train})
    if val is not None:
        r.evaluations[key]["val"].append({"summary": val})
    return expr


# ---------------------------------------------------------------- 缺值不是零

def test_missing_train_ic_produces_no_ic_or_sign_reason():
    """train 完全没有 IC：不许报「训练集 abs(IC) 未达标」，也不许报「方向不一致」。"""
    r = _mk()
    expr = _feed(r, train={}, val=dict(GOOD_VAL))
    assert r._metric_precheck(expr) is None


def test_missing_ic_on_both_sides_produces_no_reasons():
    r = _mk()
    expr = _feed(r, train={}, val={})
    assert r._metric_precheck(expr) is None


def test_missing_train_ic_does_not_crash_sign_consistency():
    """旧式 `0 * val_ic <= 0` 会把「train 缺值」读成「方向不一致」。"""
    r = _mk()
    expr = _feed(r, train={"icir": 0.62}, val={"ic": -0.033})
    out = r._metric_precheck(expr)
    assert out is None, out


def test_non_numeric_evidence_is_missing_not_zero_and_does_not_raise():
    """`"-"` / `None` / NaN 一律归「无证据」，且不能抛异常。"""
    r = _mk()
    expr = _feed(
        r,
        train={"ic": "-", "icir": None, "factor_coverage": float("nan")},
        val={"ic": "unknown"},
    )
    assert r._metric_precheck(expr) is None


# ---------------------------------------------------------------- 有证据就照判

def test_failing_values_still_produce_reasons():
    """回归面：真未达标必须照样产出理由（别把守卫做成静音）。"""
    r = _mk()
    expr = _feed(r, train={"ic": 0.001, "icir": 0.01, "factor_coverage": 0.10}, val={"ic": 0.0005})
    out = r._metric_precheck(expr)
    assert out is not None
    assert out["verdict"] == "revise"
    text = "\n".join(out["reasons"])
    assert "abs(IC)" in text                     # train IC
    assert "abs(ICIR)" in text
    assert "Coverage" in text
    assert "验证集 abs(IC)" in text
    assert "方向不一致" not in text               # 两侧同号，符号一致
    assert set(out["evidence_used"]) == {
        "train.ic", "train.icir", "train.coverage", "val.ic", "val.ic_retention", "sign_consistency",
    }


def test_sign_inconsistency_reported_when_both_sides_present():
    r = _mk()
    expr = _feed(r, train=dict(GOOD_TRAIN), val={"ic": -0.033})
    out = r._metric_precheck(expr)
    assert out is not None
    assert any("方向不一致" in s for s in out["reasons"])
    # 保留比按绝对值算，两侧都有值时应当是「已检查」而不是缺失
    assert "val.ic_retention" in out["evidence_used"]


# ---------------------------------------------------------------- 保留比两侧同一把尺

def test_retention_is_skipped_not_passed_when_train_ic_missing():
    """旧式 `abs(val)/max(abs(train), 1e-12)` 在 train 缺值时恒通过。"""
    r = _mk()
    expr = _feed(r, train={"icir": 0.62, "factor_coverage": 0.97}, val={"ic": 0.001})
    out = r._metric_precheck(expr)
    assert out is not None                     # val abs(IC) 0.001 < 0.015 仍要报
    assert "val.ic_retention" in out["evidence_missing"]
    assert not any("保留比例" in s for s in out["reasons"])


def test_retention_skipped_when_train_ic_is_effectively_zero():
    r = _mk()
    expr = _feed(r, train={"ic": 1e-12, "icir": 0.62, "factor_coverage": 0.97}, val={"ic": 0.033})
    out = r._metric_precheck(expr)
    # train abs(IC) 1e-12 < 0.020 → 报 IC 未达标；但保留比不可算，不许报「保留不足」
    assert out is not None
    assert "val.ic_retention" in out["evidence_missing"]
    assert not any("保留比例" in s for s in out["reasons"])


def test_retention_below_ratio_reported_when_computable():
    r = _mk()
    expr = _feed(r, train={"ic": 0.100, "icir": 0.62, "factor_coverage": 0.97}, val={"ic": 0.030})
    out = r._metric_precheck(expr)
    assert out is not None
    assert any("保留比例" in s for s in out["reasons"])


# ---------------------------------------------------------------- 新颖性：规则层不表态

def test_precheck_payload_has_no_fabricated_novelty():
    r = _mk()
    expr = _feed(r, train={"ic": 0.001, "icir": 0.01, "factor_coverage": 0.10}, val={"ic": 0.0005})
    out = r._metric_precheck(expr)
    assert out is not None
    assert out["novelty"] is None
    assert out["novelty_evidence"] == "rule_layer_no_novelty"
    assert out["source"] == "research_spec_metric_precheck"
    assert out["evidence_used"]


def test_novelty_gate_skips_when_model_gave_no_level():
    verdict = {"verdict": "approve", "novelty": None, "required_changes": []}
    FactorReviewer._apply_novelty_gate(verdict, {"minimum_novelty": "medium"})
    assert verdict["verdict"] == "approve"
    assert verdict["required_changes"] == []


def test_novelty_gate_skips_free_text_and_missing_key():
    for novelty in ("", "  ", "unknown", "非常高", "None"):
        verdict = {"verdict": "approve", "novelty": novelty}
        FactorReviewer._apply_novelty_gate(verdict, {"minimum_novelty": "high"})
        assert verdict["verdict"] == "approve", novelty


def test_novelty_gate_enforces_when_both_sides_declared():
    verdict = {"verdict": "approve", "novelty": "low"}
    FactorReviewer._apply_novelty_gate(verdict, {"minimum_novelty": "medium"})
    assert verdict["verdict"] == "revise"
    assert verdict["required_changes"]

    verdict = {"verdict": "approve", "novelty": "high"}
    FactorReviewer._apply_novelty_gate(verdict, {"minimum_novelty": "medium"})
    assert verdict["verdict"] == "approve"


def test_novelty_gate_default_requirement_is_medium():
    verdict = {"verdict": "approve", "novelty": "low"}
    FactorReviewer._apply_novelty_gate(verdict, {})
    assert verdict["verdict"] == "revise"


def test_rule_precheck_verdict_never_triggers_novelty_gate():
    """端到端：规则层 revise（novelty=None）再过闸也不该追加「新颖性不足」。"""
    r = _mk()
    expr = _feed(r, train={"ic": 0.001, "icir": 0.01, "factor_coverage": 0.10}, val={"ic": 0.0005})
    out = r._metric_precheck(expr)
    assert out is not None
    before = list(out["reasons"])
    FactorReviewer._apply_novelty_gate(out, {"minimum_novelty": "medium"})
    assert out["reasons"] == before
    assert not any("新颖性" in s for s in out["reasons"])


# ---------------------------------------------------------------- 摘要存放位对齐

@pytest.mark.parametrize(
    "entry",
    [
        {"summary": {}, "metrics": {"cross_sectional_core": {"ic": 0.001, "icir": 0.01, "factor_coverage": 0.1}}},
        {"metrics": {"cross_sectional_core": {"ic": 0.001, "icir": 0.01, "factor_coverage": 0.1}}},
    ],
)
def test_summary_fallback_reads_cross_sectional_core(entry):
    """实测 421 条 `evaluate_factor` 的 `summary` 为空、指标落在 `metrics.cross_sectional_core`。"""
    r = _mk()
    expr = "SUMFALLBACK"
    key = "SUMFALLBACK"
    r.evaluations[key]["train"].append(entry)
    r.evaluations[key]["val"].append({"summary": dict(GOOD_VAL)})
    out = r._metric_precheck(expr)
    assert out is not None
    assert "train.ic" in out["evidence_used"]
    assert any("abs(IC)" in s for s in out["reasons"])


def test_pre_submit_stage_is_untouched():
    r = _mk()
    expr = _feed(r, train={"ic": 0.001, "icir": 0.01, "factor_coverage": 0.10}, val={"ic": 0.0005})
    assert r._metric_precheck(expr, stage="pre_submit") is None
