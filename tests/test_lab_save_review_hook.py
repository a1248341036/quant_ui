"""因子实验室保存评审钩子的证据三态（缺陷 NL，docs §70.251）。

修前 ``_lab_save_review_hook`` 用 ``metrics.get(k) or ... or 0`` 读证据，于是：

* ``NaN`` 是**真值**（``bool(nan) is True``）⇒ ``abs(nan) < 0.015`` 恒为 ``False``
  ⇒ 「IC 算不出来」被读成「IC 达标」⇒ 一份没测过的因子拿到 ``approve`` 并写进
  ``review_status="approved"``；
* 键缺失 ⇒ 回落 ``0`` ⇒ 落进「不通过」那侧，并在人话里印出一个具体假数字
  ``|IC|=0.0000 < 0.015``。

两个方向都属于纪律 243（「没测过」不是「零」也不是「最低档」）。本文件锁定三态：
可判 / 不可判（NaN·inf·非数值）/ 键缺失，且**任一项没测出来时不许 approve**。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from backend.alphaagent_service import (
    _LAB_DISPLAY,
    _LAB_REVIEW_RULE,
    _lab_metric,
    _lab_save_review_hook,
    _lab_thresholds,
)

NAN = float("nan")
INF = float("inf")

TH = _lab_thresholds()
GOOD = {"ic": 0.0500, "icir": 0.600, "coverage": 0.950}
GOOD_SIM = {"max_abs_corr": 0.200}


def _verdict(metrics, similarity=GOOD_SIM):
    return _lab_save_review_hook(metrics, similarity)


# ── _lab_metric：三态读取 ────────────────────────────────────────────────


def test_metric_reads_value_and_key():
    assert _lab_metric({"ic": 0.05}, "ic", "train_ic") == (0.05, "ic", None)


def test_metric_true_zero_is_a_value_not_missing():
    assert _lab_metric({"ic": 0.0}, "ic") == (0.0, "ic", None)


def test_metric_falls_through_to_second_key():
    assert _lab_metric({"train_ic": 0.03}, "ic", "train_ic") == (0.03, "train_ic", None)


def test_metric_true_zero_does_not_fall_through():
    """``0.0 or train_ic`` 会越过真零去读另一个键——修前就是这条路。"""
    assert _lab_metric({"ic": 0.0, "train_ic": 0.9}, "ic", "train_ic") == (0.0, "ic", None)


@pytest.mark.parametrize("bad", [NAN, INF, -INF, "abc", None, True, [1.0]])
def test_metric_non_finite_is_unmeasurable(bad):
    value, key, reason = _lab_metric({"ic": bad}, "ic")
    assert value is None and key == "ic" and reason == "non_finite"


def test_metric_missing_key_is_missing():
    assert _lab_metric({}, "ic", "train_ic") == (None, None, "missing")
    assert _lab_metric(None, "ic") == (None, None, "missing")


# ── 修前的两个病根 ───────────────────────────────────────────────────────


def test_nan_metrics_never_approve():
    """修前：``abs(nan) < x`` 恒 False ⇒ approve「因子达到候选池门槛」。"""
    review = _verdict({"ic": NAN, "icir": NAN, "coverage": NAN})
    assert review["verdict"] == "pending_review"
    assert "达到候选池门槛" not in review["conclusion"]
    assert set(review["evidence_missing"]) == {"ic", "icir", "coverage"}


def test_missing_metrics_never_approve_and_never_claim_zero():
    review = _verdict({"coverage": 0.95})
    assert review["verdict"] == "pending_review"
    blob = review["conclusion"] + " ".join(review["issues"])
    assert "0.0000" not in blob  # 修前这里印的是 `|IC|=0.0000 < 0.015`
    assert "未被测出" in review["conclusion"] or "未测出" in review["conclusion"]


def test_true_zeros_still_fail_every_check():
    """真零是读数，必须照常判不通过（不能靠「保守」把它也算成没测到）。"""
    review = _verdict({"ic": 0.0, "icir": 0.0, "coverage": 0.0}, {"max_abs_corr": 0.9})
    assert review["verdict"] == "reject"
    assert review["evidence_missing"] == []
    assert len(review["issues"]) == 4


# ── 判定分支 ────────────────────────────────────────────────────────────


def test_all_evidence_passes_is_approve():
    review = _verdict(GOOD)
    assert review["verdict"] == "approve"
    assert review["issues"] == []
    assert set(review["evidence_used"]) == {"ic", "icir", "coverage", "max_cs_corr"}


def test_single_failing_evidence_is_revise():
    review = _verdict({**GOOD, "ic": 0.005})
    assert review["verdict"] == "revise"
    assert review["issues"] == ["|IC|=0.0050 < {}".format(TH["min_abs_ic"])]


def test_icir_label_is_not_absolute_valued():
    """修前 ICIR 那行印 ``ICIR=``，IC 那行印 ``|IC|=`` —— 两种量的显示名不许混。"""
    review = _verdict({**GOOD, "icir": 0.1})
    assert review["issues"] == ["ICIR=0.1000 < {}".format(TH["min_icir"])]


def test_two_failing_evidences_is_reject():
    review = _verdict({**GOOD, "ic": 0.001, "coverage": 0.10})
    assert review["verdict"] == "reject"
    assert len(review["issues"]) == 2


def test_failing_evidence_wins_over_missing_but_says_what_is_missing():
    review = _verdict({"ic": 0.001, "coverage": 0.10})
    assert review["verdict"] == "reject"
    assert review["evidence_missing"] == ["icir"]
    assert "未测量项" in review["conclusion"]
    assert "icir" in review["conclusion"]


def test_similarity_absent_is_unmeasured_not_zero():
    """修前 ``max_corr = 0`` 然后 ``if max_corr`` 恒假 ⇒ 这一项永远算「没超」。"""
    review = _verdict(GOOD, None)
    assert review["verdict"] == "pending_review"
    assert review["evidence_missing"] == ["max_cs_corr"]
    assert review["evidence"]["max_cs_corr"]["status"] == "missing"


def test_correlation_over_threshold_is_revise():
    review = _verdict(GOOD, {"max_abs_corr": TH["max_abs_corr"] + 0.05})
    assert review["verdict"] == "revise"
    assert "max_cs_corr" in review["issues"][0]


def test_absolute_value_is_intentional_for_magnitude_thresholds():
    """强负 IC 也是强因子：本门槛问量级（纪律 302 的例外），方向归入库侧管。"""
    assert _verdict({**GOOD, "ic": -0.30, "icir": -3.0})["verdict"] == "approve"


# ── 汇总不变量 ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"ic": NAN},
        {"ic": GOOD["ic"], "icir": NAN, "coverage": GOOD["coverage"]},
        {"ic": GOOD["ic"], "icir": GOOD["icir"]},
        {"coverage": GOOD["coverage"]},
    ],
)
def test_approve_requires_every_check_measured(metrics):
    assert _verdict(metrics)["verdict"] != "approve"


def test_verdict_is_one_of_three_states():
    for metrics in ({}, GOOD, {**GOOD, "ic": 0.0}):
        assert _verdict(metrics)["verdict"] in {"approve", "revise", "reject", "pending_review"}


def test_rule_and_evidence_are_persisted_with_the_verdict():
    review = _verdict({**GOOD, "ic": NAN})
    assert review["rule"] == _LAB_REVIEW_RULE
    assert review["evidence"]["rule"] == _LAB_REVIEW_RULE
    assert review["evidence"]["ic"]["status"] == "non_finite"
    assert review["evidence"]["ic"]["source_key"] == "ic"
    assert review["evidence"]["coverage"]["value"] == pytest.approx(GOOD["coverage"])
    assert review["evidence"]["coverage"]["threshold"] == TH["min_coverage"]


def test_reviewer_identity_preserved():
    assert _verdict(GOOD)["reviewer"] == "lab_auto_review"


# ── 门槛必须继承唯一真源（不许在钩子里自写一份） ────────────────────────


def test_thresholds_come_from_candidate_criteria():
    """修前钩子自写 0.015/0.25/0.85/0.6，而 stage_one 读 0.020/0.28/0.85/0.50。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import CandidateCriteria

    c = CandidateCriteria()
    assert TH["min_abs_ic"] == pytest.approx(float(c.min_abs_ic))
    assert TH["min_icir"] == pytest.approx(float(c.min_icir))
    assert TH["min_coverage"] == pytest.approx(float(c.min_coverage))
    assert TH["max_abs_corr"] == pytest.approx(float(c.max_abs_corr))


def test_pre_fix_hardcoded_thresholds_are_gone():
    src = Path(__file__).resolve().parents[1] / "backend" / "alphaagent_service.py"
    text = src.read_text(encoding="utf-8")
    start = text.index("_LAB_REVIEW_RULE = ")
    end = text.index("def _lab_save_review_hook(", start)
    block = text[start:end]
    assert "_LAB_MIN_ABS_IC" not in block
    assert "CandidateCriteria" in block
    # 修前那四个字面量一个都不许回到这个块里
    hardcoded = [
        line for line in block.splitlines() if line.strip().startswith("#") is False
    ]
    joined = "\n".join(hardcoded)
    for legacy in ("= 0.015", "= 0.25", "= 0.6", "= 0.85"):
        assert legacy not in joined


def test_approve_needs_the_stricter_stage_one_bar():
    """旧口径下 0.018/0.26 会 approve，stage_one（0.020/0.28）判不合格 —— 同一条因子两种结论。"""
    borderline = {"ic": 0.018, "icir": 0.26, "coverage": 0.95}
    assert _verdict(borderline)["verdict"] == "reject"


# ── 源码结构锁：不许再出现 or 0 回落 ─────────────────────────────────────


def test_no_falsy_fallback_in_source():
    src = Path(__file__).resolve().parents[1] / "backend" / "alphaagent_service.py"
    text = src.read_text(encoding="utf-8")
    start = text.index("_LAB_REVIEW_RULE = ")
    end = text.index("def save_factor(", start)
    block = text[start:end]
    # 只看代码行：注释/文档串里提到 `or 0` 是为了解释这条纪律，不算实现
    bad = [
        line
        for line in block.splitlines()
        if "or 0" in line and ("get(" in line or "similarity" in line or "metrics" in line)
    ]
    assert bad == []
    assert "float(metrics.get" not in block
    assert "math.isfinite" in block
    assert "_LAB_REVIEW_RULE" in block
