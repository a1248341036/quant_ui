"""缺陷 PH / §70.298：样本外过拟合审计的状态词表与三态判决。

修前三处病（全部来自"没有状态词"）：
1. `run_summary.overfit_audit.status` 是硬编码字面量 `"partial"`（真语料 174/174 同值，
   不在任何词表里，评分卡从不读）；
2. `overfit_suspected` 是布尔量 ⇒「一条 train/val 都没配上」与「审过且干净」同形
   （真语料 68/174 个 run 是空审计，其中 59 个验证窗一次都没评过）；
3. 段里没有分母，覆盖率看不出来（`matched/unique_train_evaluated` 中位 1.23%）。

判据不变，本文件钉的是**词表、三态、出处、覆盖率**四件事。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from alphaagent.factor.mining import overfit_audit as oa


# ── 1. 数值收口真值表 ──────────────────────────────────────────────
@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 0.0),
        (0.0, 0.0),
        (0.25, 0.25),
        (-0.25, -0.25),
        ("0.5", 0.5),
        (None, None),
        (True, None),          # bool 不是读数
        (False, None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        ("nan", None),
        ("abc", None),
        ([], None),
        ({}, None),
    ],
)
def test_finite_float_truth_table(value, expected):
    assert oa.finite_float(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 0),
        (0.0, 0),
        (3, 3),
        (3.0, 3),          # 整值浮点是合法计数
        (-1, None),
        (2.5, None),       # 非整值不是计数
        (None, None),
        (True, None),
        (float("nan"), None),
        ("8", 8),
    ],
)
def test_count_of_is_integer_only(value, expected):
    assert oa.count_of(value) == expected
    if expected is not None:
        assert isinstance(oa.count_of(value), int)


# ── 2. 单行判据（与修前逐位等价，falsy 陷阱已拆） ─────────────────
TR_THR, VA_THR = 0.02, 0.015


def _row(train_ic, val_ic, tr=TR_THR, va=VA_THR):
    return oa.audit_row(
        expression_sha256="deadbeef", train_ic=train_ic, val_ic=val_ic, train_thr=tr, val_thr=va
    )


def test_strong_train_tiny_val_is_suspected():
    row = _row(0.05, 0.001)
    assert row is not None
    assert row["overfit_suspected"] is True
    assert row["ic_retention"] == 0.02
    assert row["sign_match"] is True


def test_sign_flip_is_suspected():
    row = _row(0.05, -0.03)
    assert row["overfit_suspected"] is True
    assert row["sign_match"] is False


def test_strong_both_sides_is_clean():
    row = _row(0.05, 0.04)
    assert row["overfit_suspected"] is False


def test_train_below_threshold_is_clean():
    row = _row(0.005, 0.0)
    assert row["overfit_suspected"] is False


def test_train_ic_zero_is_not_a_reading_of_suspicion():
    """修前 `bool(train_ic and ...)` 把 `0.0` 当缺失；修后 `0.0` 是「训练侧没信号」。"""
    row = _row(0.0, 0.05)
    assert row["overfit_suspected"] is False
    assert row["ic_retention"] is None   # 近零分母 → 无保留比，不是 0 也不是天文数字
    assert row["sign_match"] is True     # 0 参与时不构成符号反转


def test_val_ic_zero_counts_as_decay():
    """修前 `not val_ic` 把 `0.0` 当缺失而走进"没有衰减"分支；修后 `0.0` 就是衰减到 0。"""
    row = _row(0.05, 0.0)
    assert row["overfit_suspected"] is True
    assert row["ic_retention"] == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, True, "abc", {}])
def test_unreadable_ic_is_unmeasured_not_clean(bad):
    """修前 `isinstance(nan, float)` 过闸然后每个比较都是 `False` ⇒ 印「无嫌疑」，
    且 `round(val/tr, 6)` 会写出 `NaN`（非法 JSON）。修后整行不出，计缺测。"""
    assert _row(0.05, bad) is None
    assert _row(bad, 0.05) is None


def test_row_is_json_safe():
    row = _row(1e-9, 0.05)
    text = json.dumps(row, allow_nan=False)   # 有 NaN/inf 会抛
    assert "NaN" not in text and "Infinity" not in text
    assert row["ic_retention"] is None        # 近零分母不许出天文数字


# ── 3. 状态词表 ────────────────────────────────────────────────────
def test_statuses_are_enumerable_and_partial_is_not_one():
    assert set(oa.OVERFIT_STATUSES) == {
        "audited",
        "no_val_coverage",
        "no_train_val_overlap",
        "ic_unmeasured",
        "no_eval",
    }
    assert "partial" not in oa.OVERFIT_STATUSES


def test_resolve_status_truth_table():
    assert oa.resolve_status(n_matched=3, n_train=100, n_val=10, n_overlap=4) == "audited"
    assert oa.resolve_status(n_matched=0, n_train=100, n_val=0) == "no_val_coverage"
    assert oa.resolve_status(n_matched=0, n_train=0, n_val=0) == "no_val_coverage"
    assert oa.resolve_status(n_matched=0, n_train=0, n_val=5) == "no_eval"
    assert oa.resolve_status(n_matched=0, n_train=100, n_val=5, n_overlap=0) == "no_train_val_overlap"
    assert oa.resolve_status(n_matched=0, n_train=100, n_val=2, n_overlap=2) == "ic_unmeasured"
    # 读侧没有 overlap 读数时：两侧都有覆盖却一条也没配上 ⇒ 缺测（不许读成「无交集」）
    assert oa.resolve_status(n_matched=0, n_train=327, n_val=2) == "ic_unmeasured"


# ── 4. 三态判决 ────────────────────────────────────────────────────
def test_verdict_only_defined_when_audited():
    assert oa.resolve_verdict(status="audited", declared=True) is True
    assert oa.resolve_verdict(status="audited", declared=False) is False
    for st in ("no_val_coverage", "no_train_val_overlap", "ic_unmeasured", "no_eval"):
        assert oa.resolve_verdict(status=st, declared=False) is None
        assert oa.resolve_verdict(status=st, rows=[{"overfit_suspected": True}]) is None


def test_verdict_from_rows_when_no_declared_value():
    rows = [{"overfit_suspected": False}, {"overfit_suspected": True}]
    assert oa.resolve_verdict(status="audited", rows=rows) is True
    assert oa.resolve_verdict(status="audited", rows=[{"overfit_suspected": False}]) is False
    # 一条都不是布尔量 ⇒ 未测到，不许折成 False
    assert oa.resolve_verdict(status="audited", rows=[]) is None


# ── 5. 覆盖率 ──────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "num, den, expected",
    [
        (0, 100, 0.0),        # 审了 0 个而分母在 ⇒ 0%（合法的坏消息）
        (1, 100, 1.0),
        (2, 8, 25.0),
        (1, 0, None),         # 分母为 0 ⇒ 不可定义
        (1, None, None),
        (None, 100, None),
        (True, 100, None),
        (1, float("nan"), None),
    ],
)
def test_coverage_pct_truth_table(num, den, expected):
    assert oa.coverage_pct(num, den) == expected


# ── 6. 读侧：存量硬编码 "partial" 当场反推 ────────────────────────
def test_legacy_partial_with_empty_rows_is_not_clean():
    """真语料那 68 个 run 的形状：status="partial" + matched=[] + suspected=False。"""
    block = {"status": "partial", "overfit_suspected": False, "matched_candidates": []}
    out = oa.read_audit(block, n_train=100, n_val=0)
    assert out["status"] == "no_val_coverage"
    assert out["status_source"] == "derived_from_counts"
    assert out["overfit_suspected"] is None       # 修前这里是 False
    assert out["n_train_evaluated"] == 100        # 计数是 int，不是 100.0
    assert out["coverage_pct"] == 0.0


def test_legacy_partial_with_val_coverage_but_no_match_is_unmeasured():
    """`b2f3c460fffe` 的形状：val 评过 2 条（其中一条 IC=0.0263），训练侧 327 条，
    但表达式指纹一条也没配上 ⇒ 缺测，不是「无嫌疑」。"""
    block = {"status": "partial", "overfit_suspected": False, "matched_candidates": []}
    out = oa.read_audit(block, n_train=327, n_val=2)
    assert out["status"] == "ic_unmeasured"
    assert out["overfit_suspected"] is None


def test_legacy_partial_no_train_eval():
    block = {"status": "partial", "overfit_suspected": False, "matched_candidates": []}
    out = oa.read_audit(block, n_train=0, n_val=3)
    assert out["status"] == "no_eval"
    assert out["overfit_suspected"] is None
    assert out["coverage_pct"] is None


def test_legacy_partial_with_rows_keeps_verdict():
    block = {
        "status": "partial",
        "overfit_suspected": True,
        "matched_candidates": [{"expression_sha256": "x", "overfit_suspected": True}],
    }
    out = oa.read_audit(block, n_train=100, n_val=5)
    assert out["status"] == "audited"
    assert out["overfit_suspected"] is True
    assert out["coverage_pct"] == 1.0


def test_written_status_wins_and_is_labelled():
    block = {"status": "no_val_coverage", "matched_candidates": []}
    out = oa.read_audit(block, n_train=100, n_val=0)
    assert out["status"] == "no_val_coverage"
    assert out["status_source"] == "run_summary"

    block = {"status": "audited", "matched_candidates": [{"overfit_suspected": False}]}
    out = oa.read_audit(block, n_train=10, n_val=1)
    assert out["status"] == "audited"
    assert out["status_source"] == "run_summary"
    assert out["overfit_suspected"] is False


def test_missing_or_broken_block_is_unmeasured_not_clean():
    for block in (None, {}, "junk", {"matched_candidates": "junk"}):
        out = oa.read_audit(block, n_train=50, n_val=0)
        assert out["overfit_suspected"] is None
        assert out["status"] in oa.OVERFIT_STATUSES


def test_read_audit_key_shape_is_constant():
    out = oa.read_audit({}, n_train=None, n_val=None)
    assert set(out) == {
        "status",
        "status_source",
        "overfit_suspected",
        "n_audited",
        "n_train_evaluated",
        "n_val_evaluated",
        "coverage_pct",
        "coverage_basis",
        "verdict_criterion",
    }


# ── 7. 写侧：键形状恒定、带分母、名称不再撒谎 ─────────────────────
def _block(**kw):
    base = dict(
        rows=[],
        n_overlap=0,
        n_train=0,
        n_val=0,
        n_unmeasured=0,
        n_val_attempts=0,
        train_thr=TR_THR,
        val_thr=VA_THR,
    )
    base.update(kw)
    return oa.audit_block(**base)


def test_audit_block_key_shape_is_constant():
    assert set(_block()) == set(
        _block(
            rows=[oa.audit_row(expression_sha256="x", train_ic=0.05, val_ic=0.04,
                               train_thr=TR_THR, val_thr=VA_THR)],
            n_overlap=1, n_train=10, n_val=1, n_val_attempts=3,
        )
    )


def test_audit_block_empty_is_not_a_false_verdict():
    out = _block(n_train=100, n_val=0)
    assert out["status"] == "no_val_coverage"
    assert out["overfit_suspected"] is None
    assert out["coverage_pct"] == 0.0
    assert out["note"] == oa.NOTE_NOT_AUDITED


def test_audit_block_audited_carries_denominators():
    row = oa.audit_row(expression_sha256="x", train_ic=0.05, val_ic=0.04,
                       train_thr=TR_THR, val_thr=VA_THR)
    out = _block(rows=[row], n_overlap=2, n_train=200, n_val=5, n_unmeasured=1, n_val_attempts=4)
    assert out["status"] == "audited"
    assert out["overfit_suspected"] is False
    assert out["n_audited"] == 1
    assert out["n_train_evaluated"] == 200
    assert out["n_train_val_overlap"] == 2
    assert out["n_ic_unmeasured"] == 1
    assert out["coverage_pct"] == 0.5
    assert out["coverage_basis"] == oa.COVERAGE_BASIS
    assert out["note"] == oa.NOTE_AUDITED
    assert out["thresholds"] == {"min_train_abs_ic": TR_THR, "min_val_abs_ic": VA_THR}


def test_selection_bias_name_no_longer_lies():
    """`selection_bias_warning` 的值不变（只是 `试了几次 > 1`），但必须同时给出次数与口径。"""
    assert _block(n_val_attempts=2)["selection_bias_warning"] is True
    assert _block(n_val_attempts=1)["selection_bias_warning"] is False
    out = _block(n_val_attempts=7)
    assert out["selection_bias_n_val_attempts"] == 7
    assert out["selection_bias_basis"] == "n_val_attempts_gt_1"


def test_audit_block_is_strict_json_serialisable():
    row = oa.audit_row(expression_sha256="x", train_ic=1e-9, val_ic=0.05,
                       train_thr=TR_THR, val_thr=VA_THR)
    text = json.dumps(_block(rows=[row], n_overlap=1, n_train=3, n_val=1), allow_nan=False)
    assert math.isfinite(float(json.loads(text)["coverage_pct"]))


# ── 8. 结构锁：三处读点都走唯一实现 ───────────────────────────────
REPO = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_write_side_no_hardcoded_status_literal():
    text = _read("alphaagent/factor/mining/agent/agentscope_run.py")
    assert '"status": "partial"' not in text
    assert "overfit_audit.audit_block(" in text
    assert "overfit_audit.audit_row(" in text


def test_read_side_uses_unique_implementation():
    text = _read("alphaagent/factor/mining/run_metrics.py")
    assert '"overfit_suspected": bool(' not in text      # 修前那一行
    assert "overfit_audit.read_audit(" in text
    for key in (
        "overfit_status",
        "overfit_status_source",
        "overfit_audited",
        "overfit_coverage_pct",
        "overfit_coverage_basis",
        "overfit_verdict_criterion",
    ):
        assert f'"{key}"' in text


def test_bench_prints_third_state():
    text = _read("scripts/benchmark_agent_run.py")
    assert "未审计到" in text
    assert "fn.get('overfit_suspected') else" not in text
