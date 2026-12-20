# -*- coding: utf-8 -*-
"""回归测试：harness_mine 停止静默吞错（err=null, ic=None）+ 批内去重/同骨架窗长配额。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_hm():
    path = ROOT / "scripts" / "harness_mine.py"
    spec = importlib.util.spec_from_file_location("harness_mine_test_mod", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("harness_mine_test_mod", mod)
    spec.loader.exec_module(mod)
    return mod


def test_eval_error_extracts_response_failure_dict() -> None:
    hm = _load_hm()
    assert hm._eval_error({"ok": True, "summary": {"ic": 0.03}}) is None
    err = hm._eval_error({
        "ok": False,
        "error": "MultiLineFactorEvalError: TS_RUNLENGTH_UP() 只接受 1 个参数\n详情",
    })
    assert err is not None
    assert "TS_RUNLENGTH_UP" in err
    assert "\n" not in err
    assert hm._eval_error({"ok": False}) == "eval_failed"


def test_filter_factors_dedup_exact_and_skeleton_budget() -> None:
    hm = _load_hm()
    factors = [
        {"name": "m5", "expr": "CS_ZSCORE(TS_MEAN($close, 5))"},
        {"name": "m5_dup", "expr": "  CS_ZSCORE(TS_MEAN($close, 5))  "},
        {"name": "m10", "expr": "CS_ZSCORE(TS_MEAN($close, 10))"},
        {"name": "m20", "expr": "CS_ZSCORE(TS_MEAN($close, 20))"},
        {"name": "std20", "expr": "CS_ZSCORE(TS_STD($close, 20))"},
        {"name": "bad_syntax", "expr": "pd = ADD($close, 1)\nADD(pd, 1)"},
    ]
    kept, skipped = hm._filter_factors_for_diversity(
        factors, dedup_exact=True, max_per_skeleton=2
    )
    assert [f["name"] for f in kept] == ["m5", "m10", "std20", "bad_syntax"]
    reasons = {s["name"]: s["skipped_reason"] for s in skipped}
    assert reasons["m5_dup"].startswith("duplicate_expr(of=m5)")
    assert reasons["m20"].startswith("skeleton_budget_exceeded")

    # max_per_skeleton=0 关闭配额，只做精确去重
    kept2, skipped2 = hm._filter_factors_for_diversity(
        factors, dedup_exact=True, max_per_skeleton=0
    )
    assert [f["name"] for f in kept2] == ["m5", "m10", "m20", "std20", "bad_syntax"]
    assert [s["name"] for s in skipped2] == ["m5_dup"]


# ---------------------------------------------------------------------------
# 2026-12-20 第二批：ic=None 成因分类 + 跨批骨架台账
# ---------------------------------------------------------------------------

def test_null_ic_reason_classifies_all_measured_shapes() -> None:
    """ic=None 的成因必须可读 —— 昨晚 25 个空值全部 n_days∈{0,None}。"""
    hm = _load_hm()
    # 1) n_days=0 且覆盖率 0/None → 没评估日
    assert hm._null_ic_reason({"ic": None, "n_days": 0, "coverage": 0.0}) == "no_eval_days"
    assert hm._null_ic_reason({"ic": None, "n_days": None, "coverage": None}) == "no_eval_days"
    # 2) ★ 昨晚漏掉的形状：值算得出来（cov>0）但 n_days=0
    assert (
        hm._null_ic_reason({"ic": None, "n_days": 0, "coverage": 0.9137})
        == "no_eval_days_with_value"
    )
    # 3) 有评估日但覆盖率为 0 → 常数/全空
    assert (
        hm._null_ic_reason({"ic": None, "n_days": 142, "coverage": 0.0})
        == "zero_coverage_or_constant"
    )
    # 4) 只有 1 个评估日 → 算不出 ICIR/autocorr
    assert hm._null_ic_reason({"ic": None, "n_days": 1, "coverage": 0.9}) == "single_eval_day"
    # 5) 有 ic 的因子一律不判空
    assert hm._null_ic_reason({"ic": 0.0392, "n_days": 0, "coverage": 0.9}) is None
    # 6) bool 不是覆盖率读数（纪律：True 是 int 子类，不许当 cov 用）
    assert hm._null_ic_reason({"ic": None, "n_days": 0, "coverage": True}) == "no_eval_days"
    # 7) 兜底：n_days 正常、cov 正常，仍然 None → 必须有个名字，不许静默
    assert (
        hm._null_ic_reason({"ic": None, "n_days": 30, "coverage": 0.5}) == "null_ic_unknown"
    )


def test_skeleton_ledger_accumulates_across_batches() -> None:
    """跨批台账：第一批用满配额，第二批同骨架必须被拦。"""
    hm = _load_hm()
    factors = [
        {"name": "w5", "expr": "CS_ZSCORE(TS_MEAN($close, 5))"},
        {"name": "w10", "expr": "CS_ZSCORE(TS_MEAN($close, 10))"},
        {"name": "w20", "expr": "CS_ZSCORE(TS_MEAN($close, 20))"},
    ]
    ledger: dict[str, list[str]] = {}
    kept1, skipped1 = hm._filter_factors_for_diversity(
        factors, max_per_skeleton=2, seen_skeletons=ledger
    )
    assert [f["name"] for f in kept1] == ["w5", "w10"]
    assert [s["name"] for s in skipped1] == ["w20"]
    # 台账只记「真正要评的」，被跳过的 w20 不占配额
    assert sum(len(v) for v in ledger.values()) == 2

    # 第二批：同一个骨架 + 新的窗长 → 全部被拦（批1已用满2个）
    kept2, skipped2 = hm._filter_factors_for_diversity(
        factors, max_per_skeleton=2, seen_skeletons=ledger
    )
    assert kept2 == []
    assert len(skipped2) == 3
    assert all(s["skipped_reason"].startswith("skeleton_budget_exceeded") for s in skipped2)
    assert "跨批已评" in skipped2[0]["skipped_reason"]

    # 不传台账 = 旧行为（批内各自计数）
    kept3, _ = hm._filter_factors_for_diversity(factors, max_per_skeleton=2)
    assert [f["name"] for f in kept3] == ["w5", "w10"]


def test_skeleton_ledger_does_not_charge_unseen_skeleton() -> None:
    """台账里的其他骨架不占用新骨架的配额（配额是按骨架分别计的）。"""
    hm = _load_hm()
    factors = [{"name": "std5", "expr": "CS_ZSCORE(TS_STD($close, 5))"}]
    ledger = {"deadbeef": ["someone_else"], "cafebabe": ["another"]}
    kept, skipped = hm._filter_factors_for_diversity(
        factors, max_per_skeleton=2, seen_skeletons=ledger
    )
    assert [f["name"] for f in kept] == ["std5"]
    assert skipped == []


def test_precheck_registry_overlap_reports_without_blocking() -> None:
    """候选池骨架重合是信息性报告，不拦因子（拦的是配额与正交门）。"""
    hm = _load_hm()
    import json as _json
    import tempfile

    reg = {
        "existing_x": {"expr": "CS_ZSCORE(TS_MEAN($close, 7))"},
        "other_y": {"expr": "CS_RANK($amount)"},
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "registry.json"
        p.write_text(_json.dumps(reg), encoding="utf-8")
        # 不抛异常即可；同骨架的被识别、不同骨架的不报
        hm._report_registry_skeleton_overlap(
            [{"name": "mine", "expr": "CS_ZSCORE(TS_MEAN($close, 99))"}], p
        )
        # 坏 registry 也不许抛（信息性报告失败不能阻断评估）
        bad = Path(td) / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        hm._report_registry_skeleton_overlap(
            [{"name": "mine", "expr": "CS_ZSCORE(TS_MEAN($close, 5))"}], bad
        )
