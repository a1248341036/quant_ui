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
