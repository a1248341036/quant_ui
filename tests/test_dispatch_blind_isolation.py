"""缺陷 E 回归：盲测段数值不得随 submit 工具返回值进入 LLM 上下文。

盲测段（2026-01-01 起）是唯一诚实样本外。实测 81 个 run / 276 次把
`test_holdout` 里的盲测 ic/icir/ic_retention 回传给了 LLM，单 run 最多 23 次，
39 个 run 泄漏 >=3 次，足以构成"试探-观察-调整"闭环。
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.tools._dispatch import withhold_blind_detail


def _payload(**over) -> dict:
    base = {
        "ok": False,
        "stored": False,
        "factor_name": "demo",
        "test_holdout": {
            "ic": 0.0181,
            "icir": 0.2459,
            "rank_ic": 0.0211,
            "ic_retention": 0.7572,
            "sign_consistent": True,
        },
        "delivery_check": {"blind_test": {"passed": True, "fail_reasons": []}},
    }
    base.update(over)
    return base


def test_blind_numbers_are_withheld():
    out = withhold_blind_detail(_payload())

    assert "test_holdout" not in out
    assert out["blind_test"] == {
        "passed": True,
        "detail": "numeric_detail_withheld",
    }
    # 数值一个都不许漏出来
    flat = repr(out)
    for leaked in ("0.0181", "0.2459", "0.0211", "0.7572"):
        assert leaked not in flat


def test_original_dict_is_mutated_in_place():
    p = _payload()
    out = withhold_blind_detail(p)
    assert out is p


def test_no_holdout_key_is_untouched():
    p = {"ok": True, "stored": True}
    assert withhold_blind_detail(p) == {"ok": True, "stored": True}


def test_empty_holdout_does_not_fabricate_blind_flag():
    """空 dict 说明未执行盲测，不能凭空造一个 blind_test 结论。

    空 test_holdout 会被摘掉（无信息量；"未执行"已由 blind_test_skipped 表达），
    但绝不能因此生出一条 blind_test 判定。
    """
    p = _payload()
    p["test_holdout"] = {}
    out = withhold_blind_detail(p)
    assert "blind_test" not in out
    assert "test_holdout" not in out


def test_missing_delivery_check_defaults_to_not_passed():
    p = _payload()
    p.pop("delivery_check")
    out = withhold_blind_detail(p)
    assert out["blind_test"]["passed"] is False


def test_non_dict_input_passes_through():
    assert withhold_blind_detail(None) is None
    assert withhold_blind_detail("x") == "x"


@pytest.mark.parametrize("failed", [True, False])
def test_passed_flag_follows_delivery_check(failed):
    p = _payload()
    p["delivery_check"] = {"blind_test": {"passed": not failed}}
    out = withhold_blind_detail(p)
    assert out["blind_test"]["passed"] is (not failed)
