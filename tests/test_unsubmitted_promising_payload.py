# -*- coding: utf-8 -*-
"""「训练过线未提交」审计清单的落盘形状（§70.293 / 缺陷 PC，2026-12-13）。

实测缺陷：`run_summary.json` 的 `unsubmitted_promising` 单条里 `expression` 取的是
``r.get("arguments_raw")``，而 ``tool_call_rows`` 上**没有这个键**（行上叫 ``expression``，
值来自解析后的 ``multi_line_expr``，见 ``agentscope_run.py`` 的落行处）。真语料 174 份
`run_summary.json`、92 个 run 的清单**共 3,876 条记录，expression 全部是 ``null``**
——清单读得出「漏了几个」，读不出「漏了谁」，而它存在的唯一理由就是回答后者。
"""
from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.agent import agentscope_run as ar

CORPUS = Path(r"D:\Quant\quant_ui\logs\factor_mining\ui")


def _row(**kw):
    base = {
        "factor_name": "f1",
        "expression": "CS_ZSCORE($close)",
        "expression_sha256": "abc123",
        "verdict": "train_passed",
        "metrics": {"ic": 0.031, "icir": 0.62},
    }
    base.update(kw)
    return base


# ── 核心回归：表达式必须来自行上真有的键 ────────────────────────────────


def test_expression_comes_from_row_expression_key():
    recs, missing = ar.unsubmitted_promising_payload([_row()])
    assert missing == 0
    assert recs[0]["expression"] == "CS_ZSCORE($close)"


def test_arguments_raw_fallback_still_works():
    """行上只有原始参数串时也能落清单（向后兼容，不再写 null）。"""
    recs, missing = ar.unsubmitted_promising_payload(
        [{"factor_name": "f2", "arguments_raw": '{"multi_line_expr": "A + B"}'}]
    )
    assert recs[0]["expression"] == '{"multi_line_expr": "A + B"}'
    assert missing == 0


def test_missing_expression_is_counted_not_silently_null():
    recs, missing = ar.unsubmitted_promising_payload(
        [_row(), {"factor_name": "noexpr"}, {"factor_name": "blank", "expression": "   "}]
    )
    assert missing == 2
    assert len(recs) == 3
    assert recs[1]["expression"] is None and recs[2]["expression"] is None


def test_payload_carries_criterion_and_ranking_keys():
    recs, _ = ar.unsubmitted_promising_payload([_row()])
    r = recs[0]
    assert r["criterion"] == ar.UNSUBMITTED_PROMISING_CRITERION == "train_screen"
    assert r["expression_sha256"] == "abc123"
    assert r["verdict"] == "train_passed"
    # rescue_unsubmitted_promising 按 |ICIR| 排序，清单必须能复算这个选择
    assert r["train_ic"] == 0.031 and r["train_icir"] == 0.62


def test_payload_handles_empty_none_and_bad_metrics():
    assert ar.unsubmitted_promising_payload([]) == ([], 0)
    assert ar.unsubmitted_promising_payload(None) == ([], 0)
    recs, _ = ar.unsubmitted_promising_payload([_row(metrics="not-a-dict")])
    assert recs[0]["train_ic"] is None and recs[0]["train_icir"] is None


# ── 数值第三态：NaN/inf/bool/不可解析 → None，0.0 如实返回 ────────────────

_TRUE_VALUES = [
    (0.0, 0.0),
    (0, 0.0),
    (-0.4, -0.4),
    (None, None),
    (float("nan"), None),
    (float("inf"), None),
    (float("-inf"), None),
    (True, None),
    (False, None),
    ("0.25", 0.25),
    ("nan", None),
    ("", None),
    ("abc", None),
    ([], None),
]


def test_finite_number_truth_table():
    for raw, expect in _TRUE_VALUES:
        got = ar._finite_number(raw)
        assert got == expect, f"{raw!r} -> {got!r}, 期望 {expect!r}"


def test_zero_ic_survives_as_zero_not_none():
    """测到的 0 是读数，不是缺测（纪律 403：缺省不许往坏侧落）。"""
    recs, _ = ar.unsubmitted_promising_payload([_row(metrics={"ic": 0.0, "icir": 0})])
    assert recs[0]["train_ic"] == 0.0 and recs[0]["train_icir"] == 0.0


# ── 源码结构锁：不许再回退到行上不存在的键 ──────────────────────────────


def _code_only(path: Path) -> str:
    """去掉整行注释，避免注释里提到坏键名就触发结构锁。"""
    return "\n".join(
        ln for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith("#")
    )


def test_summary_writer_goes_through_single_payload_builder():
    src = _code_only(Path(ar.__file__))
    assert src.count('"unsubmitted_promising": unsubmitted_promising_records') == 1
    # 修前的内联写法：直接对行取 arguments_raw 拼 json 形状
    assert '{"factor_name": r.get("factor_name"), "expression": r.get("arguments_raw")}' not in src


def test_criterion_declared_once_in_writer():
    src = _code_only(Path(ar.__file__))
    assert '"unsubmitted_promising_criterion": UNSUBMITTED_PROMISING_CRITERION' in src
    assert 'UNSUBMITTED_PROMISING_CRITERION = "train_screen"' in src


# ── 真语料不变式：新写出来的记录不许再有 null 表达式 ────────────────────


def test_build_from_real_row_shape_has_no_null_expression():
    """用真实 run 的一行（含 expression_sha256 + metrics）压清单，表达式必须落地。"""
    row = {
        "factor_name": "turnover_rev20_capind_double",
        "expression": "CS_ZSCORE(TS_MEAN($turnover, 20))",
        "expression_sha256": "deadbeef",
        "verdict": "promising",          # 历史字面量必须照样认
        "metrics": {"ic": 0.0241, "icir": 0.5512},
    }
    recs, missing = ar.unsubmitted_promising_payload([row, dict(row, expression=None)])
    assert missing == 1
    assert recs[0]["expression"] == "CS_ZSCORE(TS_MEAN($turnover, 20))"
    assert recs[0]["verdict"] == "promising"
    assert json.dumps(recs, ensure_ascii=False)  # 可序列化（落盘路径要求）


def test_legacy_corpus_is_all_null_which_is_why_this_exists():
    """取证：存量语料的清单 100% 是 null（不可反推，不回填）。语料不在就跳过。"""
    if not CORPUS.is_dir():
        return
    total = nulls = runs = 0
    for rs in sorted(CORPUS.glob("*/run_summary.json"))[:40]:
        try:
            obj = json.loads(rs.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        lst = obj.get("unsubmitted_promising")
        if not isinstance(lst, list) or not lst:
            continue
        runs += 1
        for r in lst:
            total += 1
            if not (isinstance(r, dict) and r.get("expression")):
                nulls += 1
    if total == 0:
        return
    # 修前写出来的记录：要么全空，要么（新代码跑出的 run）全有
    assert nulls in (0, total), f"混合形态：{nulls}/{total} 条为空（抽样 {runs} 个 run）"
