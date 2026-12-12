# -*- coding: utf-8 -*-
"""「训练窗上评过多少个不同表达式」的口径（§70.294 / 缺陷 PD，2026-12-13）。

缺陷：同一个名字在这个仓里有两份实现，真实语料 **171/174** 个配对 run 上读数不等
（`01a8013ff978` **335 vs 229**、`8c58c6840a94` **1514 vs 1095**），而消费侧把两份都当
同一个量。根因在母体：一次评估调用只有真的进了引擎才算「评过」，被记忆新意/预审/参数
契约拦掉的调用（真实语料 16,258/16,258 全为 `ok: False` + `error`，且整行没有 `split`）
不产生任何读数；修前两份实现都把它们算进分母，而且按工具名分叉——被拦住的
`eval_on_train_set` 进、被拦住的 `evaluate_factor` 不进。

本文件钉住三件事：判据本身（真值表）、两份实现共用同一个判据（结构锁）、
真实语料支持这个判据（「有 split 的行一定跑过、没 split 的行一定没跑过」）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaagent.factor.mining import eval_counts

CORPUS = Path(r"D:\Quant\quant_ui\logs\factor_mining\ui")
SRC = Path(__file__).resolve().parent.parent / "alphaagent" / "factor" / "mining"


def _row(**kw):
    base = {"name": "evaluate_factor", "expression_sha256": "h", "result": {}}
    base.update(kw)
    return base


# ── 判据真值表 ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "row, ran",
    [
        (_row(result={"ok": True, "split": "train"}), True),
        (_row(result={"ok": True, "split": "val"}), True),
        (_row(ok=True, result={"metrics": {"ic": 0.1}}), True),          # ok 落在行级
        (_row(result={"ok": None, "error": "x"}), False),
        (_row(result={}), False),
        (_row(), False),
        (_row(result={"ok": "true"}), False),                            # 字符串不是 True
        (_row(result={"ok": 1}), False),                                 # 1 不是 True（bool 严格）
    ],
)
def test_evaluation_ran(row, ran):
    assert eval_counts.evaluation_ran(row) is ran


@pytest.mark.parametrize(
    "row, side",
    [
        (_row(result={"ok": True, "split": "train"}), "train"),
        (_row(result={"ok": True, "split": "val"}), "val"),
        (_row(name="eval_on_train_set", result={"ok": True, "split": "train"}), "train"),
        (_row(name="eval_on_val_set", result={"ok": True, "split": "val"}), "val"),
        (_row(name="eval_on_train_set", result={"ok": True}), "train"),   # 历史形状：无 split
        (_row(name="eval_on_val_set", result={"ok": True}), "val"),
        # 被拦住的行没有 split，按工具语义归口（evaluate_factor 缺省 train_screen）
        (_row(result={"ok": False}), "train"),
        (_row(name="eval_on_val_set", result={"ok": False}), "val"),
    ],
)
def test_side_and_predicates(row, side):
    assert eval_counts._side(row) == side
    ran = eval_counts.evaluation_ran(row)
    # 没跑起来的行属于哪一侧是有的，但它**不是**一次评估（这正是本缺陷的牙）
    assert eval_counts.is_train_eval(row) is (ran and side == "train")
    assert eval_counts.is_val_eval(row) is (ran and side == "val")


@pytest.mark.parametrize(
    "row, is_eval",
    [
        (_row(), True),
        (_row(name="eval_on_train_set"), True),
        (_row(name="eval_on_val_set"), True),
        (_row(name="submit_factor"), False),
        (_row(name="memory_search"), False),
    ],
)
def test_is_eval_attempt(row, is_eval):
    assert eval_counts.is_eval_attempt(row) is is_eval


def test_blocked_row_is_not_train_eval_even_for_explicit_tool():
    """修前写相那份对 `eval_on_train_set` 不看 ok（真实语料 2,033 行被拦住却进分母）。"""
    blocked = _row(name="eval_on_train_set", result={"ok": False, "error": "memory_blocked_duplicate"})
    assert eval_counts.is_train_eval(blocked) is False


# ── 指纹回落 ──────────────────────────────────────────────────────────


def test_hash_prefers_row_field():
    assert eval_counts.row_expression_hash(_row(expression_sha256="abc")) == "abc"
    assert eval_counts.row_expression_hash(_row(expression_sha256="  abc  ")) == "abc"


def test_hash_falls_back_to_arguments_raw():
    h1 = eval_counts.row_expression_hash(
        _row(expression_sha256=None, arguments_raw='{"multi_line_expr": "CS_ZSCORE($close)"}')
    )
    h2 = eval_counts.row_expression_hash(
        _row(expression_sha256=None, arguments_raw={"multi_line_expr": "CS_ZSCORE($close)"})
    )
    h3 = eval_counts.row_expression_hash(_row(expression_sha256=None, expression="CS_ZSCORE($close)"))
    assert h1 and h1 == h2 == h3


def test_hash_none_when_no_expression():
    assert eval_counts.row_expression_hash(_row(expression_sha256=None)) is None
    assert eval_counts.row_expression_hash(_row(expression_sha256="   ")) is None
    assert eval_counts.row_expression_hash(_row(expression_sha256=None, arguments_raw="not json")) is None


# ── 计数：去重、分侧、兄弟计数器 ──────────────────────────────────────


def test_eval_counts_dedupes_and_splits():
    rows = [
        _row(expression_sha256="a", result={"ok": True, "split": "train"}),
        _row(expression_sha256="a", result={"ok": True, "split": "train"}),   # 重复
        _row(expression_sha256="b", result={"ok": True, "split": "val"}),
        _row(expression_sha256="c", result={"ok": False, "error": "blocked"}),
        _row(name="eval_on_val_set", expression_sha256="d", result={"ok": False}),
        _row(name="submit_factor", expression_sha256="e"),                    # 非评估工具
        _row(expression_sha256=None, result={"ok": True, "split": "train"}),  # 无指纹
    ]
    out = eval_counts.eval_counts(rows)
    assert out["train_evaluated"] == 1
    assert out["val_evaluated"] == 1
    assert out["train_blocked"] == 1
    assert out["val_blocked"] == 1
    assert out["criterion"] == eval_counts.EVAL_CRITERION


def test_blocked_then_evaluated_counts_as_evaluated_only():
    """同一个表达式先被拦住、后来跑起来：分母只收一次，且不许同时出现在 blocked 里。"""
    rows = [
        _row(expression_sha256="a", result={"ok": False, "error": "memory_blocked_duplicate"}),
        _row(expression_sha256="a", result={"ok": True, "split": "train"}),
    ]
    out = eval_counts.eval_counts(rows)
    assert out["train_evaluated"] == 1
    assert out["train_blocked"] == 0


def test_empty_input_gives_zeros_not_none():
    out = eval_counts.eval_counts([])
    assert out["train_evaluated"] == 0 and out["train_blocked"] == 0


# ── 两份实现共用同一个判据（结构锁） ──────────────────────────────────


def _code_only(path: Path) -> str:
    return "\n".join(
        ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#")
    )


def test_both_writers_call_shared_predicate():
    rm = _code_only(SRC / "run_metrics.py")
    ar = _code_only(SRC / "agent" / "agentscope_run.py")
    assert "eval_counts.is_train_eval(r)" in rm
    assert "eval_counts.is_train_eval(r)" in ar
    assert "eval_counts.is_val_eval(r)" in ar
    # 各自不许再自带一份 split 判据
    assert 'r.get("split") == "train"' not in ar
    assert 'res.get("split") == "train"' not in rm


def test_blocked_counter_reaches_both_artifacts():
    rm = _code_only(SRC / "run_metrics.py")
    ar = _code_only(SRC / "agent" / "agentscope_run.py")
    assert "unique_train_blocked" in rm
    assert "unique_train_blocked" in ar
    assert '"unique_train_criterion"' in rm
    assert '"unique_train_criterion"' in ar


# ── 真实语料：判据的物理依据 ──────────────────────────────────────────


def _iter_eval_rows(limit_files: int = 400):
    import json

    n = 0
    for f in CORPUS.rglob("*.jsonl"):
        n += 1
        if n > limit_files:
            break
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"tool_results"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("event") != "tool_results":
                continue
            for r in d.get("results") or []:
                if isinstance(r, dict) and r.get("name") in eval_counts.EVAL_TOOL_NAMES:
                    yield r


@pytest.mark.skipif(not CORPUS.exists(), reason="真实语料不在本机")
def test_corpus_split_implies_engine_ran():
    """有 `split` 的行一定跑过引擎；没 `split` 的行一定没跑过。

    这条不变式是本轮判据的物理依据：如果某天出现「没 split 但其实评过」的行，
    说明引擎在失败路径上也会回 split，那时这个判据会把真实读数丢掉——所以要钉住。
    """
    checked = 0
    bad = 0
    for row in _iter_eval_rows():
        res = row.get("result") if isinstance(row.get("result"), dict) else {}
        has_split = bool(eval_counts.split_of(row))
        ran = eval_counts.evaluation_ran(row)
        checked += 1
        if has_split != ran:
            bad += 1
    assert checked > 1000
    assert bad == 0, f"{bad}/{checked} 行的 split 与 ok 不同向"
