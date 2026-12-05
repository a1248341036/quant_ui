# -*- coding: utf-8 -*-
"""缺陷 EF 回归：自引用变量赋值不得让结构分析死循环（§70.49）。

背景：`terminal_smoothing` / `classify_family_ast` 里 `_resolve_var` 的 `seen`
原先建在函数内部、每次调用新建，而外层 `while` 没有守卫。于是 LLM 极常见的
「增量平滑」写法会死循环：

    rot = CS_ZSCORE(ADD(EMA(lowvol,10), EMA(illiq2,10)))
    rot = EMA(rot, 15)

`_parse_var_table` 是 dict，后赋值覆盖前一条 ⇒ `rot → EMA(rot, 15)`；剥掉 EMA
层又回到 var `rot`，再调 `_resolve_var` 又拿到全新的空 `seen` ⇒ 永不退出。
research_memory.db 实测 68,584 条里 **193 条（0.281%）** 是这种写法，而
`context_for` / `memory_search` 每次都要跑 `compute_saturation` → `classify_family`
→ 这些函数，诊断链路又直接调 `terminal_smoothing` ⇒ 整个挖掘循环/MCP 工具挂死。

约束：线程无法被杀，所以用看门狗线程 + 超时断言；被测函数是纯计算，返回即通过。
"""
from __future__ import annotations

import threading

import pytest

from alphaagent.dsl.core.ast import (
    all_smoothing_ops,
    classify_family_ast,
    structure_fingerprint,
    terminal_smoothing,
)

# 直接自引用（真实样本的精简版）
SELF_REF = "x = EMA($close, 5)\nx = EMA(x, 5)\nRANK(x)"

# 双变量互引（a → b → a）
MUTUAL_REF = "a = EMA($close, 5)\nb = RANK(a)\na = EMA(b, 3)\nCS_ZSCORE(a)"

# 真实库样本（research_memory.db rowid=67201，因子 rot2_lv_illiq_capneu）
REAL_SAMPLE = """v = CS_ZSCORE(NEG(TS_STD($ret, 60)))
sk = CS_ZSCORE(NEG(TS_SKEW($ret, 60)))
il = CS_ZSCORE(TS_MEAN(DIVIDE(TS_MEAN(DIVIDE(SUBTRACT($high,$low),$close),20), $amount), 20))
lowvol = CS_ZSCORE(EMA(ADD(ADD(v, sk), ADD(il, il)), 3))
amp = DIVIDE(SUBTRACT($high, $low), $close)
illiq_amp = CS_ZSCORE(TS_MEAN(DIVIDE(amp, $amount), 10))
to_amp = CS_ZSCORE(NEG(TS_MEAN(DIVIDE($amount, $float_cap), 10)))
illiq2 = CS_ZSCORE(ADD(illiq_amp, to_amp))
rot = CS_ZSCORE(ADD(EMA(lowvol,10), EMA(illiq2,10)))
rot = EMA(rot, 15)
CS_NEUTRALIZE(rot, LOG($float_cap))"""

CALLS = {
    "terminal_smoothing": terminal_smoothing,
    "classify_family_ast": classify_family_ast,
    "all_smoothing_ops": all_smoothing_ops,
    "structure_fingerprint": structure_fingerprint,
}


def _call_with_watchdog(fn, expr: str, timeout: float = 5.0):
    """在子线程里跑 fn，超时即判失败（死循环回归）。"""
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["value"] = fn(expr)
        except Exception as exc:  # noqa: BLE001 — 异常也算「返回了」，不挂死
            box["error"] = exc

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        pytest.fail(f"{fn.__name__} 在 {timeout:.0f}s 内未返回（自引用变量导致死循环回归）")
    return box.get("value")


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize(
    "expr", [SELF_REF, MUTUAL_REF, REAL_SAMPLE], ids=["self_ref", "mutual_ref", "real_sample"]
)
def test_cycle_vars_terminate(name: str, expr: str) -> None:
    """自引用 / 互引 / 真实样本都必须在看门狗时限内返回。"""
    value = _call_with_watchdog(CALLS[name], expr)
    assert value is not None or name == "structure_fingerprint"


def test_self_ref_smoothing_reads_one_layer() -> None:
    """环在 `x = EMA(x, 5)` 处断开：外层那层 EMA 计入，内层不再展开。"""
    res = terminal_smoothing(SELF_REF)
    assert res["root_op"] == "RANK"
    assert res["smoothing_layers"] == 1
    assert res["smoothing_ops"] == ["EMA"]
    # 环断在变量解析处 ⇒ 信号根退回根算子，不抛异常、不返回 None
    assert res["signal_root"] == "RANK"


def test_self_ref_family_falls_back_to_smoothing() -> None:
    """剥到环上即停 ⇒ 归 smoothing 族（不是崩溃、也不是空串）。"""
    assert classify_family_ast(SELF_REF) == "smoothing"
    assert classify_family_ast(REAL_SAMPLE) == "smoothing"


def test_acyclic_vars_unaffected() -> None:
    """非自引用变量链的读数必须逐项不变（修复只破环，不改语义）。"""
    expr = """m = TS_MEAN($close, 20)
s = CS_ZSCORE(EMA(m, 5))
RANK(s)"""
    res = terminal_smoothing(expr)
    assert res["root_op"] == "RANK"
    # 剥 RANK → EMA → 变量 m → TS_MEAN，两层平滑
    assert res["smoothing_layers"] == 2
    assert res["smoothing_ops"] == ["EMA", "TS_MEAN"]
    assert res["collapse_risk"] == "high"
    assert classify_family_ast(expr)
    assert all_smoothing_ops(expr) == ["EMA", "TS_MEAN"]
    assert len(structure_fingerprint(expr)) == 16


def test_two_walks_do_not_share_visited_set() -> None:
    """`terminal_smoothing` 的两条回溯链各自一份 visited。

    共享一份会让第二条链把第一次已解析的变量当成环、静默丢掉信号根，
    这正是本次修复绕开的坑（曾让 94/225 条语料的读数改变）。
    两条链都正常解析时读数与共享前一致：signal_root 落在变量节点上（'var'）。
    """
    expr = """c = EMA($close, 10)
RANK(c)"""
    res = terminal_smoothing(expr)
    assert res["smoothing_layers"] == 1
    assert res["smoothing_ops"] == ["EMA"]
    assert res["signal_root"] == "var"
