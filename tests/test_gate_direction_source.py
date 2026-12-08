"""引擎回测「建仓方向」的来源（缺陷 KR / docs §70.189）。

被保护的行为：一个候选在交付链路里跑两次引擎回测（val 段裁决 + test 段诊断），
两次的 `direction` 必须来自**同一个、且不含被裁决窗口自身的**尺子。

旧写法两处各取一次 `float(metrics.get("ic"))`，而 `metrics` 是
`stage_one_policy` 的窗口 = ``train_start..val_end``（``IngestPolicy.eval_start`` /
``eval_end`` 就是这两个字段）⇒ val 段的方向里含 val 自己的数据。同一份 payload 里
``val_long_excess`` 走的却是 train 符号，两者可能反号：同一条记录的 val 段会出现
两个方向相反的超额。

存量池实测 train / val / 全窗 IC 符号 **0/152 反号**（见 docs §70.189 取证），所以
本条修前修后净值逐位相同——它是潜伏缺陷，靠单测守，不靠读数守。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SUBMIT = REPO / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py"


def _gate_direction():
    from alphaagent.factor.mining.delivery.submit import _gate_direction as fn

    return fn


GATE_DIRECTION = _gate_direction()


# ── 单元：符号与来源标签 ──────────────────────────────────────────────


def test_train_sign_wins_over_pooled():
    """train 与合并窗口反号时取 train —— 这正是本缺陷本体。"""
    sign, source = GATE_DIRECTION({"ic": 0.021}, {"ic": -0.004})
    assert (sign, source) == (1, "train_ic")


def test_negative_train_sign():
    sign, source = GATE_DIRECTION({"ic": -0.03}, {"ic": 0.05})
    assert (sign, source) == (-1, "train_ic")


def test_falls_back_to_pooled_when_train_missing():
    """train 指标缺失时回落合并窗口，但**来源必须标出来**（不许静默冒充 train）。"""
    sign, source = GATE_DIRECTION({}, {"ic": -0.01})
    assert (sign, source) == (-1, "pooled_ic")

    sign, source = GATE_DIRECTION(None, {"ic": 0.01})
    assert (sign, source) == (1, "pooled_ic")


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), "abc", "", object()])
def test_non_finite_train_ic_falls_through(bad):
    """train 的 ic 不是可用数值时不能当成 0.0（0.0 会被判成正号，等于猜）。"""
    sign, source = GATE_DIRECTION({"ic": bad}, {"ic": -0.02})
    assert (sign, source) == (-1, "pooled_ic")


def test_both_missing_returns_explicit_default():
    """两边都没有时给 +1，但要能看出是默认值而不是测出来的。"""
    assert GATE_DIRECTION({}, {}) == (1, "default_positive")
    assert GATE_DIRECTION(None, None) == (1, "default_positive")


def test_zero_ic_is_positive_side():
    """0.0 是值不是缺值（AGENTS 红线 2）：≥0 走正号，与旧实现一致。"""
    assert GATE_DIRECTION({"ic": 0.0}, {"ic": -0.5})[0] == 1


# ── 结构：两处调用点同源 + 口径标签随读数落库 ─────────────────────────


def _submit_tree() -> ast.Module:
    return ast.parse(SUBMIT.read_text(encoding="utf-8"))


def test_no_call_site_reads_pooled_ic_directly():
    """AST 守卫：`submit.py` 里不许再出现从合并 `metrics` 直接取号的旧写法。"""
    offenders = []
    for node in ast.walk(_submit_tree()):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "ic_sign" not in targets:
            continue
        src = ast.unparse(node.value)
        if "_gate_direction" not in src:
            offenders.append(f"submit.py:{node.lineno} ic_sign = {src}")
    assert not offenders, "引擎回测方向必须走 _gate_direction：\n  " + "\n  ".join(offenders)


def test_both_engine_calls_use_gate_direction():
    """val 段与 test 段两个 `run_engine_gate` 调用都必须带 `direction=ic_sign`，
    且同一函数内的 `ic_sign` 由 `_gate_direction` 产出 ⇒ 方向来源只有一个。"""
    calls = []
    for node in ast.walk(_submit_tree()):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name == "run_engine_gate":
                calls.append(node)
    assert len(calls) == 2, f"submit.py 里 run_engine_gate 调用点数变了：{len(calls)}"
    for node in calls:
        kws = {k.arg: k.value for k in node.keywords if k.arg}
        assert "direction" in kws, f"submit.py:{node.lineno} 缺 direction"
        assert ast.unparse(kws["direction"]) == "ic_sign"
        extra = kws.get("ruler_extra")
        assert isinstance(extra, ast.Dict), f"submit.py:{node.lineno} ruler_extra 不是字面量"
        keys = [k.value for k in extra.keys if isinstance(k, ast.Constant)]
        assert "direction_source" in keys, (
            f"submit.py:{node.lineno} ruler_extra 缺 direction_source："
            "读数必须带着方向来源走"
        )
