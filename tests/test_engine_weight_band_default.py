"""`weight_band` 的默认值与 0 的语义（缺陷 HX，docs §70.147）。

修前 `core/engine/simulate.py` 写的是
`sell_band = float(getattr(cfg, "weight_band", 0.15) or 0.0)`：
声明的默认 **0.15 永远不会生效**——`None` 被 `or` 吃掉变成 **0.0**，
而 0.0 的语义是「一超目标就卖」（最严），与 0.15（容忍 15% 组合市值的漂移）方向相反。
这与 AGENTS 红线 2（`or <默认>` 吃掉 0/None）是同一族。
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.engine.simulate import _resolve_weight_band

ROOT = Path(__file__).resolve().parents[1]
SIMULATE = ROOT / "core" / "engine" / "simulate.py"


def test_missing_key_falls_back_to_engine_default() -> None:
    assert _resolve_weight_band(SimpleNamespace()) == pytest.approx(0.15)


def test_none_falls_back_to_engine_default_not_zero() -> None:
    """None = 「没配」，必须走声明默认 0.15；被 or 吃成 0.0 是最严方向。"""
    assert _resolve_weight_band(SimpleNamespace(weight_band=None)) == pytest.approx(0.15)


def test_zero_is_a_value() -> None:
    """0.0 是合法配置（一超目标就卖），不许被当成「没配」。"""
    assert _resolve_weight_band(SimpleNamespace(weight_band=0.0)) == 0.0


def test_explicit_value_passes_through() -> None:
    assert _resolve_weight_band(SimpleNamespace(weight_band=0.2)) == pytest.approx(0.2)
    assert _resolve_weight_band(SimpleNamespace(weight_band=1)) == pytest.approx(1.0)


def test_no_or_default_read_of_weight_band_in_engine() -> None:
    """结构守卫：`getattr(cfg, "weight_band", <非零>) or ...` 这种写法不许回来。"""
    tree = ast.parse(SIMULATE.read_text(encoding="utf-8"))
    bad: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BoolOp) or not isinstance(node.op, ast.Or):
            continue
        for value in node.values:
            for call in ast.walk(value):
                if not isinstance(call, ast.Call):
                    continue
                name = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
                if name not in {"getattr", "get"}:
                    continue
                for const in call.args:
                    if isinstance(const, ast.Constant) and const.value == "weight_band":
                        bad.append(call.lineno)
    assert not bad, f"weight_band 又被写成 `... or <默认>`（行 {bad}）"


def test_helper_is_the_single_read_path() -> None:
    """AST 口径（注释与 docstring 里的示例不算）：`weight_band` 只被读一次。"""
    tree = ast.parse(SIMULATE.read_text(encoding="utf-8"))
    reads = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
        in {"getattr", "get"}
        and any(isinstance(a, ast.Constant) and a.value == "weight_band"
                for a in node.args)
    ]
    assert len(reads) == 1, f"weight_band 有 {len(reads)} 处读取（行 {reads}），应只在 helper 里"
    assert "_resolve_weight_band(cfg)" in SIMULATE.read_text(encoding="utf-8")
