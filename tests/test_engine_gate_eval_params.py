"""`run_engine_gate` 的口径留痕必须从 `bt_kwargs` 派生（缺陷 HY，docs §70.148）。

修前 `eval_params` 来自一张手挑的十四元组 `_RESULT_AFFECTING`，从 `policy` 取键：
- 真的改变净值的旋钮 `max_swaps`（§70.39 冻结组合）、`exclude_st`（GG 13.86~29.19pp）、
  `price_ceiling`（HS）、`warmup_days` **一个都没记**；
- 缺键路径整条 `continue` ⇒ 靠回落取值的口径连键都没有（GK 只补了一半）。
纪律 102：手挑字段必然漏第 N+1 个 ⇒ 真源改成「实际喂给 `run_backtest` 的 kwargs」。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery.engine_gate import (
    _ENGINE_NON_CALIBER_KEYS,
    build_eval_params,
)

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "alphaagent" / "factor" / "mining" / "delivery" / "engine_gate.py"

# 缺陷 HY 里漏掉、修后必须自动留痕的四个引擎旋钮
REGRESSION_KNOBS = {
    "max_swaps": 0,
    "exclude_st": True,
    "price_ceiling": 10.0,
    "warmup_days": 25,
}


def _bt_kwargs() -> dict:
    base = {
        "codes": ["000001.SZ"],
        "factor": "pred",
        "ascending": False,
        "start": "2024-01-01",
        "end": "2024-12-31",
        "external_scores": object(),
        "capital": 100000.0,
        "top_n": 10,
        "freq": "daily",
        "slippage_bps": 0.0,
        "max_participation": 0.05,
        "selection_mode": "top_n",
        "selection_pct": 0.02,
        "buffer_ratio": 0.50,
        "no_trade_band": 0.25,
        "bench_basis_cash": "close",
        "adjust_corporate_actions": True,
    }
    base.update(REGRESSION_KNOBS)
    return base


def test_missing_knobs_are_recorded() -> None:
    """修前这四个键在 `eval_params` 里根本不存在。"""
    out = build_eval_params(_bt_kwargs(), policy={}, val_start="2024-01-01", val_end="2024-12-31")
    for key in REGRESSION_KNOBS:
        assert key in out, f"{key} 没进口径留痕"
    assert out["max_swaps"] == 0
    assert out["exclude_st"] is True
    assert out["price_ceiling"] == pytest.approx(10.0)
    assert out["warmup_days"] == pytest.approx(25.0)


def test_zero_and_false_are_values_not_absences() -> None:
    """0 / False / 0.0 必须原样留痕（AGENTS 红线 2）。"""
    kwargs = _bt_kwargs()
    kwargs.update({
        "max_swaps": 0,
        "exclude_st": False,
        "price_ceiling": 0.0,
        "amount_q": 0.0,
        "buffer_ratio": 0.0,
        "no_trade_band": 0.0,
    })
    out = build_eval_params(kwargs, policy={"max_swaps": 0, "exclude_st": False},
                            val_start="2024-01-01", val_end="2024-12-31")
    assert out["max_swaps"] == 0
    assert out["exclude_st"] is False
    assert out["price_ceiling"] == 0.0
    assert out["amount_q"] == 0.0
    assert out["buffer_ratio"] == 0.0
    assert out["no_trade_band"] == 0.0
    assert out["max_swaps_source"] == "policy"


def test_non_caliber_inputs_are_not_recorded() -> None:
    out = build_eval_params(_bt_kwargs(), policy={}, val_start="s", val_end="e")
    for key in ("codes", "factor", "ascending", "start", "end", "external_scores"):
        assert key not in out, f"{key} 是喂数据的输入，不该冒充口径"
    assert _ENGINE_NON_CALIBER_KEYS == {
        "codes", "factor", "ascending", "start", "end", "external_scores"}


def test_source_labels() -> None:
    out = build_eval_params(_bt_kwargs(), policy={"no_trade_band": 0.25},
                            val_start="s", val_end="e")
    assert out["no_trade_band_source"] == "policy"
    # 条款里没给的键走配置中心/引擎回落，标签必须能分辨出这一点
    assert out["exclude_st_source"] == "config_center"
    assert out["max_swaps_source"] == "config_center"


def test_window_is_recorded() -> None:
    out = build_eval_params(_bt_kwargs(), policy={}, val_start="2024-01-01", val_end="2024-12-31")
    assert out["window_start"] == "2024-01-01"
    assert out["window_end"] == "2024-12-31"


def test_policy_only_keys_kept() -> None:
    """判定侧（不改变净值）的键仍要留痕：`min_am20_yuan` 在打分层生效。"""
    out = build_eval_params(_bt_kwargs(), policy={"min_am20_yuan": 5e7},
                            val_start="s", val_end="e")
    assert out["min_am20_yuan"] == pytest.approx(5e7)
    assert out["min_am20_yuan_source"] == "policy"


def _bt_kwargs_keys_from_source() -> set[str]:
    """从 `run_engine_gate` 的源码里取出真正喂给引擎的键集合。

    两条来源都要看：`dict(...)` 的关键字参数（缺陷 HY 的病灶所在）与
    条件插入的 `bt_kwargs["amount_q"] = ...`（如果只认前者，这条路径会被漏掉）。
    """
    tree = ast.parse(GATE.read_text(encoding="utf-8"))
    keys: set[str] = set()
    for node in ast.walk(tree):
        # `bt_kwargs: dict[str, Any] = dict(...)` 是 AnnAssign，`bt_kwargs = dict(...)` 是
        # Assign —— 两种都要认（第一版只认 Assign，于是整条字面量路径被漏掉）。
        target = None
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ):
            target, value = node.targets[0].id, node.value
        if target == "bt_kwargs" and isinstance(value, ast.Call):
            keys.update(kw.arg for kw in value.keywords if kw.arg)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "bt_kwargs"
        ):
            sl = node.targets[0].slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                keys.add(sl.value)
    return keys


def test_every_engine_kwarg_is_auto_recorded() -> None:
    """结构回归：往 `bt_kwargs` 里加旋钮，`eval_params` 自动带上它。

    这条守的是纪律 102 本身——不需要谁记得去改留痕列表。
    """
    keys = _bt_kwargs_keys_from_source()
    assert {"max_swaps", "exclude_st", "price_ceiling", "warmup_days"} <= keys, keys
    kwargs = {k: 1 for k in keys}
    out = build_eval_params(kwargs, policy={}, val_start="s", val_end="e")
    missing = {k for k in keys if k not in _ENGINE_NON_CALIBER_KEYS and k not in out}
    assert not missing, f"这些引擎入参没进口径留痕：{sorted(missing)}"


def test_hand_picked_list_is_gone() -> None:
    """手挑元组不许回来：它已经补过三次（GK/GN/HY），每次都是事后反推不了才补。

    按 AST 判（注释里提到旧名字不算）：不许再出现 `_RESULT_AFFECTING` 这个名字。
    """
    tree = ast.parse(GATE.read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "_RESULT_AFFECTING" not in names
    src = GATE.read_text(encoding="utf-8")
    assert "eval_params = build_eval_params(" in src


def test_ruler_engine_knobs_are_derived_too() -> None:
    """结构回归（缺陷 IA）：`ruler` 的引擎旋钮也必须从 `eval_params` 派生。

    修前 ruler 是逐个 `_ruler["exclude_st"] = ...` 手写的（GG/HD/HS/GK/GN 各补一次），
    于是「新增一个改可买集合/改读数的旋钮」时 eval_params 有、ruler 没有，
    而 rollup 与统计脚本读的是 ruler。守的是同一个纪律 102。
    """
    tree = ast.parse(GATE.read_text(encoding="utf-8"))
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_engine_gate"]
    assert funcs, "run_engine_gate 不见了"
    derived = False
    for node in ast.walk(funcs[0]):
        if not isinstance(node, ast.For):
            continue
        it = node.iter
        if not (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr == "items"
            and isinstance(it.func.value, ast.Name)
            and it.func.value.id == "eval_params"
        ):
            continue
        # 循环体里必须真的往 _ruler 里写（可能嵌在 if 里，逐层展开）
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Subscript):
                tgt = stmt.targets[0].value
                if isinstance(tgt, ast.Name) and tgt.id == "_ruler":
                    derived = True
    assert derived, "ruler 的引擎旋钮又回到手挑写法了（应从 eval_params 派生）"
