"""「模拟盘 == 回测」守卫自身的口径守卫（缺陷 HW，docs §70.146）。

`scripts/verify_paper_backtest_alignment.py` 是唯一一条「模拟盘净值能不能和回测同表」的
机器判据。修前它手挑 5 个 kwarg 跑对照臂，而模拟盘链路按 `PAPER_CALIBER_KEYS` 传 8 个
口径键 ⇒ **守卫自己不带口径**：`DEFAULT_RISK` 一旦与引擎默认分叉，对照臂就变成
「拿 A 规则跑、用 B 规则比」。这里把「对照臂的口径必须派生自口径表」固化成测试
（纪律 102 的守卫版 / 纪律 144 守卫必须覆盖全部消费者）。
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from core.engine.config import run_backtest
from core.paper import storage

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_paper_backtest_alignment.py"

ENGINE_PARAMS = set(inspect.signature(run_backtest).parameters)


def _engine_keys() -> set[str]:
    return {k for k in storage.PAPER_CALIBER_KEYS if k in ENGINE_PARAMS}


def test_helper_covers_every_engine_visible_caliber_key() -> None:
    kw = storage.engine_caliber_kwargs(None)
    assert set(kw) == _engine_keys()
    assert set(kw) <= ENGINE_PARAMS


def test_helper_reports_values_not_defaults() -> None:
    """账户覆盖值必须出现在对照臂里，否则守卫比的是默认而不是账户。"""
    kw = storage.engine_caliber_kwargs({"buffer_ratio": 0.5, "no_trade_band": 0.25,
                                        "exclude_st": True, "price_ceiling": 10.0,
                                        "max_swaps": 3})
    assert kw["buffer_ratio"] == pytest.approx(0.5)
    assert kw["no_trade_band"] == pytest.approx(0.25)
    assert kw["exclude_st"] is True
    assert kw["price_ceiling"] == pytest.approx(10.0)
    assert kw["max_swaps"] == 3


def test_helper_keeps_zero_and_false_as_values() -> None:
    """`0` / `False` 是值（AGENTS 红线 2），不许被当成「没配」而回落到默认。"""
    kw = storage.engine_caliber_kwargs({"buffer_ratio": 0.0, "no_trade_band": 0.0,
                                        "exclude_st": False, "price_ceiling": 0.0,
                                        "max_swaps": 0})
    assert kw["buffer_ratio"] == 0.0
    assert kw["no_trade_band"] == 0.0
    assert kw["exclude_st"] is False
    assert kw["price_ceiling"] == 0.0
    assert kw["max_swaps"] == 0


@pytest.mark.parametrize("knob", ["buffer_ratio", "no_trade_band", "exclude_st",
                                 "price_ceiling", "max_swaps", "amount_q",
                                 "bench_basis_cash", "adjust_corporate_actions"])
def test_helper_includes_the_measured_knobs(knob: str) -> None:
    """这些键都有 A/B 实证会改读数，对照臂一个都不能少。"""
    assert knob in storage.engine_caliber_kwargs(None), knob


def _script_call() -> ast.Call:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            label = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if label == "run_backtest":
                return node
    raise AssertionError("脚本里没找到 run_backtest 调用")


def test_script_derives_caliber_kwargs() -> None:
    call = _script_call()
    kwargs_by_name = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    # **caliber_kw 必须在场（对照臂吃整份口径表）
    splats = [kw for kw in call.keywords if kw.arg is None]
    assert any(isinstance(kw.value, ast.Name) and kw.value.id == "caliber_kw"
               for kw in splats), "对照臂没有展开 engine_caliber_kwargs()"
    # 口径键不许在脚本里手挑第二份（纪律 116：单一真源）；
    # 重复关键字还会直接 TypeError（`amount_q` 由 caliber_kw 提供）。
    hand_picked = _engine_keys() & set(kwargs_by_name)
    assert not hand_picked, f"脚本手挑了口径键，应改由 engine_caliber_kwargs() 派生：{hand_picked}"


def test_script_imports_the_helper() -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert "engine_caliber_kwargs" in src
    assert "paper_storage" in src


def test_script_reports_the_caliber() -> None:
    """PASS 必须写明在哪套口径上对齐（纪律 79：口径随读数走）。"""
    src = SCRIPT.read_text(encoding="utf-8")
    assert "对照口径键数" in src
    assert "matches_backtest_default" in src
