"""缺陷 FB / docs §70.79：页面回测的调仓规则入口。

背景：`core/engine/config.py` 里 `buffer_ratio` / `no_trade_band` 的 dataclass 默认是
**0.0 / 0.0**（历史向后兼容口径），而交付门禁 `EngineGateCriteria` 与 docs 里全部头条
A/B 表用的是 **0.5 / 0.25**（`probe_ec_engine.BASE` 同值）。此前
`backend/routers/backtest.py` 的请求模型**两个字段都没有** ⇒ 页面上跑的一直是
0.0/0.0（每次全换），**页面看到的净值与交付口径/文档基线不是同一套交易规则**。

本文件的守卫：
1. 请求模型的默认值必须来自配置中心，且等于量产口径；
2. 每一条 `run_backtest` / `run_fund_backtest` 调用都必须把这两个旋钮传下去
   （只改默认值不传参 = 空转，这是缺陷 ET 的同型坑）；
3. 基金腿入口必须接受并转交（签名回归）。
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pandas as pd
import pytest

import core.fund_engine as fund_engine
from core import trading_config

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"


def _router_ast() -> ast.Module:
    return ast.parse(ROUTER.read_text(encoding="utf-8"))


def _kwarg_names(tree: ast.Module, node: ast.Call) -> set[str]:
    """调用的 kwarg 名集合，含 `f(**engine_kw)` 展开的那份字面量（缺陷 FM 改结构后）。

    QuantStats 的两个引擎调用先落 `engine_kw = dict(...)` 再展开，AST 里因此看不到
    keyword；顺着 `**Name` 找回最近一次赋值的字面量，否则这条守卫会看到空集合空转。
    """
    names = {kw.arg for kw in node.keywords if kw.arg}
    for kw in node.keywords:
        if kw.arg is None and isinstance(kw.value, ast.Name):
            assigns = [
                a for a in ast.walk(tree)
                if isinstance(a, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == kw.value.id for t in a.targets)
                and a.lineno < node.lineno
            ]
            if not assigns:
                continue
            value = max(assigns, key=lambda a: a.lineno).value
            if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
                names |= {k.arg for k in value.keywords if k.arg}
    return names


def test_config_center_holds_production_knobs():
    """量产口径收口在配置中心，不是散落在 backend。"""
    assert trading_config.BACKTEST_BUFFER_RATIO == pytest.approx(0.50)
    assert trading_config.BACKTEST_NO_TRADE_BAND == pytest.approx(0.25)
    # 与交付门禁同值（EngineGateCriteria）
    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria

    gate = EngineGateCriteria()
    assert gate.buffer_ratio == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert gate.no_trade_band == pytest.approx(trading_config.BACKTEST_NO_TRADE_BAND)


def test_request_models_default_to_production_knobs():
    from backend.routers.backtest import BacktestRequest, CompareRequest

    common = dict(universe="科技TMT", top_n=10, start="2024-01-01", end="2024-12-31")
    bt = BacktestRequest(strategy="低换手冷门", **common)
    assert bt.buffer_ratio == trading_config.BACKTEST_BUFFER_RATIO
    assert bt.no_trade_band == trading_config.BACKTEST_NO_TRADE_BAND
    # 其余旋钮也必须有入口（此前完全没有）
    for name in ("position_scale", "max_swaps", "reject_fallback",
                 "sell_down_to_target", "weight_band"):
        assert hasattr(bt, name), f"BacktestRequest 缺旋钮入口: {name}"

    cp = CompareRequest(strategies=["低换手冷门"], **common)
    assert cp.buffer_ratio == trading_config.BACKTEST_BUFFER_RATIO
    assert cp.no_trade_band == trading_config.BACKTEST_NO_TRADE_BAND


def test_every_engine_call_forwards_the_knobs():
    """结构守卫：任何 run_backtest/run_fund_backtest 调用都必须带这两个 kwarg。

    只改默认值不传参是「空转」（缺陷 ET 的同型坑），因此这里直接查源码结构。
    """
    tree = _router_ast()
    targets = {"run_backtest", "run_fund_backtest"}
    seen = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name not in targets:
            continue
        seen += 1
        kws = _kwarg_names(tree, node)
        for required in ("buffer_ratio", "no_trade_band"):
            assert required in kws, (
                f"{ROUTER.name}:{node.lineno} 的 {name}() 没传 {required}"
                "（缺陷 FB 回归：页面会退回每次全换口径）"
            )
    assert seen >= 6, f"预期至少 6 处引擎调用（3 股票 + 3 基金），实际 {seen}"


def test_fund_engine_signature_accepts_all_knobs():
    """基金腿入口的签名回归（缺陷 ET 教训：引擎透传的 kwarg 适配器必须收得下）。"""
    sig = inspect.signature(fund_engine.run_fund_backtest)
    for name in ("position_scale", "no_trade_band", "buffer_ratio", "max_swaps",
                 "reject_fallback", "sell_down_to_target", "weight_band"):
        assert name in sig.parameters, f"run_fund_backtest 缺参数: {name}"


def test_fund_engine_forwards_band_and_buffer(monkeypatch):
    """行为守卫：基金腿把两个旋钮真的交给引擎，而不是接住就丢。"""
    captured: dict = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(fund_engine, "build_fund_panel", lambda nav: pd.DataFrame())
    monkeypatch.setattr(fund_engine, "run_backtest", fake_run_backtest)

    fund_engine.run_fund_backtest(
        nav=pd.DataFrame(), codes=["000001.OF"], factor="composite",
        ascending=False, start="2024-01-01", end="2024-12-31",
        capital=100_000.0, top_n=10, freq="weekly",
        buffer_ratio=0.5, no_trade_band=0.25,
    )
    assert captured["buffer_ratio"] == pytest.approx(0.5)
    assert captured["no_trade_band"] == pytest.approx(0.25)


def test_engine_dataclass_default_untouched():
    """引擎 dataclass 默认保持 0.0 —— 脚本/探针/回归靠它逐位复现旧口径。"""
    import dataclasses

    from core.engine.config import BacktestConfig

    fields = {f.name: f for f in dataclasses.fields(BacktestConfig)}
    assert fields["buffer_ratio"].default == 0.0
    assert fields["no_trade_band"].default == 0.0
