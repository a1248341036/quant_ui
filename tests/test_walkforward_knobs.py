"""缺陷 FC / docs §70.80：walk-forward（参数稳健性扫描）分页的调仓规则口径。

背景：`/api/backtest/sweep` 的 `factor` / `rolling` 两个模式跑的是同一个净值引擎，
但 `core/walkforward.py` 的 `walk_forward_factor` / `rolling_train_test_factor` 此前
**没有任何 `buffer_ratio` / `no_trade_band` 参数** ⇒ 只能吃引擎 dataclass 默认
0.0 / 0.0（严格 top-N、每次重排），而同页主回测（缺陷 FB）与交付门禁是 0.50 / 0.25。
后果：同一策略在相邻两个分页给出两套交易规则的净值，差额 3~14pp 量级。

本文件的守卫：
1. 两个 walk-forward 函数的默认值来自配置中心，且等于量产口径；
2. 三条 `run_backtest` 调用（walk-forward × 1、rolling 训练段 × 1、rolling 测试段 × 1）
   都必须把两个旋钮传下去（只改默认值不传参 = 空转，缺陷 FB/ET 的同型坑）；
3. `rolling` 的**训练段与测试段必须同一套规则**（否则「用 A 规则挑参数、用 B 规则报指标」）；
4. `SweepRequest` 有入口且默认对齐，路由把请求值继续转交；
5. 模拟盘（`core/paper/rebalance.py`）只补入口不改默认（历史账户重放逐位不变）。
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import core.walkforward as wf
from core import trading_config

ROOT = Path(__file__).resolve().parents[1]
WF_FILE = ROOT / "core" / "walkforward.py"
ROUTER = ROOT / "backend" / "routers" / "backtest.py"
PAPER = ROOT / "core" / "paper" / "rebalance.py"

KNOBS = ("buffer_ratio", "no_trade_band")


def _calls(path: Path, targets: set[str]) -> list[tuple[int, str, set[str]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[int, str, set[str]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name in targets:
            out.append((node.lineno, name, {kw.arg for kw in node.keywords if kw.arg}))
    return out


def test_walkforward_defaults_are_production_knobs():
    """默认值必须来自配置中心（与交付门禁同值），不是字面量 0.0。"""
    for func in (wf.walk_forward_factor, wf.rolling_train_test_factor):
        sig = inspect.signature(func)
        for name in KNOBS:
            assert name in sig.parameters, f"{func.__name__} 缺参数: {name}"
        assert sig.parameters["buffer_ratio"].default == pytest.approx(
            trading_config.BACKTEST_BUFFER_RATIO)
        assert sig.parameters["no_trade_band"].default == pytest.approx(
            trading_config.BACKTEST_NO_TRADE_BAND)

    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria

    gate = EngineGateCriteria()
    assert gate.buffer_ratio == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert gate.no_trade_band == pytest.approx(trading_config.BACKTEST_NO_TRADE_BAND)


def test_every_walkforward_engine_call_forwards_the_knobs():
    """结构守卫：walkforward.py 里三条 run_backtest 调用都必须带两个 kwarg。"""
    calls = _calls(WF_FILE, {"run_backtest"})
    assert len(calls) == 3, f"预期 3 处引擎调用（walk-forward 1 + rolling 2），实际 {len(calls)}"
    for lineno, name, kws in calls:
        for required in KNOBS:
            assert required in kws, (
                f"{WF_FILE.name}:{lineno} 的 {name}() 没传 {required}"
                "（缺陷 FC 回归：扫描分页会退回每次全换口径）"
            )


def test_rolling_train_and_test_share_the_same_rules(monkeypatch):
    """训练段与测试段必须同一套规则，否则参数选择不可归因。"""
    seen: list[dict] = []

    def fake_run_backtest(*args, **kwargs):
        seen.append(kwargs)
        return {"metrics": {"夏普": 1.0}, "nav": None}

    monkeypatch.setattr("core.engine.run_backtest", fake_run_backtest)
    monkeypatch.setattr(wf, "_metrics_row", lambda *a, **k: {"total": 0.0, "sharpe": 0.0})

    wf.rolling_train_test_factor(
        panel=None, codes=["000001.SZ"], factor="pred", ascending=False,
        start="2024-01-01", end="2024-12-31", capital=100_000.0,
        top_n_list=[3], freq_list=["monthly"], n_folds=2, warmup_days=5,
        buffer_ratio=0.5, no_trade_band=0.25,
    )
    # 折 1 无训练前缀 ⇒ 1 次；折 2 有训练网格（top_n_list × freq_list = 1）+ 测试 1 次
    assert len(seen) >= 3, f"预期至少 3 次引擎调用，实际 {len(seen)}"
    for kw in seen:
        assert kw["buffer_ratio"] == pytest.approx(0.5)
        assert kw["no_trade_band"] == pytest.approx(0.25)


def test_walk_forward_factor_forwards_knobs(monkeypatch):
    seen: list[dict] = []

    def fake_run_backtest(*args, **kwargs):
        seen.append(kwargs)
        return {"metrics": {"夏普": 1.0}, "nav": None}

    monkeypatch.setattr("core.engine.run_backtest", fake_run_backtest)
    monkeypatch.setattr(wf, "_metrics_row", lambda *a, **k: {"total": 0.0, "sharpe": 0.0})

    wf.walk_forward_factor(
        panel=None, codes=["000001.SZ"], factor="pred", ascending=False,
        start="2024-01-01", end="2024-12-31", capital=100_000.0,
        top_n=3, n_folds=2, warmup_days=5,
        buffer_ratio=0.5, no_trade_band=0.25,
    )
    assert len(seen) == 2
    for kw in seen:
        assert kw["no_trade_band"] == pytest.approx(0.25)
        assert kw["buffer_ratio"] == pytest.approx(0.5)


def test_sweep_request_has_entry_and_router_forwards():
    from backend.routers.backtest import SweepRequest

    req = SweepRequest(start="2024-01-01", end="2024-12-31")
    assert req.buffer_ratio == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert req.no_trade_band == pytest.approx(trading_config.BACKTEST_NO_TRADE_BAND)

    src = ROUTER.read_text(encoding="utf-8")
    for func in ("walk_forward_factor(", "rolling_train_test_factor("):
        idx = src.index(func)
        tail = src[idx: idx + 600]
        assert "buffer_ratio=req.buffer_ratio" in tail, f"{func} 调用点没转交 buffer_ratio"
        assert "no_trade_band=req.no_trade_band" in tail, f"{func} 调用点没转交 no_trade_band"


def test_paper_rebalance_exposes_knobs_without_changing_default():
    """模拟盘只补入口：默认仍是引擎的 0.0/0.0，历史账户重放逐位不变。"""
    calls = _calls(PAPER, {"run_backtest"})
    assert calls, "core/paper/rebalance.py 里没找到 run_backtest 调用"
    for lineno, _name, kws in calls:
        for required in KNOBS:
            assert required in kws, f"{PAPER.name}:{lineno} 没传 {required}"

    from core.paper.storage import DEFAULT_RISK

    # 缺陷 GI 起这两个键**已登记**进 `DEFAULT_RISK`（要能被 `risk_caliber` 看见、
    # 能被账户覆盖），但值仍是历史重放口径 0.0 ⇒ 本测试的原意（「默认不变」）
    # 改为断言取值，而不是断言键不存在（那条断言在 GI 之后已过期）。
    assert DEFAULT_RISK["no_trade_band"] == 0.0
    assert DEFAULT_RISK["buffer_ratio"] == 0.0
