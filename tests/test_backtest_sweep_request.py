"""缺陷 FF / docs §70.83：「参数稳健性」端点读了请求模型里从未声明的字段。

背景：`backend/routers/backtest.py::sweep()` 的**第一行**是
`calc_start = _calc_start(req.start, req.warmup_days)`，第二行是
`services.build_codes(req.universe, …)`，而 `SweepRequest` 里
`warmup_days` / `universe` **两个字段都没有**（`model_fields` 实测 13 个键，
无这两个）⇒ 每次请求在进入任何 `mode` 分支之前就 `AttributeError` ⇒
`POST /api/sweep` 恒 500，界面上只是把异常文本显示成一行 `sweepError`。
四个模式（event / rolling_event / rolling / factor）**全部不可用**。

同源第二处：`codes` 曾硬编码 `services.build_codes("科技TMT", True)`，
而同一函数又用 `req.universe` 决定 ETF/基金面板口径 ⇒ 即便补齐字段，
`universe` 也只影响面板不影响股票池，换池必然池/面板错配。

本文件的守卫：
1. **结构通用守卫**：任何路由函数里 `req.<attr>` 读到的字段必须在对应请求模型
   `model_fields` 里（这一条能同时覆盖 FB/FC 那类「字段不存在/不生效」缺陷）；
2. `SweepRequest` 的 `universe` / `warmup_days` 默认值与主回测一致；
3. 行为守卫：`sweep()` 真的能跑到底，且 `codes` 来自 `req.universe` 而不是常量。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"


def _router_ast() -> ast.Module:
    return ast.parse(ROUTER.read_text(encoding="utf-8"))


def _model_names(tree: ast.Module) -> set[str]:
    """模块内定义的 pydantic 请求模型类名。"""
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }


def test_route_bodies_only_read_declared_request_fields():
    """结构守卫（缺陷 FF 的通用判据）：`req.x` 必须在请求模型里声明过。"""
    tree = _router_ast()
    from backend.routers import backtest as bt

    models = _model_names(tree)
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or not node.args.args:
            continue
        first = node.args.args[0]
        ann = first.annotation
        ann_name = getattr(ann, "id", None) or getattr(ann, "attr", None)
        if ann_name not in models:
            continue
        model = getattr(bt, ann_name)
        declared = set(model.model_fields)
        read = {
            sub.attr
            for sub in ast.walk(node)
            if isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == first.arg
        }
        undeclared = read - declared
        assert not undeclared, (
            f"{node.name}() 读取了 {ann_name} 里不存在的字段 {sorted(undeclared)}"
            "（缺陷 FF：端点会在 AttributeError 里整页 500）"
        )
        checked += 1
    assert checked >= 4, f"预期至少 4 个请求模型端点，实际匹配 {checked}"


def test_sweep_request_declares_pool_and_warmup():
    from backend.routers.backtest import SweepRequest
    from core import trading_config

    fields = SweepRequest.model_fields
    for name in ("universe", "warmup_days", "exclude_kechuang"):
        assert name in fields, f"SweepRequest 缺字段: {name}"
    req = SweepRequest(start="2024-01-01", end="2024-12-31")
    assert req.universe == "科技TMT"
    assert req.warmup_days == trading_config.WARMUP_DAYS
    assert req.exclude_kechuang is True
    # 与主回测同一套默认（同一页面两个分页不该跑在不同池/不同预热上）
    from backend.routers.backtest import BacktestRequest

    bt = BacktestRequest(strategy="低换手冷门", start="2024-01-01", end="2024-12-31")
    assert bt.warmup_days == req.warmup_days
    assert bt.universe == req.universe


def test_sweep_does_not_hardcode_universe():
    """`codes` 必须按 `req.universe` 构建，不能写死股票池（缺陷 FF 第二处）。"""
    tree = _router_ast()
    fn = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "sweep"
    )
    calls = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "attr", None) == "build_codes")
    ]
    assert calls, "sweep() 里没有 services.build_codes 调用"
    for call in calls:
        literals = [
            arg.value for arg in call.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        assert "科技TMT" not in literals, (
            f"{ROUTER.name}:{call.lineno} 仍把股票池写死为科技TMT"
            "（universe 只影响面板 ⇒ 池/面板错配）"
        )


def test_sweep_endpoint_reaches_walkforward(monkeypatch):
    """行为守卫：`sweep()` 能跑到底（不再 AttributeError），且池来自 req.universe。"""
    from backend.routers import backtest as bt

    captured: dict = {}

    def fake_build_codes(universe, exclude_kechuang=True):
        captured["universe"] = universe
        captured["exclude_kechuang"] = exclude_kechuang
        return ["000001.SZ"]

    def fake_load_data(**kwargs):
        captured["load_data"] = kwargs
        return {"panel": pd.DataFrame({"date": pd.to_datetime(["2024-06-28"])})}

    def fake_load_panel_for(*args, **kwargs):
        return pd.DataFrame({"date": pd.to_datetime(["2024-06-28"])})

    def fake_walk_forward_factor(*args, **kwargs):
        captured["walkforward"] = kwargs
        return pd.DataFrame({"fold": [1], "total": [0.0]})

    monkeypatch.setattr(bt.services, "build_codes", fake_build_codes)
    monkeypatch.setattr(bt.services, "load_data", fake_load_data)
    monkeypatch.setattr(bt, "_load_panel_for", fake_load_panel_for)
    monkeypatch.setattr(bt.backtest_archive, "save_run", lambda **kw: 1)
    monkeypatch.setattr(bt.services, "clean_records", lambda x: x)

    import core.walkforward as wf

    monkeypatch.setattr(wf, "walk_forward_factor", fake_walk_forward_factor)
    monkeypatch.setattr(bt, "_resolve_strategy",
                        lambda name: {"factor": "momentum", "ascending": False})

    req = bt.SweepRequest(
        mode="factor", start="2024-01-01", end="2024-06-30",
        strategy="低换手冷门", universe="沪深300", warmup_days=400,
    )
    out = bt.sweep(req)
    assert out["mode"] == "factor"
    assert captured["universe"] == "沪深300"
    assert captured["load_data"]["start"] == "2022-11-27"  # 2024-01-01 − 400 天
    assert captured["walkforward"]["buffer_ratio"] == pytest.approx(
        req.buffer_ratio)
    assert captured["walkforward"]["no_trade_band"] == pytest.approx(
        req.no_trade_band)
