"""缺陷 FW / docs §70.99：参数稳健性扫描的引擎旋钮开放透传通道。

背景：`/api/backtest/sweep` 的 `SweepRequest` 只有 16 个字段，主回测页
`BacktestRequest` 有 54 个，引擎 `BacktestConfig` 有 70 个。缺陷 FC 只补了
`buffer_ratio` / `no_trade_band` 两个 ⇒ 其余 40+ 个旋钮在扫描页**一个都传不进来**，
其中最要紧的是 `position_scale`（AGENTS 红线 1：唯一被实证有效的回撤控制手段）。

本文件的守卫（对应纪律 59「只改默认值不传参 = 空转」与纪律 63「参数有值 ≠ 生效」）：
1. 白名单从 `BacktestConfig` **派生**，不是手写列表 —— 引擎加字段自动支持；
2. 未知键 / 与位置参数或显式形参冲突的键**显式报错**，不静默丢弃；
3. 三条引擎调用（walk-forward 1 + rolling 训练段 1 + 测试段 1）都透传；
4. `SweepRequest` 有入口、路由转交、口径写进归档 params；
5. 真实引擎跑一遍：`position_scale` 经通道确实改变净值（不只「有参数」）。
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

import core.walkforward as wf
from core.engine.config import BacktestConfig

ROOT = Path(__file__).resolve().parents[1]
WF_FILE = ROOT / "core" / "walkforward.py"
ROUTER = ROOT / "backend" / "routers" / "backtest.py"

ENGINE_FIELDS = {f.name for f in dataclasses.fields(BacktestConfig)}
# 抽样：覆盖仓位缩放、换手上限、行业上限、权重模式、成本五个维度
# （`no_trade_band` / `buffer_ratio` 是 walkforward 的显式形参，不走通道）。
SAMPLE_KNOBS = ("position_scale", "max_swaps", "industry_cap",
                "weight_mode", "slippage_bps")


def _calls(path: Path, targets: set[str]) -> list[tuple[int, set[str], bool]]:
    """(行号, 关键字名集合, 是否带 **kwargs)。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name in targets:
            kws = {kw.arg for kw in node.keywords if kw.arg}
            has_star = any(kw.arg is None for kw in node.keywords)
            out.append((node.lineno, kws, has_star))
    return out


def test_passthrough_empty_is_noop():
    assert wf.engine_passthrough(None) == {}
    assert wf.engine_passthrough({}) == {}


def test_passthrough_whitelist_is_derived_from_engine_config():
    """白名单必须是派生集合：抽样的六个旋钮全在引擎字段里，且通道照收。"""
    for name in SAMPLE_KNOBS:
        assert name in ENGINE_FIELDS, f"{name} 不在 BacktestConfig 里，探针过期"
    overrides = {name: None for name in SAMPLE_KNOBS}
    assert wf.engine_passthrough(overrides) == overrides


def test_passthrough_rejects_unknown_key():
    with pytest.raises(ValueError) as exc:
        wf.engine_passthrough({"no_such_knob": 1})
    assert "no_such_knob" in str(exc.value)


def test_passthrough_rejects_positional_and_explicit_clash():
    for bad in ({"capital": 1.0}, {"start": "2024-01-01"}, {"codes": ["000001.SZ"]},
                {"top_n": 5}, {"no_trade_band": 0.1}, {"buffer_ratio": 0.5}):
        with pytest.raises(ValueError):
            wf.engine_passthrough(bad)


def test_every_walkforward_engine_call_forwards_overrides():
    """结构守卫：三条引擎调用都必须带 **passthrough。"""
    calls = _calls(WF_FILE, {"run_backtest"})
    assert len(calls) == 3, f"预期 3 处引擎调用，实际 {len(calls)}"
    for lineno, kws, has_star in calls:
        assert has_star, (
            f"{WF_FILE.name}:{lineno} 的 run_backtest() 没有 **passthrough"
            "（缺陷 FW 回归：扫描页会退回「只有两个旋钮」的老口径）")


def test_walk_forward_factor_forwards_overrides(monkeypatch):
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
        engine_overrides={"position_scale": 0.5, "max_swaps": 2},
    )
    assert len(seen) == 2
    for kw in seen:
        assert kw["position_scale"] == pytest.approx(0.5)
        assert kw["max_swaps"] == 2


def test_rolling_forwards_overrides_to_train_and_test(monkeypatch):
    """训练网格段与测试段必须同一口径，否则「用 A 挑参数、用 B 报指标」。"""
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
        engine_overrides={"position_scale": 0.6},
    )
    assert len(seen) >= 3, f"预期至少 3 次引擎调用（含训练段），实际 {len(seen)}"
    for kw in seen:
        assert kw["position_scale"] == pytest.approx(0.6)


def test_sweep_request_exposes_overrides_and_router_forwards():
    from backend.routers.backtest import SweepRequest

    req = SweepRequest(start="2024-01-01", end="2024-12-31")
    assert req.engine_overrides == {}

    # 缺陷 GX 同族（原写法是字符串抠 `engine_overrides=req.engine_overrides`）：缺陷 GG 之后
    # 调用点变成「`{"exclude_st": req.exclude_st, **req.engine_overrides}`」的合并字面量，
    # 抠字符串就红在「写法变了」而不是「丢了转发」。改成结构判据：`engine_overrides` 这个
    # 关键字的值必须是字典字面量，且其中带 `**req.engine_overrides` 的展开。
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name not in {"walk_forward_factor", "rolling_train_test_factor"}:
            continue
        for kw in node.keywords:
            if kw.arg == "engine_overrides":
                found[name] = kw.value
    for name in ("walk_forward_factor", "rolling_train_test_factor"):
        assert name in found, f"{name} 调用点没转交 engine_overrides"
        value = found[name]
        keys = getattr(value, "keys", None) or []
        spreads = [
            v for k, v in zip(keys, getattr(value, "values", []))
            if k is None and isinstance(v, ast.Attribute) and v.attr == "engine_overrides"
        ]
        assert spreads, (
            f"{name} 的 engine_overrides 没把请求里的覆盖项展开进去：{ast.dump(value)[:160]}")
    # 口径要进归档，否则事后无法回答「这个扫描跑的是哪套规则」
    assert src.count('"engine_overrides": req.engine_overrides') >= 2


def test_position_scale_through_channel_changes_nav(panel):
    """纪律 63：参数有值 ≠ 生效。通道必须真的改变净值，否则等于没接线。

    分数在测试内自造（`external_scores`）：`factor="pred"` 不给分数时引擎会去读
    `data/pred_demo.parquet`，那是**未入库的产物**，测试依赖它等于依赖某台机器的本地状态
    （本次实测该文件在工作区是个悬空链接 ⇒ 整条用例红）。
    """
    from core.engine import run_backtest

    codes = ["000001", "000002", "000003", "000004"]
    scores = panel.pivot_table(index="date", columns="code", values="close")

    def run(**overrides):
        return run_backtest(
            panel, codes, "pred", False, "2024-06-03", "2024-12-31",
            100_000.0, top_n=2, freq="monthly", warmup_days=0, amount_q=0.0,
            affordable=False, buffer_ratio=0.0, no_trade_band=0.0,
            external_scores=scores, **overrides)

    full = run()
    half = run(**wf.engine_passthrough({"position_scale": 0.5}))
    assert full["nav"] is not None and half["nav"] is not None
    assert not full["nav"].equals(half["nav"]), (
        "position_scale 经透传通道后净值逐位不变 ⇒ 通道空转（缺陷 FW 回归）")
