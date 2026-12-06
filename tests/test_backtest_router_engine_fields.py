"""缺陷 FY / docs §70.101：引擎旋钮必须「请求模型有字段 + 调用点真传参」。

背景：`core/engine/config.py::BacktestConfig` 有 70 个字段，而
`backend/routers/backtest.py` 的两个请求模型（修前 54 / 42 字段）是**手挑的白名单**
⇒ 13 个真实用户旋钮在 API 上一个入口都没有。更糟的是 pydantic 默认 `extra="ignore"`：
显式传 `weight_mode="score"` **不报错、不落字段、不告警**，静默按 `equal` 跑完
⇒ 以为自己验的是别的口径，实际跑了默认口径（纪律 63「参数必须生效或必须可见告警」）。

本文件的守卫全部**从 `dataclasses.fields(BacktestConfig)` 派生**（纪律 99），
不手抄字段名：
1. 「引擎字段 − 请求字段」必须**恰好等于** `ENGINE_ROUTE_EXCLUDED`（附理由）；
   给引擎加字段忘了加路由，这里直接红；
2. 13 个用户旋钮在 `BacktestRequest` 与 `CompareRequest` 里都必须有字段；
3. 请求模型的默认值必须**等于引擎 dataclass 默认**（默认口径逐位零影响，
   §70.62 基线与 §70.53 四窗表不用重跑）；
4. 每一条引擎调用都必须把旋钮传下去（只加字段不传参 = 空转，缺陷 ET 同型坑）；
   股票腿 13 个、基金腿 9 个（`statutory_*` / `adjust_corporate_actions` /
   `bench_basis_cash` 是股票腿专用口径，基金腿没有对应实现）。
"""

from __future__ import annotations

import dataclasses
import inspect

import pandas as pd
import pytest

import core.fund_engine as fund_engine
from core.engine.config import BacktestConfig

from tests.test_backtest_router_knobs import _kwarg_names, _router_ast

# 13 个「引擎有、页面曾经没有」的用户旋钮。
USER_KNOBS = (
    "selection_mode",
    "selection_pct",
    "min_positions",
    "max_positions",
    "weight_mode",
    "vol_target_annual",
    "vol_target_lo",
    "vol_target_hi",
    "vol_target_window",
    "adjust_corporate_actions",
    "bench_basis_cash",
    "statutory_stamp_duty",
    "statutory_fee_split",
)

# 股票腿能吃全部 13 个；基金腿只吃前 9 个（其余三个是股票记账口径）。
FUND_KNOBS = USER_KNOBS[:9]

_COMMON = dict(universe="科技TMT", top_n=10, start="2024-01-01", end="2024-12-31")


def _engine_defaults() -> dict:
    return {f.name: f.default for f in dataclasses.fields(BacktestConfig)}


def test_engine_route_excluded_is_complete():
    """派生式守卫：引擎字段 − 请求字段 必须恰好等于 ENGINE_ROUTE_EXCLUDED。"""
    from backend.routers.backtest import ENGINE_ROUTE_EXCLUDED, BacktestRequest

    engine_fields = set(_engine_defaults())
    gap = engine_fields - set(BacktestRequest.model_fields)
    assert gap == set(ENGINE_ROUTE_EXCLUDED), (
        "引擎字段与请求字段的差集变了。新增引擎字段必须同时加路由（或写进 "
        "ENGINE_ROUTE_EXCLUDED 并说明由谁提供）。\n"
        f"  未列进清单（漏了路由）: {sorted(gap - set(ENGINE_ROUTE_EXCLUDED))}\n"
        f"  清单里已不存在（过期）: {sorted(set(ENGINE_ROUTE_EXCLUDED) - gap)}"
    )


def test_route_excluded_entries_carry_reasons():
    """清单每个键都要写理由，否则半年后没人知道它为什么不进 API。"""
    from backend.routers.backtest import ENGINE_ROUTE_EXCLUDED

    for name, reason in ENGINE_ROUTE_EXCLUDED.items():
        assert isinstance(reason, str) and len(reason.strip()) >= 4, (
            f"ENGINE_ROUTE_EXCLUDED[{name!r}] 缺理由"
        )


def test_request_models_cover_the_user_knobs():
    from backend.routers.backtest import BacktestRequest, CompareRequest

    for name in USER_KNOBS:
        assert name in BacktestRequest.model_fields, f"BacktestRequest 缺旋钮: {name}"
        assert name in CompareRequest.model_fields, f"CompareRequest 缺旋钮: {name}"

    bt = BacktestRequest(strategy="低换手冷门", **_COMMON)
    cp = CompareRequest(strategies=["低换手冷门"], **_COMMON)
    for name in USER_KNOBS:
        assert hasattr(bt, name), f"BacktestRequest 实例上没有 {name}"
        assert hasattr(cp, name), f"CompareRequest 实例上没有 {name}"


def test_explicit_values_are_not_silently_dropped():
    """修前的形态证据：显式传值必须真的落在模型上（pydantic ignore 会静默丢掉）。"""
    from backend.routers.backtest import BacktestRequest

    bt = BacktestRequest(
        strategy="低换手冷门",
        selection_mode="top_pct",
        selection_pct=0.05,
        min_positions=20,
        max_positions=30,
        weight_mode="score",
        vol_target_annual=0.10,
        vol_target_lo=0.2,
        vol_target_hi=1.2,
        vol_target_window=40,
        adjust_corporate_actions=False,
        bench_basis_cash="open",
        statutory_stamp_duty=False,
        statutory_fee_split=False,
        **_COMMON,
    )
    assert bt.selection_mode == "top_pct"
    assert bt.selection_pct == pytest.approx(0.05)
    assert bt.min_positions == 20
    assert bt.max_positions == 30
    assert bt.weight_mode == "score"
    assert bt.vol_target_annual == pytest.approx(0.10)
    assert bt.vol_target_lo == pytest.approx(0.2)
    assert bt.vol_target_hi == pytest.approx(1.2)
    assert bt.vol_target_window == 40
    assert bt.adjust_corporate_actions is False
    assert bt.bench_basis_cash == "open"
    assert bt.statutory_stamp_duty is False
    assert bt.statutory_fee_split is False


def test_request_defaults_equal_engine_defaults():
    """默认口径逐位零影响：请求默认必须与引擎 dataclass 同源。"""
    from backend.routers.backtest import BacktestRequest, CompareRequest

    engine_defaults = _engine_defaults()
    bt = BacktestRequest(strategy="低换手冷门", **_COMMON)
    cp = CompareRequest(strategies=["低换手冷门"], **_COMMON)
    for name in USER_KNOBS:
        assert getattr(bt, name) == engine_defaults[name], (
            f"BacktestRequest.{name} 默认 {getattr(bt, name)!r} != "
            f"引擎默认 {engine_defaults[name]!r}（页面与脚本会跑两套口径）"
        )
        assert getattr(cp, name) == engine_defaults[name], (
            f"CompareRequest.{name} 默认 {getattr(cp, name)!r} != "
            f"引擎默认 {engine_defaults[name]!r}"
        )


def test_every_engine_call_forwards_the_knobs():
    """结构守卫：股票腿调用带 13 个、基金腿带 9 个，一个都不许漏。"""
    tree = _router_ast()
    stock_sites = 0
    fund_sites = 0
    for node in _call_nodes(tree):
        name = _call_name(node)
        kws = _kwarg_names(tree, node)
        if name == "run_backtest":
            stock_sites += 1
            missing = [k for k in USER_KNOBS if k not in kws]
            assert not missing, (
                f"backtest.py:{node.lineno} 的 run_backtest() 没传 {missing}"
                "（缺陷 FY 回归：页面传入会被静默忽略）"
            )
        elif name == "run_fund_backtest":
            fund_sites += 1
            missing = [k for k in FUND_KNOBS if k not in kws]
            assert not missing, (
                f"backtest.py:{node.lineno} 的 run_fund_backtest() 没传 {missing}"
            )
    assert stock_sites >= 3, f"预期 3 处股票腿引擎调用，实际 {stock_sites}"
    assert fund_sites >= 3, f"预期 3 处基金腿引擎调用，实际 {fund_sites}"


def _call_nodes(tree):
    import ast

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node) in {"run_backtest", "run_fund_backtest"}:
            yield node


def _call_name(node) -> str | None:
    return getattr(node.func, "id", None) or getattr(node.func, "attr", None)


def test_fund_engine_signature_accepts_selection_knobs():
    sig = inspect.signature(fund_engine.run_fund_backtest)
    for name in FUND_KNOBS:
        assert name in sig.parameters, f"run_fund_backtest 缺参数: {name}"


def test_fund_engine_forwards_selection_knobs(monkeypatch):
    """行为守卫：基金腿把旋钮真的交给引擎，而不是接住就丢（缺陷 ET 同型）。"""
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
        selection_mode="top_pct", selection_pct=0.05,
        min_positions=20, max_positions=30, weight_mode="score",
        vol_target_annual=0.10, vol_target_lo=0.2, vol_target_hi=1.2,
        vol_target_window=40,
    )
    for name, expected in (
        ("selection_mode", "top_pct"), ("selection_pct", 0.05),
        ("min_positions", 20), ("max_positions", 30), ("weight_mode", "score"),
        ("vol_target_annual", 0.10), ("vol_target_lo", 0.2),
        ("vol_target_hi", 1.2), ("vol_target_window", 40),
    ):
        if isinstance(expected, float):
            assert captured[name] == pytest.approx(expected), f"基金腿没转交 {name}"
        else:
            assert captured[name] == expected, f"基金腿没转交 {name}"


def test_engine_dataclass_defaults_untouched():
    """引擎默认保持历史口径 —— 脚本/探针靠它逐位复现旧读数（双口径是故意的）。"""
    engine_defaults = _engine_defaults()
    assert engine_defaults["selection_mode"] == "top_n"
    assert engine_defaults["selection_pct"] == pytest.approx(0.10)
    assert engine_defaults["min_positions"] == 1
    assert engine_defaults["max_positions"] is None
    assert engine_defaults["weight_mode"] == "equal"
    assert engine_defaults["vol_target_annual"] is None
    assert engine_defaults["vol_target_lo"] == pytest.approx(0.3)
    assert engine_defaults["vol_target_hi"] == pytest.approx(1.5)
    assert engine_defaults["vol_target_window"] == 60
    assert engine_defaults["adjust_corporate_actions"] is True
    assert engine_defaults["bench_basis_cash"] == "close"
    assert engine_defaults["statutory_stamp_duty"] is True
    assert engine_defaults["statutory_fee_split"] is True
