"""因子注册表 vs 引擎实现的**对账**回归（缺陷 JK / JL，§1.44）。

修前状态：
- `core/factor_registry.py` 是「单一事实来源」，但**没有任何机制校验它与
  `build_factor_frames` 的实际产出**。`brk20` 声明 `types=("stock","etf","fund")`，
  而 `fund_nav` 分支根本不产出 `brk20` ⇒ 场外基金组合选它、`_validate_composite_for_universe`
  放行（读的就是这张表），到引擎才抛「未知因子: brk20」。
- 组合路径（`factor_weights`）既没有对权重名做参数化双均线补齐（单因子路径有），
  又把因子帧整份重算了一遍。

本文件锁三件事：
1. 注册表声明的每个 (因子, 资产类型) 组合，引擎必须真的产得出（防止再漂移）；
2. 引擎产出的每个键，注册表必须登记（防止漏登记）；
3. 组合路径复用已建帧、且权重名走动态补齐（行为 + 源码结构双锁）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.factor_registry import FACTORS, factor_options, factor_spec
from core.engine import factor_matrix as fm
from core.engine.factors import (
    _ensure_ma_cross_factor,
    build_composite_factor,
    build_factor_frames,
)

# 注册表用 API 口径的类型名（fund），引擎用 `AssetType` 口径（fund_nav）。
REGISTRY_TO_ENGINE = {"stock": "stock", "etf": "etf", "fund": "fund_nav"}
ENGINE_TO_REGISTRY = {v: k for k, v in REGISTRY_TO_ENGINE.items()}

CODES = ["600000.SH", "600004.SH", "600009.SH", "000001.SZ", "000002.SZ"]
FINANCIAL = ("pb", "ep", "roe", "gross_margin", "rev_yoy", "np_yoy")
# `pred` 不由 `build_factor_frames` 产出——它由 `_inject_pred_factor` 从外部分数注入
# （`FactorSpec.composable=False`）。对账时豁免，但要在注释里点名，不许静默略过。
EXTERNALLY_INJECTED = {"pred"}


def _frames(days: int = 160, seed: int = 7):
    """自造 close / am20 / turn20 / volume / 财务宽表（不碰 panel，不触发 CNE 重建）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=days)
    close = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.011, (days, len(CODES))), axis=0),
        index=idx, columns=CODES)
    am20 = pd.DataFrame(rng.uniform(5e7, 5e8, (days, len(CODES))), index=idx, columns=CODES)
    turn20 = pd.DataFrame(rng.uniform(0.005, 0.06, (days, len(CODES))), index=idx, columns=CODES)
    volume = am20 / close
    financial = {n: pd.DataFrame(rng.normal(0, 1, (days, len(CODES))),
                                 index=idx, columns=CODES)
                 for n in FINANCIAL}
    return close, am20, turn20, volume, financial


def _engine_frames(asset_type: str) -> dict[str, pd.DataFrame]:
    close, am20, turn20, volume, financial = _frames()
    return build_factor_frames(
        close, am20, turn20,
        financial=financial if asset_type != "fund_nav" else None,
        asset_type=asset_type,
        volume=None if asset_type == "fund_nav" else volume,
    )


@pytest.mark.parametrize("registry_type", sorted(REGISTRY_TO_ENGINE))
def test_registry_types_are_actually_producible(registry_type: str) -> None:
    """注册表声明「某资产类型可用」⇒ 引擎在该类型下必须真的产出这个键。

    修前唯一违反者：`brk20` × `fund`（`fund_nav` 分支无 `brk20`）。
    """
    produced = set(_engine_frames(REGISTRY_TO_ENGINE[registry_type]))
    declared = {name for name, spec in FACTORS.items()
                if registry_type in spec.types} - EXTERNALLY_INJECTED
    missing = sorted(declared - produced)
    assert missing == [], (
        f"注册表声明 {registry_type} 可用的因子在引擎产出里缺席: {missing}"
        f"（types 与 build_factor_frames 漂移，会先通过前置校验再到引擎抛「未知因子」）")


@pytest.mark.parametrize("registry_type", sorted(REGISTRY_TO_ENGINE))
def test_engine_keys_are_registered(registry_type: str) -> None:
    """反向：引擎产出的每个键必须登记在注册表里（参数化 ma_cross 是动态补齐，豁免）。"""
    produced = set(_engine_frames(REGISTRY_TO_ENGINE[registry_type]))
    dynamic = {n for n in produced if n.startswith("ma_cross") and n not in FACTORS}
    unregistered = sorted(produced - set(FACTORS) - dynamic)
    assert unregistered == [], f"引擎产出但注册表没登记: {unregistered}"


def test_brk20_is_not_offered_for_fund() -> None:
    """突破新高是量价语义，`fund_nav` 分支不产出 ⇒ 不得声明 fund 可用。"""
    assert factor_spec("brk20").types == ("stock", "etf")
    fund_options = {o["name"] for o in factor_options()}
    assert "brk20" in fund_options, "组合编辑器仍应能选它（股票/ETF 用）"
    assert "fund" not in factor_spec("brk20").types


def test_spec_name_matches_dict_key() -> None:
    """`factor_options()` 用 `spec.name`、`known_factor()` 用 dict key，两者必须一致。"""
    assert [(k, v.name) for k, v in FACTORS.items() if k != v.name] == []


def test_fund_composite_with_brk20_is_rejected_before_engine() -> None:
    """端到端的前置校验：场外基金 + brk20 必须被拒（修前放行，到引擎才炸）。"""
    from backend.routers.backtest import _validate_composite_for_universe

    err = _validate_composite_for_universe({"brk20": 1.0}, "场外基金")
    assert err, "场外基金组合里的 brk20 应该被前置校验拒绝"
    assert "brk20" in err and "基金" in err
    # 股票/ETF 侧不受影响
    assert _validate_composite_for_universe({"brk20": 1.0}, "A股") is None
    assert _validate_composite_for_universe({"brk20": 1.0}, "ETF") is None


def test_parametrized_ma_cross_is_computable_but_unregistered() -> None:
    """`ma_cross{fast}_{slow}` 引擎能动态补，注册表没收录（编辑器选不到，属设计缺口）。"""
    close, am20, turn20, _volume, _financial = _frames()
    frames = build_factor_frames(close, am20, turn20, asset_type="stock")
    assert "ma_cross10_120" not in frames
    assert "ma_cross10_120" not in FACTORS
    _ensure_ma_cross_factor(frames, close, "ma_cross10_120")
    assert "ma_cross10_120" in frames
    # 非法参数不补（1 <= fast < slow <= 500）
    for bad in ("ma_cross120_10", "ma_cross0_20", "ma_cross10_900"):
        assert bad not in _ensure_ma_cross_factor({}, close, bad)


def test_composite_path_fills_parametrized_ma_cross() -> None:
    """缺陷 JL 第一处：组合权重里的参数化双均线必须能算出来。

    修前 `build_composite_factor` 拿到的帧里没有 `ma_cross10_120`
    （`_ensure_ma_cross_factor` 只补了单因子 `factor`）⇒ 抛「未知因子」。
    """
    close, am20, turn20, _volume, _financial = _frames()
    frames = build_factor_frames(close, am20, turn20, asset_type="stock")
    _ensure_ma_cross_factor(frames, close, "ma_cross10_120")
    combo = build_composite_factor(
        close, am20, turn20, {"ma_cross10_120": 1.0},
        factor_builder=lambda c, a, t: dict(frames))
    assert combo.shape == close.shape
    assert combo.notna().any().any()


def test_composite_run_backtest_builds_frames_once(monkeypatch) -> None:
    """缺陷 JL 第二处：组合分支复用已建帧，`build_factor_frames` 只跑一次。

    修前 `factor_matrix` 先 `factors = builder(...)`，又把 `builder` 透传给
    `build_composite_factor`（内部第二次 `builder(...)`）⇒ 整份重算。
    """
    calls: list[int] = []
    real = fm.build_factor_frames

    def _counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(fm, "build_factor_frames", _counting)

    from core.engine import run_backtest

    days = 45
    dates = pd.bdate_range("2024-01-02", periods=days)
    rows = []
    for j, code in enumerate(CODES):
        px = 10.0 * (1.0 + 0.004 * j) * np.cumprod(np.full(days, 1.0015))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": px, "high": px * 1.01, "low": px * 0.99, "close": px,
            "turnover": np.full(days, 0.05), "amount": np.full(days, 1e9),
            "am20": np.full(days, 1e9), "turn20": np.full(days, 0.05),
        }))
    frame = pd.concat(rows, ignore_index=True)

    res = run_backtest(
        frame, codes=CODES, factor="composite", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=100_000.0, top_n=2, freq="daily", warmup_days=25,
        slippage_bps=0.0,
        factor_weights={"mom20": 1.0, "vol20": -1.0},
    )
    assert "nav" in res
    assert len(calls) == 1, f"组合路径把因子帧建了 {len(calls)} 次（应为 1 次）"


def test_factor_matrix_source_structure_lock() -> None:
    """源码结构锁：组合分支必须（a）按权重名补齐动态因子、（b）不再透传 builder。"""
    import inspect

    src = inspect.getsource(fm._build_factor_matrix)
    assert "_ensure_ma_cross_factor" in src
    assert "for _w_name in factor_weights" in src, "组合分支必须逐个权重名补齐动态因子"
    assert "factor_builder=builder" not in src, "组合分支不许把 builder 透传（会重算一遍）"
    assert "factor_builder=lambda" in src
