# -*- coding: utf-8 -*-
"""position_scale（策略仓位）与 suggest_equity_weight（回撤反推仓位）。

契约：
- 默认 1.0：行为与历史回测逐位一致（向后兼容）；
- < 1.0：持仓市值占组合总值比例 ≈ scale，其余为现金；
- 0.0：全部空仓，净值恒 1（不吃任何收益也不吃亏损）；
- 越界值被夹到 [0, 1]；
- suggest_equity_weight 按 目标回撤 / 满仓历史回撤 线性反推。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import CODES, END, START
from core.engine import run_backtest
from core.paper import DEFAULT_RISK, suggest_equity_weight
from core.paper.allocation import resolve_position_scale


def _scores(panel):
    """固定分数梯度：末位代码分最高。"""
    dts = sorted(panel["date"].unique())
    vals = {c: float(i + 1) for i, c in enumerate(CODES)}
    return pd.DataFrame({c: [vals[c]] * len(dts) for c in CODES},
                        index=pd.DatetimeIndex(dts))


def _run(panel, **kw):
    return run_backtest(
        panel=panel, codes=CODES, factor="pred", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        external_scores=_scores(panel), amount_q=0.0,
        buy_cost=0.0, sell_cost=0.0, **kw)


def _invested_ratio(res) -> float:
    """最后一日的持仓市值 / 组合总值。"""
    w = res["weight_history"][-1]
    return float(sum(v for v in w.values() if v > 0))


def test_default_scale_matches_legacy(panel):
    """不传 position_scale 与显式 1.0 完全一致（向后兼容硬要求）。"""
    a = _run(panel)
    b = _run(panel, position_scale=1.0)
    assert np.allclose(a["nav"].to_numpy(float), b["nav"].to_numpy(float))


def test_half_scale_halves_invested_ratio(panel):
    """scale=0.5 + band=0 → 持仓占比约 50%（整手取整略低）。

    注意必须同时把 weight_band 归零：默认 band=0.15 允许仓位在
    目标 ±15% 内漂移（0.5 → 最多 0.575），那是容差带的正常行为。
    """
    full = _invested_ratio(_run(panel, weight_band=0.0))
    half = _invested_ratio(_run(panel, position_scale=0.5, weight_band=0.0))
    assert full == pytest.approx(1.0, abs=1e-2)  # 整手向上取整会略欠一点
    assert 0.45 <= half <= 0.52


def test_half_scale_with_default_band_stays_near_target(panel):
    """默认 band=0.15 下仓位只在该容差内漂移，不会回到满仓。"""
    half = _invested_ratio(_run(panel, position_scale=0.5))
    assert 0.40 <= half <= 0.58


def test_zero_scale_stays_in_cash(panel):
    res = _run(panel, position_scale=0.0)
    assert _invested_ratio(res) == pytest.approx(0.0, abs=1e-9)
    nav = res["nav"].to_numpy(float)
    assert np.allclose(nav, nav[0])  # 全程空仓，净值不动


def test_scale_out_of_range_is_clamped(panel):
    """>1 夹到 1，<0 夹到 0；不抛错。"""
    over = _run(panel, position_scale=5.0)
    full = _run(panel)
    assert np.allclose(over["nav"].to_numpy(float), full["nav"].to_numpy(float))
    neg = _run(panel, position_scale=-3.0)
    assert _invested_ratio(neg) == pytest.approx(0.0, abs=1e-9)


def test_suggest_equity_weight_linear():
    assert suggest_equity_weight(0.15, hist_max_drawdown=0.30) == pytest.approx(0.5)
    assert suggest_equity_weight(0.30, hist_max_drawdown=0.30) == pytest.approx(1.0)
    # 超过满仓历史回撤 → 夹到 1.0（不可能放大仓位）
    assert suggest_equity_weight(0.90, hist_max_drawdown=0.30) == pytest.approx(1.0)


def test_suggest_equity_weight_defaults_from_config():
    w = suggest_equity_weight(0.20)
    assert w == pytest.approx(0.20 / DEFAULT_RISK["hist_max_drawdown"], abs=1e-4)
    assert 0.0 < w <= 1.0


def test_suggest_equity_weight_rejects_bad_input():
    with pytest.raises(ValueError):
        suggest_equity_weight(0.0)
    with pytest.raises(ValueError):
        suggest_equity_weight(0.1, hist_max_drawdown=0.0)


def test_default_risk_has_equity_weight():
    """配置中心必须有该键且默认满仓。"""
    assert DEFAULT_RISK["equity_weight"] == 1.0
    assert DEFAULT_RISK["hist_max_drawdown"] > 0


def test_default_risk_enables_reject_fallback():
    """模拟盘默认开启拒单顺延补位。

    这是降仓位时的容量解药：5 万 + top20 + 0.7 仓时每票预算约 1750 元，
    大量标的一手即超预算，不开补位实际仓位只有 64.6%（目标 70%）——
    仓位承诺被结构性封顶，而且不报错。2026-11-29 实测：6 年 18.39%→22.18%、
    夏普 1.012→1.104；OOS 6.48%→10.98%。满仓时几乎无影响，故默认开。
    """
    assert DEFAULT_RISK["reject_fallback"] is True


def test_resolve_position_scale_mapping():
    """账户 risk_config → 引擎 position_scale 的唯一映射入口。

    这条最容易静默失效：账户建好、配置写了、但引擎没收到参数，仓位永远 100%
    且不会报错。历史上 `risk.get(..., 1.0) or 1.0` 把 0.0 变成 1.0 踩过两次。
    """
    assert resolve_position_scale(None) == 1.0
    assert resolve_position_scale({}) == 1.0
    assert resolve_position_scale({"equity_weight": None}) == 1.0
    assert resolve_position_scale({"equity_weight": 0.7}) == pytest.approx(0.7)
    assert resolve_position_scale({"equity_weight": 0.0}) == 0.0  # 关键：不能变 1.0
    assert resolve_position_scale({"equity_weight": 1.5}) == 1.0
    assert resolve_position_scale({"equity_weight": -2.0}) == 0.0
    # 其他键不影响
    assert resolve_position_scale({"weight_band": 0.2}) == 1.0
