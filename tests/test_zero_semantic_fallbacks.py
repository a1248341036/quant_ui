# -*- coding: utf-8 -*-
"""「0.0 / 0 有语义」的旋钮不许被 `or <默认>` 抹掉（缺陷 FV）。

同一族在仓库里反复出现（AGENTS 红线 2 已记 `position_scale` / `equity_weight` 两例，
缺陷 FR 记 `regime_scale` 第三例）。本条收口的是**整数 0 与成本 0.0** 四个落点：

1. ``core/engine/result.py`` / ``core/engine/simulate.py`` 的 ``short_n or top_n``：
   显式 ``short_n=0``（不要空腿）被抹成整条 ``top_n`` 空腿 ⇒ 用户要纯多头，
   拿到的是满额多空对冲（净敞口被悄悄做成 0）。
2. ``backend/lab_runner.py`` 的 ``buy_cost`` / ``sell_cost`` / ``slippage_bps``：
   显式传 0.0（零成本 A/B，§70.32 的正式实验口径）被换回默认万 2.5 / 万 12.5
   ⇒ 「跑了两遍同一件事」且两条臂逐位相同，看起来像「成本不影响结果」。
3. ``core/paper/rebalance.py`` 的 ``warmup_days or 400``：显式 0（不预热）被换成
   400 天，账户重放起点静默前移。

判定口径（纪律 92）：回落值是否等于 0/0.0 **且** 该键的 0/0.0 是否有业务语义。
是 ⇒ 只允许 ``is None`` 判定，禁止 ``or``。本文件后半是结构守卫，
这些写法一旦复发就 fail。
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import CODES, END, START
from core.engine import latest_signals, run_backtest

ROOT = Path(__file__).resolve().parents[1]


# ─────────────────────────── 预览路径（latest_signals） ───────────────────────────
def _preview_panel() -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    rows = []
    for code, slope, base in (("000001", +0.02, 10.0), ("000002", -0.02, 30.0),
                             ("000003", +0.005, 20.0)):
        path = base * np.cumprod(np.full(len(idx), 1 + slope))
        for d, c in zip(idx, path):
            rows.append({"date": d, "code": code, "close": c, "open": c, "high": c,
                         "low": c, "volume": 1e6, "amount": 1e8, "am20": 1e8,
                         "turn20": 0.02, "turnover": 0.02, "adjfactor": 1.0})
    return pd.DataFrame(rows)


PCODES = ["000001", "000002", "000003"]


def test_preview_short_n_zero_means_no_short_leg():
    sig, _ = latest_signals(_preview_panel(), PCODES, "mom20", False, top_n=1,
                            long_short=True, short_n=0)
    assert set(sig["side"]) == {"多"}, "short_n=0 应当只要多头腿，实测出现了空腿"
    assert len(sig) == 1


def test_preview_short_n_none_still_defaults_to_top_n():
    """不传 short_n 的行为一个字节都不变（向后兼容硬要求）。"""
    sig, _ = latest_signals(_preview_panel(), PCODES, "mom20", False, top_n=1,
                            long_short=True, short_n=None)
    assert set(sig["side"]) == {"多", "空"}
    assert len(sig) == 2


def test_preview_short_n_two_limits_short_leg():
    sig, _ = latest_signals(_preview_panel(), PCODES, "mom20", False, top_n=1,
                            long_short=True, short_n=2)
    assert int((sig["side"] == "空").sum()) == 2   # 3 只候选，多头占 1，空腿取最低 2 只


# ─────────────────────────── 回测路径（simulate） ───────────────────────────
def _scores(panel):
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


def _min_shares(res) -> float:
    vals = [float(v) for h in res["positions_history"] for v in h.values()]
    return min(vals) if vals else 0.0


def test_engine_short_n_zero_has_no_short_position(panel):
    res = _run(panel, long_short=True, short_n=0)
    assert _min_shares(res) >= 0.0, "short_n=0 仍然建了空头持仓"
    # 修前 short_count 回落到 top_n、且 `ordered_sel[-0:]` 取到整条全序 ⇒ 空腿把
    # 多头名单也一起空了。修后必须与「整条空腿」那条臂明显不同（读数真的动了）。
    hedged = _run(panel, long_short=True, short_n=None)
    assert not np.allclose(res["nav"].to_numpy(float), hedged["nav"].to_numpy(float))
    assert _min_shares(hedged) < 0.0


def test_engine_short_n_none_creates_short_leg(panel):
    res = _run(panel, long_short=True, short_n=None)
    assert _min_shares(res) < 0.0, "long_short=True 且不传 short_n 应当有空头持仓"


# ─────────────────────────── 结构守卫（复发即 fail） ───────────────────────────
def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize("rel,pattern", [
    ("core/engine/result.py", "short_count = short_n or"),
    ("core/engine/simulate.py", "short_count = short_n or"),
    ("backend/lab_runner.py", 'buy_cost=float(cfg.get("buy_cost", trading_config.BUY_COST) or'),
    ("backend/lab_runner.py", 'sell_cost=float(cfg.get("sell_cost", trading_config.SELL_COST) or'),
    ("backend/lab_runner.py", 'slippage_bps=float(cfg.get("slippage_bps", trading_config.SLIPPAGE_BPS) or'),
    ("core/paper/rebalance.py", 'warmup_days = int(risk.get("warmup_days", 400) or 400)'),
])
def test_or_fallback_not_reintroduced(rel, pattern):
    assert pattern not in _src(rel), (
        f"{rel} 里又出现了 0-有语义键的 `or` 回落：{pattern}\n"
        "改用 `x is None` 判定（纪律 92 / 缺陷 FV）")
