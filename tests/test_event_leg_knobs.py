"""缺陷 GH / docs §70.110：事件腿（事件驱动引擎 + Brinson 归因）的旋钮落地。

背景：`/api/backtest/attribution` 的 `AttributionRequest` 是从主回测页照抄的请求模型，
于是带进了 4 个事件腿**做不到**的旋钮：
  - `max_weight` 是**策略类的类属性**（`core/event_engine/strategies.py:14/65`，由
    `on_bar` 里的 `self.max_weight` 读取），不在 `run_event_backtest` 签名里
    ⇒ 修前「输入框保存成功、归因表一位不变」（纪律 63）；
  - `amount_q` / `affordable` / `cash_mode` 在事件腿**结构性无对应物**（候选域由策略
    决定、只有现金账本一条撮合路）⇒ 静默丢弃。

本文件的守卫：
1. `max_weight` 必须真的送到策略类上（动态子类），且覆盖值等于类默认时零差异；
2. 原策略类不许被改动（它来自用户临时模块，改了会污染下一次请求）；
3. 结构性不支持的旋钮必须出现在常量表里、逐项有原因，并被 `caliber` 带回响应；
4. 调用点结构守卫：`max_weight=req.max_weight` 与 `"caliber": caliber` 必须在源码里
   （只改默认值不传参 = 空转，缺陷 ET/FB 的同型坑）。
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from backend.routers import backtest as bt
from core.event_engine.context import EventStrategy
from core.event_engine.runner import run_event_backtest


class _FixedWeight(EventStrategy):
    """空仓时按 `self.max_weight` 买两只：让 max_weight 直接决定净值。"""

    max_weight = 0.30
    top_n = 2

    def on_bar(self, ctx, bar):
        held = {c for c, s in ctx.positions.items() if s > 0}
        tradable = [c for c in bar.tradable if c not in held]
        for code in sorted(tradable)[: max(0, 2 - len(held))]:
            ctx.order_target_pct(code, self.max_weight)


class _NoWeightKnob(EventStrategy):
    """没有 `max_weight` 类属性的策略（用户代码里很常见）。"""

    def on_bar(self, ctx, bar):
        return None


def _synth_panel(n_codes: int = 6, n_days: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    rows = []
    for k in range(n_codes):
        code = f"{k + 1:06d}.SZ"
        px = 10.0 + k
        rets = rng.normal(0.0006, 0.012, n_days)
        for i, day in enumerate(dates):
            px = max(1.0, px * (1.0 + rets[i]))
            rows.append({
                "date": day, "code": code,
                "open": px, "close": px * 1.001,
                "turnover": 1.0, "am20": 1e9,
            })
    return pd.DataFrame(rows)


def _run(panel: pd.DataFrame, strategy_class) -> np.ndarray:
    res = run_event_backtest(
        panel=panel, codes=sorted(panel["code"].unique()),
        strategy_class=strategy_class,
        start=str(panel["date"].min().date()), end=str(panel["date"].max().date()),
        capital=1_000_000, limit_flags=False, lot_size=100,
        adjust_corporate_actions=False,
    )
    return np.asarray(res["nav"], dtype=float)


def _req(**kw) -> bt.AttributionRequest:
    base = dict(code="", strategy="demo", start="2024-01-01", end="2024-06-30")
    return bt.AttributionRequest(**{**base, **kw})


# ── 1. 结构性不支持的旋钮：常量表 + 逐项原因（纪律 73）──────────────
def test_unsupported_knob_table_is_complete_and_reasoned():
    table = bt.EVENT_LEG_UNSUPPORTED_KNOBS
    assert set(table) == {"amount_q", "affordable", "cash_mode"}
    for key, (engine_side, reason) in table.items():
        assert engine_side and reason, key
        assert len(reason) >= 20, f"{key} 的原因太短，等于没写"
    # amount_q 的原因必须能指到已定位缺陷（否则下一个人会以为它是「没实现」）
    assert "FH" in table["amount_q"][1]


def test_applied_knob_table_matches_engine_signature():
    """「确实生效」的旋钮每一个都必须是 run_event_backtest 的形参（防手挑漏项）。"""
    params = set(inspect.signature(run_event_backtest).parameters)
    for key in bt.EVENT_LEG_APPLIED_KNOBS:
        assert key in params, key


# ── 2. max_weight 的落地路径 ────────────────────────────────────
def test_knob_none_returns_same_class():
    assert bt._event_strategy_with_knobs(_FixedWeight, None) is _FixedWeight


def test_knob_overrides_class_attribute_without_touching_original():
    sub = bt._event_strategy_with_knobs(_FixedWeight, 0.10)
    assert issubclass(sub, _FixedWeight) and sub is not _FixedWeight
    assert sub.max_weight == pytest.approx(0.10)
    assert _FixedWeight.max_weight == pytest.approx(0.30)  # 原类未被改动
    instance = sub()
    assert instance.max_weight == pytest.approx(0.10)  # on_bar 里 self.max_weight 拿到新值


def test_knob_ignored_when_strategy_has_no_such_attribute():
    assert bt._event_strategy_with_knobs(_NoWeightKnob, 0.10) is _NoWeightKnob


def test_max_weight_really_changes_the_nav():
    """语义守卫：0.10 与类默认 0.30 必须给出不同净值。"""
    panel = _synth_panel()
    base = _run(panel, _FixedWeight)
    loosened = _run(panel, bt._event_strategy_with_knobs(_FixedWeight, 0.10))
    assert np.nanmax(np.abs(loosened - base)) > 1e-6


def test_override_with_class_default_is_bit_identical():
    """覆盖值 == 类默认时不许引入任何差异（守卫「探针接错变量」的假阳性）。"""
    panel = _synth_panel()
    base = _run(panel, _FixedWeight)
    same = _run(panel, bt._event_strategy_with_knobs(_FixedWeight, 0.30))
    assert np.nanmax(np.abs(same - base)) == 0.0


# ── 3. 口径清单随读数走 ────────────────────────────────────────
# 形状与主回测页统一（缺陷 KC / §70.178）：`rules` / `forced` / `unsupported`(字符串)
# 三个入口共用一套，不再有事件腿私有的 `applied` 字典。
def test_caliber_reports_applied_and_unsupported():
    cal = bt._event_leg_caliber(_req(max_weight=0.15), _FixedWeight)
    assert cal["schema"] == bt.CALIBER_SCHEMA
    assert cal["leg"] == "event" and cal["leg_label"] == "事件策略腿"
    # 事件引擎只有现金账本一条撮合路（GH 已定位），画像必须自己说出来
    assert cal["branch"] == "cash"
    assert cal["rules"]["max_weight"]["value"] == pytest.approx(0.15)
    assert cal["rules"]["max_weight"]["delivered"] is True
    assert cal["rules"]["capital"]["value"] == pytest.approx(bt.trading_config.COMPARE_CAPITAL)
    assert set(cal["unsupported"]) == {"amount_q", "affordable", "cash_mode"}
    # 理由一律是字符串（与 `/backtest` 同类型），且带引擎侧口径
    assert all(isinstance(v, str) and "｜" in v for v in cal["unsupported"].values())


def test_caliber_reports_unwired_max_weight_per_strategy():
    """策略类没有该属性时，max_weight 进 unsupported 而不是静默忽略。"""
    cal = bt._event_leg_caliber(_req(max_weight=0.15), _NoWeightKnob)
    assert "max_weight" in cal["unsupported"]
    assert cal["rules"]["max_weight"]["delivered"] is False
    assert "max_weight" in cal["not_delivered"]


def test_caliber_marks_engine_default_when_not_set():
    """请求没给 max_weight 时必须能区分「没设，吃类默认」与「显式设成默认值」。"""
    cal = bt._event_leg_caliber(_req(), _FixedWeight)
    assert cal["rules"]["max_weight"]["value"] == pytest.approx(_FixedWeight.max_weight)
    assert cal["rules"]["max_weight"]["explicit"] is False
    assert cal["forced"]["max_weight"]["requested"] is None
    assert "类属性默认值" in cal["forced"]["max_weight"]["reason"]


# ── 4. 调用点结构守卫（纪律 59：只改默认值不传参 = 空转）────────────
def test_endpoint_wires_knob_and_returns_caliber():
    src = inspect.getsource(bt.backtest_attribution)
    assert "max_weight=req.max_weight" in src
    assert "strategy_class=strategy_class" in src
    assert '"caliber": caliber' in src
