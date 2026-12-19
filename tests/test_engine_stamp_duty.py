"""卖出印花税按法定分段（缺陷 EY 正解）的回归测试。

背景：`trading_config.SELL_COST = 0.00125` 是「卖出佣金万2.5 + 印花税万10」的常数全价，
而印花税**由法定调整过一次**：2023-08-28 起由千分之一减半至万分之五
⇒ 该日之后每一元卖出多扣 0.0005。本仓库全部可信窗口都在 2023-05 之后
（4 窗 A/B：年化 +2.80~+5.96pp、年费率降 1.68~3.13pp，4/4 窗同向、4/4 窗 HAC |t|≥2）。

修复用**逐日费率数组**而不是把常数改成 0.00075：2023-05-01~2023-08-25 那段仍是万10，
一律按万5 处理会凭空高估这 80 天。本测试钉住三条语义：
  1. `STAMP_DUTY_SCHEDULE` 的分段边界（含减半日当天）；
  2. `sell_cost_series` 的哨兵语义：默认常量 ⇒ 按日期解析，显式改值 ⇒ 原样使用；
  3. 引擎真实成交侧：同一次回测里，减半日**之前**的卖出按万10 扣、**之后**按万5 扣，
     且 `statutory_stamp_duty=False` 时全程按万10（旧口径可复现）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import trading_config
from core.engine import run_backtest


# ── 1. 法定分段本身 ──────────────────────────────────────────────

def test_stamp_duty_schedule_boundaries() -> None:
    """减半日必须精确落在 2023-08-28，前后各一天读数不同。"""
    assert trading_config.stamp_duty_rate("2023-08-25") == pytest.approx(0.0010)
    assert trading_config.stamp_duty_rate("2023-08-28") == pytest.approx(0.0005)
    assert trading_config.stamp_duty_rate("2023-08-29") == pytest.approx(0.0005)
    assert trading_config.stamp_duty_rate("2015-01-05") == pytest.approx(0.0010)
    assert trading_config.stamp_duty_rate(pd.Timestamp("2026-06-30")) == pytest.approx(0.0005)


def test_sell_cost_at_adds_commission() -> None:
    """卖出全价 = 佣金万2.5 + 当日法定印花税。"""
    assert trading_config.sell_cost_at("2023-08-25") == pytest.approx(0.00125)
    assert trading_config.sell_cost_at("2024-01-02") == pytest.approx(0.00075)
    # 旧常量必须仍等于减半前的全价（大量哨兵比较依赖这一点）
    assert trading_config.SELL_COST == pytest.approx(0.00125)


def test_sell_cost_series_sentinel() -> None:
    """默认常量/None ⇒ 按日期解析；显式改值 ⇒ 原样返回标量。"""
    dates = pd.DatetimeIndex(["2023-08-25", "2023-08-28", "2024-06-03"])

    arr = trading_config.sell_cost_series(dates, None)
    assert isinstance(arr, np.ndarray) and arr.shape == (3,)
    assert arr.tolist() == pytest.approx([0.00125, 0.00075, 0.00075])

    # 传默认常量（= 调用方没改费率）同样走解析
    arr2 = trading_config.sell_cost_series(dates, trading_config.SELL_COST)
    assert np.array_equal(arr, arr2)

    # 显式钉死 ⇒ 不解析（旧口径/自定义费率由调用方负责）
    assert trading_config.sell_cost_series(dates, 0.0) == 0.0
    assert trading_config.sell_cost_series(dates, 0.00075) == pytest.approx(0.00075)


# ── 2. 引擎成交侧 ────────────────────────────────────────────────

CODES = ["600000.SH", "600001.SH"]


def _frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """两只同价票（价 10 元、成交额/换手恒定），只为让 fee/amount 直接读到费率。"""
    rows = []
    for code in CODES:
        closes = np.full(len(dates), 10.0)
        rows.append(pd.DataFrame({
            "date": dates,
            "code": code,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "turnover": np.full(len(dates), 0.05),
            "amount": np.full(len(dates), 1e9),
            "am20": np.full(len(dates), 1e9),
            "turn20": np.full(len(dates), 0.05),
        }))
    return pd.concat(rows, ignore_index=True)


def _scores(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """A 领先 → 中途换 B（减半日**之前**卖出）→ 再换回 A（减半日**之后**卖出）。"""
    a = np.ones(len(dates))
    b = np.zeros(len(dates))
    b[8:18] = 2.0          # B 在 8..17 严格领先 A ⇒ 第 9 天卖 A，第 19 天卖 B
    b[:8] = 0.0
    b[18:] = 0.0
    return pd.DataFrame({"600000.SH": a, "600001.SH": b}, index=dates)


def _run(statutory: bool | None, sell_cost: float | None = None) -> list[dict]:
    dates = pd.bdate_range("2023-08-10", periods=21)   # 含 08-25 与 08-28 两侧
    frame = _frame(dates)
    kw = {} if statutory is None else {"statutory_stamp_duty": statutory}
    res = run_backtest(
        frame,
        codes=CODES,
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=1,
        freq="daily",
        warmup_days=0,
        external_scores=_scores(dates),
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=trading_config.SELL_COST if sell_cost is None else sell_cost,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
        **kw,
    )
    detail = res.get("trades_detail") or []
    return [t for t in detail if t.get("side") == "sell" and float(t.get("fee", 0.0)) > 0]


def _rate(sell: dict) -> float:
    return float(sell["fee"]) / float(sell["amount"])


def test_engine_charges_schedule_by_trade_date() -> None:
    """同一次回测里跨越减半日：之前按万12.5+过户费、之后按万7.5+过户费。

    注：缺陷 EZ（§70.77）修好后，每元卖出额外含 0.001% 过户费（双向），
    因此全价从 0.00125/0.00075 变为 0.00126/0.00076——印花税分量的**差额**不变。
    """
    sells = _run(statutory=True)
    assert sells, "合成面板必须产生至少一笔卖出"

    before = [t for t in sells if pd.Timestamp(t["date"]) < pd.Timestamp("2023-08-28")]
    after = [t for t in sells if pd.Timestamp(t["date"]) >= pd.Timestamp("2023-08-28")]
    assert before and after, [t["date"] for t in sells]

    for t in before:
        assert _rate(t) == pytest.approx(0.00126, abs=1e-9), t["date"]
    for t in after:
        assert _rate(t) == pytest.approx(0.00076, abs=1e-9), t["date"]


def test_legacy_flat_rate_reproducible() -> None:
    """`statutory_stamp_duty=False` 必须逐位复现旧口径（全程万12.5）。"""
    sells = _run(statutory=False)
    assert sells
    for t in sells:
        assert _rate(t) == pytest.approx(0.00125, abs=1e-9), t["date"]


def test_explicit_rate_disables_schedule() -> None:
    """调用方显式钉死费率时不得被日程表覆盖（回退通路）。"""
    sells = _run(statutory=True, sell_cost=0.001)
    assert sells
    for t in sells:
        assert _rate(t) == pytest.approx(0.001, abs=1e-9), t["date"]


def test_default_is_statutory() -> None:
    """默认口径 = 按法定日程：不传参数与显式 True 逐位相同。"""
    a = _run(statutory=True)
    b = _run(statutory=None)
    assert [t["date"] for t in a] == [t["date"] for t in b]
    assert [float(t["fee"]) for t in a] == pytest.approx([float(t["fee"]) for t in b])
