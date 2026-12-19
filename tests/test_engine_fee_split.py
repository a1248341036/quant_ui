"""法定费用分解（缺陷 EZ 正解）的回归测试。

背景：引擎单边费用原写成一个合并费率再套最低佣金
``_fee(金额, 全价费率) = max(金额×全价费率, min_commission)``，
而 A 股的三项法定费用性质不同：

* **佣金**：按金额万分之 2.5，**单笔最低 5 元**（只有这一项有最低额）；
* **印花税**：卖出单边，2023-08-28 起万分之 5（此前千分之一），**没有最低额**；
* **过户费**：双向 0.001%，**没有最低额**，此前**完全不在模型里**。

合并口径把「最低 5 元」兜到了印花税和过户费上 ⇒ 小额卖出单被系统性少收，
净值被高估（引擎默认口径四窗实测 0.39~1.40pp/年）。本测试钉住四条语义：

  1. 分解公式本身（卖出 = 佣金兜底 + 印花税 + 过户费；买入 = 佣金兜底 + 过户费）；
  2. 印花税按**成交日**取税率（跨减半日同一次回测里前后不同）；
  3. 只有「按法定日程解析」时才分解；调用方显式钉死费率 ⇒ 退回合并口径（逐位等于旧行为）；
  4. `statutory_fee_split=False` ⇒ 与 2026-12-06 之前逐位相同（回退通路）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import trading_config
from core.engine import run_backtest
from core.execution import StockExecutionAdapter


# ── 1. 分解公式本身 ──────────────────────────────────────────────

DATES = pd.DatetimeIndex(pd.to_datetime(["2023-08-25", "2023-08-28", "2024-06-03"]))


def _adapter(split: bool = True, base: float | None = None) -> StockExecutionAdapter:
    """最小可用的股票执行器：只为直接调 ``buy_fee`` / ``sell_fee``。"""
    kw: dict = dict(
        codes=["600000.SH"],
        open_mat=np.full((len(DATES), 1), 10.0),
        valid_open=np.ones((len(DATES), 1), dtype=bool),
        am20_mat=np.full((len(DATES), 1), 1e9),
        turnover_mat=np.full((len(DATES), 1), 0.05),
        limit_up=None,
        limit_down=None,
        dates=DATES,
        buy_cost=trading_config.BUY_COST,
        sell_cost=trading_config.sell_cost_series(
            DATES, trading_config.SELL_COST if base is None else base),
        lot_size=100,
        slippage_bps=0.0,
        max_participation=0.1,
        min_commission=5.0,
    )
    if split and base is None:
        kw.update(
            commission_rate=trading_config.SELL_COMMISSION,
            stamp_duty=trading_config.stamp_duty_series(DATES, trading_config.SELL_COST),
            transfer_fee=trading_config.TRANSFER_FEE,
        )
    return StockExecutionAdapter(**kw)


def test_transfer_fee_constant() -> None:
    """过户费必须是 0.001%（双向），且与佣金/印花税分开。"""
    assert trading_config.TRANSFER_FEE == pytest.approx(0.00001)
    assert trading_config.SELL_COMMISSION + trading_config.STAMP_DUTY_SCHEDULE[0][1] == \
        pytest.approx(trading_config.SELL_COST)


def test_stamp_duty_series_sentinel() -> None:
    """印花税分量：默认常量 ⇒ 逐日解析；被显式钉死 ⇒ 0（走合并口径）。"""
    arr = trading_config.stamp_duty_series(DATES, trading_config.SELL_COST)
    assert isinstance(arr, np.ndarray) and arr.shape == (3,)
    assert arr.tolist() == pytest.approx([0.0010, 0.0005, 0.0005])

    assert trading_config.stamp_duty_series(DATES, None).tolist() == pytest.approx(
        [0.0010, 0.0005, 0.0005])
    # 显式改值 ⇒ 不解析（调用方自己负责全价里含什么）
    assert trading_config.stamp_duty_series(DATES, 0.00075) == 0.0


def test_split_formula_matches_statute() -> None:
    """卖出 = max(金额×万2.5, 5) + 金额×印花税 + 金额×过户费。"""
    a = _adapter()
    assert a.fee_split is True
    duty = 0.0005                       # DATES[1] 及之后

    # 小额：佣金被最低额兜住，印花税与过户费**不被兜住**
    amt = 10_000.0
    assert a.sell_fee(amt, 1) == pytest.approx(5.0 + amt * duty + amt * 0.00001)
    assert a.sell_fee(amt, 1) < max(amt * (0.00025 + duty + 0.00001),
                                    a.min_commission) + amt * duty
    # 大额：佣金按率
    amt = 100_000.0
    assert a.sell_fee(amt, 1) == pytest.approx(
        amt * 0.00025 + amt * duty + amt * 0.00001)
    # 买入没有印花税，但有过户费
    assert a.buy_fee(10_000.0) == pytest.approx(5.0 + 10_000.0 * 0.00001)
    assert a.buy_fee(100_000.0) == pytest.approx(25.0 + 100_000.0 * 0.00001)


def test_split_is_per_date() -> None:
    """同一次回测里印花税按成交日取：减半日前后金额相同、费率不同。"""
    a = _adapter()
    amt = 100_000.0
    assert a.sell_fee(amt, 0) - a.sell_fee(amt, 1) == pytest.approx(amt * 0.0005)


def test_merged_path_is_bitwise_legacy() -> None:
    """关掉分解 ⇒ 逐位复现旧口径 ``max(金额×全价费率, 最低佣金)``。"""
    a = _adapter(split=False)
    assert a.fee_split is False
    for idx, rate in ((0, 0.00125), (1, 0.00075), (2, 0.00075)):
        for amt in (1_000.0, 5_000.0, 10_000.0, 66_667.0, 100_000.0):
            assert a.sell_fee(amt, idx) == max(amt * rate, 5.0)
            assert a.buy_fee(amt) == max(amt * trading_config.BUY_COST, 5.0)


def test_zero_amount_charges_nothing() -> None:
    a = _adapter()
    assert a.sell_fee(0.0, 1) == 0.0
    assert a.buy_fee(0.0) == 0.0


# ── 2. 引擎成交侧 ────────────────────────────────────────────────

CODES = ["600000.SH", "600001.SH"]


def _frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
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
    a = np.ones(len(dates))
    b = np.zeros(len(dates))
    b[8:18] = 2.0                      # 中途严格领先 A 换 B ⇒ 产生卖出
    return pd.DataFrame({"600000.SH": a, "600001.SH": b}, index=dates)


def _run(split: bool | None, *, pinned: float | None = None) -> list[dict]:
    dates = pd.bdate_range("2023-08-10", periods=21)   # 含 08-25 与 08-28 两侧
    kw = {} if split is None else {"statutory_fee_split": split}
    res = run_backtest(
        _frame(dates),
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
        buy_cost=trading_config.BUY_COST,
        sell_cost=trading_config.SELL_COST if pinned is None else pinned,
        min_commission=5.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
        **kw,
    )
    return res.get("trades_detail") or []


def _sell_rates(trades: list[dict]) -> list[tuple[str, float]]:
    out = []
    for t in trades:
        if t.get("side") == "sell" and float(t.get("amount", 0.0)) > 0:
            out.append((str(t["date"]), float(t["fee"]) / float(t["amount"])))
    return out


def test_engine_sell_rate_includes_transfer_fee() -> None:
    """引擎真实成交侧：卖出全价必须比「佣金率+印花税」多一档过户费。"""
    rates = _sell_rates(_run(True))
    assert rates, "合成面板必须产生至少一笔卖出"
    for date, rate in rates:
        expect = (trading_config.SELL_COMMISSION
                  + trading_config.stamp_duty_rate(date)
                  + trading_config.TRANSFER_FEE)
        assert rate == pytest.approx(expect, abs=1e-9), date


def test_default_is_split() -> None:
    """默认口径 = 分解：不传参数与显式 True 逐位相同。"""
    a = _run(True)
    b = _run(None)
    assert [t["date"] for t in a] == [t["date"] for t in b]
    assert [float(t["fee"]) for t in a] == pytest.approx([float(t["fee"]) for t in b])


def test_split_off_restores_legacy_fees() -> None:
    """`statutory_fee_split=False` ⇒ 卖出费率回到「佣金率+印花税」，无过户费。"""
    rates = _sell_rates(_run(False))
    assert rates
    for date, rate in rates:
        expect = trading_config.SELL_COMMISSION + trading_config.stamp_duty_rate(date)
        assert rate == pytest.approx(expect, abs=1e-9), date


def test_pinned_rate_disables_split() -> None:
    """调用方显式钉死 sell_cost ⇒ 不分解、不叠加过户费（回退通路）。"""
    rates = _sell_rates(_run(True, pinned=0.001))
    assert rates
    for date, rate in rates:
        assert rate == pytest.approx(0.001, abs=1e-9), date
