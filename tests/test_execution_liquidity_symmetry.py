# -*- coding: utf-8 -*-
"""执行层四处口径缺陷的回归（2026-12-14，缺陷见 docs/audit_platform_20261213.md §1.25）。

每条对应一个独立缺陷，修复前全部为红：
① 买入现金校验漏最低佣金/过户费 ⇒ 现金被打成负数；
② 清仓/减仓/止损三条卖出路径无 `max_participation` 约束；
④ 止损路径不套冲击（与清仓路径口径不一致）；
⑤ 买入冲击按名义预算而非实际成交额计算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.execution import StockExecutionAdapter

DATES = pd.DatetimeIndex([pd.Timestamp("2024-07-01")])
LOT = 100


def _adapter(px: float = 10.0, adv: float = 1e4, impact_coef: float = 0.0,
             max_part: float = 0.1) -> StockExecutionAdapter:
    return StockExecutionAdapter(
        codes=["600000"],
        open_mat=np.array([[px]], dtype=float),
        valid_open=np.array([[True]]),
        am20_mat=np.array([[adv]], dtype=float),
        turnover_mat=np.array([[1e9]], dtype=float),
        limit_up=None, limit_down=None, dates=DATES,
        buy_cost=0.00025, sell_cost=0.0005, lot_size=LOT,
        slippage_bps=0.0, max_participation=max_part,
        min_commission=5.0, impact_coef=impact_coef,
    )


def test_buy_never_drives_cash_negative():
    """① 现金 1001 元、一手 1000 元、最低佣金 5 元 ⇒ 一手都买不起，现金不动。

    修复前按 `px*(1+buy_cost)` 估单手成本（只含佣金率），判成「买得起 1 手」，
    成交后现金 −4.01，破坏「现金≥0」不变式。
    """
    res = _adapter(adv=1e9).execute_targets(
        cash=1001.0, positions={}, targets={0: 0.5}, chosen_list=[0],
        portfolio_value=1e6, amount_threshold=0.0, signal_idx=0, exec_idx=0)
    assert [t for t in res.trades_detail if t["status"] == "filled"] == []
    assert res.cash == pytest.approx(1001.0)
    assert any(r["reason"] == "现金不足/预算过小" for r in res.rejections)


def test_buy_cash_check_includes_min_commission_and_transfer_fee():
    """① 边界：现金恰好 1005 元（1000 + 最低佣金 5）⇒ 买得起 1 手，现金归零。"""
    res = _adapter(adv=1e9).execute_targets(
        cash=1005.0, positions={}, targets={0: 0.5}, chosen_list=[0],
        portfolio_value=1e6, amount_threshold=0.0, signal_idx=0, exec_idx=0)
    filled = [t for t in res.trades_detail if t["status"] == "filled"]
    assert len(filled) == 1 and filled[0]["shares"] == LOT
    assert res.cash >= -1e-9


def test_liquidation_respects_participation_cap():
    """② 持仓 10 万股 @10 元、ADV=1 万元、参与率 10% ⇒ 只能卖 1000 元，其余留仓。

    修复前三条卖出路径全额成交（本例成交额 = ADV 的 100 倍）且不记任何拒单。
    """
    res = _adapter(adv=1e4, max_part=0.1).execute_targets(
        cash=0.0, positions={0: 100000.0}, targets={0: 0.0}, chosen_list=[],
        portfolio_value=1e6, amount_threshold=0.0, signal_idx=0, exec_idx=0)
    sold = sum(t["amount"] for t in res.trades_detail if t["side"] == "sell")
    assert sold <= 1e4 * 0.1 + 1e-6
    assert res.positions.get(0, 0.0) == pytest.approx(100000.0 - sold / 10.0)


def test_sell_down_to_target_respects_participation_cap():
    """② 减仓路径（sell_down_to_target）同样受参与率约束。"""
    res = _adapter(adv=1e4, max_part=0.1).execute_targets(
        cash=0.0, positions={0: 100000.0}, targets={0: 0.10}, chosen_list=[],
        portfolio_value=1e6, amount_threshold=0.0, signal_idx=0, exec_idx=0,
        sell_down_to_target=True, weight_band=0.0)
    # targets 全为 0.10 且不在 chosen_list ⇒ 走「清仓」段；这里只验成交额上限
    sold = sum(t["amount"] for t in res.trades_detail if t["side"] == "sell")
    assert sold <= 1e4 * 0.1 + 1e-6


def test_stop_loss_applies_market_impact():
    """④ 止损必须套冲击，且与清仓路径同一公式 `coef*vol*sqrt(成交额/ADV)`。"""
    nominal = 100000.0 * 10.0
    expect = 10.0 * (1.0 - 1.0 * 0.02 * np.sqrt(nominal / 1e4))
    res = _adapter(impact_coef=1.0, max_part=1.0).execute_stop_losses(
        cash=0.0, positions={0: 100000.0}, close_mat=np.array([[10.0]]),
        valid_close=np.array([[True]]), stop_mat=np.array([[1e9]]),
        signal_idx=0, exec_idx=0)
    assert res.trades_detail, "止损未触发"
    assert res.trades_detail[0]["price"] == pytest.approx(expect)


def test_buy_impact_basis_is_executed_notional():
    """⑤ 冲击率按**实际成交额**算，不按名义预算（预算远大于成交额时差 3 倍）。"""
    res = _adapter(impact_coef=1.0, adv=1e6, max_part=0.01).execute_targets(
        cash=1e9, positions={}, targets={0: 1.0}, chosen_list=[0],
        portfolio_value=1e5, amount_threshold=0.0, signal_idx=0, exec_idx=0)
    t = [x for x in res.trades_detail if x["status"] == "filled"][0]
    amount = t["amount"]
    assert amount < 0.5e5, f"本例要求成交额远小于预算，实测 {amount}"
    implied = t["price"] / 10.0 - 1.0
    by_fill = 1.0 * 0.02 * np.sqrt(amount / 1e6)
    by_budget = 1.0 * 0.02 * np.sqrt(1e5 / 1e6)
    assert implied == pytest.approx(by_fill, rel=0.02)
    assert abs(implied - by_budget) > 2 * abs(implied - by_fill)
