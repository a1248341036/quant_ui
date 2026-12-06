"""成本 / 换手读数装配（缺陷 HP，§70.141）。

**一条实现，两个引擎共用**：主引擎（`core.engine.result`，现金逐笔配对支路 +
权重向量支路）与事件腿（`core.event_engine.runner`）。

为什么收口成一个函数（纪律 116 / 141）：

1. 成本只有一份实现，在撮合层（`core.engine.simulate` 的 `trades[*]["fee"]` /
   `core.event_engine.context` 的 `fills[*]["fee"]`）。这里**只做汇总**，不重算。
2. 换手的分母只有一种选法（净值天数，不是 `trades` 行数，见纪律 140）。事件腿
   与主引擎的 `trades` 都只在**有成交的日子**追加一行，拿行数当分母会把日均换手
   放大数倍；写成两份实现必然只修好其中一份（HL/HO/HP 已经是同族第三次）。
3. 「成本与换手是一条读数」（纪律 139）：`fee_annual_pct` 与 `turnover_annual`
   必须同时出现，缺一个就把「不交易」读成「降本成功」。

缺少费用列 / 换手列时**不补 0.0**，而是落 `None` + `*_available=False`
（纪律 134：结构性缺列 ≠ 该量为零）。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# 交易日年化基数：与 §70.32 的事后分账同源（不是日历天，见纪律 BB）。
TRADING_DAYS_PER_YEAR = 244.0


def _numeric(x: Any) -> pd.Series | None:
    """把列 / 列表 / Series 归一成 float Series（保留 NaN，不做填充）。"""
    if x is None:
        return None
    s = x if isinstance(x, pd.Series) else pd.Series(list(x), dtype="object")
    if not len(s):
        return None
    return pd.to_numeric(s, errors="coerce")


def build_cost_report(
    *,
    nav_days: int,
    capital: float,
    fees: Any = None,
    fee_dates: Any = None,
    turnover: Any = None,
    borrow_fee_total: float = 0.0,
) -> dict:
    """按撮合层已写好的费用 / 换手序列装配成本读数。

    参数
    ----
    nav_days : 净值观测天数（**换手与年化的唯一分母**）。
    capital : 初始资本（`fee_annual_pct` 的分母，与事后分账同源）。
    fees : 逐笔（或逐日）费用金额序列；`None` 表示该引擎没有费用明细。
    fee_dates : 与 `fees` 对齐的成交日期；给了就按**不同日期**数 `fee_days`
        （事件腿的 `trades_detail` 是逐笔成交，按行数会数成「笔数」）。
    turnover : 逐调仓日单边换手序列（`trades[*]["turnover"]` 语义）。
    borrow_fee_total : 融券费（只 `long_short` 支路有），单列不并入 `fee_total`。
    """
    nav_days = int(nav_days or 0)
    fee_vals = _numeric(fees)
    turn_vals = _numeric(turnover)

    fee_total = float(fee_vals.fillna(0.0).sum()) if fee_vals is not None else 0.0
    if fee_vals is not None and fee_dates is not None:
        _dd = pd.Series(list(fee_dates))
        if len(_dd) == len(fee_vals):
            _paid = _dd[(fee_vals.fillna(0.0) != 0.0).to_numpy()]
            fee_days = int(_paid.nunique())
        else:  # 长度对不上 → 退回按行数数，并保持「不是零」语义
            fee_days = int((fee_vals.fillna(0.0) != 0.0).sum())
    elif fee_vals is not None:
        fee_days = int((fee_vals.fillna(0.0) != 0.0).sum())
    else:
        fee_days = 0

    years = float(nav_days / TRADING_DAYS_PER_YEAR) if nav_days else 0.0
    _cap = float(capital or 0.0)
    cost: dict = {
        "fee_total": fee_total,
        "borrow_fee_total": float(borrow_fee_total or 0.0),
        "fee_days": fee_days,
        "years": years,
        "fee_annual_pct": (fee_total / _cap / years * 100.0
                           if _cap > 0 and years > 0 else float("nan")),
    }
    cost["fee_annual_pct_incl_borrow"] = (
        (fee_total + cost["borrow_fee_total"]) / _cap / years * 100.0
        if _cap > 0 and years > 0 else float("nan"))
    cost["fee_available"] = fee_vals is not None

    if turn_vals is not None and turn_vals.notna().any():
        _turn = turn_vals.fillna(0.0)
        _den = nav_days or int(len(_turn))
        cost["turnover_daily"] = float(_turn.sum() / _den)
        cost["turnover_annual"] = cost["turnover_daily"] * TRADING_DAYS_PER_YEAR
        cost["turnover_trade_days"] = int((_turn > 0).sum())
        cost["turnover_days"] = int(_den)
        cost["turnover_available"] = True
    else:
        cost["turnover_daily"] = None
        cost["turnover_annual"] = None
        cost["turnover_trade_days"] = None
        cost["turnover_days"] = None
        cost["turnover_available"] = False
    return cost


def label_branch(cost: dict, *, branch: str, note: str) -> dict:
    """给成本读数贴「撮合支路 / 费用口径」标签并返回原 dict（原地）。

    两条支路的「成本」绝对量级不可横向比较：现金支路的滑点/冲击折进**成交价**，
    只在 `fee` 里留显性费用；权重支路没有成交价，点差与滑点是显式费率项。
    这条差异必须由读数自己说出来（纪律 79），否则「成本率」会被当成同口径数字。
    """
    cost["branch"] = str(branch)
    cost["fee_basis"] = ("explicit_fees_plus_spread_and_slippage"
                         if branch == "vector_weight" else "explicit_fees_only")
    cost["fee_basis_note"] = note
    return cost


__all__ = ["build_cost_report", "label_branch", "TRADING_DAYS_PER_YEAR"]
