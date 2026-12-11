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

import logging
import math
from typing import Any

import pandas as pd

from .metrics import TRADING_DAYS_PER_YEAR as _DAYS

logger = logging.getLogger(__name__)

# 交易日年化基数：与 §70.32 的事后分账同源（不是日历天，见纪律 BB）。
# 缺陷 NR（§70.257）起改为**引用唯一真源** `core/metrics.py::TRADING_DAYS_PER_YEAR`，
# 不再在本文件写第二份 244 —— 两份数字即使当前相等，改一处就会静默分叉（纪律 309）。
TRADING_DAYS_PER_YEAR = float(_DAYS)

_TURNOVER_DEN_WARNED = False


def _finite_pos(x: Any) -> float | None:
    """有限正数才返回，其余（缺键 / None / 非数值 / NaN / inf / ≤0）一律 None。"""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not (v == v) or v in (float("inf"), float("-inf")) or v <= 0.0:
        return None
    return v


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
    borrow_fee_total: float | None = None,
    nav_mean: float | None = None,
) -> dict:
    """按撮合层已写好的费用 / 换手序列装配成本读数。

    参数
    ----
    nav_days : 净值观测天数（**换手与年化的唯一分母**）。
    capital : 初始资本；`fee_annual_pct` 的分母（**历史口径，与净值不同基**，
        见缺陷 NP / §70.255）。
    fees : 逐笔（或逐日）费用金额序列；`None` 表示该引擎没有费用明细。
    fee_dates : 与 `fees` 对齐的成交日期；给了就按**不同日期**数 `fee_days`
        （事件腿的 `trades_detail` 是逐笔成交，按行数会数成「笔数」）。
    turnover : 逐调仓日单边换手序列（`trades[*]["turnover"]` 语义）。
    borrow_fee_total : 融券费（只 `long_short` 支路有），单列不并入 `fee_total`。
        **三态**：`None` = 这条支路没有融券腿（也没为此计过费），`0.0` = 计过且为零。
    nav_mean : 净值序列的均值（货币单位）。给了才产 `fee_annual_pct_nav` ——
        **成本占净值**的读数，与同一份报告里的「年化收益 / 超额年化」同基可比。

    读数三个基（缺陷 NP，§70.255）
    ------------------------------
    `fee_annual_pct`       = 费用 / **初始资本** / 年数 × 100（历史列，分母不随净值变）
    `fee_annual_pct_nav`   = 费用 / **平均净值** / 年数 × 100（与收益同基，判「吃掉多少收益」用这一列）
    两列的比值恰好是 `初始资本 / 平均净值`：亏钱窗口里历史列**低估**成本拖累
    （本地落盘了 `nav.parquet` 的 4 个 run，净值均值/起点低至 **0.8722** ⇒ 低估
    1.147 倍），赚钱窗口里**高估**（高至 **1.1351**）。⇒ 成本率因此与业绩耦合，
    跨窗口不得只看历史列；两者只在净值不涨不跌时相等。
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
    _cap = _finite_pos(capital)
    _nav_mean = _finite_pos(nav_mean)
    # 融券费三态（缺陷 NP）：None = 这条支路没有融券腿，0.0 = 算过且为零。修前默认
    # `0.0` + 调用处 `sim.get(...) or 0.0` 把两者并成一个 0 ⇒ 「含融券」列恒等于
    # 「不含融券」列，读侧分不出「没算」与「算了是零」（纪律 243/307 同族）。
    _borrow = None if borrow_fee_total is None else float(borrow_fee_total)
    if _borrow is not None and not math.isfinite(_borrow):
        _borrow = None
    cost: dict = {
        "fee_total": fee_total,
        "borrow_fee_total": _borrow,
        "borrow_available": _borrow is not None,
        "fee_days": fee_days,
        "years": years,
        "fee_annual_pct": (fee_total / _cap / years * 100.0
                           if _cap is not None and years > 0 else float("nan")),
        "fee_cost_basis": "initial_capital",
    }
    # 与收益同基的成本率（缺陷 NP）：分母是平均净值，不是初始资本。
    cost["nav_mean"] = _nav_mean
    cost["fee_annual_pct_nav"] = (
        fee_total / _nav_mean / years * 100.0
        if _nav_mean is not None and years > 0 else None)
    _borrow_sum = fee_total + (_borrow if _borrow is not None else 0.0)
    if _borrow is None:
        cost["fee_annual_pct_incl_borrow"] = None
        cost["fee_annual_pct_incl_borrow_nav"] = None
    else:
        cost["fee_annual_pct_incl_borrow"] = (
            _borrow_sum / _cap / years * 100.0
            if (_cap is not None and years > 0) else float("nan"))
        cost["fee_annual_pct_incl_borrow_nav"] = (
            _borrow_sum / _nav_mean / years * 100.0
            if (_nav_mean is not None and years > 0) else None)
    cost["fee_available"] = fee_vals is not None

    if turn_vals is not None and turn_vals.notna().any():
        _turn = turn_vals.fillna(0.0)
        # 分母只许是净值天数（纪律 140）：`nav_days == 0` 时退回成交行数会把
        # 「日均换手」偷偷换成「每次成交换手」——那是同族 HL/HO/HP 的病根。
        # 读数保留（无 nav_days 时没有更好的分母），但**必须带来源标签**（纪律 295）。
        global _TURNOVER_DEN_WARNED
        if nav_days > 0:
            _den, _den_src = nav_days, "nav_days"
        else:
            _den, _den_src = int(len(_turn)), "trade_rows"
            if not _TURNOVER_DEN_WARNED:
                _TURNOVER_DEN_WARNED = True
                logger.warning(
                    "缺陷 NP：nav_days=0 ⇒ 换手分母退回「成交行数」(%d)，"
                    "日均换手会被放大数倍（纪律 140）；读数已标 turnover_den_source。",
                    _den)
        cost["turnover_daily"] = float(_turn.sum() / _den)
        cost["turnover_annual"] = cost["turnover_daily"] * TRADING_DAYS_PER_YEAR
        cost["turnover_trade_days"] = int((_turn > 0).sum())
        cost["turnover_days"] = int(_den)
        cost["turnover_den_source"] = _den_src
        cost["turnover_available"] = True
    else:
        cost["turnover_daily"] = None
        cost["turnover_annual"] = None
        cost["turnover_trade_days"] = None
        cost["turnover_days"] = None
        cost["turnover_den_source"] = None
        cost["turnover_available"] = False
    return cost


def build_fee_caliber(
    *,
    buy_cost: Any = None,
    sell_cost: Any = None,
    sell_commission: Any = None,
    stamp_duty: Any = None,
    transfer_fee: Any = None,
    spread_bps: Any = None,
    min_commission: Any = None,
    slippage_bps: Any = None,
) -> dict:
    """费用口径的**生效值**（缺陷 IB，§70.152）。

    为什么不能只记入参：`run_backtest(sell_cost=0.00125)` 传进去的是**参数**，而
    `core/engine/prepare.py` 在 `statutory_stamp_duty=True` 时用
    `trading_config.sell_cost_series(dates, sell_cost_base)` 把它替换成按日期解析的
    法定日程（2023-08-28 印花税减半 ⇒ 全价 万12.5 → 万7.5），并且
    `statutory_fee_split=True` 时再拆成佣金/印花税/过户费三项。

    于是两条 run 的 `sell_cost` 参数逐位相同（都写着 0.00125），**实际扣的钱不同**：
    区间全在 2023-08-28 之后的 run 每 1 元卖出少扣 0.0005。归档只记参数 ⇒ 这两条
    读数会被判成同口径（这正是 §70.151 口径对比器的盲区，纪律 160/161 管的就是这件事）。

    本函数只做**归一化汇总**，不重算费率：入参全部来自 `prepare()` 的返回值，
    也就是执行时真正用到的对象（纪律 151：守卫/标签的入参必须从被守护对象真源派生）。

    `sell_cost` / `stamp_duty` 可能是**标量**（合并口径、调用方钉死费率、非股票腿）
    也可能是**逐日数组**（法定日程）。数组不展开：落 `mode` + 首/末/最小/最大四个数，
    这样既能判「同不同口径」，又不会把 report.json 撑成几千行。
    """
    def _summ(x: Any) -> dict | None:
        if x is None:
            return None
        arr = pd.to_numeric(pd.Series(list(x) if not isinstance(x, pd.Series) else x),
                            errors="coerce").dropna()
        if not len(arr):
            return None
        return {
            "mode": "series",
            "n_days": int(len(arr)),
            "first": float(arr.iloc[0]),
            "last": float(arr.iloc[-1]),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    def _scalar_or_summary(x: Any) -> Any:
        if x is None:
            return None
        if isinstance(x, pd.Series) or (hasattr(x, "__len__")
                                        and not isinstance(x, (str, bytes))):
            return _summ(x)
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    caliber: dict = {
        "buy_cost": _scalar_or_summary(buy_cost),
        "sell_cost": _scalar_or_summary(sell_cost),
        "sell_commission": _scalar_or_summary(sell_commission),
        "stamp_duty": _scalar_or_summary(stamp_duty),
        "transfer_fee": _scalar_or_summary(transfer_fee),
        "spread_bps": None if spread_bps is None else float(spread_bps),
        "min_commission": None if min_commission is None else float(min_commission),
        "slippage_bps": None if slippage_bps is None else float(slippage_bps),
    }
    # 一句话口径名：判「能不能同表比」只需要这一格（纪律 161：给结论而不是给表）。
    caliber["sell_cost_basis"] = (
        "statutory_schedule" if isinstance(caliber["sell_cost"], dict)
        else ("flat" if caliber["sell_cost"] is not None else "unknown"))
    caliber["fee_split"] = caliber["stamp_duty"] is not None
    return caliber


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


__all__ = ["build_cost_report", "build_fee_caliber", "label_branch",
           "TRADING_DAYS_PER_YEAR"]
