"""调仓日「信号整行缺失」守卫（缺陷 QA，2026-12-16）。

病根不在数据，在**语义**：引擎的卖出段判据是
``core/execution.py`` 的 ``if targets.get(k, 0.0) > 0: continue`` ——
它把「这一期没有目标」读成「目标组合是空仓」，于是**把全部持仓卖掉**。
而候选为空有一半的成因是「**分数还没推上来**」，不是策略判断该空仓。

一手读数（2026-12 模拟盘，`data/db/quant.db`）：

* `data/stock/pred_demo.parquet` 最后日期 **2026-11-27**，停更 19 天；
* 2026-12-01 调仓日的信号日 11-28 整行无分数 ⇒ 账户 7 卖 11 笔 / 买 0 笔，
  账户 9 卖 5 笔 / 买 0 笔，账户 8 剩 1 只（42 元）；
* 净值 2026-12-10 / 12-11 / 12-14 **三天逐位完全相同**；
* 12-07 起每天只记 ``level=info`` 的「成交 0 笔，拒单 0 笔，持仓 0 只」
  ⇒ 10 天没人发现。

这里只做两件事，**都不改判据**：

1. ``signal_row_state`` 把「信号日整行有没有分数」变成一个三态读数
   （``ok`` / ``empty`` / ``unknown``），并给出**距最后一份有效分数几个交易日**。
   `unknown` 用于「不是 pred 因子」的情形 —— 结构性不适用与被测到为空必须分开
   （纪律 134）。
2. ``stale_hold_decision`` 给出动作：``hold``（保持原持仓 + 告警）或
   ``proceed``（按原口径走）。**判据是「整行没有任何分数」**，不是「个别票缺分」；
   个别票缺分是正常的截面收窄，老口径本来就对。

阈值进配置中心（``trading_config.STALE_SIGNAL_MAX_GAP_DAYS`` /
``STALE_SIGNAL_HOLD``），模块里不写魔数。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import trading_config

# 三态状态词：可枚举 = 可聚合（纪律 404）。
STATE_OK = "ok"
STATE_EMPTY = "empty"
STATE_UNKNOWN = "unknown"
SIGNAL_STATES: tuple[str, ...] = (STATE_OK, STATE_EMPTY, STATE_UNKNOWN)

# 动作词。`hold` = 保持原持仓；`proceed` = 按原口径走（含「本来就没有持仓」）。
ACTION_HOLD = "hold"
ACTION_PROCEED = "proceed"
STALE_ACTIONS: tuple[str, ...] = (ACTION_HOLD, ACTION_PROCEED)


@dataclass(frozen=True)
class SignalRowState:
    """信号日的分数行状态。

    ``state``: 三态之一（见 ``SIGNAL_STATES``）。
    ``score_count``: 该行非 NaN 的票数（``state=unknown`` 时为 ``None``）。
    ``symbol_count``: 该行总列数（同上）。
    ``last_covered``: 最后一份有效分数的日期（整份矩阵口径，不是本行）。
    ``gap_days``: 信号日距 ``last_covered`` 的**交易行数**；信号日自己有分数时为 0。
    """

    state: str
    score_count: int | None
    symbol_count: int | None
    last_covered: pd.Timestamp | None
    gap_days: int | None
    reason: str

    @property
    def is_empty(self) -> bool:
        return self.state == STATE_EMPTY


def signal_row_state(fmat, sig: int, dates) -> SignalRowState:
    """判 ``fmat[sig]`` 这一行有没有分数。

    ``fmat`` 可以是二维 ndarray 或 DataFrame；``dates`` 用来给出 ``last_covered``。
    **是否该启用这条守卫由调用方判**（只有 pred 类分数才有「外部推分停更」
    这个成因）；本函数只回答「这一行有没有分数」，不猜因子类型。
    """
    if fmat is None:
        return SignalRowState(STATE_UNKNOWN, None, None, None, None, "fmat 未构建")
    arr = np.asarray(fmat, dtype=float) if not isinstance(fmat, pd.DataFrame) \
        else fmat.to_numpy(dtype=float)
    if arr.ndim != 2 or sig < 0 or sig >= arr.shape[0]:
        return SignalRowState(STATE_UNKNOWN, None, None, None, None,
                              f"sig={sig} 越界（行数 {arr.shape[0]}）")
    row = arr[sig]
    finite = np.isfinite(row)
    n_score = int(finite.sum())
    n_symbol = int(row.shape[0])
    # 最后一份有效分数：从信号日**往前**找最近的非空行。往后找会把还没发生的
    # 分数算进「当前有没有停更」，那是前视。
    last_covered: pd.Timestamp | None = None
    gap_days: int | None = None
    if n_score:
        last_covered = pd.Timestamp(dates[sig]) if dates is not None else None
        gap_days = 0
    else:
        has_row = np.isfinite(arr[: sig + 1]).any(axis=1)
        prev = np.flatnonzero(has_row)
        if prev.size:
            last_idx = int(prev[-1])
            last_covered = (pd.Timestamp(dates[last_idx])
                            if dates is not None else None)
            gap_days = int(sig - last_idx)
    state = STATE_OK if n_score else STATE_EMPTY
    reason = "" if n_score else (
        "该行整行无分数" + (
            f"（距最后一份有效分数 {gap_days} 个交易日）"
            if gap_days is not None else "（此前从未有过分数）"))
    return SignalRowState(state, n_score, n_symbol, last_covered, gap_days, reason)


def stale_hold_decision(
    row_state: SignalRowState,
    has_positions: bool,
    *,
    hold: bool | None = None,
    max_gap_days: int | None = None,
) -> tuple[str, str]:
    """给动作与一句话理由。

    ``hold`` / ``max_gap_days`` 缺省取配置中心；显式传参只供测试与账户级覆盖。

    判据（三条缺一不可）：
    ① ``state == empty``（整行无分数，不是个别票缺分）；
    ② ``has_positions``（没有持仓时「保持」与「清仓」是同一件事，不该报停更）；
    ③ ``hold`` 为真（旧口径复现开关）。

    满足就回 ``hold``；否则 ``proceed``。**理由字符串由读数生成**，
    不许写死（纪律 421）：把计数改掉，这句话要跟着变。
    """
    hold = bool(trading_config.STALE_SIGNAL_HOLD) if hold is None else bool(hold)
    limit = (int(trading_config.STALE_SIGNAL_MAX_GAP_DAYS)
             if max_gap_days is None else int(max_gap_days))
    if row_state.state != STATE_EMPTY:
        return ACTION_PROCEED, ""
    if not has_positions:
        return ACTION_PROCEED, "信号整行缺失，但当前无持仓 ⇒ 无仓位可保"
    if not hold:
        return ACTION_PROCEED, (
            "信号整行缺失，但 STALE_SIGNAL_HOLD=False（旧口径）⇒ 按空目标清仓")
    gap = row_state.gap_days
    if gap is None:
        return ACTION_HOLD, (
            "信号整行缺失且此前从未有过分数 ⇒ 保持原持仓不变（不按空目标清仓）")
    if last := row_state.last_covered:
        head = f"信号整行缺失（距最后一份有效分数 {gap} 个交易日，{last.date()}）"
    else:
        head = f"信号整行缺失（距最后一份有效分数 {gap} 个交易日）"
    level = "错误" if gap >= limit else "警告"
    return ACTION_HOLD, (
        f"{level}: {head} ⇒ 保持原持仓不变，"
        f"不按空目标清仓（缺陷 QA；阈值 {limit} 个交易日）。"
        "请重推 data/stock/pred_demo.parquet")


def warn_if_stale(row_state: SignalRowState, action: str, message: str,
                  *, once_flag: list | None = None) -> None:
    """把 ``hold`` 动作打到 stderr，并支持「每段只报一次」。

    ``once_flag`` 传一个可变单元素列表（如 ``[False]``）；已报过就不再刷屏。
    **但每一次 hold 都必须计数**，计数由调用方落到 ``trades`` 行里，
    否则「连续 10 天」这种事实在日志里看不出来。
    """
    if action != ACTION_HOLD or not message:
        return
    if once_flag is not None:
        if once_flag and once_flag[0]:
            return
        if once_flag:
            once_flag[0] = True
    print(message, file=sys.stderr)


def summarize_holds(holds: list[dict]) -> dict:
    """把一段回测里所有 ``hold`` 事件汇总成随读数交出的画像。

    ``applied=False`` 表示**这段读数根本没遇到停更**（不是「守卫生效且无异常」），
    两者在盘上必须可区分（纪律 134）。
    """
    if not holds:
        return {"applied": False, "hold_days": 0, "first_date": None,
                "last_date": None, "max_gap_days": None}
    gaps = [h["gap_days"] for h in holds if h.get("gap_days") is not None]
    return {
        "applied": True,
        "hold_days": len(holds),
        "first_date": holds[0].get("date"),
        "last_date": holds[-1].get("date"),
        "max_gap_days": max(gaps) if gaps else None,
    }
