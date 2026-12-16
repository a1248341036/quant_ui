"""成本读数随结果下发的回归测试（缺陷 HL，docs §70.137）。

背景：修前两条支路都是「成本进了净值、不进读数」——
  ① 现金支路：成本逐笔在 `trades_detail[*]["fee"]` 里，但 `trades` 那张按日表**没有**
     成本列，于是「按日看成本」必须自己跨表 join；
  ② 权重支路（`cash_mode=False` / `long_short=True`）：按权重向量撮合，**根本不产**
     `trades_detail` ⇒ 下游任何 `sum(t.fee for t in trades_detail)` 的事后分账
     （`scripts/probe_trade_cost.py`、回合盈亏、UI 成交明细）在这条支路上**恒为 0**：
     净值已经扣过佣金/印花税/滑点/点差，读数却说年成本 0.00%。

本测试钉住六条语义：
  1. 现金支路：`trades[*]["fee"]` 与 `trades_detail` **逐日、全窗**都对得上（同源，纪律 116）；
  2. 权重支路：`fee_total > 0`，且零成本对照臂**严格更小**（旋钮真被读数看见，纪律 63）；
  3. `fee` 的单位两支路都是**元**（权重支路必须先乘当期权益；修前若漏乘，量级会掉 5 个数量级）；
  4. 融券费**单列**（`borrow_fee_total`），不进 `trades[*]["fee"]`——
     否则 `fee_total + borrow_fee_total` 会双算；
  5. 成本旋钮单调：`slippage_bps` 变大 ⇒ `fee_total` 变大、`nav` 变小；
  6. 结构性守卫：当日成交费只有一处来源（`_fee_since` 只读 `trades_detail` 切片），
     权重支路只有一处成本计算（记账与上报共用同一个变量）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest


CODES = ["600000.SH", "000001.SZ", "600519.SH", "000002.SZ"]
RETS = {
    "600000.SH": 0.010,
    "000001.SZ": 0.006,
    "600519.SH": -0.004,
    "000002.SZ": -0.008,
}


def _frame(n: int = 12) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for code in CODES:
        r = RETS[code]
        close = 10.0 * np.cumprod(np.concatenate([[1.0], np.full(n - 1, 1.0 + r)]))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(n, 0.05),
            "amount": np.full(n, 1.0e9),
            "am20": np.full(n, 1.0e9),
            "turn20": np.full(n, 0.05),
        }))
    return pd.concat(rows, ignore_index=True)


def _scores(dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {c: np.full(len(dates), 3.0 - i) for i, c in enumerate(CODES)},
        index=dates,
    )


def _run(frame: pd.DataFrame, scores: pd.DataFrame, **over) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    kw = dict(
        codes=list(CODES),
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=2,
        freq="daily",
        warmup_days=0,
        external_scores=scores,
        slippage_bps=0.0,
        buy_cost=0.0005,
        sell_cost=0.0015,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
    )
    kw.update(over)
    return run_backtest(frame, **kw)


def _fee_of(rows) -> float:
    return float(sum(float(r.get("fee") or 0.0) for r in (rows or [])))


def test_cash_branch_daily_fee_matches_trades_detail():
    """现金支路：`trades[*]["fee"]` 与 `trades_detail` 逐日同源、全窗相等。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    res = _run(frame, _scores(dates))

    detail = _fee_of(res["trades_detail"])
    assert detail > 0.0, "对照组无效：成本全 0 时这条测试没有分辨力"

    trades = res["trades"]
    assert "fee" in trades.columns
    assert _fee_of(trades.to_dict("records")) == detail

    cost = res["cost"]
    assert cost["fee_total"] == detail
    # 缺陷 NP（§70.255）：现金支路没有融券腿 ⇒ 融券费是 `None`（三态），不是 0.0。
    assert cost["borrow_fee_total"] is None
    assert cost["borrow_available"] is False
    assert cost["fee_annual_pct_incl_borrow"] is None
    assert cost["fee_annual_pct"] > 0.0
    assert cost["fee_annual_pct_nav"] > 0.0

    # 逐日对账（不是只对总额）：任何一天漏记/重记都会在这里翻出来。
    per_day: dict[str, float] = {}
    for row in res["trades_detail"]:
        key = str(pd.Timestamp(row["date"]).date())
        per_day[key] = per_day.get(key, 0.0) + float(row.get("fee") or 0.0)
    for row in trades.to_dict("records"):
        key = str(pd.Timestamp(row["date"]).date())
        assert float(row.get("fee") or 0.0) == per_day.get(key, 0.0)


def test_weight_branch_reports_cost_and_zero_cost_arm_is_smaller():
    """权重支路：成本必须出现在读数里，且零成本对照臂严格更小（纪律 63）。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    live = _run(frame, scores, cash_mode=False)
    assert live["cost"]["fee_total"] > 0.0, "权重支路的成本没进读数（缺陷 HL 复现）"
    assert live["cost"]["fee_days"] > 0
    assert "fee" in live["trades"].columns
    # 权重支路结构上不产逐笔成交 ⇒ `trades_detail` 为空是**如实**的，不得伪造虚拟成交。
    assert live["trades_detail"] == []

    free = _run(frame, scores, cash_mode=False, buy_cost=0.0, sell_cost=0.0,
                spread_bps=0.0, slippage_bps=0.0)

    # 零成本臂只能把费率项清零；过户费（`transfer_fee`）仍按法定口径在，
    # 所以这里只要求「严格变小」，不要求等于 0。
    assert free["cost"]["fee_total"] < live["cost"]["fee_total"]
    assert float(np.asarray(free["nav"])[-1]) >= float(np.asarray(live["nav"])[-1])


def test_weight_branch_fee_is_currency_not_weight_fraction():
    """单位守卫：两条支路的 `fee` 都是**元**（权重支路须乘当期权益）。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    cash = _run(frame, scores)["cost"]["fee_total"]
    weight = _run(frame, scores, cash_mode=False)["cost"]["fee_total"]
    assert weight > 1.0, "权重支路报的是占权益比例而不是金额（漏乘权益）"
    # 同量纲 ⇒ 同一份合成数据下两个数应在同一数量级（差 100 倍就是单位错了）。
    assert 0.01 < weight / cash < 100.0


def test_borrow_cost_is_reported_separately():
    """融券费单列，不进 `trades[*]["fee"]`，避免 `fee_total + borrow` 双算。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    res = _run(frame, scores, long_short=True, short_n=1, short_cost_rate=0.08)
    cost = res["cost"]
    assert cost["borrow_fee_total"] > 0.0
    assert cost["fee_annual_pct_incl_borrow"] > cost["fee_annual_pct"]
    # 成交费仍等于按日 `trades.fee` 之和 ⇒ 融券没有被并进去。
    # 用近似而不是 `==`：买入预算按当期权益算，融券日费率分母从 252 改 244（§70.257）
    # 会让现金在最后几位上变化，进而让某几笔成交金额差 1 ULP —— 结构不变，浮点尾数变。
    assert cost["fee_total"] == pytest.approx(
        _fee_of(res["trades"].to_dict("records")), rel=1e-12)
    assert all(float(r.get("borrow_fee") or 0.0) >= 0.0
               for r in res["trades"].to_dict("records"))


def test_slippage_raises_reported_cost_in_both_branches():
    """成本旋钮单调：滑点变大 ⇒ 净值变小；权重支路的成本读数同步变大。

    现金支路例外**且必须被标出来**：滑点/冲击折进成交价，不进 `fee` 列 ⇒
    `fee_total` 只会因「整手取整少买了几手」而微动（可增可减），这条语义由
    `cost["fee_basis"]` 随读数返回，不能被当成同口径的年成本横向比较。
    """
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    base = _run(frame, scores)
    slip = _run(frame, scores, slippage_bps=50.0)
    assert float(np.asarray(slip["nav"])[-1]) < float(np.asarray(base["nav"])[-1])
    assert base["cost"]["branch"] == "cash_lots"
    assert base["cost"]["fee_basis"] == "explicit_fees_only"
    assert slip["cost"]["fee_total"] != base["cost"]["fee_total"]  # 成交路径变了

    base_w = _run(frame, scores, cash_mode=False)
    slip_w = _run(frame, scores, cash_mode=False, slippage_bps=50.0)
    assert slip_w["cost"]["fee_total"] > base_w["cost"]["fee_total"]
    assert float(np.asarray(slip_w["nav"])[-1]) < float(np.asarray(base_w["nav"])[-1])
    assert base_w["cost"]["branch"] == "vector_weight"
    assert base_w["cost"]["fee_basis"] == "explicit_fees_plus_spread_and_slippage"


def test_cost_has_single_source():
    """结构性守卫：当日成交费只有一处来源，权重支路记账与上报共用同一个变量。"""
    src = (Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
           ).read_text(encoding="utf-8")
    # 现金支路：唯一的取数入口是 `_fee_since`，它只读 `trades_detail` 的切片。
    assert src.count("def _fee_since(") == 1
    # 三个分支各记一次：①免调（band 内）、②分数停更守卫（缺陷 QA，2026-12-16）、
    # ③真调仓。计数从 2 变 3 是**分支变多**，不是来源变多——三处取的都是同一个
    # `_fee_since(_td_start)`，单源纪律未破。
    assert src.count('"fee": _fee_since(_td_start)') == 3
    # 权重支路：成本只算一次，`raw` 的扣减与上报的 `fee` 用同一个变量（纪律 116）。
    assert src.count("_cost_trade = (") == 1
    assert src.count("raw = raw - _cost_trade") == 1
    assert src.count('"fee": _cost_trade * _eq_prev') == 1
