"""账本口径回归（缺陷 IA / docs\\audit_platform_20261213.md §1.35）。

修前 `core/ledger.py` 有六类静默错误，全部能在接口层看到、但都不报错：

1. `pnl = equity - equity.iloc[0]` —— 出现在首个估值日之后的任何一笔入金
   都被整笔读成盈利（实测 +10005 的假盈利）。
2. `current_positions` 的 `cost` 扣掉了 fee、`pnl` 不含费 ⇒ 与 equity 差一个
   累计费用，两个页面各说各话。
3. `if action == "buy"` 之外一律走卖出分支 ⇒ 大写 `"BUY"` 变成「卖出」，
   现金反向增加、持仓变负、市值归零。
4. 卖出不校验持仓 ⇒ 超卖凭空生成现金。
5. 面板里查不到收盘价时该持仓不进市值且不告警 ⇒ 一次缺价凭空少一块净资产。
6. `transactions.groupby("date")` 与 `close.index` 键空间不同 ⇒ 带时刻
   （`15:00:00`）的流水整天消失，现金不减、持仓不建、净值一条直线。

本文件锁的是修后口径，任何一条被改回去都会红。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.ledger import compute_equity, current_positions


DATES = pd.bdate_range("2024-07-01", periods=6)


def _panel(codes=("600000", "000001"), dates=DATES, drop=()):
    """合成面板：600000 从 10.0 逐日 +0.5，000001 从 10.0 逐日 +0.5。"""
    rows = []
    for i, d in enumerate(dates):
        for c in codes:
            if c in drop:
                continue
            rows.append({"date": d, "code": c, "close": 10.0 + 0.5 * i})
    return pd.DataFrame(rows)


def _tx(rows):
    base = {"name": "A", "fee": 0.0, "note": ""}
    return pd.DataFrame([{**base, **r} for r in rows])


def _dep(rows):
    base = {"note": ""}
    return pd.DataFrame([{**base, **r} for r in rows])


# ---------------------------------------------------------------- ① 入金不计盈亏
def test_midway_deposit_is_not_pnl():
    """中途入金不得进 pnl —— 修前 10005 的假盈利就是这个。"""
    tx = _tx([
        {"date": DATES[0], "code": "600000", "action": "buy",
         "shares": 1000, "price": 10.0, "fee": 5.0},
    ])
    dep = _dep([
        {"date": DATES[0], "amount": 20000.0},
        {"date": DATES[3], "amount": 10000.0},   # 中途再入 1 万
    ])
    eq = compute_equity(_panel(), tx, dep)

    assert eq["net_deposit"].iloc[-1] == pytest.approx(30000.0)
    # 恒等式必须逐日成立，不是只有末值
    assert np.allclose(eq["pnl"], eq["equity"] - eq["net_deposit"])
    # 真实盈亏 = 持仓浮盈 − 手续费，与「累计净流入」无关
    mv_last = 1000 * (10.0 + 0.5 * (len(DATES) - 1))
    assert eq["pnl"].iloc[-1] == pytest.approx(mv_last - 10000.0 - 5.0)
    # 修前这里会是 (30000 + pnl) / 20000 − 1 ≈ +53.7%
    assert eq["pnl_pct"].iloc[-1] == pytest.approx(eq["pnl"].iloc[-1] / 30000.0)


def test_deposit_day_pnl_does_not_jump():
    """入金当天 pnl 只应变化「当天行情」，不应整笔跳升。"""
    tx = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
               "shares": 1000, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 20000.0},
                {"date": DATES[2], "amount": 50000.0}])
    eq = compute_equity(_panel(), tx, dep).set_index("date")
    jump = eq["pnl"].loc[DATES[2]] - eq["pnl"].loc[DATES[1]]
    assert jump == pytest.approx(500.0)  # 1000 股 × 0.5 的价格变动


# ------------------------------------------------- ② 成本基：两页同一个盈亏口径
def test_positions_and_equity_share_cost_basis():
    """纯买入（无卖出实现盈亏）时 Σ持仓 pnl 必须等于 equity 的 pnl。"""
    tx = _tx([
        {"date": DATES[0], "code": "600000", "action": "buy",
         "shares": 1000, "price": 10.0, "fee": 5.0},
        {"date": DATES[0], "code": "000001", "action": "buy",
         "shares": 500, "price": 10.0, "fee": 5.0},
    ])
    dep = _dep([{"date": DATES[0], "amount": 30000.0}])
    panel = _panel()
    eq = compute_equity(panel, tx, dep)
    pos = current_positions(panel, tx)

    assert pos["cost"].sum() == pytest.approx(15010.0)   # 含费：10005 + 5005
    assert pos["pnl"].sum() == pytest.approx(eq["pnl"].iloc[-1])
    # avg_cost 是含费摊薄价，不是裸成交价
    assert pos.set_index("code")["avg_cost"].loc["600000"] == pytest.approx(10.005)


def test_positions_cost_keeps_fee_after_partial_sell():
    """部分卖出按比例摊销含费成本：4884 − 1831.5 = 3052.5（修前 3050，差一个费）。"""
    tx = _tx([
        {"date": DATES[0], "code": "600000", "action": "buy",
         "shares": 800, "price": 6.10, "fee": 4.0},
        {"date": DATES[2], "code": "600000", "action": "sell",
         "shares": 300, "price": 6.55, "fee": 2.5},
    ])
    pos = current_positions(_panel(), tx)
    assert pos["shares"].iloc[0] == pytest.approx(500.0)
    assert pos["cost"].iloc[0] == pytest.approx(3052.5)


# ------------------------------------------------------- ③ 方向：归一，不再靠猜
@pytest.mark.parametrize("action", ["BUY", " Buy ", "sell", "SELL"])
def test_action_is_case_insensitive(action):
    """大小写/空格归一后 `BUY` 仍是买入（修前它被当成卖出，零告警）。"""
    tx = _tx([{"date": DATES[0], "code": "600000", "action": action,
               "shares": 1000, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(), tx, dep)
    cash = eq["cash"].iloc[0]
    if action.strip().lower() == "buy":
        assert cash == pytest.approx(10000.0)
    else:   # 无持仓卖出 → 截到 0，现金不动
        assert cash == pytest.approx(20000.0)


@pytest.mark.parametrize("action", ["买入", "B", "", "buyy"])
def test_unknown_action_skipped_with_warning(action, capsys):
    """认不出的方向不许记账，且必须留下日志（修前静默当卖出）。"""
    tx = _tx([{"date": DATES[0], "code": "600000", "action": action,
               "shares": 1000, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(), tx, dep)
    assert eq["cash"].iloc[0] == pytest.approx(20000.0)
    assert eq["market_value"].iloc[0] == pytest.approx(0.0)
    assert "方向非法" in capsys.readouterr().out


def test_non_positive_shares_skipped():
    tx = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
               "shares": 0, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(), tx, dep)
    assert eq["cash"].iloc[0] == pytest.approx(20000.0)


# --------------------------------------------------------------- ④ 超卖：不再造钱
def test_oversell_is_clamped_to_holding(capsys):
    """持 1000 卖 5000：只允许卖 1000，现金不得凭空多出来。"""
    tx = _tx([
        {"date": DATES[0], "code": "600000", "action": "buy",
         "shares": 1000, "price": 10.0},
        {"date": DATES[1], "code": "600000", "action": "sell",
         "shares": 5000, "price": 10.0},
    ])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(), tx, dep)
    assert eq["cash"].iloc[1] == pytest.approx(20000.0)   # 10000 + 1000×10
    assert eq["market_value"].iloc[1] == pytest.approx(0.0)
    assert "卖出超过持仓" in capsys.readouterr().out


def test_positions_oversell_does_not_create_negative_holding():
    tx = _tx([
        {"date": DATES[0], "code": "600000", "action": "buy",
         "shares": 1000, "price": 10.0},
        {"date": DATES[1], "code": "600000", "action": "sell",
         "shares": 5000, "price": 10.0},
    ])
    pos = current_positions(_panel(), tx)
    assert pos.empty or (pos["shares"] > 0).all()


# ------------------------------------------------------------- ⑤ 缺价：可见，不静默
def test_unpriced_holding_is_counted_and_warned(capsys):
    tx = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
               "shares": 1000, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(drop=("600000",)), tx, dep)
    assert eq["n_unpriced"].iloc[0] == 1
    assert eq["market_value"].iloc[0] == pytest.approx(0.0)
    out = capsys.readouterr().out
    assert "无收盘价" in out
    assert "600000" in out


def test_warning_list_is_bounded(capsys):
    """同一天 6 只缺价：只列前 5 条 + 一行摘要，不许刷屏（纪律 427）。"""
    codes = tuple(f"60000{i}" for i in range(6))
    tx = _tx([{"date": DATES[0], "code": c, "action": "buy",
               "shares": 100, "price": 10.0} for c in codes])
    dep = _dep([{"date": DATES[0], "amount": 200000.0}])
    # 面板里只有一只无关票（不能是空面板：pivot 连 close 列都没有）
    eq = compute_equity(_panel(codes=("000001",)), tx, dep)
    assert eq["n_unpriced"].iloc[0] == 6
    out = capsys.readouterr().out
    # 6 只 × 6 个交易日 = 36 条同类告警，但只打 5 条明细 + 1 条摘要
    assert out.count("[ledger]") == 6
    assert "另有 31 条同类告警未列出" in out


# ---------------------------------------------- ⑥ 键空间：带时刻的流水必须同日
def test_intraday_timestamp_same_as_midnight():
    """同一笔买入写成 15:00:00 与 00:00:00 必须逐位相同。"""
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    panel = _panel()
    midnight = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
                     "shares": 1000, "price": 10.0}])
    intraday = _tx([{"date": DATES[0] + pd.Timedelta(hours=15), "code": "600000",
                     "action": "buy", "shares": 1000, "price": 10.0}])
    a = compute_equity(panel, midnight, dep)
    b = compute_equity(panel, intraday, dep)
    pd.testing.assert_frame_equal(a, b)


def test_intraday_deposit_same_day_as_midnight():
    dep0 = _dep([{"date": DATES[0], "amount": 20000.0}])
    dep1 = _dep([{"date": DATES[0] + pd.Timedelta(hours=9, minutes=31),
                  "amount": 20000.0}])
    tx = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
               "shares": 1000, "price": 10.0}])
    panel = _panel()
    pd.testing.assert_frame_equal(compute_equity(panel, tx, dep0),
                                  compute_equity(panel, tx, dep1))


# ----------------------------------------------------- ⑦ 空/零净流入：不许出 inf
def test_pnl_pct_nan_when_no_net_deposit():
    """净流入为 0（例如纯账本回放）时 pnl_pct 是 NaN，不是 inf。"""
    tx = _tx([{"date": DATES[0], "code": "600000", "action": "buy",
               "shares": 100, "price": 10.0}])
    dep = _dep([{"date": DATES[0], "amount": 0.0}])
    eq = compute_equity(_panel(), tx, dep)
    assert eq["pnl_pct"].isna().all()
    assert np.isfinite(eq["pnl"]).all()


# ----------------------------------------------------------------- ⑧ 空表契约
def test_empty_returns_empty_frame_with_new_columns():
    eq = compute_equity(_panel(), _tx([]), _dep([]))
    assert eq.empty
    assert list(eq.columns) == ["date", "cash", "market_value", "equity",
                                "net_deposit", "pnl", "pnl_pct", "n_unpriced"]
    pos = current_positions(_panel(), _tx([]))
    assert pos.empty
    assert list(pos.columns) == ["code", "name", "shares", "avg_cost", "price",
                                 "market_value", "cost", "pnl", "pnl_pct"]


def test_bad_fee_value_does_not_poison_cash():
    """CSV 手改后 fee 可能是空串/NaN/'-'：按 0 处理，不许把现金变 NaN。"""
    tx = pd.DataFrame([
        {"date": DATES[0], "code": "600000", "name": "A", "action": "buy",
         "shares": 1000, "price": 10.0, "fee": "-", "note": ""},
        {"date": DATES[1], "code": "600000", "name": "A", "action": "buy",
         "shares": 100, "price": 10.0, "fee": np.nan, "note": ""},
    ])
    dep = _dep([{"date": DATES[0], "amount": 20000.0}])
    eq = compute_equity(_panel(), tx, dep)
    assert np.isfinite(eq["cash"]).all()
    assert eq["cash"].iloc[-1] == pytest.approx(20000.0 - 11000.0)
