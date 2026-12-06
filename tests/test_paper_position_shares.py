"""模拟盘持仓股数的企业行为口径（缺陷 ER）回归测试。

背景：模拟盘（`core/paper/rebalance.py`）的账户状态是「每次从起始日整体重放
引擎结果」——净值取自引擎 `nav`（已是总回报口径，含企业行为），但持仓是从
`trades_detail` 逐笔还原股数（`_replay_event_positions`）。

问题：**企业行为不产生成交记录**。除权除息/送转是引擎在除权日开盘前按
`r = adjfactor[t]/adjfactor[t−1]` 直接缩放 `positions` 股数
（`core/engine/simulate.py:147`，缺陷 EC/EL），因此回放股数在除权日之后
系统性偏小（10 转 10 差一倍）⇒ 持仓表 `shares·close` 与
`market_value = equity − cash` 互不相容（缺陷 EJ 的同型错位），持仓页
市值/盈亏同时错，而净值页是对的。

本测试钉住三条语义：
  1. 引擎最终持仓含企业行为缩放，逐笔成交和**不含**（root cause）；
  2. `_align_shares_with_engine` 把股数对齐到引擎，`avg_cost` 反缩放，
     持股总成本不变；
  3. 无需修正 / 引擎持仓缺失 / 代码带后缀不一致时都不出错。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest
from core.paper.rebalance import _align_shares_with_engine


def _frame(closes: list[float], adjfactors: list[float]) -> pd.DataFrame:
    """单票合成面板：n 个交易日，逐日 close 与 adjfactor，open=close。"""
    n = len(closes)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "date": dates,
        "code": ["600000.SH"] * n,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "turnover": np.full(n, 0.05),
        "amount": np.full(n, 1e9),
        "am20": np.full(n, 1e9),
        "turn20": np.full(n, 0.05),
        "adjfactor": np.asarray(adjfactors, dtype=float),
    })


def _run(frame: pd.DataFrame) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = pd.DataFrame(1.0, index=dates, columns=["600000.SH"])
    return run_backtest(
        frame,
        codes=["600000.SH"],
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=1,
        freq="daily",
        warmup_days=0,
        external_scores=scores,
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=0.0,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
    )


def _trade_only_shares(res: dict) -> dict[str, float]:
    """复刻 `_replay_event_positions` 的股数还原（只累加成交，不看企业行为）。"""
    out: dict[str, float] = {}
    for t in res.get("trades_detail", []):
        code = str(t["code"])
        sh = float(t["shares"])
        out[code] = out.get(code, 0.0) + (sh if str(t["side"]) == "buy" else -sh)
    return out


def test_engine_positions_include_corporate_action_shares() -> None:
    """10 转 10：成交只有 5000 股，引擎最终持仓 10000 股（root cause）。"""
    res = _run(_frame([20.0] * 6 + [10.0] * 4, [1.0] * 6 + [2.0] * 4))

    replayed = _trade_only_shares(res)
    engine_final = res["positions_history"][-1]

    assert replayed == pytest.approx({"600000.SH": 5000.0})
    assert engine_final == pytest.approx({"600000.SH": 10000.0})
    # 净值（总回报口径）持有 10 万，而持仓表按老股数只能算出 5 万
    close_last = float(res["positions_history"] and 10.0)
    assert replayed["600000.SH"] * close_last == pytest.approx(50_000.0)
    assert engine_final["600000.SH"] * close_last == pytest.approx(100_000.0)


def test_align_restores_engine_shares_and_keeps_cost_basis(capsys) -> None:
    """对齐后股数=引擎值，avg_cost 反缩放，持股总成本不变。"""
    positions = {"600000.SH": {"shares": 5000.0, "avg_cost": 20.0,
                               "updated_date": "2024-01-08"}}
    fixed = _align_shares_with_engine(positions, {"600000.SH": 10000.0}, "2024-01-09")

    assert fixed == 1
    assert positions["600000.SH"]["shares"] == pytest.approx(10000.0)
    assert positions["600000.SH"]["avg_cost"] == pytest.approx(10.0)
    cost_after = positions["600000.SH"]["shares"] * positions["600000.SH"]["avg_cost"]
    assert cost_after == pytest.approx(100_000.0)
    assert positions["600000.SH"]["updated_date"] == "2024-01-09"
    assert "缺陷 ER" in capsys.readouterr().err


def test_align_cash_dividend_scaling() -> None:
    """纯现金分红按 r=1/0.95 扩股（总额再投资口径）：5000 → 5263.16 股。"""
    positions = {"600000.SH": {"shares": 5000.0, "avg_cost": 20.0,
                               "updated_date": "2024-01-08"}}
    factor = 1.0 / 0.95
    fixed = _align_shares_with_engine(positions, {"600000.SH": 5000.0 * factor},
                                      "2024-01-09")

    assert fixed == 1
    assert positions["600000.SH"]["shares"] == pytest.approx(5000.0 * factor)


def test_align_noop_when_shares_already_match(capsys) -> None:
    """股数本来就一致（无企业行为）⇒ 不动、不告警。"""
    positions = {"600000.SH": {"shares": 5000.0, "avg_cost": 20.0,
                               "updated_date": "2024-01-08"}}
    fixed = _align_shares_with_engine(positions, {"600000.SH": 5000.0}, "2024-01-09")

    assert fixed == 0
    assert positions["600000.SH"]["avg_cost"] == pytest.approx(20.0)
    assert positions["600000.SH"]["updated_date"] == "2024-01-08"
    assert capsys.readouterr().err == ""


def test_align_handles_code_suffix_mismatch() -> None:
    """回放侧代码可能不带交易所后缀，引擎侧带 ⇒ 仍要能配上。"""
    positions = {"600000": {"shares": 5000.0, "avg_cost": 20.0,
                            "updated_date": "2024-01-08"}}
    fixed = _align_shares_with_engine(positions, {"600000.SH": 10000.0}, "2024-01-09")

    assert fixed == 1
    assert positions["600000"]["shares"] == pytest.approx(10000.0)


def test_align_tolerates_missing_engine_positions(capsys) -> None:
    """引擎没有持仓信息（空/None）⇒ 原样返回，不抛错。"""
    for eng in (None, {}, []):
        positions = {"600000.SH": {"shares": 5000.0, "avg_cost": 20.0,
                                   "updated_date": "2024-01-08"}}
        assert _align_shares_with_engine(positions, eng, "2024-01-09") == 0
        assert positions["600000.SH"]["shares"] == pytest.approx(5000.0)
    assert capsys.readouterr().err == ""


def test_align_skips_codes_absent_from_engine() -> None:
    """引擎最终持仓里没有的票（已清仓）不得被改动。"""
    positions = {"600000.SH": {"shares": 5000.0, "avg_cost": 20.0,
                               "updated_date": "2024-01-08"}}
    fixed = _align_shares_with_engine(positions, {"000001.SZ": 100.0}, "2024-01-09")

    assert fixed == 0
    assert positions["600000.SH"]["shares"] == pytest.approx(5000.0)
