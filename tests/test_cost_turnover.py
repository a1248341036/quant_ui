"""成本读数必须与换手读数同屏（缺陷 HO，docs §70.140）。

背景（§70.39）：`max_swaps` / 免调带这类旋钮能在**不改变成本列语义**的前提下把年成本
压下来，靠的往往是把组合冻结（实测 `max_swaps=1`：年成本 9.45%→0.04%，换手
0.196→0.001/日，超额两窗同向 −25.52pp / −15.50pp）。缺陷 HM/HN 只把**成本**这一列
接到了页面上 ⇒ 用户看到一个漂亮的「年成本 0.04%」，那正是把「不交易」读成
「降本成功」的标准姿势。

本测试钉住五条语义：
  1. 两条撮合支路都要报换手（`turnover_available=True`），且**不重算**——直接等于
     `trades[*]["turnover"]` 之和除以净值天数（纪律 116：换手只有一份实现）；
  2. 分母是**净值天数**，不是 `trades` 行数（周频/免调带下 `trades` 只在调仓日追加）；
  3. 「成本降 + 换手降」必须成对可读（冻结组合的典型形态）；
  4. 结构性缺列与「换手为零」可区分（纪律 134）：缺列时 `turnover_available=False`
     且 **不补 0.0**，前端显示「未测」；
  5. 前端消费者的键名与引擎生产者**机械同名**（纪律 136）——不许手写第二份口径。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backend.routers.backtest import _cost_payload
from core.engine import run_backtest

REPO = Path(__file__).resolve().parents[1]
YEAR_DAYS = 244.0

CODES = ["600000.SH", "000001.SZ", "600519.SH", "000002.SZ"]
RETS = {"600000.SH": 0.010, "000001.SZ": 0.006, "600519.SH": -0.004, "000002.SZ": -0.008}


def _frame(n: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for code in CODES:
        r = RETS[code]
        close = 10.0 * np.cumprod(np.concatenate([[1.0], np.full(n - 1, 1.0 + r)]))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(n, 0.05), "amount": np.full(n, 1.0e9),
            "am20": np.full(n, 1.0e9), "turn20": np.full(n, 0.05),
        }))
    return pd.concat(rows, ignore_index=True)


def _scores(dates: pd.DatetimeIndex) -> pd.DataFrame:
    # 分数每 3 天轮换一次 ⇒ 全窗都有换手（否则冻结臂与默认臂没有差别，测试失去分辨力）
    return pd.DataFrame(
        {c: [3.0 - ((t // 3 + i) % len(CODES)) for t in range(len(dates))]
         for i, c in enumerate(CODES)},
        index=dates,
    )


def _run(frame: pd.DataFrame, scores: pd.DataFrame, **over) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    kw = dict(
        codes=list(CODES), factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=100_000.0, top_n=2, freq="daily", warmup_days=0,
        external_scores=scores, slippage_bps=0.0,
        buy_cost=0.0005, sell_cost=0.0015, min_commission=0.0, amount_q=0.0,
        selection_mode="top_n", sell_down_to_target=False, reject_fallback=False,
    )
    kw.update(over)
    return run_backtest(frame, **kw)


def _sum_turnover(res: dict) -> float:
    return float(pd.to_numeric(res["trades"]["turnover"], errors="coerce")
                 .fillna(0.0).sum())


def test_turnover_reported_in_both_branches_and_matches_trades():
    """支路无关：换手随成本一起下发，且逐位等于 `trades.turnover` 之和 / 净值天数。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    for label, over in (("cash", {}), ("weight", {"cash_mode": False})):
        res = _run(frame, scores, **over)
        cost = res["cost"]
        assert cost["turnover_available"] is True, f"{label}: 成本读数没带换手"
        assert cost["turnover_days"] == len(res["nav"])
        assert cost["turnover_trade_days"] > 0
        expect = _sum_turnover(res) / len(res["nav"])
        assert abs(cost["turnover_daily"] - expect) < 1e-12, label
        # 年化口径与 §70.32 的事后分账同源：日均 × 244（不是日历天）
        assert abs(cost["turnover_annual"] - cost["turnover_daily"] * YEAR_DAYS) < 1e-12


def test_turnover_denominator_is_nav_days_not_rebalance_rows():
    """分母守卫：周频下 `trades` 行数 < 净值天数，拿行数当分母会把日换手放大数倍。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    res = _run(frame, _scores(dates), freq="weekly")
    cost = res["cost"]

    n_rows = len(res["trades"])
    n_nav = len(res["nav"])
    assert n_rows < n_nav, "对照组无效：周频没让 trades 行数少于净值天数"
    assert cost["turnover_days"] == n_nav
    assert abs(cost["turnover_daily"] - _sum_turnover(res) / n_nav) < 1e-12
    assert abs(cost["turnover_daily"] - _sum_turnover(res) / n_rows) > 1e-12


def test_lower_cost_always_ships_with_lower_turnover():
    """冻结组合的读数形态：成本降必须伴随换手降，两列缺一就读错（§70.39）。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    base = _run(frame, scores)["cost"]
    frozen = _run(frame, scores, buffer_ratio=0.5, max_swaps=1)["cost"]

    assert frozen["fee_annual_pct"] < base["fee_annual_pct"], "对照组无效：成本没降"
    assert frozen["turnover_annual"] < base["turnover_annual"], "对照组无效：换手没降"
    # 两列都在 ⇒ 「省下的成本是少交易换来的」这句话在读数里成立，不必外部推理。
    assert frozen["turnover_available"] is True and base["turnover_available"] is True


def test_missing_turnover_is_not_filled_with_zero():
    """结构性缺列 ≠ 换手为零：API 层原样透传，不替引擎编一个 0.0（纪律 134）。"""
    legacy = {"fee_total": 12.0, "fee_annual_pct": 1.5,
              "branch": "cash_lots", "fee_basis": "explicit_fees_only"}
    out = _cost_payload(legacy)
    assert out["available"] is True
    assert "turnover_annual" not in out, "旧引擎没这列时必须缺列，不能补 0"
    assert "turnover_daily" not in out

    live = {"fee_total": 12.0, "fee_annual_pct": 1.5, "turnover_daily": 0.0,
            "turnover_annual": 0.0, "turnover_available": True}
    out = _cost_payload(live)
    # 0.0 是**值**（真的没交易），必须与缺列分开保留（AGENTS 红线 2）
    assert out["turnover_annual"] == 0.0
    assert out["turnover_available"] is True

    assert _cost_payload(None)["available"] is False


def test_frontend_consumes_turnover_with_engine_key_names():
    """纪律 136：生产者的键名与前端读取的键名必须机械同名，且缺列有兜底文案。"""
    fmt_src = (REPO / "static" / "src" / "utils" / "format.js").read_text(encoding="utf-8")
    assert "export function turnoverText(" in fmt_src
    assert "未测" in fmt_src

    hist = (REPO / "static" / "src" / "views" / "History.vue").read_text(encoding="utf-8")
    assert "turnoverText(s.turnover_annual)" in hist

    bt = (REPO / "static" / "src" / "views" / "Backtest.vue").read_text(encoding="utf-8")
    assert "turnoverText(btResult.cost.turnover_annual)" in bt

    # 归档 summary 必须落这三个键（否则历史表读不到换手）
    router = (REPO / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    for key in ('"turnover_daily"', '"turnover_annual"', '"turnover_available"'):
        assert key in router, key
