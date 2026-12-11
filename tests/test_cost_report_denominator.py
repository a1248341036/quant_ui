"""成本率的分母与融券费的三态（缺陷 NP，docs §70.255）。

修前三处病：

1. **成本率与收益不同基**。`fee_annual_pct = 费用 / 初始资本 / 年数`，而同一份
   报告里的 `年化收益`/`超额年化` 是**净值口径**。两个分母只在净值不变时相等；
   本地 10 个 run 的「净值均值 / 初始资本」实测落在 **0.682~1.134** ⇒ 亏钱窗口
   历史列**低估**成本拖累最多 1.47 倍，赚钱窗口**高估**最多 1.13 倍。成本率因此
   与业绩耦合，跨窗口不得只读历史列。
2. **融券费缺值被读成 0**。`simulate` 恒返回 `borrow_fee_total=0.0`、装配层又写
   `sim.get(...) or 0.0` ⇒ 现金/事件支路（根本没有融券腿）与「算过且为零」同形，
   `fee_annual_pct_incl_borrow` 恒等于 `fee_annual_pct`，读侧看不出这一腿没算。
3. **换手分母静默换义**。`nav_days or len(_turn)`：`nav_days == 0` 时「日均换手」
   悄悄变成「每次成交换手」（同族 HL/HO/HP 的病根），而这个模块自己声称换手分母
   只有净值天数一个来源（纪律 140）。

本测试钉住：两个基各自的数值、`fee_cost_basis` 标签、融券费三态、换手分母来源
标签、`nav_mean` 的四种缺值形态，以及三条结构锁（不许再出现两种旧写法）。
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from core.cost_report import build_cost_report


SRC_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 成本率的两个基

def test_capital_basis_matches_legacy_formula():
    """`fee_annual_pct` 仍是「费用 / 初始资本 / 年数」（历史列，语义不变）。"""
    cost = build_cost_report(nav_days=244, capital=100_000.0, fees=[1000.0])
    assert cost["years"] == pytest.approx(1.0)
    assert cost["fee_annual_pct"] == pytest.approx(1.0)
    assert cost["fee_cost_basis"] == "initial_capital"


def test_nav_basis_uses_mean_nav_and_ratio_is_measurable():
    """`fee_annual_pct_nav` 的分母是平均净值；比值恰为 平均净值/初始资本。"""
    cost = build_cost_report(
        nav_days=244, capital=100_000.0, fees=[1000.0], nav_mean=68_200.0)
    assert cost["nav_mean"] == pytest.approx(68_200.0)
    assert cost["fee_annual_pct"] == pytest.approx(1.0)
    # 亏损窗口：净值均值只有起点的 0.682 ⇒ 同基成本率是历史列的 1.47 倍（低估）。
    assert cost["fee_annual_pct_nav"] == pytest.approx(1000.0 / 68_200.0 * 100.0)
    assert (cost["fee_annual_pct_nav"] / cost["fee_annual_pct"]
            == pytest.approx(100_000.0 / 68_200.0))
    assert cost["fee_annual_pct_nav"] > cost["fee_annual_pct"]


def test_nav_basis_high_window_overstates_legacy():
    """赚钱窗口（净值均值 1.134× 起点）里历史列**高估**成本拖累。"""
    cost = build_cost_report(
        nav_days=244, capital=100_000.0, fees=[1000.0], nav_mean=113_400.0)
    assert cost["fee_annual_pct_nav"] < cost["fee_annual_pct"]


@pytest.mark.parametrize("bad", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_nav_mean_unusable_gives_none_not_zero(bad):
    """`nav_mean` 缺值/非正/非有限 ⇒ `fee_annual_pct_nav` 是 `None`（不是 0、不是 nan）。"""
    cost = build_cost_report(
        nav_days=244, capital=100_000.0, fees=[1000.0], nav_mean=bad)
    assert cost["nav_mean"] is None
    assert cost["fee_annual_pct_nav"] is None


def test_nav_basis_needs_years():
    """没有净值天数 ⇒ 年化无意义（历史列 nan、净值列 None），不制造 0。"""
    cost = build_cost_report(nav_days=0, capital=100_000.0, fees=[1000.0],
                             nav_mean=100_000.0)
    assert cost["years"] == 0.0
    assert cost["fee_annual_pct"] != cost["fee_annual_pct"]  # nan
    assert cost["fee_annual_pct_nav"] is None


def test_capital_unusable_gives_nan_but_nav_basis_still_works():
    """初始资本缺值只毁掉历史列；净值口径仍能出数（它不依赖资本）。"""
    cost = build_cost_report(nav_days=244, capital=float("nan"),
                             fees=[1000.0], nav_mean=50_000.0)
    assert cost["fee_annual_pct"] != cost["fee_annual_pct"]  # nan
    assert cost["fee_annual_pct_nav"] == pytest.approx(2.0)


# ------------------------------------------------------------ 融券费的三态语义

def test_borrow_missing_is_not_the_same_as_zero():
    """没有融券腿（`None`）⇒ 三键明确「不可用」，且**不等于**不含融券那列。"""
    cost = build_cost_report(nav_days=244, capital=100_000.0, fees=[1000.0],
                             nav_mean=100_000.0)
    assert cost["borrow_fee_total"] is None
    assert cost["borrow_available"] is False
    assert cost["fee_annual_pct_incl_borrow"] is None
    assert cost["fee_annual_pct_incl_borrow_nav"] is None
    assert cost["fee_annual_pct_incl_borrow"] != cost["fee_annual_pct"]


def test_borrow_measured_zero_equals_excluding_column():
    """算过且为零（`0.0`）⇒ `available=True`，两列逐位相等（这是**真**相等）。"""
    cost = build_cost_report(nav_days=244, capital=100_000.0, fees=[1000.0],
                             nav_mean=100_000.0, borrow_fee_total=0.0)
    assert cost["borrow_fee_total"] == 0.0
    assert cost["borrow_available"] is True
    assert cost["fee_annual_pct_incl_borrow"] == pytest.approx(cost["fee_annual_pct"])
    assert (cost["fee_annual_pct_incl_borrow_nav"]
            == pytest.approx(cost["fee_annual_pct_nav"]))


def test_borrow_positive_adds_on_both_bases():
    cost = build_cost_report(nav_days=244, capital=100_000.0, fees=[1000.0],
                             nav_mean=50_000.0, borrow_fee_total=1500.0)
    assert cost["borrow_fee_total"] == 1500.0
    assert cost["fee_annual_pct_incl_borrow"] == pytest.approx(2.5)
    assert cost["fee_annual_pct_incl_borrow_nav"] == pytest.approx(5.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_borrow_non_finite_degrades_to_unavailable(bad):
    """非有限值不是「测到的费用」⇒ 退回不可用，不许进响应体（纪律 307/310）。"""
    cost = build_cost_report(nav_days=244, capital=100_000.0, fees=[1000.0],
                             borrow_fee_total=bad)
    assert cost["borrow_fee_total"] is None
    assert cost["borrow_available"] is False
    assert cost["fee_annual_pct_incl_borrow"] is None


# --------------------------------------------------------- 换手分母必须带来源

def test_turnover_denominator_is_nav_days_when_available():
    cost = build_cost_report(nav_days=10, capital=100_000.0,
                             turnover=[0.1] * 10)
    assert cost["turnover_den_source"] == "nav_days"
    assert cost["turnover_days"] == 10
    assert cost["turnover_daily"] == pytest.approx(0.1)


def test_turnover_falls_back_to_rows_but_says_so(caplog):
    """`nav_days=0` 时仍出数，但必须标来源并打一次可见告警（纪律 140/295）。"""
    import core.cost_report as cr
    cr._TURNOVER_DEN_WARNED = False  # 告警是「一次」语义，测试里显式复位
    with caplog.at_level(logging.WARNING, logger="core.cost_report"):
        cost = build_cost_report(nav_days=0, capital=100_000.0,
                                 turnover=[0.2, 0.4, 0.6])
    assert cost["turnover_den_source"] == "trade_rows"
    assert cost["turnover_days"] == 3
    assert cost["turnover_daily"] == pytest.approx(1.2 / 3)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("nav_days=0" in m for m in msgs), "换手分母换义必须打可见告警"


def test_turnover_unavailable_is_explicit():
    cost = build_cost_report(nav_days=10, capital=100_000.0, turnover=None)
    assert cost["turnover_available"] is False
    assert cost["turnover_days"] is None
    assert cost["turnover_den_source"] is None


# --------------------------------------------------------------- 结构锁（防回归）

def test_engine_wires_nav_mean_in_currency(monkeypatch):
    """引擎装配层必须把**归一净值**乘回资本再当分母（结构上最容易写错的一格）。

    修这一条时第一版就是直接传 `float(nav_s.mean())`——而 `sim["nav"]` 是归一到
    1.0 的倍数序列 ⇒ 分母变成 ~1 元，成本率被放大 5 个数量级。这里用引擎真跑
    一遍，把「`fee_annual_pct_nav` 的比值恰好是 资本/平均净值」钉住。
    """
    from core.engine import run_backtest
    import numpy as np
    import pandas as pd

    codes = ["600000.SH", "000001.SZ"]
    dates = pd.bdate_range("2024-01-02", periods=12)
    rows = []
    for i, code in enumerate(codes):
        close = 10.0 * np.cumprod(np.concatenate(
            [[1.0], np.full(11, 1.0 + (0.01 if i == 0 else 0.006))]))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(12, 0.05), "amount": np.full(12, 1.0e9),
            "am20": np.full(12, 1.0e9), "turn20": np.full(12, 0.05),
        }))
    frame = pd.concat(rows, ignore_index=True)
    scores = pd.DataFrame({c: np.full(12, 3.0 - i) for i, c in enumerate(codes)},
                          index=dates)
    res = run_backtest(
        frame, codes=codes, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=100_000.0, top_n=1, freq="daily", warmup_days=0,
        external_scores=scores, slippage_bps=0.0, buy_cost=0.0005,
        sell_cost=0.0015, min_commission=0.0, amount_q=0.0,
        selection_mode="top_n", sell_down_to_target=False, reject_fallback=False,
    )
    cost = res["cost"]
    nav_mean_ccy = float(res["nav"].mean()) * float(res["capital"])
    assert cost["nav_mean"] == pytest.approx(nav_mean_ccy)
    # 5 个数量级的错会在这里直接炸：分母是 ~1 元 vs ~10 万元。
    assert 0.0 < cost["fee_annual_pct_nav"] < 100.0
    assert cost["fee_annual_pct_nav"] == pytest.approx(
        cost["fee_total"] / nav_mean_ccy / cost["years"] * 100.0)
    assert cost["borrow_available"] is False


def _src(rel: str) -> str:
    return (SRC_ROOT / rel).read_text(encoding="utf-8")


def test_no_truthiness_fallback_for_borrow_fee():
    """装配层不得再用 `borrow_fee_total ... or 0.0` 把「没算」写成 0。"""
    for rel in ("core/engine/result.py", "core/event_engine/runner.py"):
        src = _src(rel)
        assert "borrow_fee_total" in src
        for line in src.splitlines():
            if "borrow_fee_total" in line and "or 0.0" in line:
                raise AssertionError(f"{rel} 仍在用真值回落读融券费: {line.strip()}")


def test_simulate_reports_three_state_borrow():
    """引擎出口必须是三态：`borrow_charged` 为假时落 `None`。"""
    src = _src("core/engine/simulate.py")
    assert "borrow_charged" in src
    assert '"borrow_fee_total": borrow_fee_total if borrow_charged else None' in src


def test_cost_report_has_no_second_turnover_denominator():
    """换手分母只许是净值天数；旧写法 `nav_days or int(len(` 不许复活。"""
    src = _src("core/cost_report.py")
    assert "nav_days or int(len(" not in src
    assert "turnover_den_source" in src
