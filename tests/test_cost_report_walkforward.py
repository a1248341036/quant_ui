"""缺陷 HP（§70.141）与 HQ（§70.141 一）回归：成本/换手读数覆盖到扫描与归因，且单位只定义一次。

HP 的病灶：同一份成本读数在主回测页有、在 `/backtest/sweep` 的三个分页（`event` /
`rolling_event` / `rolling`）与 `/backtest/attribution` 全都没有 ⇒ 「净额高」无法区分
「赚得多」与「几乎不交易」（纪律 139/141）。事件腿连 `cost` 段都不上报。

HQ 的病灶：`cost.fee_annual_pct` 在引擎侧是**百分数**（`* 100.0`），两个页面又过了一次
`pct()`（×100）⇒ 年成本被放大 100 倍（8.15% 印成 815.00%）。

七组守卫：
1. `build_cost_report` 的年化口径 = `fee_total / capital / years * 100`（百分数，不是小数）；
2. `fee_days` 按**不同成交日**数，换手分母是**净值天数**不是 `trades` 行数（纪律 140）；
3. 缺换手列 ⇒ 三个键全 `None` + `turnover_available=False`（纪律 134，不落 0.0）；
4. `walkforward._metrics_row` 带成本/换手；底层没 `cost` 段 ⇒ `cost_available=False`；
5. `_aggregate` / `_rolling_summary` 带 `mean_fee_annual_pct` / `mean_turnover_annual`，
   全 NaN 列回落 `None`；`golden_cross_sweep` 空结果的列清单含新键（防「手挑字段漏第 N+1 个」）；
6. 事件腿结果自带 `cost`（`branch=cash_lots`）且换手非空；
7. 静态守卫：前端不得再对 `fee_annual_pct` 乘 100（单位只在 `feeAnnualText` 定义一次）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.cost_report import (
    TRADING_DAYS_PER_YEAR,
    build_cost_report,
    label_branch,
)

REPO = Path(__file__).resolve().parents[1]
STATIC_SRC = REPO / "static" / "src"


# ---------------------------------------------------------------- 1. 年化口径与单位
def test_fee_annual_pct_is_percent_not_fraction():
    """`fee_annual_pct` 是百分数（缺陷 HQ 的根因就在这里）。"""
    cost = build_cost_report(
        nav_days=244, capital=100_000.0, fees=[500.0, 500.0],
    )
    # 1000 元 / 10 万 / 1 年 = 1.0% ⇒ 读数必须是 1.0，不是 0.01
    assert cost["years"] == pytest.approx(1.0)
    assert cost["fee_annual_pct"] == pytest.approx(1.0)
    assert cost["fee_total"] == pytest.approx(1000.0)


def test_fee_annual_pct_incl_borrow_adds_borrow_only():
    cost = build_cost_report(
        nav_days=244, capital=100_000.0, fees=[1000.0], borrow_fee_total=2000.0,
    )
    assert cost["fee_annual_pct"] == pytest.approx(1.0)
    assert cost["fee_annual_pct_incl_borrow"] == pytest.approx(3.0)
    # 融券费单列，不进 `fee_total`（否则加总会双算）
    assert cost["fee_total"] == pytest.approx(1000.0)


# ---------------------------------------------------------------- 2. 分母与计日
def test_fee_days_counts_distinct_dates_not_rows():
    """事件腿 `trades_detail` 是逐笔成交：同一天 3 笔只能算 1 个交费日。"""
    cost = build_cost_report(
        nav_days=10, capital=100_000.0,
        fees=[5.0, 5.0, 5.0, 7.0],
        fee_dates=["2024-01-02"] * 3 + ["2024-01-05"],
    )
    assert cost["fee_days"] == 2

    # 长度对不上时退回「非零行数」，且不假装成日数
    fallback = build_cost_report(
        nav_days=10, capital=100_000.0, fees=[5.0, 0.0, 7.0],
        fee_dates=["2024-01-02"],
    )
    assert fallback["fee_days"] == 2


def test_turnover_denominator_is_nav_days_not_trade_rows():
    """换手分母是净值天数（纪律 140）；用行数会把日均换手放大数倍。"""
    # 10 个净值日里只有 2 天调仓，合计单边换手 0.5
    cost = build_cost_report(
        nav_days=10, capital=100_000.0, turnover=[0.25, 0.25],
    )
    assert cost["turnover_days"] == 10
    assert cost["turnover_trade_days"] == 2
    assert cost["turnover_daily"] == pytest.approx(0.05)
    assert cost["turnover_annual"] == pytest.approx(0.05 * TRADING_DAYS_PER_YEAR)
    assert cost["turnover_available"] is True


# ---------------------------------------------------------------- 3. 缺列 ≠ 0
def test_missing_turnover_is_none_not_zero():
    cost = build_cost_report(nav_days=20, capital=100_000.0, fees=[10.0])
    assert cost["turnover_daily"] is None
    assert cost["turnover_annual"] is None
    assert cost["turnover_trade_days"] is None
    assert cost["turnover_available"] is False
    assert cost["fee_available"] is True


def test_missing_fees_is_flagged_available_false():
    cost = build_cost_report(nav_days=20, capital=100_000.0)
    assert cost["fee_available"] is False
    assert cost["fee_days"] == 0


def test_label_branch_marks_fee_basis():
    cash = label_branch(build_cost_report(nav_days=10, capital=1e5, fees=[1.0]),
                        branch="cash_lots", note="现金账本")
    assert cash["branch"] == "cash_lots"
    assert cash["fee_basis"] == "explicit_fees_only"
    weight = label_branch(build_cost_report(nav_days=10, capital=1e5, fees=[1.0]),
                          branch="vector_weight", note="权重向量")
    assert weight["fee_basis"] == "explicit_fees_plus_spread_and_slippage"


# ---------------------------------------------------------------- 4. 折叠表带成本
def _fake_res(fee_annual_pct=8.15, turnover_annual=40.5, with_cost=True) -> dict:
    res = {
        "nav": pd.Series([1.0, 1.1]),
        "metrics": {"总收益": 0.1, "年化收益": 0.2, "夏普": 1.5,
                    "最大回撤": -0.05, "卡玛": 4.0, "胜率": 0.6},
    }
    if with_cost:
        res["cost"] = {
            "fee_annual_pct": fee_annual_pct,
            "turnover_annual": turnover_annual,
            "turnover_daily": 0.166,
            "turnover_available": True,
            "fee_basis": "explicit_fees_only",
        }
    return res


def test_metrics_row_carries_cost_and_turnover():
    from core.walkforward import _metrics_row

    row = _metrics_row(1, "2024-01-01", "2024-06-30", _fake_res())
    assert row["fee_annual_pct"] == pytest.approx(8.15)
    assert row["turnover_annual"] == pytest.approx(40.5)
    assert row["turnover_available"] is True
    assert row["cost_available"] is True
    assert row["fee_basis"] == "explicit_fees_only"


def test_metrics_row_without_cost_reports_unavailable():
    """底层没 `cost` 段时不许写 0.0（否则「没测」会被读成「零成本」）。"""
    from core.walkforward import _metrics_row

    row = _metrics_row(1, "2024-01-01", "2024-06-30", _fake_res(with_cost=False))
    assert row["fee_annual_pct"] is None
    assert row["turnover_annual"] is None
    assert row["turnover_available"] is False
    assert row["cost_available"] is False


# ---------------------------------------------------------------- 5. 汇总行与空结果
def test_aggregate_and_rolling_summary_carry_cost_means():
    from core.walkforward import _aggregate, _metrics_row, _rolling_summary

    rows = pd.DataFrame([
        _metrics_row(1, "a", "b", _fake_res(8.0, 40.0)),
        _metrics_row(2, "c", "d", _fake_res(4.0, 20.0)),
    ])
    agg = _aggregate(rows, {"short": 3, "long": 10})
    assert agg["mean_fee_annual_pct"] == pytest.approx(6.0)
    assert agg["mean_turnover_annual"] == pytest.approx(30.0)
    assert agg["cost_available"] is True

    # rolling 汇总需要 `trained` 列，补上再调
    rows2 = rows.copy()
    rows2["trained"] = [True, True]
    summ = _rolling_summary(rows2)
    assert summ["mean_fee_annual_pct"] == pytest.approx(6.0)
    assert summ["mean_turnover_annual"] == pytest.approx(30.0)


def test_aggregate_cost_mean_is_none_when_all_missing():
    """全 NaN 列回落 `None`——汇总行也不能把「没测」印成 0.0。"""
    from core.walkforward import _aggregate, _metrics_row

    rows = pd.DataFrame([
        _metrics_row(1, "a", "b", _fake_res(with_cost=False)),
        _metrics_row(2, "c", "d", _fake_res(with_cost=False)),
    ])
    agg = _aggregate(rows, {"short": 3, "long": 10})
    assert agg["mean_fee_annual_pct"] is None
    assert agg["mean_turnover_annual"] is None
    assert agg["cost_available"] is False


def test_sweep_empty_fallback_columns_include_cost():
    """空结果的列清单必须含新键（纪律 102：手挑字段必然漏第 N+1 个）。"""
    from core.walkforward import golden_cross_sweep

    # 无参数组合 ⇒ 走空结果回落分支，不必真跑回测
    summary, heatmap, windows = golden_cross_sweep(
        pd.DataFrame(columns=["date", "code", "close"]), [],
        "2024-01-01", "2024-02-01", 1e5,
        short_list=[], long_list=[],
    )
    assert not len(summary)
    for key in ("fee_annual_pct", "turnover_annual",
                "turnover_available", "cost_available"):
        assert key in windows.columns, f"空结果列清单缺 {key}"


# ---------------------------------------------------------------- 6. 事件腿上报 cost
def test_event_leg_reports_cost(panel):
    from core.event_engine import Context, EventStrategy, run_event_backtest
    from conftest import CODES, END, START

    class BuyFirstStrategy(EventStrategy):
        def __init__(self) -> None:
            self._done = False

        def on_bar(self, ctx: Context, bar) -> None:
            if self._done:
                return
            self._done = True
            for code in ctx.codes[:2]:
                if ctx.is_tradable(code):
                    ctx.order_target_pct(code, 0.4)

    res = run_event_backtest(
        panel=panel, codes=CODES, strategy_class=BuyFirstStrategy,
        start=START, end=END, capital=1_000_000,
    )
    cost = res["cost"]
    assert cost["branch"] == "cash_lots"
    assert cost["fee_basis"] == "explicit_fees_only"
    assert cost["fee_available"] is True
    # 真的买了 ⇒ 成本必须非零（对照组有效性：全 0 时这条测试没有分辨力）
    assert cost["fee_total"] > 0.0
    # 事件腿有 `trades` 换手列 ⇒ 换手读数必须存在
    assert cost["turnover_available"] is True
    assert cost["turnover_annual"] > 0.0


# ---------------------------------------------------------------- 7. 单位静态守卫
@pytest.mark.parametrize("rel", ["views/Backtest.vue", "views/History.vue"])
def test_no_view_rescales_fee_annual_pct(rel: str):
    """缺陷 HQ 守卫：页面不得再对 `fee_annual_pct` 乘 100（单位只在 format.js 定义）。"""
    src = (STATIC_SRC / rel).read_text(encoding="utf-8")
    offenders = []
    for lineno, line in enumerate(src.splitlines(), 1):
        if line.lstrip().startswith(("*", "//", "<!--")):
            continue
        if "fee_annual_pct" in line and ("* 100" in line or "*100" in line):
            offenders.append((lineno, line.strip()))
    assert not offenders, f"{rel} 里仍有把百分数再乘 100 的地方: {offenders}"


def test_fee_annual_text_defined_once():
    """单位格式化只能有一处实现（否则第 N+1 个消费者又会自己乘一次）。"""
    hits = [p for p in STATIC_SRC.rglob("*.js")
            if "export function feeAnnualText" in p.read_text(encoding="utf-8")]
    assert [p.name for p in hits] == ["format.js"]


@pytest.mark.parametrize("rel", ["backend/routers/backtest.py",
                                 "core/walkforward.py",
                                 "core/engine/result.py",
                                 "core/event_engine/runner.py"])
def test_no_backend_rescales_fee_annual_pct(rel: str):
    """缺陷 HR（§70.142）：后端也不许对百分数再乘 100。

    修前 `QuantStats` 报告标题里是 `_cost['fee_annual_pct'] * 100`，把 1.02% 印成
    102.00%——前端修完了，**第四条第 N+1 个消费点**还留在后端（纪律 102）。
    """
    src = (REPO / rel).read_text(encoding="utf-8")
    offenders = []
    for lineno, line in enumerate(src.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith(("#", "*", '"""', "'''")):
            continue
        # 排除产出侧（`cost_report.py` 才是唯一允许乘 100 的地方，不在此参数表里）
        if "fee_annual_pct" in line and ("* 100" in line or "*100" in line):
            offenders.append((lineno, line.strip()))
    assert not offenders, f"{rel} 里仍有把百分数再乘 100 的地方: {offenders}"


# ---------------------------------------------------------------- 8. 接线守卫（纪律 59）
def test_attribution_router_returns_cost():
    """`/backtest/attribution` 必须把引擎的 `cost` 段带出去（缺陷 HP）。"""
    src = (REPO / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    assert '"cost": _cost_payload(res.get("cost"))' in src


def test_sweep_views_consume_cost_columns():
    """扫描/滚动两个汇总表必须渲染成本与换手（纪律 141：纪律要有消费者）。"""
    src = (STATIC_SRC / "views" / "Backtest.vue").read_text(encoding="utf-8")
    for key in ("mean_fee_annual_pct", "mean_turnover_annual",
                "fee_annual_pct", "turnover_annual"):
        assert key in src, f"Backtest.vue 没有任何地方消费 {key}"
    # 逐窗口明细的表头映射也要覆盖新增两列，否则会印出英文字段名
    assert "windowColLabel" in src
