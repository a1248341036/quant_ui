"""缺陷 EP 回归：Brinson 归因的两处口径错误。

1. 月度收益必须走总回报（乘 adjfactor 区间倍数），否则除权月的假跳空被算成真实亏损，
   污染配置/选择效应（与引擎 §70.52 / 缺陷 EC 同一套换算，写法必须是 (1+ret)·r−1）。
2. `dates` / `weight_history` 是位置语义，价格矩阵是日期标签语义。旧实现先按
   `dates.isin(cal)` 剔日期、再拿剔完后的位置索引 weight_history，又用 cal 的位置取
   close_mat[t0]/[t1] ⇒ 任何缺失日都会让权重与价格整体错位且不报错。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.attribution import brinson_attribution


def _panel(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _month_days(n: int, month: int = 1) -> list[pd.Timestamp]:
    return [pd.Timestamp(2024, month, d) for d in range(1, n + 1)]


def test_total_return_uses_adjfactor_multiple():
    """除息月：close 10→9.5（−5%）+ adjfactor 1→1/0.95 ⇒ 总回报 0，不是 −5%。"""
    days = _month_days(2)
    af1 = 1.0 / 0.95
    panel = _panel([
        {"date": days[0], "code": "A", "close": 10.0, "adjfactor": 1.0},
        {"date": days[1], "code": "A", "close": 9.5, "adjfactor": af1},
    ])
    detail, summary = brinson_attribution(
        panel=panel, codes=["A"], weight_history=[{"A": 1.0}, {"A": 1.0}],
        dates=pd.DatetimeIndex(days), industry_map={"A": "银行"},
    )
    assert len(detail) == 1
    row = detail.iloc[0]
    # (1 + (−0.05)) × (af1/1.0) − 1 == 0
    assert row["combo_ret"] == pytest.approx(0.0, abs=1e-12)
    assert row["bench_ret"] == pytest.approx(0.0, abs=1e-12)
    assert row["total"] == pytest.approx(0.0, abs=1e-12)


def test_total_return_is_not_ret_times_r():
    """缺陷 EM 的写法（ret·r）会把 10 转 10 那样的除权算成 −100%。"""
    days = _month_days(2)
    panel = _panel([
        {"date": days[0], "code": "A", "close": 10.0, "adjfactor": 1.0},
        # 10 转 10：价格腰斩，adjfactor 翻倍 ⇒ 总回报 0
        {"date": days[1], "code": "A", "close": 5.0, "adjfactor": 2.0},
    ])
    detail, _ = brinson_attribution(
        panel=panel, codes=["A"], weight_history=[{"A": 1.0}, {"A": 1.0}],
        dates=pd.DatetimeIndex(days), industry_map={"A": "电子"},
    )
    assert detail.iloc[0]["combo_ret"] == pytest.approx(0.0, abs=1e-12)


def test_weights_aligned_by_position_not_by_filtered_dates():
    """月初头两天全池无价：区间端点应取有价的日子，权重也要取同一天的。

    A 在这三天 10→20（+100%），B 10→11（+10%）。Jan1/Jan2 barrier 无数据时，
    正确的月初权重是 Jan3 的 {B:1}（组合收益 +10%）；旧实现会取 weight_history[0]
    的 {A:1} 并把 Jan3 当区间起点，读成 +100%。
    """
    days = _month_days(5)
    w = [{}, {}, {"B": 1.0}, {"B": 1.0}, {"B": 1.0}]
    panel = _panel([
        {"date": days[2], "code": "A", "close": 10.0},
        {"date": days[3], "code": "A", "close": 15.0},
        {"date": days[4], "code": "A", "close": 20.0},
        {"date": days[2], "code": "B", "close": 10.0},
        {"date": days[3], "code": "B", "close": 10.5},
        {"date": days[4], "code": "B", "close": 11.0},
    ])
    detail, _ = brinson_attribution(
        panel=panel, codes=["A", "B"], weight_history=w,
        dates=pd.DatetimeIndex(days), industry_map={"A": "电子", "B": "电子"},
    )
    assert len(detail) == 1
    assert detail.iloc[0]["combo_ret"] == pytest.approx(0.10, abs=1e-9)


def test_price_matrix_realigned_to_dates_when_backtest_skips_days():
    """dates 是 panel 日历的子集（回测跳过 Jan3）：区间终点必须是 Jan5 而不是 Jan3。"""
    days = _month_days(5)
    backtest_days = [days[0], days[2], days[4]]
    panel = _panel([
        {"date": days[0], "code": "A", "close": 10.0},
        {"date": days[1], "code": "A", "close": 10.0},
        {"date": days[2], "code": "A", "close": 10.0},
        {"date": days[3], "code": "A", "close": 15.0},
        {"date": days[4], "code": "A", "close": 20.0},
    ])
    detail, _ = brinson_attribution(
        panel=panel, codes=["A"],
        weight_history=[{"A": 1.0} for _ in backtest_days],
        dates=pd.DatetimeIndex(backtest_days), industry_map={"A": "电子"},
    )
    assert len(detail) == 1
    # Jan1(10) → Jan5(20) = +100%；旧实现读成 Jan1 → Jan3 = 0%
    assert detail.iloc[0]["combo_ret"] == pytest.approx(1.0, abs=1e-9)


def test_missing_adjfactor_warns_and_falls_back_to_raw(capsys):
    days = _month_days(2)
    panel = _panel([
        {"date": days[0], "code": "A", "close": 10.0},
        {"date": days[1], "code": "A", "close": 9.5},
    ])
    detail, _ = brinson_attribution(
        panel=panel, codes=["A"], weight_history=[{"A": 1.0}, {"A": 1.0}],
        dates=pd.DatetimeIndex(days), industry_map={"A": "银行"},
    )
    err = capsys.readouterr().err
    assert "adjfactor" in err and "缺陷 EP" in err
    assert detail.iloc[0]["combo_ret"] == pytest.approx(-0.05, abs=1e-12)


def test_all_nan_adjfactor_warns(capsys):
    days = _month_days(2)
    panel = _panel([
        {"date": days[0], "code": "A", "close": 10.0, "adjfactor": np.nan},
        {"date": days[1], "code": "A", "close": 11.0, "adjfactor": np.nan},
    ])
    detail, _ = brinson_attribution(
        panel=panel, codes=["A"], weight_history=[{"A": 1.0}, {"A": 1.0}],
        dates=pd.DatetimeIndex(days), industry_map={"A": "银行"},
    )
    err = capsys.readouterr().err
    assert "全为 NaN" in err
    assert detail.iloc[0]["combo_ret"] == pytest.approx(0.10, abs=1e-12)


def test_length_mismatch_still_raises():
    days = _month_days(2)
    panel = _panel([{"date": d, "code": "A", "close": 10.0} for d in days])
    with pytest.raises(ValueError):
        brinson_attribution(
            panel=panel, codes=["A"], weight_history=[{"A": 1.0}],
            dates=pd.DatetimeIndex(days), industry_map={"A": "银行"},
        )


def test_empty_codes_returns_empty_frames():
    days = _month_days(2)
    panel = _panel([{"date": d, "code": "A", "close": 10.0} for d in days])
    detail, summary = brinson_attribution(
        panel=panel, codes=[], weight_history=[{"A": 1.0}, {"A": 1.0}],
        dates=pd.DatetimeIndex(days), industry_map={},
    )
    assert detail.empty and summary.empty
