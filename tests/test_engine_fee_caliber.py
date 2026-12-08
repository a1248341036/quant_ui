# -*- coding: utf-8 -*-
"""费用口径必须随读数落盘，且必须是**生效值**（缺陷 IB，docs §70.152）。

病根：`run_backtest(sell_cost=0.00125)` 的入参是万12.5 常数，而
`core/engine/prepare.py` 在 `statutory_stamp_duty=True` 时用
`trading_config.sell_cost_series(dates, base)` 换成按日期解析的法定日程
（2023-08-28 印花税减半 ⇒ 万7.5），`statutory_fee_split=True` 时再拆成
佣金 / 印花税 / 过户费三项。归档只记入参 ⇒ 两条 run 参数逐位相同、实际扣的钱不同，
会被判成「同口径可比」。

本测试锁三件事：
1. `build_fee_caliber` 把逐日数组归一成 `mode=series` + 首/末/最小/最大，
   且**不展开**成几千行（report.json 不能爆）；
2. 引擎结果里的 `fee_caliber` 是**生效值**：跨 2023-08-28 的窗口
   `sell_cost_basis == "statutory_schedule"` 且 max≠min；显式钉死费率 ⇒ `flat`；
3. 门禁 `ruler.fee_caliber` 从**执行结果**派生（不是 policy 重算），
   且 `scripts/diff_run_caliber.py` 把 `fee_caliber` 当口径段 ⇒ 有差即「口径不同」。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import trading_config  # noqa: E402
from core.cost_report import build_fee_caliber  # noqa: E402
from core.engine import run_backtest  # noqa: E402


def _panel(start="2023-06-01", end="2023-10-31", n_codes=6):
    """小面板：列就够引擎跑通（open/close/high/low/amount/turnover）。"""
    dates = pd.bdate_range(start, end)
    codes = [f"{i:06d}.SZ" for i in range(1, n_codes + 1)]
    rng = np.random.default_rng(7)
    rows = []
    px = {c: 10.0 + i for i, c in enumerate(codes)}
    for d in dates:
        for i, c in enumerate(codes):
            px[c] *= float(np.exp(rng.normal(0.0, 0.01)))
            p = px[c]
            rows.append({
                "date": d, "code": c,
                "open": p * 1.001, "close": p, "high": p * 1.01, "low": p * 0.99,
                "pre_close": p, "amount": 5e8, "turnover": 2.0,
                "volume": 1e7, "is_trade": 1, "not_st": 1, "is_st": 0,
                "tot_cap": 1e10, "float_cap": 8e9,
                "am20": 5e8, "turn20": 2.0,
                "industry_sw_l1": "电子",
            })
    panel = pd.DataFrame(rows)
    panel["factor"] = (
        panel.groupby("date")["close"].rank(pct=True).astype(float)
    )
    return panel


def _codes(panel):
    return sorted(panel["code"].unique())


def _run(**kw):
    panel = _panel()
    codes = _codes(panel)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    # 分数矩阵（外部分数注入，省掉 DSL 依赖）：逐日截面拉平，方便顶部 3 名换手
    rng = np.random.default_rng(11)
    scores = pd.DataFrame(rng.normal(size=(len(dates), len(codes))),
                          index=dates, columns=codes)
    base = dict(
        codes=codes,
        factor="pred", ascending=False, start="2023-07-01", end="2023-10-30",
        capital=100000.0, top_n=3, freq="weekly", cash_mode=True,
        external_scores=scores,
    )
    base.update(kw)
    return run_backtest(panel, **base)


# ---------------------------------------------------------------- 归一化 ----------
def test_scalar_and_series_are_distinguished():
    flat = build_fee_caliber(buy_cost=0.00025, sell_cost=0.00125)
    assert flat["sell_cost_basis"] == "flat"
    assert flat["sell_cost"] == pytest.approx(0.00125)
    assert flat["fee_split"] is False

    dates = pd.bdate_range("2023-06-01", "2023-10-31")
    series = trading_config.sell_cost_series(dates, trading_config.SELL_COST)
    sched = build_fee_caliber(
        buy_cost=0.00025, sell_cost=series,
        sell_commission=trading_config.SELL_COMMISSION,
        stamp_duty=trading_config.stamp_duty_series(dates, trading_config.SELL_COST),
        transfer_fee=trading_config.TRANSFER_FEE,
    )
    assert sched["sell_cost_basis"] == "statutory_schedule"
    assert sched["fee_split"] is True
    # 不展开：4 个数 + 天数，而不是 100+ 个元素
    assert set(sched["sell_cost"]) == {"mode", "n_days", "first", "last", "min", "max"}
    assert sched["sell_cost"]["mode"] == "series"
    assert sched["sell_cost"]["n_days"] == len(dates)
    # 2023-08-28 印花税减半 ⇒ 全价从 0.00125 掉到 0.00075
    assert sched["sell_cost"]["max"] == pytest.approx(0.00125)
    assert sched["sell_cost"]["min"] == pytest.approx(0.00075)
    assert sched["sell_cost"]["first"] > sched["sell_cost"]["last"]


def test_missing_is_not_zero():
    """缺项落 None（纪律 134），不补 0.0。"""
    cal = build_fee_caliber(buy_cost=0.00025, sell_cost=0.00125)
    assert cal["spread_bps"] is None
    assert cal["min_commission"] is None
    assert cal["slippage_bps"] is None
    assert cal["stamp_duty"] is None


# ---------------------------------------------------------------- 引擎生效值 ----------
def test_engine_reports_effective_statutory_schedule():
    """窗口跨 2023-08-28 ⇒ 生效值是逐日日程，不是入参常数。"""
    res = _run()
    cal = res["fee_caliber"]
    assert cal["sell_cost_basis"] == "statutory_schedule", cal
    assert cal["fee_split"] is True
    assert cal["sell_cost"]["max"] > cal["sell_cost"]["min"]
    # 入参仍是常数万12.5——正是「参数 ≠ 生效值」的那一半
    assert trading_config.SELL_COST == pytest.approx(0.00125)


def test_engine_flat_when_rate_pinned():
    """显式钉死费率 ⇒ 引擎不解析法定日程，归档写 flat。"""
    res = _run(sell_cost=0.0008)
    cal = res["fee_caliber"]
    assert cal["sell_cost_basis"] == "flat", cal
    assert cal["sell_cost"] == pytest.approx(0.0008)
    assert cal["fee_split"] is False


def test_engine_flat_when_statutory_disabled():
    res = _run(statutory_stamp_duty=False, statutory_fee_split=False)
    cal = res["fee_caliber"]
    assert cal["sell_cost_basis"] == "flat"
    assert cal["sell_cost"] == pytest.approx(trading_config.SELL_COST)


# ---------------------------------------------------------------- 归档可以判口径 ----------
def test_caliber_diff_detects_fee_change():
    """两条 run 参数相同、费用口径不同 ⇒ 对比器必须判「口径不同」。"""
    from scripts.diff_run_caliber import build_diff

    a = {"gate": {"ruler": {"source": "submit"},
                  "fee_caliber": _run().get("fee_caliber")}}
    b = {"gate": {"ruler": {"source": "submit"},
                  "fee_caliber": _run(statutory_stamp_duty=False).get("fee_caliber")}}
    out = build_diff(a, b)
    assert out["verdict"] == "different_caliber", out
    assert any("sell_cost_basis" in k or "sell_cost" in k
               for k, _va, _vb in out["diffs"]["fee_caliber"])


def test_same_caliber_when_fee_identical():
    from scripts.diff_run_caliber import build_diff

    # 口径段必须**两侧都在**：`eval_params` 缺一侧就是「口径未知」不是「相同」
    # （缺陷 GL / 纪律 163），所以这里显式带上它。
    # `thresholds` 同一条纪律的第二个段：两侧都没落盘时 `verdict` 是
    # `unknown_threshold`（判定线未知），不是 `same_caliber`——本用例问的是
    # 「费用口径相同 ⇒ 同口径」，判据段必须齐，否则它测的是另一件事。
    def _rep(**kw):
        return {"gate": {"ruler": {"source": "submit"},
                         "eval_params": {"amount_q": 0.2, "top_n": 10},
                         "thresholds": {"min_excess_annual": 3.0,
                                        "min_excess_sharpe": 0.5},
                         "fee_caliber": _run(**kw).get("fee_caliber")}}

    out = build_diff(_rep(), _rep())
    assert out["absent"] == [], out
    assert out["verdict"] == "same_caliber", out
