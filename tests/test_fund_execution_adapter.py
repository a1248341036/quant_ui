"""缺陷 ET：场外基金执行器与引擎调用约定的签名漂移。

引擎（``core/engine/simulate.py``）把成本模型四参数与拒单顺延两参数**无条件**
传给所有执行器；股票/ETF 腿跟上、``FundNavExecutionAdapter`` 没跟上，导致
``run_fund_backtest`` 在执行日直接 TypeError ——场外基金回测整条路径 100%
不可用（不是"读数偏差"，是"没有读数"）。四组用例：签名、定价不受成本参数影响、
顺延补位、端到端可跑。
"""
import numpy as np
import pandas as pd
import pytest

from core.execution import FundNavExecutionAdapter
from core.fund_engine import run_fund_backtest


def _adapter(n: int = 3, navs=(1.0, 1.0, 1.0), **kwargs):
    dates = pd.date_range("2024-01-01", periods=2)
    nav = np.tile(np.asarray(navs, dtype=float), (2, 1))
    return FundNavExecutionAdapter(
        codes=[f"00000{i}" for i in range(n)],
        open_mat=nav,
        valid_open=np.ones((2, n), dtype=bool),
        am20_mat=np.ones((2, n)),
        turnover_mat=np.ones((2, n)),
        limit_up=None,
        limit_down=None,
        dates=dates,
        buy_cost=0.0,
        sell_cost=0.0,
        lot_size=1,
        slippage_bps=0.0,
        max_participation=0.0,
        **kwargs,
    )


def test_adapter_accepts_engine_cost_kwargs():
    """引擎无条件传的四个成本参数必须被接收，否则整条基金链路 TypeError。"""
    adapter = _adapter(spread_bps=5.0, min_commission=5.0,
                       impact_coef=0.1, impact_vol=0.02)
    assert adapter.asset_type == "fund_nav"
    assert adapter.spread == pytest.approx(5.0 / 1e4)


def _call(adapter, cash, targets, chosen, pv=None, **kwargs):
    """每次传入全新的 positions dict：执行器会就地改写调用方的 dict。"""
    return adapter.execute_targets(
        cash=cash, positions={}, targets=targets, chosen_list=chosen,
        portfolio_value=cash if pv is None else pv, amount_threshold=0.0,
        signal_idx=0, exec_idx=1, **kwargs,
    )


def test_cost_kwargs_do_not_change_fund_fill_price(capsys):
    """场外基金按净值申赎：价差/佣金/冲击接受但不参与定价。"""
    plain = _adapter()
    loaded = _adapter(spread_bps=50.0, min_commission=5.0,
                      impact_coef=1.0, impact_vol=0.5)
    a = _call(plain, 10000.0, {0: 1.0}, [0])
    b = _call(loaded, 10000.0, {0: 1.0}, [0])
    assert a.trades_detail[0]["price"] == pytest.approx(
        b.trades_detail[0]["price"]), "成本参数不该改基金成交净值"
    assert a.cash == pytest.approx(b.cash)
    assert a.positions == b.positions


def test_nonzero_cost_kwargs_warn_visibly(capsys):
    """被忽略的参数必须可见（纪律⑭），否则用户以为成本已计入。"""
    _adapter()
    assert "不参与定价" not in capsys.readouterr().out
    _adapter(spread_bps=5.0)
    assert "不参与定价" in capsys.readouterr().out


def test_reject_fallback_swallows_shortfall_without_rejection():
    """现金只剩不足最小份额时，顺延补位静默换下一位候选、不记拒单。"""
    adapter = _adapter(navs=(1.0, 1.0, 1.0))
    res = _call(adapter, 500.0, {0: 0.5, 1: 0.5}, [0, 1], pv=1000.0,
                fallback_list=[2], reject_fallback=True)
    assert res.bought_codes == ["000000"]
    assert res.rejections == [], "顺延补位时不该记拒单"


def test_without_reject_fallback_keeps_old_behaviour():
    """关闭顺延补位时行为与旧版一致：买不满就记拒单，不碰候选池。"""
    adapter = _adapter(navs=(1.0, 1.0, 1.0))
    res = _call(adapter, 500.0, {0: 0.5, 1: 0.5}, [0, 1], pv=1000.0,
                fallback_list=[2])
    assert res.bought_codes == ["000000"]
    assert [r["reason"] for r in res.rejections] == ["现金不足/预算过小"]


def test_run_fund_backtest_end_to_end():
    """端到端守卫：这条链路曾经 100% TypeError，跑通就是回归基线。"""
    dates = pd.date_range("2022-01-03", periods=260, freq="B")
    navs = []
    for i, code in enumerate(["000001", "000002", "000003"]):
        rng = np.random.default_rng(i)
        rets = rng.normal(0.0004, 0.004, len(dates))
        rets[0] = 0.0
        navs.append(pd.DataFrame({"date": dates, "code": code,
                                  "nav": np.cumprod(1 + rets)}))
    res = run_fund_backtest(pd.concat(navs), ["000001", "000002", "000003"],
                            "mom20", False, "2022-02-01", "2023-02-01",
                            100000.0, 2, freq="monthly")
    assert len(res["nav"]) > 200
    assert np.isfinite(float(res["nav"].iloc[-1]))
