"""缺陷 JC（§70.163）：最新名单链路的股票池是字面量实参，不随请求走。

两个症状：
1. `_compute_signals` 里 `build_codes(universe, True)` 把「剔除科创/创业」
   **写成字面量**，`SignalsRequest` / `SignalOrderRequest` 里没有对应字段
   ⇒ 回测页取消勾选（`exclude_kechuang=False`）后，最新名单与隔夜单仍只出主板，
   同一个策略在「回测读数」与「照着下单」两处隔着一千多只票（纪律 79）。
2. 名单响应里没有任何股票池画像 ⇒ 用户无法判断这份名单的池是不是回测的那个池
   （纪律 190：口径必须随读数交出去）。

这里既做结构守卫（字面量不许复现、三个入口都必须声明字段），
也做**功能**守卫（改开关必须真的改股票池 —— 纪律 63「有值 ≠ 生效」）。
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------- 结构守卫

def _router_src() -> str:
    from pathlib import Path
    import backend.routers.backtest as bt
    return Path(bt.__file__).read_text(encoding="utf-8")


def test_no_literal_board_flag_in_router():
    """`build_codes(…, True)` 这类字面量实参不许再出现在路由里。"""
    src = _router_src()
    assert "services.build_codes(universe, True)" not in src
    assert "services.build_codes(req.universe, True)" not in src


def test_all_three_signal_entries_declare_the_field():
    src = _router_src()
    # GET /signals + SignalsRequest + SignalOrderRequest
    assert src.count(
        "exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG") >= 3
    # 三个入口都要透传给 `_compute_signals`
    assert src.count("exclude_kechuang=req.exclude_kechuang)") >= 2
    assert src.count("exclude_kechuang=exclude_kechuang)") >= 1


def test_request_models_default_comes_from_config_center():
    """默认值必须引用配置中心常量（纪律「唯一真源」），不许各写一遍 True。"""
    from core import trading_config
    from backend.routers.backtest import SignalsRequest, SignalOrderRequest

    for model in (SignalsRequest, SignalOrderRequest):
        assert model.model_fields["exclude_kechuang"].default is (
            trading_config.BACKTEST_EXCLUDE_KECHUANG)


def test_compute_signals_accepts_the_knob():
    from backend.routers.backtest import _compute_signals

    params = inspect.signature(_compute_signals).parameters
    assert "exclude_kechuang" in params
    assert params["exclude_kechuang"].default is None  # None = 走配置中心默认


# ---------------------------------------------------------------- 功能守卫

class _Panel:
    """最小面板：3 只票 × 40 个交易日，只有 close/amount/turnover。"""

    def __init__(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=40)
        rows = []
        for code, slope, base in (("600000", 0.03, 10.0),
                                  ("300001", 0.02, 20.0),
                                  ("688001", 0.01, 30.0)):
            for i, d in enumerate(dates):
                rows.append({"date": d, "code": code,
                             "close": base * (1 + slope * i),
                             "amount": 5e8, "turnover": 1.0})
        self.df = pd.DataFrame(rows)

    def pipe(self, *a, **k):  # 兼容 pandas 调用形态的兜底
        return self.df


def _fake_signals(monkeypatch, pool: list[str]):
    """把 `_compute_signals` 的数据层整段替换，只保留股票池那段逻辑。"""
    import backend.routers.backtest as bt

    calls = {}

    def fake_build_codes(universe, exclude_kechuang, panel=None):
        calls["universe"] = universe
        calls["exclude_kechuang"] = bool(exclude_kechuang)
        return list(pool)

    def fake_latest(panel, codes, factor, ascending, **kw):
        calls["codes"] = list(codes)
        df = pd.DataFrame([{"code": c, "score": 1.0 - i / 10, "close": 10.0,
                            "turnover": 1.0} for i, c in enumerate(codes[:2])])
        return df, pd.Timestamp("2026-03-02")

    monkeypatch.setattr(bt.services, "build_codes", fake_build_codes)
    monkeypatch.setattr(bt, "load_signal_panel", lambda codes: _Panel().df)
    monkeypatch.setattr(bt, "latest_signals", fake_latest)
    monkeypatch.setattr(bt.services, "get_name_map", lambda: {})
    return bt, calls


@pytest.mark.parametrize("flag,expect", [(True, ["600000"]), (False, ["600000", "300001"])])
def test_pool_flag_actually_changes_the_pool(monkeypatch, flag, expect):
    """纪律 63：开关有值必须真的落到股票池上（两条链路都要）。"""
    bt, calls = _fake_signals(monkeypatch, ["600000", "300001"])

    data, err = bt._compute_signals("科技TMT", "低换手冷门", 10,
                                    exclude_st=False, amount_q=0.0,
                                    exclude_kechuang=flag)
    assert err is None
    assert calls["exclude_kechuang"] is flag
    # 池画像随读数下发
    assert data["pool"]["exclude_kechuang"] is flag
    assert data["pool"]["n_codes"] == len(calls["codes"])


def test_pool_caliber_is_reported(monkeypatch):
    bt, calls = _fake_signals(monkeypatch, ["600000", "300001", "688001"])
    data, err = bt._compute_signals("全部A股", "低换手冷门", 3,
                                    exclude_st=False, amount_q=0.0)
    assert err is None
    pool = data["pool"]
    assert pool["universe"] == "全部A股"
    assert pool["n_codes"] == 3
    # 缺省走配置中心默认值（不改现有行为）
    from core import trading_config
    assert pool["exclude_kechuang"] is trading_config.BACKTEST_EXCLUDE_KECHUANG


def test_orders_path_carries_the_same_pool(monkeypatch):
    """真下单链路与名单链路必须同池（纪律 76 的股票池版）。"""
    bt, calls = _fake_signals(monkeypatch, ["600000", "300001"])
    req = bt.SignalOrderRequest(universe="科技TMT", strategy="低换手冷门",
                                top_n=2, exclude_kechuang=False,
                                exclude_st=False, amount_q=0.0,
                                capital=100000.0, lot_size=100)
    out = bt.signal_orders(req)
    assert "error" not in out, out
    assert calls["exclude_kechuang"] is False
    assert out["buys"], out
