"""缺陷 GI：模拟盘调仓口径（buffer_ratio / no_trade_band）必须显式、可比、随读数返回。

缺陷形态：`DEFAULT_RISK` 里没有这两个键 ⇒ `{**DEFAULT_RISK, **risk_config}` 恒缺 ⇒
重放回落 0.0/0.0（严格 top-N、每次重排），而回测页/交付门禁默认 0.50/0.25 ⇒ 同一份
参数两套规则、读数还不带这条信息（纪律 63「参数有值 ≠ 生效」的静默版）。

处置：①默认仍 0.0（历史账户重放逐位不变）；②新账户写入量产口径；③口径随读数返回。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from core import trading_config
from core.paper import storage
from core.paper import account as account_mod
from core.paper import rebalance as rebalance_mod


REPO = Path(__file__).resolve().parents[1]


# ---------- 常量层 ----------

def test_defaults_are_pinned_to_legacy_replay():
    """默认必须是 0.0：模拟盘每次全量重放，改默认等于重写历史成交。"""
    assert storage.DEFAULT_RISK["buffer_ratio"] == 0.0
    assert storage.DEFAULT_RISK["no_trade_band"] == 0.0


def test_reference_caliber_comes_from_config_center():
    """参照口径只能来自 trading_config（唯一真源），不能在 paper 层重写字面量。"""
    assert storage.BACKTEST_REFERENCE_CALIBER == {
        "buffer_ratio": float(trading_config.BACKTEST_BUFFER_RATIO),
        "no_trade_band": float(trading_config.BACKTEST_NO_TRADE_BAND),
        # 缺陷 GJ
        "exclude_st": bool(trading_config.BACKTEST_EXCLUDE_ST),
        "adjust_corporate_actions": bool(trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS),
        "bench_basis_cash": str(trading_config.BACKTEST_BENCH_BASIS_CASH),
        # 缺陷 HF：可买板块集合的真源是 `trading_config.GATE_BOARD`（它取自 core.boards）
        "board": str(trading_config.GATE_BOARD),
        # 缺陷 HI：回测页三处请求模型的默认值就是 `trading_config.AMOUNT_Q`
        "amount_q": float(trading_config.AMOUNT_Q),
        # 缺陷 HU：选股池价格上界，页面/门禁默认 = `trading_config.GATE_PRICE_CEILING`
        "price_ceiling": float(trading_config.GATE_PRICE_CEILING),
        # 缺陷 HV：硬换手上限，页面/门禁默认 = `trading_config.GATE_MAX_SWAPS`
        "max_swaps": int(trading_config.GATE_MAX_SWAPS),
        # 缺陷 MU：单笔最低佣金，真源 = `trading_config.MIN_COMMISSION`（引擎 profile 同一个数）
        "min_commission": float(trading_config.MIN_COMMISSION),
    }
    assert storage.NEW_ACCOUNT_RISK_CALIBER == storage.BACKTEST_REFERENCE_CALIBER


# ---------- risk_caliber ----------

def test_legacy_account_is_reported_as_not_comparable():
    cal = storage.risk_caliber(None)
    assert cal["matches_backtest_default"] is False
    assert set(cal["differences"]) == {"buffer_ratio", "no_trade_band", "exclude_st",
                                       "board", "price_ceiling", "min_commission"}
    assert cal["differences"]["no_trade_band"]["account"] == 0.0
    assert cal["differences"]["no_trade_band"]["backtest_default"] == pytest.approx(0.25)
    # GJ：历史模拟盘不剔 ST，页面/门禁剔 —— 这是最贵的那一条差异
    assert cal["exclude_st"] is False
    assert cal["differences"]["exclude_st"]["backtest_default"] is True


def test_new_account_caliber_matches_backtest_default():
    cal = storage.risk_caliber({**storage.DEFAULT_RISK, **storage.NEW_ACCOUNT_RISK_CALIBER})
    assert cal["matches_backtest_default"] is True
    assert cal["differences"] == {}
    assert cal["buffer_ratio"] == pytest.approx(0.50)
    assert cal["no_trade_band"] == pytest.approx(0.25)


def test_explicit_zero_is_a_value_not_a_missing():
    """0.0 是值（AGENTS 红线 2）：显式写 0.0 不许被参照口径吃掉。"""
    cal = storage.risk_caliber({"buffer_ratio": 0.0, "no_trade_band": 0.0})
    assert cal["buffer_ratio"] == 0.0
    assert cal["no_trade_band"] == 0.0
    cal2 = storage.risk_caliber({"no_trade_band": 0.4})
    assert cal2["no_trade_band"] == pytest.approx(0.4)
    assert cal2["matches_backtest_default"] is False


def test_caliber_rides_along_on_account_rows():
    row = storage._acc_row({"id": 1, "name": "x", "risk_config": {}})
    assert row["risk_caliber"]["matches_backtest_default"] is False
    row2 = storage._acc_row(
        {"id": 2, "name": "y", "risk_config": storage.NEW_ACCOUNT_RISK_CALIBER}
    )
    assert row2["risk_caliber"]["matches_backtest_default"] is True


# ---------- 新账户真的写入量产口径（纪律 59：只看默认值 = 空转） ----------

def test_create_account_persists_production_caliber(monkeypatch):
    saved: dict = {}

    monkeypatch.setattr(account_mod.pg, "configured", lambda: False)
    monkeypatch.setattr(account_mod, "_ensure_columns", lambda: None)
    monkeypatch.setattr(account_mod, "_json_state",
                        lambda: {"accounts": {}})
    monkeypatch.setattr(account_mod, "_json_save", lambda state: saved.update(state))

    acc = account_mod.create_account(
        name="caliber-probe", strategy_name="probe", factor="close",
        ascending=True, capital=100000.0, top_n=5, freq="weekly",
    )
    risk = acc["risk_config"]
    assert risk["buffer_ratio"] == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert risk["no_trade_band"] == pytest.approx(trading_config.BACKTEST_NO_TRADE_BAND)
    assert saved["accounts"]["1"]["risk_config"]["no_trade_band"] == pytest.approx(
        trading_config.BACKTEST_NO_TRADE_BAND
    )


def test_create_account_respects_explicit_caliber(monkeypatch):
    monkeypatch.setattr(account_mod.pg, "configured", lambda: False)
    monkeypatch.setattr(account_mod, "_ensure_columns", lambda: None)
    monkeypatch.setattr(account_mod, "_json_state", lambda: {"accounts": {}})
    monkeypatch.setattr(account_mod, "_json_save", lambda state: None)

    acc = account_mod.create_account(
        name="caliber-explicit", strategy_name="probe", factor="close",
        ascending=True,
        risk_config={"no_trade_band": 0.0, "buffer_ratio": 0.0},
    )
    assert acc["risk_config"]["no_trade_band"] == 0.0
    assert acc["risk_config"]["buffer_ratio"] == 0.0


# ---------- 重放侧结构守卫（纪律 59：验收看调用点有没有真的用口径） ----------

def test_rebalance_uses_caliber_not_ad_hoc_get():
    src = (REPO / "core/paper/rebalance.py").read_text(encoding="utf-8")
    assert 'buffer_ratio=caliber["buffer_ratio"]' in src
    assert 'no_trade_band=caliber["no_trade_band"]' in src
    # 旧写法（就地 .get(k, 0.0) 猜口径）不得复活
    assert not re.search(r"buffer_ratio=float\(risk\.get", src)
    assert not re.search(r"no_trade_band=float\(risk\.get", src)


def test_run_one_attaches_caliber_even_when_skipped():
    paused = {"id": 7, "name": "p", "status": "paused",
              "strategy_type": "event", "risk_config": {}}
    out = rebalance_mod._run_one(paused, None, {}, None, True)
    assert out["processed"] == "skipped"
    assert out["caliber"]["engine"] == "event_replay"
    assert out["caliber"]["no_trade_band"] is None

    paused_factor = {"id": 8, "name": "f", "status": "paused",
                     "strategy_type": "factor", "risk_config": {}}
    out2 = rebalance_mod._run_one(paused_factor, None, {}, None, True)
    assert out2["caliber"]["engine"] == "paper_replay"
    assert out2["caliber"]["matches_backtest_default"] is False


# ---------- 缺陷 GJ：可买集合与记账口径（exclude_st / 除权 / 基准边界） ----------

def test_gj_defaults_keep_engine_dataclass_semantics():
    """登记这三个键不改历史读数：默认值 == 引擎 dataclass 默认。

    `exclude_st=False` 与页面默认 True 相反，那是**故意的**（改默认=重写历史成交）；
    `adjust_corporate_actions=True` / `bench_basis_cash="close"` 与引擎默认一致。
    """
    from core.engine.config import BacktestConfig

    assert storage.DEFAULT_RISK["exclude_st"] is False
    assert storage.DEFAULT_RISK["adjust_corporate_actions"] is True
    assert storage.DEFAULT_RISK["bench_basis_cash"] == "close"
    # 与引擎默认对齐（谁改了 dataclass 默认，这条会红）
    assert BacktestConfig.exclude_st is False
    assert BacktestConfig.adjust_corporate_actions is True
    assert BacktestConfig.bench_basis_cash == "close"


def test_gj_explicit_false_and_open_are_values_not_missing():
    """False / "open" 都是值：显式写不许被参照口径吃掉（AGENTS 红线 2）。"""
    cal = storage.risk_caliber({"adjust_corporate_actions": False,
                               "bench_basis_cash": "open",
                               "exclude_st": True})
    assert cal["adjust_corporate_actions"] is False
    assert cal["bench_basis_cash"] == "open"
    assert cal["exclude_st"] is True
    assert set(cal["differences"]) == {"buffer_ratio", "no_trade_band",
                                       "adjust_corporate_actions", "bench_basis_cash",
                                       "board", "price_ceiling", "min_commission"}


def test_gj_new_account_persists_buyable_set_caliber():
    """新账户必须写入剔 ST（否则模拟盘买实盘买不到的名字）。"""
    risk = {**storage.DEFAULT_RISK, **storage.NEW_ACCOUNT_RISK_CALIBER}
    assert risk["exclude_st"] is True
    assert risk["adjust_corporate_actions"] is True
    assert risk["bench_basis_cash"] == "close"


def test_gj_rebalance_forwards_three_knobs_to_engine():
    """纪律 59：验收看调用点有没有真的把口径传进引擎。"""
    src = (REPO / "core/paper/rebalance.py").read_text(encoding="utf-8")
    assert 'exclude_st=bool(caliber["exclude_st"])' in src
    assert 'adjust_corporate_actions=bool(caliber["adjust_corporate_actions"])' in src
    assert 'bench_basis_cash=str(caliber["bench_basis_cash"])' in src
    # 事件腿的两个形参（run_event_backtest 有，模拟盘此前没传）
    assert 'bench_basis=str(base["caliber"].get("bench_basis_cash")' in src
    assert 'adjust_corporate_actions=bool(' in src


def test_gj_event_leg_lists_exclude_st_as_unsupported():
    """纪律 79：结构性不支持要显式 + 随读数走。"""
    paused = {"id": 9, "name": "e", "status": "paused",
              "strategy_type": "event", "risk_config": {}}
    cal = rebalance_mod._run_one(paused, None, {}, None, True)["caliber"]
    assert cal["engine"] == "event_replay"
    assert "exclude_st" in cal["unsupported"]
    # 事件腿这两个是**真生效**的（形参存在且被透传），不许混进 unsupported
    assert "adjust_corporate_actions" not in cal["unsupported"]
    assert "bench_basis_cash" not in cal["unsupported"]
    assert cal["bench_basis_cash"] == "close"
    assert cal["adjust_corporate_actions"] is True
