"""口径画像随读数返回（缺陷 JZ / §70.175）。

修前 `/backtest` 的响应只有读数、没有「这套读数由哪套规则产生」：页面有 60+ 个旋钮，
用户看不出默认吃的是「剔 ST + 价格上界 10 元 + 免调带 0.25 + 缓冲 0.50」，也看不出
ETF 腿把 `limit_flags` / `exclude_st` / `price_ceiling` 结构性关掉、基金腿有一批旋钮
根本吃不到（那些只到 stderr，读数本身不带这条信息，纪律 79）。

这些测试锁三件事：
1. **完整性**：引擎字段 = 画像里的规则 ∪ `ENGINE_ROUTE_EXCLUDED` ∪ `engine_only`。
   手工少写一份清单是不可能的（画像按 `BacktestConfig` 机械派生，纪律 66）。
2. **默认可区分**（纪律 134）：`explicit` 必须分出「请求体里设了」与「吃默认」——
   引擎 dataclass 默认（`exclude_st=False`）与页面默认（`BACKTEST_EXCLUDE_ST=True`）
   是故意两套口径（纪律 58），不标出来就是在骗人。
3. **强制改写/做不到都要显式**（纪律 73/79）：`forced` 带 requested/applied/理由，
   `unsupported` 带理由。
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from backend.routers.backtest import (
    BacktestRequest,
    ENGINE_ROUTE_EXCLUDED,
    _ENGINE_FIELDS,
    _backtest_caliber,
    _request_field_names,
)
from core import trading_config


def _req(**kw):
    kw.setdefault("start", "2025-01-01")
    kw.setdefault("end", "2025-06-30")
    return BacktestRequest(**kw)


def _stock_caliber(req=None, **kw):
    req = req or _req()
    return _backtest_caliber(req, universe="全A主板", leg="stock", **kw)


# ── 1. 完整性：机械派生，不写第二份清单 ──────────────────────────────

def test_engine_fields_fully_accounted_for():
    """引擎每个字段都必须落在三格之一：rules / engine_only / route。"""
    caliber = _stock_caliber()
    covered = set(caliber["rules"]) | set(caliber["engine_only"]) | set(caliber["route"])
    assert set(_ENGINE_FIELDS) <= covered
    assert set(_ENGINE_FIELDS) - covered == set()


def test_request_fields_all_present_in_rules():
    """请求模型能表达的每个引擎字段都必须在 rules 里（少一个就等于对用户隐藏一个旋钮）。"""
    req = _req()
    caliber = _stock_caliber(req)
    expected = set(_request_field_names(req)) & set(_ENGINE_FIELDS)
    expected -= set(ENGINE_ROUTE_EXCLUDED)
    assert set(caliber["rules"]) == expected
    assert caliber["n_rules"] == len(expected)


def test_engine_only_is_empty_under_current_alias_table():
    """没有映射的引擎字段应为 0（`ENGINE_ROUTE_EXCLUDED` 已逐项给了理由）。

    这条红了只有两种可能：引擎加了字段没加路由（= 用户调不到），
    或路由加了字段没进 `ENGINE_ROUTE_EXCLUDED`（= 别名表过时）。
    """
    assert _stock_caliber()["engine_only"] == {}


# ── 2. 默认可区分（纪律 134）────────────────────────────────────────

def test_default_value_is_flagged_not_explicit():
    caliber = _stock_caliber(_req())
    # 只有区间是真传的（`_req` 必须给 start/end），其余旋钮全是默认
    assert {n for n, v in caliber["rules"].items() if v["explicit"]} == {"start", "end"}
    assert caliber["n_explicit"] == 2
    assert caliber["rules"]["no_trade_band"]["explicit"] is False
    # 页面默认取配置中心常量，不是引擎 dataclass 默认（纪律 58 的双口径是故意的）
    assert caliber["rules"]["no_trade_band"]["value"] == trading_config.BACKTEST_NO_TRADE_BAND
    assert _ENGINE_FIELDS["no_trade_band"].default == 0.0


def test_explicit_value_equal_to_default_is_still_explicit():
    """显式把旋钮设成默认值，也必须标 explicit（回退 0.25→0.0 那种场景靠它认口径）。"""
    req = _req(no_trade_band=0.0)
    caliber = _stock_caliber(req)
    assert caliber["rules"]["no_trade_band"] == {"value": 0.0, "explicit": True,
                                                "delivered": True}
    assert {n for n, v in caliber["rules"].items() if v["explicit"]} == {
        "start", "end", "no_trade_band"}


def test_dual_default_is_disclosed():
    """`exclude_st` 引擎默认 False、页面默认 True —— 画像里必须是 True 且非 explicit。"""
    caliber = _stock_caliber(_req())
    assert _ENGINE_FIELDS["exclude_st"].default is False
    assert caliber["rules"]["exclude_st"]["value"] is trading_config.BACKTEST_EXCLUDE_ST
    assert caliber["rules"]["exclude_st"]["explicit"] is False


# ── 3. 本腿强制改写 / 做不到：都带理由 ──────────────────────────────

def test_etf_forced_values_carry_requested_applied_and_reason():
    """ETF 腿要了 True、实际跑 False —— 必须同时看到两侧和理由。"""
    req = _req(universe="ETF", limit_flags=True, exclude_st=True,
                          price_ceiling=10.0)
    caliber = _backtest_caliber(
        req, universe="ETF", leg="etf",
        overrides={"limit_flags": False, "exclude_st": False, "price_ceiling": 0.0},
        override_reasons={"exclude_st": "ETF 无 ST 概念"},
    )
    assert caliber["leg_label"] == "ETF 腿"
    assert set(caliber["forced"]) == {"limit_flags", "exclude_st", "price_ceiling"}
    st = caliber["forced"]["exclude_st"]
    assert st["requested"] is True and st["applied"] is False
    assert st["reason"] == "ETF 无 ST 概念"
    # 没给理由的也要有通用文案，绝不静默
    assert caliber["forced"]["limit_flags"]["reason"]
    # rules 记的是引擎真收到的值
    assert caliber["rules"]["exclude_st"]["value"] is False


def test_override_equal_to_request_is_not_reported_as_forced():
    """请求本来就是 False 时，ETF 那三个闸不算「被改掉」（不制造噪声）。"""
    req = _req(universe="ETF", limit_flags=False, exclude_st=False,
                          price_ceiling=0.0)
    caliber = _backtest_caliber(
        req, universe="ETF", leg="etf",
        overrides={"limit_flags": False, "exclude_st": False, "price_ceiling": 0.0})
    assert caliber["forced"] == {}


def test_unsupported_passthrough_keeps_reason():
    req = _req(price_ceiling=10.0)
    caliber = _backtest_caliber(
        req, universe="场外基金", leg="fund",
        unsupported={"price_ceiling": "价格上界是股票低价池口径"})
    assert caliber["unsupported"] == {"price_ceiling": "价格上界是股票低价池口径"}
    assert caliber["leg_label"] == "场外基金腿"


def test_fields_not_passed_to_engine_are_not_reported_as_effective():
    """基金腿没形参的旋钮：`value=None` + `delivered=False`，并进 `not_delivered`。

    只报 `unsupported` 是不够的：`_fund_leg_unsupported` 只报「用户显式改过默认」的那些，
    剩下十几个（`exclude_st` / `price_ceiling` / `statutory_*` …）在画像里会显示成
    「请求值 = 生效值」，而它们连函数形参都没有 —— 那正是纪律 63 那个坑的读法。
    """
    req = _req(universe="场外基金", exclude_st=True, price_ceiling=20.0)
    delivered = {"amount_q", "top_n", "lot_size", "buy_cost", "sell_cost"}
    caliber = _backtest_caliber(req, universe="场外基金", leg="fund",
                                delivered=delivered)
    assert caliber["rules"]["amount_q"]["delivered"] is True
    st = caliber["rules"]["exclude_st"]
    assert st["delivered"] is False
    assert st["value"] is None
    assert st["explicit"] is True          # 「用户设了」与「本腿没通道」是两件事
    assert set(caliber["not_delivered"]) == set(caliber["rules"]) - delivered
    assert "exclude_st" in caliber["not_delivered"]
    assert "amount_q" not in caliber["not_delivered"]


def test_not_delivered_is_empty_when_every_field_reaches_the_engine():
    caliber = _stock_caliber()
    assert caliber["not_delivered"] == []
    assert all(v["delivered"] is True for v in caliber["rules"].values())


# ── 4. 可序列化 + 结构稳定 ─────────────────────────────────────────

def test_caliber_is_json_serializable():
    req = _req(composite_weights={"mom20": 1.0},
                          price_ceiling=10.0)
    caliber = _backtest_caliber(
        req, universe="全A主板", leg="stock",
        overrides={"buy_cost": 0.0003},
        override_reasons={"buy_cost": "ETF 成本口径"},
        unsupported={"min_score": "基金腿未接"},
    )
    text = json.dumps(caliber, ensure_ascii=False)
    assert '"rules"' in text and '"forced"' in text
    assert caliber["route"]["panel"]


def test_route_table_is_not_mutated_by_call():
    before = dict(ENGINE_ROUTE_EXCLUDED)
    caliber = _stock_caliber()
    caliber["route"]["panel"] = "被外部改了"
    assert ENGINE_ROUTE_EXCLUDED == before


pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
