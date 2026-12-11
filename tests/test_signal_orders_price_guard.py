"""`/api/signals/orders` 的价格读法：缺值 / NaN / inf 不许伪装成 0 元或抛 500。

缺陷 NM（§70.252）回归：修前价格一律走真值回落
（`float(it.get("close") or 0.0)`、`close_map.get(c, 0.0)`、`px or None`），两处病：
①`float("nan")` 是真值 ⇒ NaN 穿进 `int(capital * pct // (px * ...))` 抛
`ValueError: cannot convert float NaN to integer`（整条下单接口 500），`inf` 则一路走进
JSON 编码器（`allow_nan=False`）再抛；②真缺值被读成 0 元 ⇒ 印「资金不足一手」+
`target_value: 0`，把「没有价格」报成「钱不够」；`avg_cost` 缺值印 `0.00` 成本。

本文件只打桩 `_compute_signals` / `load_signal_panel` / `services.get_name_map`，
不加载任何面板。
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

NAN = float("nan")
INF = float("inf")


def _stub(monkeypatch, closes, backfill=None, name_map=None):
    """closes: 逐个名单条目的收盘价；backfill: 持仓补查的收盘价（None = 补查失败）。"""
    import backend.routers.backtest as bt

    items = [{"code": f"60000{i}.SH", "name": "", "score": 1.0 - i * 0.01,
              "close": c, "turnover": 0.01, "side": "多"}
             for i, c in enumerate(closes)]

    def fake_signals(*a, **k):
        return ({"items": items, "signal_date": "2026-12-11", "factor": "composite",
                 "caliber": {"universe_names": len(items)}, "pool": {"n_codes": 9}}, None)

    def fake_panel(codes):
        if backfill is None:
            raise RuntimeError("补查不可用")
        return pd.DataFrame({"date": pd.to_datetime(["2026-12-10"] * len(codes)),
                             "code": list(codes),
                             "close": [backfill] * len(codes)})

    monkeypatch.setattr(bt, "_compute_signals", fake_signals)
    monkeypatch.setattr(bt, "load_signal_panel", fake_panel)
    monkeypatch.setattr(bt.services, "get_name_map", lambda: name_map or {})
    return bt


def _req(bt, top_n=1, holdings=None):
    return bt.SignalOrderRequest(universe="全部A股", strategy="低换手冷门",
                                 top_n=top_n, capital=100000.0, lot_size=100,
                                 holdings=holdings or [])


def _json_safe(payload):
    """响应必须能过 FastAPI 的 JSON 编码器（`allow_nan=False`）——NaN/inf 一律不许出站。"""
    json.dumps(payload, allow_nan=False)


# ---------- 价格助手本身 ----------

@pytest.mark.parametrize("value,expect", [
    (10.0, 10.0), (10, 10.0), ("12.5", 12.5),
    (NAN, None), (INF, None), (-INF, None), (0.0, None), (-3.0, None),
    (None, None), ("", None), ("abc", None),
])
def test_finite_price_is_three_state(value, expect):
    import backend.routers.backtest as bt
    assert bt._finite_price(value) == expect


def test_finite_price_falls_through_to_next_candidate():
    import backend.routers.backtest as bt
    assert bt._finite_price(NAN, None, 8.0) == 8.0
    assert bt._finite_price(None, NAN, INF) is None


# ---------- 有限价：读数与修前逐位相同 ----------

def test_finite_prices_are_unchanged(monkeypatch):
    bt = _stub(monkeypatch, [10.0, 20.0, 30.0])
    out = bt.signal_orders(_req(bt, top_n=3))
    _json_safe(out)
    assert [b["shares"] for b in out["buys"]] == [2400, 1200, 800]
    assert [b["close"] for b in out["buys"]] == [10.0, 20.0, 30.0]
    assert [b["action"] for b in out["buys"]] == ["买入"] * 3
    assert [b["target_value"] for b in out["buys"]] == [24000.0, 24000.0, 24000.0]
    assert out["unknown_price"] == []
    # 限价 = 收盘 ×(1+2% 缓冲)
    assert out["buys"][0]["limit_price"] == 10.2


# ---------- 名单条目价格 NaN / inf / None：不许 500，也不许印假因 ----------

@pytest.mark.parametrize("bad", [NAN, INF, None], ids=["nan", "inf", "none"])
def test_bad_item_price_does_not_500(monkeypatch, bad):
    """一只票没有价格，不许把整份下单表带走（修前 NaN 直接 ValueError、inf 编码崩）。"""
    bt = _stub(monkeypatch, [10.0, bad, 30.0])
    out = bt.signal_orders(_req(bt, top_n=3))
    _json_safe(out)

    bad_row = out["buys"][1]
    assert bad_row["code"] == "600001.SH"
    assert bad_row["close"] is None
    assert bad_row["shares"] == 0
    assert bad_row["target_value"] is None
    assert bad_row["limit_price"] is None
    # 主诉：不能说「资金不足一手」——那不是资金问题
    assert bad_row["action"] == "价格缺失，未生成订单"
    assert "600001.SH" in out["unknown_price"]
    # 其余票照旧
    assert out["buys"][0]["shares"] == 2400
    assert out["buys"][2]["shares"] == 800


def test_missing_price_is_reported_once(monkeypatch):
    bt = _stub(monkeypatch, [NAN, NAN, 30.0])
    out = bt.signal_orders(_req(bt, top_n=3))
    _json_safe(out)
    assert out["unknown_price"] == ["600000.SH", "600001.SH"]


# ---------- 持仓侧：现价补查拿到 NaN 时不许污染 pnl / 限价 ----------

def test_held_nan_backfill_keeps_response_json_safe(monkeypatch):
    """持仓票停牌（补查回 NaN）时，修前的 close/pnl_pct/limit_price 全是 NaN ⇒ 整条接口 500。"""
    bt = _stub(monkeypatch, [10.0], backfill=NAN)
    out = bt.signal_orders(_req(bt, top_n=1, holdings=[
        {"code": "600009.SH", "shares": 100, "avg_cost": 12.0}]))
    _json_safe(out)

    sell = out["sells"][0]
    assert sell["close"] is None
    assert sell["pnl_pct"] is None
    assert sell["limit_price"] is None
    # 成本已知 ⇒ 止损触发价仍算得出（不受现价缺失影响）
    assert out["stoploss"][0]["trigger_price"] == 11.16
    assert "600009.SH" in out["unknown_price"]


def test_held_finite_backfill_still_computes(monkeypatch):
    bt = _stub(monkeypatch, [10.0], backfill=12.5)
    out = bt.signal_orders(_req(bt, top_n=1, holdings=[
        {"code": "600009.SH", "shares": 100, "avg_cost": 12.0}]))
    _json_safe(out)
    assert out["sells"][0]["close"] == 12.5
    assert out["sells"][0]["pnl_pct"] == 0.0417
    assert out["sells"][0]["limit_price"] == 12.25
    assert out["unknown_price"] == []


@pytest.mark.parametrize("cost", [NAN, INF, None])
def test_missing_cost_is_not_zero(monkeypatch, cost):
    """成本缺值不许写成 0.00 元（修前 `float(pos["avg_cost"] or 0.0)` ⇒ 印 0 成本 + pnl 空）。"""
    bt = _stub(monkeypatch, [10.0], backfill=12.5)
    out = bt.signal_orders(_req(bt, top_n=1, holdings=[
        {"code": "600009.SH", "shares": 100, "avg_cost": cost}]))
    _json_safe(out)
    sl = out["stoploss"][0]
    assert sl["avg_cost"] is None
    assert sl["pnl_pct"] is None
    assert sl["trigger_price"] is None
    assert sl["close"] == 12.5


# ---------- 结构锁：价格不许再走真值回落 ----------

def test_no_truthiness_price_reads_in_orders():
    """结构锁：`signal_orders` 里不许再出现 `or 0.0` 式价格读法与对 px 的裸整数运算。"""
    from pathlib import Path
    src = Path("backend/routers/backtest.py").read_text(encoding="utf-8")
    body = src[src.index("def signal_orders"):]
    body = body[:body.index("\n@router.")] if "\n@router." in body else body
    for bad in ('it.get("close") or 0.0',
                'close_map.get(c, 0.0)',
                'float(px)',
                'px or None',
                'float(pos["avg_cost"] or 0.0)'):
        assert bad not in body, bad
    # 价格必须经三态助手
    assert "_finite_price(" in body
