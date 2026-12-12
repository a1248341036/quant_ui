"""明细写库失败不许改落 JSON（缺陷 OV，审计 §2）。

修前四处写路径都是「pg 已配置但 INSERT 失败 ⇒ 打一行 print + 把记录写进 JSON」，
而四处读路径只在 **SQL 读失败** 时才回落 JSON ⇒ 被改道写进 JSON 的记录，SQL 读得通、
页面上永远看不见（订单消失 / 估值断点 / 持仓与净值对不上），唯一痕迹是一行 print。
本文件钉住修后规矩：

1. `pg.configured()` 且写失败 ⇒ 抛 `PaperWriteError`，**JSON 里不许出现这条记录**；
2. 抛出的错带 `table` / `account_id` / `date` 三个上下文（上层要能整段回滚并如实报错）；
3. 同一次失败要在事件表留一条 `error`（best-effort，且不许掩盖原始异常）；
4. `unique/duplicate` 仍然是幂等（返回 0），不走失败路径；
5. `not pg.configured()`（本地 JSON 模式）照旧写 JSON——那不是降级，是另一套存储。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paper import details as D  # noqa: E402


def _empty_state() -> dict:
    return {"orders": [], "trades": [], "events": [], "positions": {}, "snapshots": {},
            "accounts": {}}


def _install(monkeypatch, exc: BaseException):
    """让 pg 显示「已配置」但所有写都抛 exc；JSON 侧只记录调用，不真落盘。"""
    calls = {"ex": 0, "saved": 0}

    def _boom(*_a, **_k):
        calls["ex"] += 1
        raise exc

    state = _empty_state()
    monkeypatch.setattr(D.pg, "configured", lambda: True)
    monkeypatch.setattr(D, "_ex", _boom)
    monkeypatch.setattr(D, "_ex_id", _boom)
    monkeypatch.setattr(D, "_json_state", lambda: state)
    monkeypatch.setattr(D, "_json_save", lambda _s: calls.__setitem__("saved", calls["saved"] + 1))
    monkeypatch.setattr(D, "_json_next_id", lambda _s, _k: 1)
    return calls, state


ORDER = dict(code="000001", side="buy", target_pct=0.1,
             signal_date="2026-12-11", exec_date="2026-12-12", status="filled",
             shares=100, fill_price=10.0, fee=5.0, reject_reason=None)


def test_add_order_raises_and_leaves_no_json_copy(monkeypatch) -> None:
    calls, state = _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError):
        D._add_order(7, dict(ORDER))
    assert state["orders"] == [], "写库失败后 JSON 里出现了订单 ⇒ 就是「静默改落」那条病"
    assert calls["saved"] >= 0  # 事件可能落盘，但订单/成交不许落


def test_add_trade_raises_and_leaves_no_json_copy(monkeypatch) -> None:
    _calls, state = _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError):
        D._add_trade(7, {"order_id": 1, "exec_date": "2026-12-12", "code": "000001",
                         "side": "buy", "shares": 100, "price": 10.0, "fee": 5.0})
    assert state["trades"] == []


def test_set_position_raises_and_leaves_no_json_copy(monkeypatch) -> None:
    _calls, state = _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError):
        D._set_position(7, "000001", 100.0, 10.0, "2026-12-12")
    assert state["positions"] == {}


def test_add_snapshot_raises_and_leaves_no_json_copy(monkeypatch) -> None:
    _calls, state = _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError):
        D._add_snapshot(7, {"date": "2026-12-12", "cash": 1.0, "market_value": 2.0,
                            "equity": 3.0, "pnl": 0.0, "pnl_pct": 0.0})
    assert state["snapshots"] == {}


def test_error_carries_table_account_and_date(monkeypatch) -> None:
    _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError) as ei:
        D._add_order(7, dict(ORDER))
    err = ei.value
    assert (err.table, err.account_id, err.date) == ("paper_orders", 7, "2026-12-12")
    text = str(err)
    for token in ("table=paper_orders", "account_id=7", "date=2026-12-12", "RuntimeError"):
        assert token in text


def test_date_falls_back_to_signal_date(monkeypatch) -> None:
    _install(monkeypatch, RuntimeError("boom"))
    o = dict(ORDER)
    o["exec_date"] = None
    with pytest.raises(D.PaperWriteError) as ei:
        D._add_order(7, o)
    assert ei.value.date == "2026-12-11"


def test_failure_is_recorded_as_an_error_event(monkeypatch) -> None:
    _calls, state = _install(monkeypatch, RuntimeError("connection closed"))
    with pytest.raises(D.PaperWriteError):
        D._add_trade(7, {"order_id": 1, "exec_date": "2026-12-12", "code": "000001",
                         "side": "buy", "shares": 100, "price": 10.0, "fee": 5.0})
    # 事件走它自己的 DB→JSON 既有降级路径；这里要求「失败留下过痕迹」，
    # 而且痕迹里必须带表名与 account（不许只有一行 print）
    evs = [e for e in state["events"] if e.get("level") == "error"]
    assert len(evs) == 1
    assert "table=paper_trades" in evs[0]["msg"]
    assert "account_id=7" in evs[0]["msg"]
    assert evs[0]["date"] == "2026-12-12"


def test_error_event_write_failure_does_not_mask_original(monkeypatch) -> None:
    _install(monkeypatch, RuntimeError("connection closed"))

    def _state_boom():
        raise OSError("json 也写不动")

    monkeypatch.setattr(D, "_json_state", _state_boom)
    with pytest.raises(D.PaperWriteError) as ei:
        D._add_trade(7, {"order_id": 1, "exec_date": "2026-12-12", "code": "000001",
                         "side": "buy", "shares": 100, "price": 10.0, "fee": 5.0})
    assert isinstance(ei.value.original, RuntimeError)


def test_duplicate_order_stays_idempotent(monkeypatch) -> None:
    _calls, state = _install(
        monkeypatch,
        RuntimeError('duplicate key value violates unique constraint "paper_orders_pkey"'))
    assert D._add_order(7, dict(ORDER)) == 0
    assert state["orders"] == []


def test_json_mode_still_writes_json(monkeypatch) -> None:
    """本地 JSON 模式（pg 未配置）照旧——那不是降级，是另一套存储。"""
    calls, state = _install(monkeypatch, RuntimeError("不该被调用"))
    monkeypatch.setattr(D.pg, "configured", lambda: False)
    oid = D._add_order(7, dict(ORDER))
    assert oid == 1 and len(state["orders"]) == 1
    assert calls["ex"] == 0
    D._add_trade(7, {"order_id": 1, "exec_date": "2026-12-12", "code": "000001",
                     "side": "buy", "shares": 100, "price": 10.0, "fee": 5.0})
    assert len(state["trades"]) == 1
    D._set_position(7, "000001", 100.0, 10.0, "2026-12-12")
    assert state["positions"]["7"]["000001"]["shares"] == 100.0
    D._add_snapshot(7, {"date": "2026-12-12", "cash": 1.0, "market_value": 2.0,
                        "equity": 3.0, "pnl": 0.0, "pnl_pct": 0.0})
    assert "2026-12-12" in state["snapshots"]["7"]


def test_no_writer_still_falls_through_to_json() -> None:
    """源码结构锁：四处写路径的 except 只允许 `_fail_write(...)`，不许 print 后落空。"""
    src = Path(D.__file__).read_text(encoding="utf-8")
    assert src.count("_fail_write(") == 5, "四处调用 + 一处定义"
    for legacy in ("SQLite 订单写入失败", "SQLite 成交写入失败",
                   "SQLite 持仓写入失败", "SQLite 估值写入失败"):
        assert legacy not in src
