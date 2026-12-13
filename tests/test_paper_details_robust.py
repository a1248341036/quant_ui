"""回归：模拟盘明细两条派生列（`name` / `amount`）的唯一取值器（缺陷 JW / docs §1.49）。

修前 `core/paper/details.py` 把同一件事写了四种守卫，四种写法在「缺值 / NaN / 空串 /
非数字」上给出四个不同答案：

* `account_orders_with_names` 判了 `sh is not None and px is not None` ⇒ `amount=None`；
* 同一个函数里的 `fills_by_order` **只判 `shares` 不判 `price`** ⇒ `float(None)` 抛异常，
  外层 `except: fills_by_order = {}` 把**已经回填好的那些**一起丢掉（半成功整体作废）；
* `account_trades_with_names` **一个都不判**：`float(r["shares"]) * float(r["price"])`
  ⇒ `None` 抛 `TypeError`（`/api/paper/trades` 直接 500），`nan` 写成金额 `nan`、进 JSON
  变成非法字面量 `NaN`；而同样输入的订单页返回 `None`（**同一份数据两个接口两种结果**）；
* `account_positions` 的 JSON 回退**过滤**用 `p.get("shares", 0)`、**排序**用 `p["shares"]`
  ⇒ 缺键 `KeyError`、字符串 `-str` 抛 `TypeError`；
* `_name_map()` 任一 loader 抛异常就跳进最外层 `except: return {}`：**已经建好的名字一起丢掉**、
  页面上「名字全空」与「这些代码本来没名字」同形、**一行日志都没有**。

处置：`_finite()` 一个数值收口 + `_amount_of()` 一个金额算法 + `_shares_of()` 一个持仓口径
+ `_name_map()` 逐池 try（**局部失败局部降级 + 降级必须可见**）。

本文件钉七件事：真值表、两个读者**同答案**、回填的**部分保留**、`name` 的**部分保留与告警**、
坏 shares 不炸、以及三条源码结构锁（不许再长出第二套守卫）。
"""
from __future__ import annotations

import ast
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import data as core_data
from core.paper import details as D

DETAILS_PY = Path(D.__file__)


# ---------------------------------------------------------- 1) 数值收口真值表

@pytest.mark.parametrize("raw", [
    None, True, False, "", "abc", [1], {"a": 1},
    float("nan"), float("inf"), float("-inf"), "nan", "None",
])
def test_finite_returns_none_for_non_readings(raw):
    assert D._finite(raw) is None


@pytest.mark.parametrize("raw,expected", [
    (0, 0.0), (0.0, 0.0), ("0.0", 0.0), (-1, -1.0),
    (1.5, 1.5), ("1e3", 1000.0), ("100", 100.0),
    (np.float64(2.5), 2.5), (np.int64(7), 7.0),
])
def test_finite_keeps_real_numbers_including_true_zero(raw, expected):
    """真 `0.0` 必须原样返回（纪律 403：缺省值不许往坏侧落）。"""
    assert D._finite(raw) == expected


# -------------------------------------------------------------- 2) 金额算法

@pytest.mark.parametrize("shares,price,trades,orders", [
    (100, 10.0, 1000.0, 1000.0),
    (0, 10.0, 0.0, None),          # 被拒订单：订单页不算 0 元成交额，成交页照实算
    (100, 0.0, 0.0, 0.0),
    (None, 10.0, None, None),
    (100, None, None, None),
    (float("nan"), 10.0, None, None),
    (100, float("nan"), None, None),
    ("100", "10.5", 1050.0, 1050.0),
    ("abc", 1, None, None),
])
def test_amount_of_symmetry(shares, price, trades, orders):
    assert D._amount_of(shares, price) == trades
    assert D._amount_of(shares, price, require_positive=True) == orders


# ------------------------------------- 3) 两个读者对同一缺值必须给同一个答案

def _stub_trades(monkeypatch, rows):
    monkeypatch.setattr(D, "account_trades", lambda _aid: [dict(r) for r in rows])
    monkeypatch.setattr(D, "account_orders", lambda _aid: [])
    monkeypatch.setattr(D, "_name_map", lambda: {})


@pytest.mark.parametrize("row", [
    {"code": "000001", "shares": None, "price": 10.0},
    {"code": "000001", "shares": 100, "price": None},
    {"code": "000001", "shares": float("nan"), "price": 10.0},
    {"code": "000001", "shares": 100, "price": "abc"},
    {"code": "000001"},                                  # 两列都缺
])
def test_trades_reader_survives_missing_values(monkeypatch, row):
    _stub_trades(monkeypatch, [row])
    out = D.account_trades_with_names(7)
    assert out[0]["amount"] is None


def test_trades_reader_and_orders_reader_agree_on_missing(monkeypatch):
    """修前：orders 读者 `None`、trades 读者 `TypeError`——同一份数据两个答案。"""
    row = {"code": "000001", "shares": None, "price": 10.0, "status": "filled"}
    _stub_trades(monkeypatch, [row])
    trades = D.account_trades_with_names(7)
    monkeypatch.setattr(D, "account_orders", lambda _aid: [dict(row, id=1)])
    orders = D.account_orders_with_names(7)
    assert trades[0]["amount"] is None
    assert orders[0]["amount"] is None


def test_trades_reader_keeps_ordinary_numbers(monkeypatch):
    _stub_trades(monkeypatch, [{"code": "000001", "shares": 300, "price": 12.5}])
    assert D.account_trades_with_names(7)[0]["amount"] == 3750.0


# ----------------------------------- 4) 订单回填：一条坏成交不许作废另一条

def test_orders_backfill_keeps_partial_results(monkeypatch, capsys):
    orders = [
        {"id": 1, "code": "000001", "status": "filled",
         "shares": None, "fill_price": None},
        {"id": 2, "code": "000002", "status": "filled",
         "shares": None, "fill_price": None},
    ]
    trades = [
        {"order_id": 1, "code": "000001", "shares": 100, "price": 10.0},
        {"order_id": 2, "code": "000002", "shares": 100, "price": None},
    ]
    monkeypatch.setattr(D, "account_orders", lambda _aid: [dict(o) for o in orders])
    monkeypatch.setattr(D, "account_trades", lambda _aid: [dict(t) for t in trades])
    monkeypatch.setattr(D, "_name_map", lambda: {})
    out = D.account_orders_with_names(7)
    assert out[0]["shares"] == 100 and out[0]["amount"] == 1000.0
    assert out[1]["amount"] is None
    # 修前的坏 price 会抛异常后被吞掉、`fills_by_order = {}`，第 1 条也跟着变 None
    assert "回填" not in capsys.readouterr().out


def test_orders_reader_handles_rows_without_id(monkeypatch):
    monkeypatch.setattr(D, "account_orders",
                        lambda _aid: [{"code": "000001", "status": "filled",
                                       "shares": None, "fill_price": None}])
    monkeypatch.setattr(D, "account_trades", lambda _aid: [])
    monkeypatch.setattr(D, "_name_map", lambda: {})
    assert D.account_orders_with_names(7)[0]["amount"] is None


# -------------------------------------------- 5) 持仓 JSON 回退：坏 shares

def _stub_json_positions(monkeypatch, positions):
    monkeypatch.setattr(D.pg, "configured", lambda: False)
    monkeypatch.setattr(D, "_json_state",
                        lambda: {"positions": {"7": positions}})


def test_positions_json_fallback_ignores_bad_shares(monkeypatch):
    _stub_json_positions(monkeypatch, {
        "A": {"code": "000001", "shares": 100},
        "B": {"code": "000002", "shares": "abc"},
        "C": {"code": "000003"},                          # 缺键
        "D": {"code": "000004", "shares": float("nan")},
        "E": {"code": "000005", "shares": "0.0"},
        "F": {"code": "000006", "shares": None},
    })
    assert [p["code"] for p in D.account_positions(7)] == ["000001"]


def test_positions_json_fallback_sorts_desc_by_shares(monkeypatch):
    _stub_json_positions(monkeypatch, {
        "A": {"code": "000001", "shares": 100},
        "B": {"code": "000002", "shares": "300"},
        "C": {"code": "000003", "shares": 200.0},
    })
    assert [p["code"] for p in D.account_positions(7)] == [
        "000002", "000003", "000001"]


def test_shares_of_is_the_single_reader():
    assert D._shares_of({"shares": "12"}) == 12.0
    assert D._shares_of({}) == 0.0
    assert D._shares_of({"shares": float("nan")}) == 0.0
    assert D._shares_of({"shares": 0}) == 0.0


# ------------------------------------------- 6) _name_map 部分保留 + 可见降级

def _df(pairs):
    return pd.DataFrame({"code": [c for c, _ in pairs],
                         "name": [n for _, n in pairs]})


def _stub_loaders(monkeypatch, *, universe=None, tech=None, etf=None, fund=None):
    def make(val):
        if isinstance(val, BaseException):
            def boom():
                raise val
            return boom
        return lambda: val
    monkeypatch.setattr(core_data, "load_universe", make(universe))
    monkeypatch.setattr(core_data, "load_tech", make(tech))
    monkeypatch.setattr(core_data, "load_etf", make(etf))
    monkeypatch.setattr(core_data, "load_fund", make(fund))


def test_name_map_keeps_partial_results_and_warns(monkeypatch, capsys):
    _stub_loaders(
        monkeypatch,
        universe=RuntimeError("panel 目录不存在"),
        tech=_df([("000001", "平安银行"), ("000002", "万科A")]),
        etf=_df([("510300", "沪深300ETF")]),
        fund=FileNotFoundError("fund.csv 不存在"),
    )
    m = D._name_map()
    assert m == {"000001": "平安银行", "000002": "万科A", "510300": "沪深300ETF"}
    out = capsys.readouterr().out
    assert "股票池" in out and "行业池" not in out
    assert "场外基金" in out
    assert out.count("[paper]") == 2


def test_name_map_all_empty_warns_whole_column_blank(monkeypatch, capsys):
    _stub_loaders(monkeypatch, universe=_df([]), tech=_df([]),
                  etf=_df([]), fund=_df([]))
    assert D._name_map() == {}
    assert "整列为空" in capsys.readouterr().out


def test_name_map_all_loaders_failing_warns(monkeypatch, capsys):
    _stub_loaders(monkeypatch, universe=RuntimeError("a"), tech=RuntimeError("b"),
                  etf=RuntimeError("c"), fund=RuntimeError("d"))
    assert D._name_map() == {}
    out = capsys.readouterr().out
    assert out.count("[paper]") == 5      # 四个池 + 一行「整列为空」


def test_name_map_missing_columns_is_reported(monkeypatch, capsys):
    _stub_loaders(monkeypatch, universe=pd.DataFrame({"ticker": ["000001"]}),
                  tech=_df([("000002", "万科A")]),
                  etf=_df([]), fund=_df([]))
    m = D._name_map()
    assert m == {"000002": "万科A"}
    assert "没有 code/name" in capsys.readouterr().out


def test_name_map_overwrite_semantics_kept(monkeypatch):
    """股票池 found first（setdefault）、ETF/基金后写覆盖——修前修后同一条语义。"""
    _stub_loaders(monkeypatch,
                  universe=_df([("000001", "旧名"), ("000002", "万科A")]),
                  tech=_df([("000001", "更旧的名")]),
                  etf=_df([("000002", "ETF 名")]),
                  fund=_df([]))
    assert D._name_map() == {"000001": "旧名", "000002": "ETF 名"}


def test_name_map_import_failure_is_visible(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "core.data", types.SimpleNamespace())
    assert D._name_map() == {}
    assert "数据层导入失败" in capsys.readouterr().out


# ------------------------------------------------------------- 7) 结构锁

def _source(func) -> str:
    return inspect.getsource(func)


def test_no_bare_float_mult_in_detail_readers():
    """两个读者体内不许再出现 `float(...) * ...` 这类无守卫的金额算式。"""
    tree = ast.parse(DETAILS_PY.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
                "account_trades_with_names", "account_orders_with_names"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                    offenders.append(f"{node.name}:{sub.lineno}")
    assert offenders == []


def test_name_map_wraps_each_loader_separately():
    src = _source(D._name_map)
    assert src.count("except Exception as exc:") >= 2       # import + 逐池
    assert 'return {}' in src
    # 不许再出现「一个 except 直接 return {}」把已建好的部分一起丢掉
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            body = node.body
            if len(body) == 1 and isinstance(body[0], ast.Return):
                value = body[0].value
                assert not (isinstance(value, ast.Dict) and not value.keys), (
                    "except 分支直接 `return {}` = 半成功整体作废，必须逐池降级")


def test_positions_uses_single_reader():
    src = _source(D.account_positions)
    assert src.count("_shares_of(") == 2          # 过滤 + 排序同一口径
    assert 'p["shares"]' not in src
