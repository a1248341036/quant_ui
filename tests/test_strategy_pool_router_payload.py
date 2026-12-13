"""`backend/routers/strategy_pool.py` 响应体的 JSON 安全与错误面（缺陷 JU）。

两条被锁住的性质：

1. **单元格值必须是 JSON 原生类型**：numpy 标量（`int64`/`int32`/`bool_` 都不是 Python
   内建类型的子类）原样返回会让响应序列化 500；`pd.NaT` 有 `isoformat` ⇒ 旧实现会把它写成
   字符串 `"NaT"`（「没测到」被印成一个具体值）；文本 `"nan"` / `"inf"` 不许被当数字洗成 null。
2. **失败必须带原因**：`add` / `full-delete` 早就有 `error` 字段，而 `remove` / `restore` /
   `purge` 只回一个裸 `ok: bool`。前端 `Pool.vue` 的失败分支是
   `err = (r && r.error) || ''` ⇒ 裸 `ok:false` 让 `if (err)` 恒假，**移除失败会静默**。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backend.routers import strategy_pool as router_mod
from backend.routers.strategy_pool import (
    NameReq,
    _clean_df,
    _clean_value,
    add,
    empty,
    full_delete,
    full,
    pooled,
    purge,
    remove,
    restore,
    trash,
)


# ---------------------------------------------------------------- _clean_value

@pytest.mark.parametrize("value,expected", [
    (np.int64(3), 3),
    (np.int32(3), 3),
    (np.uint8(7), 7),
    (np.bool_(True), True),
    (np.bool_(False), False),
    (np.float64(0.5), 0.5),
    (np.float32(0.25), 0.25),
    (True, True),          # 布尔不许被洗成 1.0（前端有 `ascending === true` 判定）
    (False, False),
    (0, 0),
    (0.0, 0.0),
    ("600000", "600000"),
    ("", ""),
])
def test_clean_value_returns_json_native_types(value, expected):
    out = _clean_value(value)
    assert out == expected
    assert isinstance(out, bool) if isinstance(expected, bool) else True
    json.dumps(out)  # 不得抛 TypeError


@pytest.mark.parametrize("value", [
    np.int64(1), np.int32(1), np.bool_(True), np.float64(1.5),
])
def test_clean_value_numpy_scalars_are_json_serializable(value):
    json.dumps(_clean_value(value))


@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), float("-inf"),
    np.float64("nan"), np.float64("inf"),
])
def test_clean_value_non_finite_numbers_become_none(value):
    assert _clean_value(value) is None


def test_clean_value_nat_is_none_not_literal_string():
    assert _clean_value(pd.NaT) is None
    assert _clean_value(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"


@pytest.mark.parametrize("text", ["nan", "NaN", "inf", "-inf", "infinity"])
def test_clean_value_does_not_treat_text_as_number(text):
    """文本字段里的 `nan` / `inf` 是内容，不是「没测到」。"""
    assert _clean_value(text) == text


def test_clean_value_recurses_into_dict_and_list():
    raw = {"a": np.int64(2), "b": [np.float64("nan"), pd.NaT, {"c": np.bool_(True)}]}
    out = _clean_value(raw)
    assert out == {"a": 2, "b": [None, None, {"c": True}]}
    json.dumps(out)


# -------------------------------------------------------------------- _clean_df

def test_clean_df_empty_and_none():
    assert _clean_df(None) == []
    assert _clean_df(pd.DataFrame()) == []


def test_clean_df_matches_full_pool_shape_and_serializes():
    df = pd.DataFrame([
        {"name": "a", "factor": "f", "ascending": True, "group": "g", "desc": "",
         "source": "registry", "n_runs": 3, "last_run_at": None, "sharpe": 1.25,
         "annual": None, "mdd": np.float64("nan"), "params_summary": {"x": np.int64(1)}},
    ]).reset_index(drop=True)
    items = _clean_df(df)
    assert items[0]["n_runs"] == 3 and items[0]["ascending"] is True
    assert items[0]["mdd"] is None
    assert items[0]["params_summary"] == {"x": 1}
    json.dumps(items)


# --------------------------------------------------------- 错误面（缺陷 JU 主修）

@pytest.fixture()
def pg_on(monkeypatch):
    monkeypatch.setattr(router_mod, "configured", lambda: True)


@pytest.fixture()
def pg_off(monkeypatch):
    monkeypatch.setattr(router_mod, "configured", lambda: False)


@pytest.mark.parametrize("fn,sp_name", [
    (remove, "remove_from_pool"),
    (restore, "restore_from_trash"),
    (purge, "purge_from_trash"),
])
def test_bool_only_endpoints_report_reason_on_failure(pg_on, monkeypatch, fn, sp_name):
    monkeypatch.setattr(router_mod.sp, sp_name, lambda name: False)
    out = fn(NameReq(name="s1"))
    assert out["ok"] is False
    assert out.get("error"), f"{fn.__name__} 失败时必须给出原因，否则前端静默"
    assert "s1" in out["error"]


@pytest.mark.parametrize("fn,sp_name", [
    (remove, "remove_from_pool"),
    (restore, "restore_from_trash"),
    (purge, "purge_from_trash"),
])
def test_bool_only_endpoints_omit_error_on_success(pg_on, monkeypatch, fn, sp_name):
    monkeypatch.setattr(router_mod.sp, sp_name, lambda name: True)
    out = fn(NameReq(name="s1"))
    assert out["ok"] is True
    assert "error" not in out


def test_add_and_full_delete_keep_their_reason_shapes(pg_on, monkeypatch):
    monkeypatch.setattr(router_mod.sp, "add_from_full", lambda name: False)
    assert add(NameReq(name="s2"))["ok"] is False
    assert "s2" in add(NameReq(name="s2"))["error"]

    monkeypatch.setattr(router_mod.sp, "delete_from_full", lambda name: False)
    assert "s2" in full_delete(NameReq(name="s2"))["error"]

    def boom(name):
        raise RuntimeError("pg down")

    monkeypatch.setattr(router_mod.sp, "add_from_full", boom)
    out = add(NameReq(name="s2"))
    assert out["ok"] is False and "RuntimeError" in out["error"]


def test_empty_trash_reports_deleted_count(pg_on, monkeypatch):
    monkeypatch.setattr(router_mod.sp, "empty_trash", lambda: 4)
    assert empty() == {"ok": True, "deleted": 4}


@pytest.mark.parametrize("fn,needs_name", [
    (full, False), (trash, False), (pooled, False),
    (remove, True), (restore, True), (purge, True), (empty, False),
])
def test_all_endpoints_keep_pg_unconfigured_shape(pg_off, fn, needs_name):
    out = fn(NameReq(name="s1")) if needs_name else fn()
    assert out["ok"] is False
    assert out["error"] == "PG 未配置"
    if not needs_name and fn is not empty:
        assert out["items"] == []


# ---------------------------------------------------------------- 结构锁

def test_source_has_no_bare_ok_bool_returns():
    """不许再出现 `return {"ok": sp.xxx(...)}` 这种「只有布尔、没有原因」的形态。"""
    src = open(router_mod.__file__, encoding="utf-8").read()
    assert 'return {"ok": sp.' not in src
    assert "np.isnan(f) or np.isinf(f)" not in src


def test_clean_value_never_returns_numeric_string_as_number():
    """`float("600000")` 能过，但它是代码不是数值。"""
    out = _clean_value("600000")
    assert isinstance(out, str)
    assert out == "600000"
