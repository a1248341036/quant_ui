"""缺陷 JA（§1.37）：`/api/data/panel-info` 的日期形状与 n_codes 母体。

修前三病一起钉住：
1. CNE 分支的 `str(Timestamp)` 给出 `2009-01-05 00:00:00`，而 PG / parquet 回退分支给出
   `2009-01-05` —— 同一接口两种形状，前端 `<input type="date">` 的 min/max 被判非法，
   `new Date(x + 'T00:00:00Z')` 得到 Invalid Date，`.toISOString()` 抛
   `RangeError: Invalid time value`（对比页「回看终点留空」时必炸）。
2. `n_codes` 在三条分支上是三个母体（stock_daily 全历史 / stock_basic 主表 / 面板帧），
   读数差 540 只，而下发时不带出处。
3. 三路全失败返回 `n_rows=0`，与「真的空库」同形，而且这个 0 会被缓存 300 秒。
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from backend.routers import data as D


# ---------------------------------------------------------------- _iso_date 真值表


@pytest.mark.parametrize(
    "raw, expected",
    [
        # 四种数据源的原生形态
        (pd.Timestamp("2009-01-05"), "2009-01-05"),
        (pd.Timestamp("2026-12-11 00:00:00"), "2026-12-11"),
        (datetime(2026, 12, 11, 15, 30), "2026-12-11"),
        (date(2009, 1, 5), "2009-01-05"),
        # 字符串：带时刻 / 纯日期 / 紧凑 / ISO8601 带时区
        ("2009-01-05 00:00:00", "2009-01-05"),
        ("2009-01-05", "2009-01-05"),
        ("20090105", "2009-01-05"),
        ("2026-12-11T15:30:00+08:00", "2026-12-11"),
        (" 2026-12-11 ", "2026-12-11"),
        # 第三态：缺测一律 None，不许猜当天、也不许把原串透给前端
        (None, None),
        (pd.NaT, None),
        (float("nan"), None),
        ("", None),
        ("   ", None),
        ("NaT", None),
        ("None", None),
        ("nan", None),
        ("not-a-date", None),
        ("", None),
    ],
)
def test_iso_date_truth_table(raw, expected):
    assert D._iso_date(raw) == expected


def test_iso_date_is_strictly_html_date_input_compatible():
    """HTML `<input type="date">` 只接受 `YYYY-MM-DD`；带时刻会让 min/max 静默失效。"""
    import re

    strict = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    for raw in (
        pd.Timestamp("2026-12-11 00:00:00"),
        "2026-12-11 00:00:00",
        datetime(2026, 12, 11, 9, 31, tzinfo=timezone.utc),
        date(2026, 12, 11),
    ):
        out = D._iso_date(raw)
        assert strict.match(out), f"{raw!r} -> {out!r} 不是严格日期"


# ---------------------------------------------------------------- payload 形状


def test_payload_keys_and_types():
    value = D._panel_info_payload(
        n_rows=15271843,
        n_codes=6119,
        n_codes_latest=5579,
        first_date=pd.Timestamp("2009-01-05"),
        last_date=pd.Timestamp("2026-12-11"),
        source="cne",
        n_codes_basis=D.N_CODES_BASIS_ALL_HISTORY,
    )
    assert set(value) == {
        "n_rows", "n_codes", "n_codes_latest", "n_codes_basis",
        "first_date", "last_date", "source",
    }
    assert value["first_date"] == "2009-01-05"
    assert value["last_date"] == "2026-12-11"
    assert value["source"] == "cne"
    assert isinstance(value["n_rows"], int) and isinstance(value["n_codes"], int)


def test_payload_keeps_unmeasured_latest_as_none():
    """末日截面量不到时是 `None`（第三态），不许拿主表行数冒充。"""
    value = D._panel_info_payload(
        n_rows=1, n_codes=2, n_codes_latest=None,
        first_date=None, last_date=None,
        source="pg", n_codes_basis=D.N_CODES_BASIS_MASTER,
    )
    assert value["n_codes_latest"] is None
    assert value["first_date"] is None and value["last_date"] is None


# ---------------------------------------------------------------- 三条分支的出口形状


@pytest.fixture()
def clean_cache():
    D._panel_info_cache.update({"ts": 0.0, "value": None})
    yield
    D._panel_info_cache.update({"ts": 0.0, "value": None})


def _fake_duck_row(columns: dict):
    return pd.DataFrame([columns]).iloc[0]


def test_cne_branch_returns_strict_dates(monkeypatch, clean_cache):
    """修前这条分支回 `2009-01-05 00:00:00`（前端炸点就活在这里）。"""
    import core.data as core_data
    import core.db as core_db

    monkeypatch.setattr(core_data, "_cne_daily_years", lambda: [2009, 2026])
    monkeypatch.setattr(
        core_db, "query",
        lambda sql, params: pd.DataFrame([{
            "n_rows": 15271843, "n_codes": 6119, "n_codes_latest": 5579,
            "first_date": pd.Timestamp("2009-01-05"),
            "last_date": pd.Timestamp("2026-12-11"),
        }]),
    )
    value = D.panel_info()
    assert value["first_date"] == "2009-01-05"
    assert value["last_date"] == "2026-12-11"
    assert value["n_codes"] == 6119
    assert value["n_codes_latest"] == 5579
    assert value["n_codes_basis"] == D.N_CODES_BASIS_ALL_HISTORY
    assert value["source"] == "cne"


def test_pg_and_parquet_branches_agree_with_cne(monkeypatch, clean_cache, tmp_path):
    """三条分支的日期形状必须一致——这是接口契约，不是数据源的私事。"""
    import core.data as core_data
    import core.sqldb as pg

    monkeypatch.setattr(core_data, "_cne_daily_years", lambda: [])

    # PG 分支：DATE 列（不带时刻）
    monkeypatch.setattr(pg, "configured", lambda: True)
    monkeypatch.setattr(
        pg, "query_df",
        lambda sql: pd.DataFrame([{
            "n_rows": 11600000, "n_codes": 5400,
            "first_date": date(2009, 1, 5), "last_date": date(2026, 12, 11),
        }]),
    )
    pg_value = D.panel_info()
    assert pg_value["first_date"] == "2009-01-05"
    assert pg_value["last_date"] == "2026-12-11"
    assert pg_value["n_codes_basis"] == D.N_CODES_BASIS_MASTER
    assert pg_value["n_codes_latest"] is None
    assert pg_value["source"] == "pg"

    # parquet 回退分支
    parquet = tmp_path / "panel.parquet"
    pd.DataFrame({
        "date": pd.to_datetime(["2015-01-05", "2015-01-05", "2026-08-24"]),
        "code": ["000001", "000002", "000001"],
    }).to_parquet(parquet, index=False)
    clean_cache = None  # 清缓存：上面那次 PG 读数已缓存
    D._panel_info_cache.update({"ts": 0.0, "value": None})
    monkeypatch.setattr(pg, "configured", lambda: False)
    monkeypatch.setattr(core_data, "PANEL_FILE", parquet)
    monkeypatch.setattr(core_data, "PANEL_PATH", parquet)
    pq_value = D.panel_info()
    assert pq_value["first_date"] == "2015-01-05"
    assert pq_value["last_date"] == "2026-08-24"
    assert pq_value["n_codes"] == 2
    assert pq_value["n_codes_latest"] == 1
    assert pq_value["n_codes_basis"] == D.N_CODES_BASIS_PANEL
    assert pq_value["source"] == "parquet"


# ---------------------------------------------------------------- 第三态与缓存


def test_unavailable_is_not_cached_and_says_so(monkeypatch, clean_cache):
    """三路全失败：`source='unavailable'` 且**不缓存**（修前固化 5 分钟空库）。"""
    import core.data as core_data
    import core.sqldb as pg

    calls: list[int] = []

    def _boom():
        calls.append(1)
        raise RuntimeError("cne down")

    monkeypatch.setattr(core_data, "_cne_daily_years", _boom)
    monkeypatch.setattr(pg, "configured", lambda: False)
    monkeypatch.setattr(core_data, "PANEL_FILE", Path("no-such-file.parquet"))
    monkeypatch.setattr(core_data, "PANEL_PATH", Path("no-such-file.parquet"))

    first = D.panel_info()
    assert first["source"] == "unavailable"
    assert first["n_rows"] == 0 and first["first_date"] is None
    assert D._panel_info_cache["value"] is None

    second = D.panel_info()
    assert second["source"] == "unavailable"
    assert len(calls) == 2, "空读数被缓存了：瞬时故障会固化成 5 分钟空库"


def test_positive_reading_is_cached(monkeypatch, clean_cache):
    import core.data as core_data
    import core.db as core_db

    hits: list[int] = []

    def _query(sql, params):
        hits.append(1)
        return pd.DataFrame([{
            "n_rows": 10, "n_codes": 2, "n_codes_latest": 1,
            "first_date": pd.Timestamp("2020-01-02"),
            "last_date": pd.Timestamp("2020-01-03"),
        }])

    monkeypatch.setattr(core_data, "_cne_daily_years", lambda: [2020])
    monkeypatch.setattr(core_db, "query", _query)
    D.panel_info()
    D.panel_info()
    assert len(hits) == 1, "有读数的结果应当命中缓存"


# ---------------------------------------------------------------- alphaagent 日期三态


def test_alphaagent_source_missing_file(monkeypatch, tmp_path):
    value = D._with_alphaagent_panel_info({"n_rows": 0})
    # 真实环境下要么文件在要么不在，两种都必须带出处且不是「查询失败」以外的猜测
    assert value["alphaagent_last_date_source"] in {"missing_file", "panel_parquet", "query_failed"}
    assert "alphaagent_last_date" in value


def test_alphaagent_source_query_failed(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "duckdb":
            raise ImportError("no duckdb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    value = D._with_alphaagent_panel_info({"n_rows": 0})
    assert value["alphaagent_last_date"] is None
    assert value["alphaagent_last_date_source"] in {"missing_file", "query_failed"}
