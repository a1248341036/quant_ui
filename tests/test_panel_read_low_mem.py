# -*- coding: utf-8 -*-
"""读路径低内存优化回归测试（2026-12-19）。

覆盖：
1. `_read_parquet_filtered` datetime 谓词下推（含空结果 / 精确边界匹配）；
2. `_cache_date_range` 优先走 row-group stats（无需解压 datetime 列）；
3. `_find_cached_panel` 在 `keep_columns` 非空时跳过 row-major `.matrix.npy` 与 `.arrow`，
   全列时仍优先走 `.matrix.npy`；
4. `load_panel_from_cne` 缓存未命中回退优先调用 `registry.build_panel_polars`。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphaagent.data.adapters import cnequity as cne


def _write_multi_rg_cache(cache_dir: Path, name: str = "panel_v13_test_all") -> Path:
    path = cache_dir / f"{name}.parquet"
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    tables = []
    for chunk_start in range(0, len(dates), 20):
        chunk_dates = dates[chunk_start:chunk_start + 20]
        rows_d = np.repeat(chunk_dates.to_numpy().astype("datetime64[ms]"), 2)
        rows_s = np.tile(np.array(["000001.SZ", "600000.SH"]), len(chunk_dates))
        tbl = pa.table({
            "datetime": pa.array(rows_d, type=pa.timestamp("ms")),
            "instrument": pa.array(rows_s, type=pa.string()),
            "close": pa.array(np.linspace(10.0, 20.0, len(rows_d)), type=pa.float32()),
            "amount": pa.array(np.linspace(100.0, 200.0, len(rows_d)), type=pa.float32()),
            "volume": pa.array(np.full(len(rows_d), 1000.0), type=pa.float32()),
            "funda_roe": pa.array(np.full(len(rows_d), 0.15), type=pa.float32()),
        })
        tables.append(tbl)
    with pq.ParquetWriter(str(path), tables[0].schema, compression="snappy") as w:
        for t in tables:
            w.write_table(t)
    meta = {
        "schema": cne._CACHE_SCHEMA_VERSION,
        "signature": "all",
        "focus_facets": None,
        "include_fundamentals": True,
        "board_filter": cne._board_filter_flag(),
        "start": dates[0].date().isoformat(),
        "end": dates[-1].date().isoformat(),
        "columns": 4,
        "rows": sum(t.num_rows for t in tables),
    }
    cne._meta_path(path).write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_read_parquet_filtered_matches_full_slice(tmp_path: Path) -> None:
    path = _write_multi_rg_cache(tmp_path)
    full = pd.read_parquet(path)
    req_s, req_e = pd.Timestamp("2023-02-01"), pd.Timestamp("2023-02-20")
    expect = full[(full["datetime"] >= req_s) & (full["datetime"] <= req_e)].reset_index(drop=True)
    got = cne._read_parquet_filtered(
        path, columns=["datetime", "instrument", "close"], req_start=req_s, req_end=req_e
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, expect[["datetime", "instrument", "close"]])

    # 窗口落在右端之外应返回 0 行
    empty = cne._read_parquet_filtered(
        path,
        columns=["datetime", "instrument", "close"],
        req_start=pd.Timestamp("2025-01-01"),
        req_end=pd.Timestamp("2025-01-10"),
    )
    assert len(empty) == 0


def test_cache_date_range_uses_row_group_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_multi_rg_cache(tmp_path)

    def _boom(*a, **k):
        raise AssertionError("不应回退到 pd.read_parquet 解压整列 datetime")

    monkeypatch.setattr(pd, "read_parquet", _boom)
    cov = cne._cache_date_range(path)
    assert cov is not None
    assert cov[0] == pd.Timestamp("2023-01-02")
    assert cov[1] == pd.Timestamp("2023-03-24")


def test_find_cached_panel_skips_matrix_and_arrow_for_keep_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_multi_rg_cache(tmp_path)
    # 伪造一份 .arrow 存在
    path.with_suffix(".arrow").write_bytes(b"fake")
    cne._ACTUAL_RANGE_MEMO.clear()
    monkeypatch.setattr(cne, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(cne, "_expected_sentinel_columns", lambda **k: [])

    calls = {"matrix": 0, "arrow": 0, "pq_filtered": 0}

    def _fake_matrix(p, columns=None):
        calls["matrix"] += 1
        return None

    def _fake_arrow(p, columns=None):
        calls["arrow"] += 1
        return None

    orig_pq = cne._read_parquet_filtered

    def _spy_pq(p, *, columns=None, req_start=None, req_end=None):
        calls["pq_filtered"] += 1
        assert req_start == pd.Timestamp("2023-02-01")
        assert req_end == pd.Timestamp("2023-02-20")
        return orig_pq(p, columns=columns, req_start=req_start, req_end=req_end)

    from alphaagent.data.adapters import panel_matrix as pm_mod
    from alphaagent.data.adapters import panel_mmap as pmm_mod

    monkeypatch.setattr(pm_mod, "read_panel_matrix", _fake_matrix)
    monkeypatch.setattr(pmm_mod, "read_panel_arrow_mmap", _fake_arrow)
    monkeypatch.setattr(cne, "_read_parquet_filtered", _spy_pq)

    df = cne._find_cached_panel(
        "2023-02-01", "2023-02-20", True, None, ("close",)
    )
    assert df is not None and not df.empty
    assert calls["matrix"] == 0
    assert calls["arrow"] == 0
    assert calls["pq_filtered"] == 1
    assert list(df.columns) == ["close"]

    # 全列读取（keep_columns=None）仍优先走 matrix
    df_all = cne._find_cached_panel(
        "2023-02-01", "2023-02-20", True, None, None
    )
    assert df_all is not None and not df_all.empty
    assert calls["matrix"] == 1


def test_load_panel_from_cne_prefers_build_panel_polars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"polars": 0, "pandas": 0}
    sample = pl.DataFrame({
        "datetime": [pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-04")],
        "instrument": ["000001.SZ", "000001.SZ"],
        "close": pl.Series([10.0, 10.5], dtype=pl.Float32),
        "volume": pl.Series([100.0, 200.0], dtype=pl.Float32),
    })

    class _FakeReg:
        def list_plugins(self):
            return []

        def build_panel_polars(self, **kw):
            calls["polars"] += 1
            return sample, ["dummy_aux"]

        def build_panel(self, **kw):
            calls["pandas"] += 1
            raise AssertionError("缓存未命中且存在 build_panel_polars 时不应走 pandas build_panel")

    monkeypatch.setattr(cne, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(cne, "_find_cached_panel", lambda *a, **k: None)
    monkeypatch.setattr(cne, "_find_extendable_cache", lambda *a, **k: None)
    monkeypatch.setattr(cne, "_warn_panel_rebuild_cost", lambda *a, **k: None)
    monkeypatch.setattr(cne, "_save_cached_panel", lambda *a, **k: None)
    monkeypatch.setattr(cne, "_enrich_trade_flags", lambda df: None)
    monkeypatch.setattr(cne, "get_registry", lambda: _FakeReg())

    out = cne.load_panel_from_cne(
        start="2023-01-03", end="2023-01-04", universe_mask=False, asset_type="stock",
        include_fundamentals=False,
    )
    assert calls["polars"] == 1
    assert calls["pandas"] == 0
    assert isinstance(out.index, pd.MultiIndex)
    assert list(out.index.names) == ["datetime", "instrument"]
    assert out.attrs.get("failed_aux_plugins") == ["dummy_aux"]


def test_find_cached_panel_reuses_funda_superset_for_false_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """盘上仅有 funda=True 缓存时，请求 include_fundamentals=False 必须复用并剔除 funda_*。"""
    _write_multi_rg_cache(tmp_path, name="panel_v13_onlytrue_all")
    cne._ACTUAL_RANGE_MEMO.clear()
    monkeypatch.setattr(cne, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(cne, "_expected_sentinel_columns", lambda **k: frozenset())

    # 1) 不带 keep_columns：命中并自动剔除 funda_roe
    df_all = cne._find_cached_panel("2023-02-01", "2023-02-20", False, None, None)
    assert df_all is not None and not df_all.empty
    assert not any(c.startswith("funda_") for c in df_all.columns)
    assert {"close", "amount", "volume"} <= set(df_all.columns)

    # 2) 带 keep_columns（session.py:132 B-01 降级形态）：命中且仅含请求列
    df_sub = cne._find_cached_panel("2023-02-01", "2023-02-20", False, None, ("close", "amount"))
    assert df_sub is not None and not df_sub.empty
    assert set(df_sub.columns) == {"close", "amount"}


def test_find_cached_panel_prefers_exact_funda_false_over_superset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同时存在 funda=False 与 funda=True 缓存时，优先命中精确的 funda=False。"""
    # 故意让 true 排在字典序前面，验证第一轮确实只认精确匹配
    _write_multi_rg_cache(tmp_path, name="panel_v13_aaa_true_all")
    p_false = tmp_path / "panel_v13_zzz_false_all.parquet"
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    rows_d = np.repeat(dates.to_numpy().astype("datetime64[ms]"), 1)
    tbl = pa.table({
        "datetime": pa.array(rows_d, type=pa.timestamp("ms")),
        "instrument": pa.array(["000001.SZ"] * len(rows_d), type=pa.string()),
        "close": pa.array(np.full(len(rows_d), 42.0), type=pa.float32()),
    })
    pq.write_table(tbl, str(p_false))
    cne._meta_path(p_false).write_text(json.dumps({
        "schema": cne._CACHE_SCHEMA_VERSION,
        "signature": "all",
        "focus_facets": None,
        "include_fundamentals": False,
        "board_filter": cne._board_filter_flag(),
        "start": dates[0].date().isoformat(),
        "end": dates[-1].date().isoformat(),
        "columns": 1,
        "rows": len(rows_d),
    }), encoding="utf-8")

    cne._ACTUAL_RANGE_MEMO.clear()
    monkeypatch.setattr(cne, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(cne, "_expected_sentinel_columns", lambda **k: frozenset())

    df = cne._find_cached_panel("2023-02-01", "2023-02-20", False, None, ("close",))
    assert df is not None and not df.empty
    assert float(df["close"].iloc[0]) == pytest.approx(42.0)

