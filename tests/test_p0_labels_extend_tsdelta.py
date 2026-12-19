# -*- coding: utf-8 -*-
"""回归测试：P0 全局标签重算 / P1 _find_extendable_cache 精确匹配 / P2 TS_DELTA 别名。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphaagent.data.adapters import cnequity as cne
from alphaagent.dsl.core import operators as ops
from alphaagent.dsl.core.parser import parse_multi_line_expression

ROOT = Path(__file__).resolve().parents[1]


def _load_bpcb():
    path = ROOT / "scripts" / "build_panel_cache_batched.py"
    spec = importlib.util.spec_from_file_location("bpcb_p0_labels", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bpcb_p0_labels", mod)
    spec.loader.exec_module(mod)
    return mod


def test_recompute_labels_global_polars_fixes_batch_truncation_and_preserves_schema(
    tmp_path: Path,
) -> None:
    bpc = _load_bpcb()
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    close = np.linspace(10.0, 20.0, len(dates)).astype(np.float32)
    opn = (close - 0.1).astype(np.float32)

    # 模拟两个分片（各 15 天）—— 批内 label_20d 全空，且第 1 个 rg 的 extra_col 全空
    schema = pa.schema([
        pa.field("datetime", pa.timestamp("ms")),
        pa.field("instrument", pa.string()),
        pa.field("adj_open", pa.float32()),
        pa.field("adj_close", pa.float32()),
        pa.field("extra_col", pa.float32()),
        pa.field("ret", pa.float32()),
        pa.field("label_1d_open_to_open", pa.float32()),
        pa.field("label_1d_close_to_close", pa.float32()),
        pa.field("label_5d_close_to_close", pa.float32()),
        pa.field("label_10d_close_to_close", pa.float32()),
        pa.field("label_20d_close_to_close", pa.float32()),
    ])
    src = tmp_path / "src.parquet"
    dst = tmp_path / "dst.parquet"
    with pq.ParquetWriter(str(src), schema) as w:
        for i, sl in enumerate((slice(0, 15), slice(15, 30))):
            n = len(dates[sl])
            extra = [None] * n if i == 0 else [1.5] * n
            tbl = pa.table({
                "datetime": pa.array(dates[sl].to_numpy().astype("datetime64[ms]"), type=pa.timestamp("ms")),
                "instrument": pa.array(["000001.SZ"] * n, type=pa.string()),
                "adj_open": pa.array(opn[sl], type=pa.float32()),
                "adj_close": pa.array(close[sl], type=pa.float32()),
                "extra_col": pa.array(extra, type=pa.float32()),
                "ret": pa.array([None] * n, type=pa.float32()),
                "label_1d_open_to_open": pa.array([None] * n, type=pa.float32()),
                "label_1d_close_to_close": pa.array([None] * n, type=pa.float32()),
                "label_5d_close_to_close": pa.array([None] * n, type=pa.float32()),
                "label_10d_close_to_close": pa.array([None] * n, type=pa.float32()),
                "label_20d_close_to_close": pa.array([None] * n, type=pa.float32()),
            }, schema=schema)
            w.write_table(tbl)

    bpc._recompute_labels_global_polars(src, dst)
    out = pl.read_parquet(str(dst)).sort(["datetime", "instrument"])
    assert out.height == 30
    assert out.schema["extra_col"] == pl.Float32
    assert out["extra_col"].slice(15, 15).null_count() == 0
    # label_20d 前 9 行必须非空（30 - 21 = 9）
    assert out["label_20d_close_to_close"].is_not_null().sum() == 9
    want_0 = (float(close[21]) - float(close[1])) / float(close[1])
    assert float(out["label_20d_close_to_close"][0]) == pytest.approx(want_0, abs=1e-6)


def test_find_extendable_cache_requires_exact_funda_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / f"panel_v{cne._CACHE_SCHEMA_VERSION}_onlytrue_all.parquet"
    dates = pd.date_range("2023-01-02", periods=10, freq="B")
    pq.write_table(
        pa.table({
            "datetime": pa.array(dates.to_numpy().astype("datetime64[ms]"), type=pa.timestamp("ms")),
            "instrument": pa.array(["000001.SZ"] * len(dates), type=pa.string()),
            "close": pa.array(np.ones(len(dates), dtype=np.float32), type=pa.float32()),
        }),
        str(p),
    )
    cne._meta_path(p).write_text(json.dumps({
        "schema": cne._CACHE_SCHEMA_VERSION,
        "signature": "all",
        "focus_facets": None,
        "include_fundamentals": True,
        "board_filter": cne._board_filter_flag(),
        "start": dates[0].date().isoformat(),
        "end": dates[-1].date().isoformat(),
        "columns": 1,
        "rows": len(dates),
    }), encoding="utf-8")

    cne._ACTUAL_RANGE_MEMO.clear()
    monkeypatch.setattr(cne, "_CACHE_ROOT", tmp_path)
    # 请求 funda=False 补尾绝不能命中 funda=True 缓存
    assert cne._find_extendable_cache("2023-01-02", "2023-02-28", False, None) is None
    # 请求 funda=True 补尾可以命中
    hit = cne._find_extendable_cache("2023-01-02", "2023-02-28", True, None)
    assert hit is not None and hit[0] == p


def test_ts_delta_alias_matches_delta() -> None:
    assert ops.TS_DELTA is ops.DELTA
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=10, freq="B"), ["000001.SZ", "600000.SH"]],
        names=["datetime", "instrument"],
    )
    df = pd.DataFrame({"x": np.linspace(1.0, 20.0, len(idx))}, index=idx)
    pd.testing.assert_frame_equal(ops.TS_DELTA(df, 3), ops.DELTA(df, 3))
    # 确保 parser 把 TS_DELTA 视为保留函数名
    with pytest.raises(Exception, match="保留名称"):
        parse_multi_line_expression("TS_DELTA = ADD($close, 1)\nADD(TS_DELTA, 1)")
