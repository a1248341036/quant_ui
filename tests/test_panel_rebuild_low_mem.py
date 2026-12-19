# -*- coding: utf-8 -*-
"""面板低内存重建三级优化（L1 / L2 / L3）回归测试。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from alphaagent.data.adapters.plugins import style_state as ss_mod
from alphaagent.data.adapters.registry import (
    SELF_WARMUP_PLUGINS,
    DataSourcePlugin,
    PluginRegistry,
    resolve_plugin_starts,
)
from alphaagent.data.panel import build_panel_from_hq

ROOT = Path(__file__).resolve().parents[1]


def _load_bpcb():
    path = ROOT / "scripts" / "build_panel_cache_batched.py"
    spec = importlib.util.spec_from_file_location("bpcb_low_mem_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bpcb_low_mem_test", mod)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_registry() -> PluginRegistry:
    reg = PluginRegistry()
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    rows = []
    for d_i, d in enumerate(dates):
        for s_i, sym in enumerate(("000001.SZ", "600000.SH")):
            base = 10.0 + s_i * 5.0 + d_i * 0.1
            rows.append({
                "trade_date": d,
                "ts_code": sym,
                "open": base,
                "high": base + 0.5,
                "low": base - 0.5,
                "close": base + 0.2,
                "vol": 1000.0 + d_i * 10.0,
                "amount": (base + 0.2) * (1000.0 + d_i * 10.0),
                "adj_factor": 1.0 + d_i * 0.01,
                "circ_mv": 1e9,
                "total_mv": 2e9,
                "is_st": 0,
            })
    core_df = pd.DataFrame(rows)
    # 故意插入一条重复键验证 keep="first"
    dup = core_df.iloc[[0]].copy()
    dup["close"] = 999.0
    core_df = pd.concat([core_df, dup], ignore_index=True)

    core_plugin = DataSourcePlugin(
        name="stock_daily_wide",
        dataset="stock_daily_wide",
        join_keys=("trade_date", "ts_code"),
        datetime_key="trade_date",
        instrument_key="ts_code",
        column_map={
            "open": "open", "high": "high", "low": "low", "close": "close",
            "vol": "volume", "amount": "amount", "adj_factor": "adjfactor",
            "circ_mv": "float_cap", "total_mv": "tot_cap", "is_st": "is_st",
        },
        priority=0,
    )
    reg.register(core_plugin, lambda ds, start=None, end=None, **kw: core_df.copy())

    aux_rows = pd.DataFrame({
        "trade_date": [dates[0], dates[0], dates[5]],
        "ts_code": ["000001.SZ", "000001.SZ", "600000.SH"],
        "val": [1.5, 99.0, 2.5],  # 第二条重复应被 keep="first" 忽略
        "close": [123.0, 456.0, 789.0],  # 重名列应加后缀 __aux_a
    })
    aux_plugin = DataSourcePlugin(
        name="aux_a",
        dataset="aux_a",
        join_keys=("trade_date", "ts_code"),
        datetime_key="trade_date",
        instrument_key="ts_code",
        column_map={"val": "aux_val", "close": "close"},
        priority=50,
    )
    reg.register(aux_plugin, lambda ds, start=None, end=None, **kw: aux_rows.copy())
    return reg


def test_l1_pandas_and_l2_polars_parity() -> None:
    reg = _make_synthetic_registry()
    pd_df = reg.build_panel(start="2024-01-02", end="2024-02-15", universe_mask=False)
    pl_df, failed = reg.build_panel_polars(start="2024-01-02", end="2024-02-15", universe_mask=False)
    assert failed == []
    assert pl_df.schema["datetime"] == pl.Datetime("ms")
    assert pl_df.schema["instrument"] == pl.Utf8

    pd_flat = pd_df.reset_index().sort_values(["datetime", "instrument"]).reset_index(drop=True)
    pl_pd = pl_df.sort(["datetime", "instrument"]).to_pandas()
    assert set(pd_flat.columns) == set(pl_pd.columns)
    assert list(pl_pd.columns[:2]) == ["datetime", "instrument"]
    assert len(pd_flat) == len(pl_pd) == 60
    assert "close__aux_a" in pl_pd.columns
    assert pl_pd["aux_val"].iloc[0] == pytest.approx(1.5)
    assert pd_flat["close"].iloc[0] != 999.0

    for col in ("open", "close", "adj_open", "adj_close", "vwap", "adj_vwap", "ret",
                "label_1d_open_to_open", "label_1d_close_to_close",
                "label_5d_close_to_close", "label_20d_close_to_close", "aux_val", "close__aux_a"):
        np.testing.assert_allclose(
            pd_flat[col].to_numpy(dtype=np.float64),
            pl_pd[col].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-6,
            equal_nan=True,
        )


def test_build_panel_from_hq_inplace_matches_copy() -> None:
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=10, freq="B"), ["000001.SZ"]],
        names=["datetime", "instrument"],
    )
    src = pd.DataFrame({
        "open": np.linspace(10, 12, 10),
        "high": np.linspace(10.5, 12.5, 10),
        "low": np.linspace(9.5, 11.5, 10),
        "close": np.linspace(10.1, 12.1, 10),
        "volume": np.full(10, 1000.0),
        "amount": np.full(10, 11000.0),
        "adjfactor": np.ones(10),
    }, index=idx)
    out_copy = build_panel_from_hq(src, universe_mask=False, inplace=False)
    out_inplace = build_panel_from_hq(src.copy(), universe_mask=False, inplace=True)
    pd.testing.assert_frame_equal(out_copy, out_inplace)


def test_resolve_plugin_starts_modes() -> None:
    plugins = [
        DataSourcePlugin("stock_daily_wide", "swd", ("d", "s"), "d", "s", {}, priority=0),
        DataSourcePlugin("fundamental", "f", ("d", "s"), "d", "s", {}, priority=30),
        DataSourcePlugin("dividend", "div", ("d", "s"), "d", "s", {}, priority=40),
        DataSourcePlugin("brand_new_plugin", "new", ("d", "s"), "d", "s", {}, priority=50),
    ]
    assert "fundamental" in SELF_WARMUP_PLUGINS
    assert "dividend" not in SELF_WARMUP_PLUGINS

    full = resolve_plugin_starts(
        plugins, seg_start="2024-02-01", global_start="2020-01-01", warmup_days=400, mode="full"
    )
    assert all(v == "2022-12-28" for v in full.values())

    auto = resolve_plugin_starts(
        plugins, seg_start="2024-02-01", global_start="2020-01-01",
        warmup_days=400, core_margin_days=15, mode="auto",
    )
    assert auto["stock_daily_wide"] == "2024-01-17"
    assert auto["fundamental"] == "2024-02-01"
    # dividend / 未知新插件保守回退 full warmup
    assert auto["dividend"] == "2022-12-28"
    assert auto["brand_new_plugin"] == "2022-12-28"


def test_style_state_prefix_cache_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    fake_series = pd.Series(
        [1.0, 2.0],
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        name="style_state",
    )

    def _fake_compute(**kwargs):
        calls["n"] += 1
        return fake_series

    ss_mod.clear_state_cache()
    ss_mod.set_end_hint("2024-06-30")
    monkeypatch.setattr(ss_mod, "_compute_market_state_chunked", _fake_compute)
    try:
        s1 = ss_mod.precompute_states(start="2024-01-02", end="2024-02-01")
        s2 = ss_mod.precompute_states(start="2024-01-02", end="2024-05-01")
        assert calls["n"] == 1
        pd.testing.assert_series_equal(s1, s2)
    finally:
        ss_mod.set_end_hint(None)
        ss_mod.clear_state_cache()


def test_board_filter_polars_matches_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    bpc = _load_bpcb()
    monkeypatch.setattr(bpc.cne, "_exclude_bse_enabled", lambda: True)
    monkeypatch.setattr(bpc.cne, "_exclude_kechuang_enabled", lambda: False)
    monkeypatch.setattr(bpc.cne, "_exclude_chinext_enabled", lambda: False)
    syms = ["000001.SZ", "600000.SH", "300001.SZ", "688001.SH", "430047.BJ", "832566.BJ"]
    dates = [pd.Timestamp("2024-01-02")] * len(syms)
    pl_df = pl.DataFrame({"datetime": dates, "instrument": syms, "close": [1.0] * len(syms)})
    pd_df = pd.DataFrame(
        {"close": [1.0] * len(syms)},
        index=pd.MultiIndex.from_arrays([dates, syms], names=["datetime", "instrument"]),
    )
    got_pl = bpc._board_filter_polars(pl_df)["instrument"].to_list()
    got_pd = bpc._board_filter(pd_df).index.get_level_values("instrument").tolist()
    assert got_pl == got_pd == ["000001.SZ", "600000.SH", "300001.SZ", "688001.SH"]
