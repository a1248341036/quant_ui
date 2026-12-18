# -*- coding: utf-8 -*-
"""Task 3B 插件单测：industry_index.py / market_context.py（5 天小窗口）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaagent.data.adapters.plugins import industry_index, market_context
from alphaagent.data.adapters.registry import DataSourcePlugin, PluginRegistry
from alphaagent.factor.mining.memory.expressions import expr_facets

START, END = "2024-06-03", "2024-06-07"

IND_COLS = [
    "ind_l1_ret_eq", "ind_l1_ret_amt", "ind_l1_lead_spread", "ind_l1_amt_share",
    "ind_l1_breadth", "ind_l3_ret_eq", "ind_l3_ret_amt",
]
MKT_COLS = [
    "mkt_advance_ratio", "mkt_limit_up_ratio", "mkt_limit_down_ratio",
    "idx_hs300_ret", "idx_csi1000_ret", "mkt_size_spread",
]


def test_industry_index_columns_primary_key_coverage_and_no_future_leak():
    df = industry_index.load("industry_index", start=START, end=END)
    assert list(df.columns) == ["trade_date", "symbol", *IND_COLS]
    assert not df.duplicated(["trade_date", "symbol"]).any()
    assert df["symbol"].notna().all()
    dates = pd.to_datetime(df["trade_date"])
    assert dates.min() >= pd.Timestamp(START)
    assert dates.max() <= pd.Timestamp(END)
    assert df["ind_l1_ret_eq"].notna().mean() >= 0.90
    assert df["ind_l3_ret_eq"].notna().mean() >= 0.90
    # spread 是两列之差（同日同票严格一致）
    np.testing.assert_allclose(
        df["ind_l1_lead_spread"].dropna(),
        (df["ind_l1_ret_amt"] - df["ind_l1_ret_eq"]).dropna(),
        rtol=0, atol=1e-6,
    )


def test_market_context_columns_primary_key_cross_section_and_no_future_leak():
    df = market_context.load("market_breadth", start=START, end=END)
    assert list(df.columns) == ["trade_date", "symbol", *MKT_COLS]
    assert not df.duplicated(["trade_date", "symbol"]).any()
    dates = pd.to_datetime(df["trade_date"])
    assert dates.min() >= pd.Timestamp(START)
    assert dates.max() <= pd.Timestamp(END)
    g = df.groupby("trade_date")
    assert (g["mkt_size_spread"].count() > 0).all()
    assert g["mkt_size_spread"].nunique(dropna=True).max() == 1
    # 市场级列同日截面同值、有限且 spread = csi1000 - hs300
    for col in MKT_COLS:
        assert g[col].nunique(dropna=True).max() == 1
    assert df["mkt_size_spread"].notna().all()
    np.testing.assert_allclose(
        df["mkt_size_spread"].to_numpy(),
        (df["idx_csi1000_ret"] - df["idx_hs300_ret"]).to_numpy(),
        rtol=0, atol=1e-6, equal_nan=True,
    )


def test_coverage_check_ignores_holiday_rows_in_skeleton():
    """休市日不能进覆盖率分母（2026-12-19 修复的回归）。

    ``industry_members`` 骨架含春节/国庆整段休市日（2020-01-24~01-31 等），外部行业指数与
    breadth 在这些日子本来就没有行。修前拿全部骨架日做分母，0.696 < 0.90 直接抛
    ``ValueError`` ⇒ 整批 13 个新列被丢弃（panel_v13 前 14 个分片实测缺列）。
    """
    start, end = "2020-01-23", "2020-02-19"       # 窗口内含 6 个春节休市日
    ind = industry_index.load("industry_index", start=start, end=end)
    mkt = market_context.load("market_breadth", start=start, end=end)
    src_days = pd.to_datetime(market_context._load_tables()["daily"].index)
    ind_spanned = pd.to_datetime(ind["trade_date"]).dt.normalize().isin(src_days)
    mkt_spanned = pd.to_datetime(mkt["trade_date"]).dt.normalize().isin(src_days)
    # 分母口径：只在外部源有行的交易日上考核
    assert 0 < int(ind_spanned.sum()) < len(ind), "该窗口应同时含源交易日与休市日"
    assert ind.loc[ind_spanned, "ind_l1_ret_eq"].notna().mean() >= 0.90
    assert mkt.loc[mkt_spanned, "mkt_advance_ratio"].notna().mean() >= 0.90


def test_plugins_discovered_and_facets_registered():
    reg = PluginRegistry()
    assert reg.discover() >= 2
    assert reg.get("industry_index") is not None and reg.get("industry_index").priority == 65
    assert reg.get("market_context") is not None and reg.get("market_context").priority == 70
    assert "industry_index" in expr_facets("SUBTRACT($ret, $ind_l3_ret_eq)")
    assert "market_context" in expr_facets("DIVIDE($mkt_advance_ratio, $idx_hs300_ret)")
    assert "industry_index" not in expr_facets("$industry_sw_l1 + $ind_asof_days")


def test_registry_forwards_cne_root_and_config_when_loader_accepts_them():
    reg = PluginRegistry()
    seen = {}

    def loader(dataset, *, start=None, end=None, cne_root=None, cne_config=None):
        seen.update(dataset=dataset, start=start, end=end, cne_root=cne_root, cne_config=cne_config)
        return {}

    plugin = DataSourcePlugin(
        name="probe_loader", dataset="probe", join_keys=("trade_date", "symbol"),
        datetime_key="trade_date", instrument_key="symbol", priority=99,
    )
    reg.register(plugin, loader)
    reg._call_loader(plugin, start="2024-06-03", end="2024-06-07", cne_root="R", cne_config="C")
    assert seen == {
        "dataset": "probe", "start": "2024-06-03", "end": "2024-06-07",
        "cne_root": "R", "cne_config": "C",
    }
