# -*- coding: utf-8 -*-
"""市场状态上下文插件（2026-12-18，Task 3B / panel_v13）。

数据源：CNEquity ``curated/market_breadth``（advance_ratio / limit_up_count /
limit_down_count / total_count）与 ``curated/index_bars``（精确 000300.SH、000852.SH
日线）。产出 6 列市场级上下文，按股票日历 ``(trade_date, symbol)`` 广播：

- ``mkt_advance_ratio``      上涨家数占比（原值）
- ``mkt_limit_up_ratio``     涨停家数 / max(total_count, 1)
- ``mkt_limit_down_ratio``   跌停家数 / max(total_count, 1)
- ``idx_hs300_ret``          沪深300 日收益（close pct_change）
- ``idx_csi1000_ret``       中证1000 日收益（close pct_change）
- ``mkt_size_spread``        idx_csi1000_ret - idx_hs300_ret

广播骨架复用 ``industry.load`` 的每日个股 PIT 成员网格（与 style_state 同样先建
唯一 (date,symbol) 网格再按日 map，不做全表笛卡尔积）。外部表模块级缓存，分批构建
panel_v13 时每个进程只解析一次。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from alphaagent.core.paths import data_roots, repo_root
from alphaagent.data.adapters.registry import DataSourcePlugin

from . import industry as _industry

logger = logging.getLogger(__name__)

_COLUMNS = (
    "mkt_advance_ratio",
    "mkt_limit_up_ratio",
    "mkt_limit_down_ratio",
    "idx_hs300_ret",
    "idx_csi1000_ret",
    "mkt_size_spread",
)

PLUGIN = DataSourcePlugin(
    name="market_context",
    dataset="market_breadth",
    join_keys=("trade_date", "symbol"),
    datetime_key="trade_date",
    instrument_key="symbol",
    column_map={c: c for c in _COLUMNS},
    priority=70,
)

_TABLES: dict[str, Any] | None = None


def _ext_dir(rel: str) -> Path:
    tail = Path(rel)
    for root in data_roots():
        cand = Path(root) / "CNEquity" / "data" / "quant_dataset" / "_cnequity" / tail
        if cand.is_dir():
            return cand
    return Path(repo_root()) / "CNEquity" / "data" / "quant_dataset" / "_cnequity" / tail


def _load_ext(rel: str, cols: list[str]) -> tuple[pd.DataFrame, int]:
    files = sorted(_ext_dir(rel).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{rel} 下无 parquet 分片")
    tables = [pq.ParquetFile(f).read(columns=cols) for f in files]
    return pa.concat_tables(tables).to_pandas(), len(files)


def _load_tables() -> dict[str, Any]:
    global _TABLES
    if _TABLES is not None:
        return _TABLES
    mb, n_mb = _load_ext("curated/market_breadth", ["trade_date", "metric_id", "value"])
    mb["trade_date"] = pd.to_datetime(mb["trade_date"]).dt.normalize()
    wide = mb.pivot_table(index="trade_date", columns="metric_id", values="value", aggfunc="last").sort_index()
    needed = {"advance_ratio", "limit_up_count", "limit_down_count", "total_count"}
    missing = needed - set(wide.columns)
    if missing:
        raise ValueError(f"market_breadth 缺指标列 {sorted(missing)}")
    total = wide["total_count"].clip(lower=1)
    mkt = pd.DataFrame({
        "mkt_advance_ratio": wide["advance_ratio"].astype(np.float64),
        "mkt_limit_up_ratio": (wide["limit_up_count"] / total).astype(np.float64),
        "mkt_limit_down_ratio": (wide["limit_down_count"] / total).astype(np.float64),
    })

    ib, n_ib = _load_ext("curated/index_bars", ["symbol", "trade_date", "close", "frequency"])
    ib["trade_date"] = pd.to_datetime(ib["trade_date"]).dt.normalize()
    ib = ib[ib["symbol"].isin(["000300.SH", "000852.SH"])]
    if "frequency" in ib.columns:
        ib = ib[ib["frequency"].astype(str) == "1d"]
    close = ib.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last").sort_index()
    for sym in ("000300.SH", "000852.SH"):
        if sym not in close.columns:
            raise ValueError(f"index_bars 缺指数 {sym}")
    rets = close[["000300.SH", "000852.SH"]].pct_change()
    idx = pd.DataFrame({
        "idx_hs300_ret": rets["000300.SH"],
        "idx_csi1000_ret": rets["000852.SH"],
    })
    idx["mkt_size_spread"] = idx["idx_csi1000_ret"] - idx["idx_hs300_ret"]

    all_index = mkt.index.union(idx.index)
    daily = pd.concat([mkt.reindex(all_index), idx.reindex(all_index)], axis=1).sort_index()
    _TABLES = {
        "daily": daily, "n_mb_files": n_mb, "n_ib_files": n_ib,
        "mb_rows": int(len(mb)), "ib_rows": int(len(ib)),
        "min_date": daily.index.min(), "max_date": daily.index.max(),
    }
    return _TABLES


def load(
    dataset: str,
    *,
    start: str | None = None,
    end: str | None = None,
    cne_root: str | None = None,
    cne_config: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """按股票日历广播 6 列市场上下文（同日截面同值）。"""
    _ = dataset, cne_root, cne_config, kwargs
    tables = _load_tables()
    grid = _industry.load("industry_members", start=start, end=end)
    if grid is None or grid.empty:
        raise ValueError(f"market_context: 窗口 {start}~{end} 内无股票日历骨架")
    out = grid[["trade_date", "symbol"]].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.normalize()
    out["symbol"] = out["symbol"].astype(str)
    out = out.drop_duplicates(["trade_date", "symbol"], keep="first").reset_index(drop=True)
    dates = pd.DatetimeIndex(out["trade_date"])
    daily = tables["daily"]
    pos = daily.index.get_indexer(dates)
    for col in _COLUMNS:
        vals = daily[col].to_numpy(dtype=np.float64, copy=False)
        arr = np.full(len(out), np.nan, dtype=np.float32)
        ok = pos >= 0
        arr[ok] = vals[pos[ok]].astype(np.float32)
        out[col] = arr
    # 覆盖率分母只取**外部源有行的交易日**：industry_members 骨架含休市日（春节/国庆整段），
    # 源在这些日子本来就没有行情行；若把它们算进分母，长假附近的窗口会被误判成
    # 「覆盖不足」而整列丢弃（2026-12-19 实测 2020 上半年 9 个分片因此缺列）。
    src_days = daily.index
    covered = dates.isin(src_days)
    if covered.any():
        rate = float(np.isfinite(out.loc[covered, "mkt_advance_ratio"]).mean())
        if rate < 0.90:
            raise ValueError(f"market_context: 源交易日 mkt_advance_ratio 非空率 {rate:.2%} < 90%")
        logger.info(
            "market_context 覆盖考核：源交易日骨架行 %d 条，非空率 %.2f%%（另有 %d 条休市日/源外骨架行不计入分母）",
            int(covered.sum()), rate * 100.0, int((~covered).sum()),
        )
    logger.info("market_context adapter: %d rows × %d cols (start=%s end=%s)", *out.shape, start, end)
    return out
