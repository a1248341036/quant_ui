# -*- coding: utf-8 -*-
"""申万行业指数派生插件（2026-12-18，Task 3B / panel_v13）。

数据源：CNEquity ``derived/industry_index``（按 trade_date 分区 parquet）。
把 L1 / L3 行业指数日频收益按当日个股 PIT 行业归属左关联回 ``(trade_date, symbol)``，
输出 7 列（ind_l1_* 5 列 + ind_l3_* 2 列）；``ind_l3_excess_ret`` 留给 DSL 用
SUBTRACT($ret, $ind_l3_ret_eq) 实时计算，不落盘省磁盘。

编码对齐：行业指数 industry_code 为字符串（L1 两位如 "11"/"48"、L3 六位如 "480301"），
面板 PIT 归属 industry_sw_l1 / industry_sw_code 为数值 → 统一取整成整数键匹配；
在外部表覆盖的日期上做非空率断言（>=90%），不静默产出全 NaN。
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
    "ind_l1_ret_eq",
    "ind_l1_ret_amt",
    "ind_l1_lead_spread",
    "ind_l1_amt_share",
    "ind_l1_breadth",
    "ind_l3_ret_eq",
    "ind_l3_ret_amt",
)

PLUGIN = DataSourcePlugin(
    name="industry_index",
    dataset="industry_index",
    join_keys=("trade_date", "symbol"),
    datetime_key="trade_date",
    instrument_key="symbol",
    column_map={c: c for c in _COLUMNS},
    priority=65,
)

_TABLES: dict[str, Any] | None = None


def _ext_dir(rel: str) -> Path:
    tail = Path(rel)
    for root in data_roots():
        cand = Path(root) / "CNEquity" / "data" / "quant_dataset" / "_cnequity" / tail
        if cand.is_dir():
            return cand
    return Path(repo_root()) / "CNEquity" / "data" / "quant_dataset" / "_cnequity" / tail


def _load_tables() -> dict[str, Any]:
    """一次读入全部 industry_index 分片 → 按 (trade_date, industry_code[int]) 透视宽表并缓存。"""
    global _TABLES
    if _TABLES is not None:
        return _TABLES
    files = sorted(_ext_dir("derived/industry_index").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError("derived/industry_index 下无 parquet 分片")
    cols = ["trade_date", "industry_code", "level", "weighting", "ret", "n_members", "n_priced", "amount"]
    tables = [pq.ParquetFile(f).read(columns=cols) for f in files]
    df = pa.concat_tables(tables).to_pandas()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df["industry_code_int"] = pd.to_numeric(df["industry_code"], errors="coerce").round().astype("Int64")

    def pivot(level: str, weighting: str, value: str) -> pd.DataFrame:
        sub = df[(df["level"] == level) & (df["weighting"] == weighting)]
        p = sub.pivot_table(index="trade_date", columns="industry_code_int", values=value, aggfunc="last").sort_index()
        return p.astype(np.float64)

    l1_eq = pivot("L1", "equal", "ret")
    l1_amt = pivot("L1", "amount", "ret")
    l1_amount = pivot("L1", "amount", "amount")
    l1_members = pivot("L1", "amount", "n_members")
    l1_priced = pivot("L1", "amount", "n_priced")
    l3_eq = pivot("L3", "equal", "ret")
    l3_amt = pivot("L3", "amount", "ret")
    denom = l1_amount.sum(axis=1, min_count=1)
    l1_share = l1_amount.div(denom, axis=0)
    l1_breadth = l1_priced.div(l1_members.clip(lower=1))
    _TABLES = {
        "l1_eq": l1_eq, "l1_amt": l1_amt, "l1_share": l1_share, "l1_breadth": l1_breadth,
        "l3_eq": l3_eq, "l3_amt": l3_amt,
        # 外部行业指数的真实交易日历（industry_members 骨架含休市日，考核对齐率时不能拿它当分母）
        "src_days": l1_eq.index,
        "min_date": l1_eq.index.min(), "max_date": l1_eq.index.max(),
        "n_files": len(files), "n_rows": int(len(df)),
    }
    return _TABLES


def _lookup(table: pd.DataFrame, dates: pd.Series, codes: pd.Series) -> np.ndarray:
    """按 (date, code) 从宽表取值；缺失返回 NaN。"""
    row_pos = table.index.get_indexer(pd.DatetimeIndex(dates))
    col_index = pd.Index([int(x) if pd.notna(x) else -1 for x in table.columns])
    code_vals = pd.to_numeric(codes, errors="coerce")
    col_codes = pd.Index(np.where(code_vals.notna(), code_vals.round(), -1).astype(np.int64))
    col_pos = col_index.get_indexer(col_codes.to_numpy())
    out = np.full(len(dates), np.nan, dtype=np.float32)
    ok = (row_pos >= 0) & (col_pos >= 0)
    if ok.any():
        vals = table.to_numpy(dtype=np.float64, copy=False)
        out[ok] = vals[row_pos[ok], col_pos[ok]].astype(np.float32)
    return out


def load(
    dataset: str,
    *,
    start: str | None = None,
    end: str | None = None,
    cne_root: str | None = None,
    cne_config: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """返回 (trade_date, symbol) 粒度 7 列行业指数派生量。"""
    _ = dataset, cne_root, cne_config, kwargs
    tables = _load_tables()
    mem = _industry.load("industry_members", start=start, end=end)
    if mem is None or mem.empty:
        raise ValueError(f"industry_index: 窗口 {start}~{end} 内无个股行业归属")
    needed = {"trade_date", "symbol", "industry_sw_l1", "industry_sw_code"}
    missing = needed - set(mem.columns)
    if missing:
        raise ValueError(f"industry_index: industry_members 缺列 {sorted(missing)}")
    mem = mem[["trade_date", "symbol", "industry_sw_l1", "industry_sw_code"]].copy()
    mem["trade_date"] = pd.to_datetime(mem["trade_date"]).dt.normalize()
    if start:
        mem = mem[mem["trade_date"] >= pd.Timestamp(start)]
    if end:
        mem = mem[mem["trade_date"] <= pd.Timestamp(end)]
    mem = mem.drop_duplicates(["trade_date", "symbol"], keep="last").reset_index(drop=True)

    dates = mem["trade_date"]
    l1c = mem["industry_sw_l1"]
    l3c = mem["industry_sw_code"]
    out = pd.DataFrame({"trade_date": dates.to_numpy(), "symbol": mem["symbol"].astype(str).to_numpy()})
    ret_eq = _lookup(tables["l1_eq"], dates, l1c)
    ret_amt = _lookup(tables["l1_amt"], dates, l1c)
    out["ind_l1_ret_eq"] = ret_eq
    out["ind_l1_ret_amt"] = ret_amt
    out["ind_l1_lead_spread"] = (ret_amt - ret_eq).astype(np.float32)
    out["ind_l1_amt_share"] = _lookup(tables["l1_share"], dates, l1c)
    out["ind_l1_breadth"] = _lookup(tables["l1_breadth"], dates, l1c)
    out["ind_l3_ret_eq"] = _lookup(tables["l3_eq"], dates, l3c)
    out["ind_l3_ret_amt"] = _lookup(tables["l3_amt"], dates, l3c)

    # 编码对齐断言：分母必须与外部源的日历对齐，不能拿全部骨架行做分母。
    # industry_members 骨架含**休市日**（春节/国庆整段，实测 2020-01-24~01-31、
    # 2024-02-09~02-16 等），外部行业指数只在真实交易日有行；拿全部骨架行当分母，
    # 会把「休市日没有行情」算成「编码对齐失败」，整列被丢弃（2026-12-19 实测：
    # 2020 上半年 9 个分片因此缺列，最终 panel 新列非空率从 0.998 掉到 0.916）。
    src_days = tables["src_days"]
    covered = dates.isin(src_days) & l1c.notna()
    if covered.any():
        rate = float(np.isfinite(out.loc[covered, "ind_l1_ret_eq"]).mean())
        if rate < 0.90:
            raise ValueError(
                f"industry_index 编码对齐失败：外部源交易日 ind_l1_ret_eq 非空率 {rate:.2%} < 90%"
                f"（start={start} end={end}；请检查 industry_code 与 industry_sw_l1 对齐）"
            )
        l3_rate = float(np.isfinite(out.loc[covered, "ind_l3_ret_eq"]).mean())
        logger.info(
            "industry_index 覆盖考核：源交易日骨架行 %d 条，L1 非空率 %.2f%%，L3 非空率 %.2f%%"
            "（骨架另有 %d 条休市日/源外日期行不计入分母）",
            int(covered.sum()), rate * 100.0, l3_rate * 100.0,
            int((~dates.isin(src_days)).sum()),
        )
    elif len(out):
        logger.warning(
            "industry_index: 窗口 %s~%s 完全早于外部行业指数覆盖起点 %s，输出列全 NaN",
            start, end, tables["min_date"],
        )
    logger.info("industry_index adapter: %d rows × %d cols (start=%s end=%s)", *out.shape, start, end)
    return out
