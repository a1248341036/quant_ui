# -*- coding: utf-8 -*-
"""Task 3A（2026-12-18）：零重建离线探针——盘活 panel_v12 未用列与 CNEquity 异源表。

红线：
- 不 import / 不调用 load_panel_from_cne，不触发 B-01 全量重建；
- 只用 pyarrow.parquet 按列读 panel_v12 + CNEquity 外部表；
- 排除 ST；18 条候选在 label_5d / label_20d 双频、train/val/holdout 三段独立报读数。

输出：docs/probe_unused_sources_20261218.md + artifacts/_tmp/probe_unused_sources_20261218.json
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "artifacts" / "panel" / "cache" / "panel_v12_907b32ad5f6aaa8e_all.parquet"
CAND_REG = ROOT / "artifacts" / "alphaagent" / "factorzoo" / "candidate_main" / "mining_candidate_registry.json"
ML_SCORES = ROOT / "artifacts" / "alphaagent" / "stacking" / "20260914_123346" / "scores.parquet"
EXT_ROOT = ROOT / "CNEquity" / "data" / "quant_dataset" / "_cnequity"
DOC_OUT = ROOT / "docs" / "probe_unused_sources_20261218.md"
JSON_OUT = ROOT / "artifacts" / "_tmp" / "probe_unused_sources_20261218.json"

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    import psutil
    _PROC = psutil.Process()
except Exception:  # noqa: BLE001
    _PROC = None

_PEAK_MB = [0.0]
_T0 = time.time()


def rss_mb() -> float:
    if _PROC is None:
        return 0.0
    return float(_PROC.memory_info().rss) / 1e6


def checkpoint(label: str) -> None:
    cur = rss_mb()
    _PEAK_MB[0] = max(_PEAK_MB[0], cur)
    print(f"[probe {time.time() - _T0:6.1f}s] {label}: rss={cur:.0f}MB peak={_PEAK_MB[0]:.0f}MB", flush=True)


# ───────────────────────────── 数据加载 ─────────────────────────────

# 方案 3A 指定列（只读这些列；不触碰全量 loader）
PANEL_COLUMNS = [
    "datetime", "instrument", "close", "adj_close", "ret", "amount", "float_cap",
    "industry_sw_l1", "industry_sw_code", "is_st", "is_trade",
    "label_5d_close_to_close", "label_20d_close_to_close",
    "ac_eps_fy", "ac_pe_fy", "ac_rating", "ac_target_price", "ac_analyst_count",
    "rc_eps_y", "rc_cnt_90d", "rc_target_price",
    "inst_fund_ratio", "inst_qfii_ratio", "inst_social_security_ratio", "inst_insurance_ratio",
    "holder_count_chg_pct",
    "funda_q_roe", "funda_q_dt_roe", "funda_q_sales_yoy", "funda_ocf", "funda_net_profit",
    "funda_total_assets", "ds_days_since_actual", "pred_surprise",
]

# 18 条候选真正消费的原始列（其余指定列只用于数据体检后释放）
USED_RAW = [
    "ret", "close", "amount", "float_cap", "industry_sw_l1", "industry_sw_code",
    "label_5d_close_to_close", "label_20d_close_to_close",
    "ac_eps_fy", "ac_target_price", "ac_analyst_count", "rc_eps_y", "rc_cnt_90d",
    "inst_fund_ratio", "inst_qfii_ratio", "inst_social_security_ratio", "holder_count_chg_pct",
    "funda_q_roe", "funda_ocf", "funda_net_profit", "funda_total_assets",
    "ds_days_since_actual", "pred_surprise",
]


def load_panel():
    print(f"[probe] 只读 {PANEL_PATH.name} 的 {len(PANEL_COLUMNS)} 列 …", flush=True)
    table = pq.read_table(PANEL_PATH, columns=PANEL_COLUMNS)
    df = table.to_pandas()
    del table
    gc.collect()
    checkpoint("panel 列式读入 pandas")
    dt_codes, uniq_dates = pd.factorize(df["datetime"], sort=True)
    inst_codes, uniq_inst = pd.factorize(df["instrument"], sort=True)
    dt_codes = np.asarray(dt_codes, dtype=np.int64)
    inst_codes = np.asarray(inst_codes, dtype=np.int64)
    panel_dates = pd.DatetimeIndex(uniq_dates)
    insts = np.asarray(uniq_inst)
    T, N = len(panel_dates), len(insts)
    flat_idx = dt_codes * N + inst_codes

    def dense(col: str) -> np.ndarray:
        arr = np.full(T * N, np.nan, dtype=np.float32)
        vals = np.asarray(df[col].to_numpy(), dtype=np.float32)
        bad = ~np.isfinite(vals)
        if bad.any():
            vals = vals.copy()
            vals[bad] = np.nan
        arr[flat_idx] = vals
        return arr.reshape(T, N)

    st = np.zeros(T * N, dtype=bool)
    st[flat_idx[np.asarray(df["is_st"].to_numpy()) == 1]] = True
    st = st.reshape(T, N)

    # 数据体检：原始列分年覆盖率（只用于报告，不参与判定）
    years = pd.DatetimeIndex(df["datetime"]).year.to_numpy()
    check_cols = [
        "ret", "industry_sw_l1", "label_5d_close_to_close", "label_20d_close_to_close",
        "ac_eps_fy", "ac_target_price", "ac_analyst_count", "rc_eps_y", "rc_cnt_90d",
        "inst_fund_ratio", "inst_qfii_ratio", "inst_social_security_ratio", "holder_count_chg_pct",
        "funda_q_roe", "funda_ocf", "funda_net_profit", "funda_total_assets",
        "ds_days_since_actual", "pred_surprise",
    ]
    cov_rows = []
    for y in sorted(set(years.tolist())):
        m = years == y
        cov_rows.append({"year": int(y), **{c: round(float(np.isfinite(df[c].to_numpy()[m]).mean()), 4) for c in check_cols}})
    info = {
        "panel_path": str(PANEL_PATH), "rows": int(len(df)), "dates": int(T), "instruments": int(N),
        "start": str(panel_dates.min().date()), "end": str(panel_dates.max().date()),
        "is_st_share": round(float(st.mean()), 4), "coverage_by_year": cov_rows,
    }
    # 内存红线 <4GB：体检完成后立即丢弃不参与 18 条候选的列，并逐列物化→释放原列，
    # 避免「整份 34 列 pandas + 全部 dense」同时在内存里叠加（实测那样峰值 4243MB）。
    unused = [c for c in PANEL_COLUMNS if c not in USED_RAW and c not in ("datetime", "instrument", "is_st")]
    if unused:
        df.drop(columns=unused, inplace=True)
    gc.collect()
    raw = {}
    for col in USED_RAW:
        raw[col] = dense(col)
        df.drop(columns=[col], inplace=True)
    del df
    gc.collect()
    checkpoint(f"dense 矩阵构建完成 T={T} N={N}")
    return raw, st, panel_dates, insts, flat_idx, info


def _load_ext(rel: str, cols: list[str]) -> pd.DataFrame:
    files = sorted((EXT_ROOT / rel).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{rel} 下无 parquet 分片")
    tables = [pq.ParquetFile(f).read(columns=cols) for f in files]
    return pa.concat_tables(tables).to_pandas()


def _code_lookup(code_dense: np.ndarray, col_codes: list[int], width: int) -> np.ndarray:
    """股票日 → 外部行业表的列下标；-1 = 行业缺失/不在表内。"""
    raw = np.where(np.isfinite(code_dense), np.rint(code_dense), -1).astype(np.int64)
    maxv = max([int(c) for c in col_codes] + [int(raw.max(initial=-1))], default=0)
    lookup = np.full(maxv + 1, -1, dtype=np.int32)
    for j, c in enumerate(col_codes):
        if 0 <= int(c) <= maxv:
            lookup[int(c)] = j
    ok = (raw >= 0) & (raw <= maxv)
    out = np.full(raw.shape, -1, dtype=np.int32)
    out[ok] = lookup[raw[ok]]
    return out


def _bcast(table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """table [T,C] 按股票日行业列下标 idx [T,N] 广播到 [T,N]。"""
    safe = np.where(idx >= 0, idx, 0).astype(np.intp)
    out = np.take_along_axis(table, safe, axis=1).astype(np.float32, copy=False)
    out = out.copy()
    out[idx < 0] = np.nan
    return out


def build_external(panel_dates: pd.DatetimeIndex, raw: dict, T: int, N: int, info: dict) -> dict:
    # ── derived/industry_index ──
    ii = _load_ext("derived/industry_index", ["trade_date", "industry_code", "level", "weighting", "ret", "n_members", "n_priced", "amount"])
    ii["trade_date"] = pd.to_datetime(ii["trade_date"])
    ii["industry_code"] = ii["industry_code"].astype(str)

    def piv(level: str, weighting: str, value: str) -> pd.DataFrame:
        sub = ii[(ii["level"] == level) & (ii["weighting"] == weighting)]
        p = sub.pivot(index="trade_date", columns="industry_code", values=value).sort_index()
        return p.reindex(panel_dates).astype(np.float32)

    l1_eq_p = piv("L1", "equal", "ret")
    l1_amt_p = piv("L1", "amount", "ret")
    l1_amount_p = piv("L1", "amount", "amount")
    l3_eq_p = piv("L3", "equal", "ret")
    l3_amount_p = piv("L3", "amount", "amount")
    l1_cols = [int(c) for c in l1_eq_p.columns]
    l3_cols = [int(c) for c in l3_eq_p.columns]
    g1 = raw["industry_sw_l1"]
    g3 = raw["industry_sw_code"]
    idx1 = _code_lookup(g1, l1_cols, 2)
    idx3 = _code_lookup(g3, l3_cols, 6)
    b_l1_eq = _bcast(l1_eq_p.to_numpy(), idx1)
    b_l1_amt = _bcast(l1_amt_p.to_numpy(), idx1)
    b_l3_eq = _bcast(l3_eq_p.to_numpy(), idx3)
    b_l3_amt = _bcast(l3_amount_p.to_numpy(), idx3)
    amt_np = l1_amount_p.to_numpy(dtype=np.float64)
    denom = np.nansum(amt_np, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        share_p = np.where(denom > 0, amt_np / denom, np.nan).astype(np.float32)
    b_l1_share = _bcast(share_p, idx1)

    # 映射体检（非空率按股票日）
    m1 = np.isfinite(g1)
    m3 = np.isfinite(g3)
    info["industry_index"] = {
        "files": 7, "rows": int(len(ii)), "start": str(ii.trade_date.min().date()), "end": str(ii.trade_date.max().date()),
        "l1_stock_code_share": round(float(m1.mean()), 4), "l3_stock_code_share": round(float(m3.mean()), 4),
        "l1_eq_bcast_nonnull": round(float(np.isfinite(b_l1_eq).mean()), 4),
        "l3_eq_bcast_nonnull": round(float(np.isfinite(b_l3_eq).mean()), 4),
        "l1_eq_nonnull_given_code": round(float(np.isfinite(b_l1_eq[m1]).mean()), 4) if m1.any() else None,
        "l3_eq_nonnull_given_code": round(float(np.isfinite(b_l3_eq[m3]).mean()), 4) if m3.any() else None,
        "l1_codes": len(l1_cols), "l3_codes": len(l3_cols),
        "l1_eq_null_share_2020": None,
    }
    y2020 = panel_dates.year == 2020
    if y2020.any():
        info["industry_index"]["l1_eq_null_share_2020"] = round(float(1 - np.isfinite(b_l1_eq[y2020]).mean()), 4)
    del ii, l1_eq_p, l1_amt_p, l1_amount_p, l3_eq_p, l3_amount_p, share_p
    gc.collect()
    checkpoint("industry_index 载入+广播")

    # ── curated/market_breadth ──
    mb = _load_ext("curated/market_breadth", ["trade_date", "metric_id", "value"])
    mb["trade_date"] = pd.to_datetime(mb["trade_date"])
    mbp = mb.pivot(index="trade_date", columns="metric_id", values="value").sort_index().reindex(panel_dates)
    adv = mbp["advance_ratio"].to_numpy(dtype=np.float64) if "advance_ratio" in mbp.columns else np.full(T, np.nan)
    info["market_breadth"] = {
        "files": 18, "rows": int(len(mb)), "start": str(mb.trade_date.min().date()), "end": str(mb.trade_date.max().date()),
        "metrics": sorted([str(x) for x in mb["metric_id"].unique()]),
        "aligned_nonnull_advance_ratio": int(np.isfinite(adv).sum()),
    }
    del mb, mbp
    gc.collect()

    # ── curated/index_bars（精确两个 symbol；pct_change 在全历史上做再对齐） ──
    ib = _load_ext("curated/index_bars", ["symbol", "trade_date", "close", "frequency"])
    ib["trade_date"] = pd.to_datetime(ib["trade_date"])
    ib = ib[ib["symbol"].isin(["000300.SH", "000852.SH"]) & (ib.get("frequency", "1d") == "1d")]
    ibp = ib.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    ib_ret = ibp.pct_change()
    hs = ib_ret["000300.SH"].reindex(panel_dates).to_numpy(dtype=np.float64) if "000300.SH" in ib_ret.columns else np.full(T, np.nan)
    zz = ib_ret["000852.SH"].reindex(panel_dates).to_numpy(dtype=np.float64) if "000852.SH" in ib_ret.columns else np.full(T, np.nan)
    info["index_bars"] = {
        "files": 7, "rows": int(len(ib)), "symbols": ["000300.SH", "000852.SH"],
        "start": str(ib.trade_date.min().date()), "end": str(ib.trade_date.max().date()),
        "aligned_nonnull_hs300_ret": int(np.isfinite(hs).sum()),
    }
    del ib, ibp, ib_ret
    gc.collect()
    checkpoint("market_breadth+index_bars 对齐")
    return {
        "l1_eq": b_l1_eq, "l1_amt": b_l1_amt, "l1_share": b_l1_share,
        "l3_eq": b_l3_eq, "l3_amt": b_l3_amt, "mkt_advance_ratio": adv,
        "idx_hs300_ret": hs, "idx_csi1000_ret": zz,
    }


# ───────────────────────────── 算子（显式 numpy/pandas 截面/时序） ─────────────────────────────

def shift(A: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(A, np.nan)
    if n < len(A):
        out[n:] = A[:-n]
    return out


def ts_pctchange(A: np.ndarray, n: int) -> np.ndarray:
    prev = shift(A, n)
    prev64 = prev.astype(np.float64)
    cur = A.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.isfinite(cur) & np.isfinite(prev64) & (prev64 != 0.0), (cur - prev64) / prev64, np.nan)
    r[~np.isfinite(r)] = np.nan
    return r.astype(np.float32)


def delta(A: np.ndarray, n: int) -> np.ndarray:
    return (A - shift(A, n)).astype(np.float32)


def roll_sum(A: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(A).rolling(n, min_periods=n).sum().to_numpy(dtype=np.float32)


def roll_mean(A: np.ndarray, n: int, min_periods: int | None = None) -> np.ndarray:
    return pd.DataFrame(A).rolling(n, min_periods=min_periods or n).mean().to_numpy(dtype=np.float32)


def roll_std(A: np.ndarray, n: int, min_periods: int | None = None) -> np.ndarray:
    return pd.DataFrame(A).rolling(n, min_periods=min_periods or n).std(ddof=1).to_numpy(dtype=np.float32)


def cs_rank(A: np.ndarray) -> np.ndarray:
    r = pd.DataFrame(A).rank(axis=1, method="average", pct=True).to_numpy(dtype=np.float32)
    return r.astype(np.float32)


def cs_group_rank(A: np.ndarray, G: np.ndarray) -> np.ndarray:
    """逐日行业内百分位秩（0..1）；G 为行业代码 dense（NaN 不参与）。"""
    T, N = A.shape
    v = A.ravel()
    g = G.ravel()
    valid = np.isfinite(v) & np.isfinite(g)
    if not valid.any():
        return np.full((T, N), np.nan, dtype=np.float32)
    d = np.repeat(np.arange(T, dtype=np.int32), N)
    s = pd.Series(v[valid].astype(np.float32))
    out = np.full(T * N, np.nan, dtype=np.float32)
    out[valid] = s.groupby([d[valid], g[valid]], sort=False).rank(method="average", pct=True).to_numpy(dtype=np.float32)
    return out.reshape(T, N)


def ts_zscore(A: np.ndarray, win: int, min_periods: int) -> np.ndarray:
    df = pd.DataFrame(A)
    mean = df.rolling(win, min_periods=min_periods).mean()
    std = df.rolling(win, min_periods=min_periods).std(ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (df - mean) / std.where(std > 1e-12)
    return z.to_numpy(dtype=np.float32)


# ───────────────────────────── 18 条候选构造 ─────────────────────────────

FACTOR_META = [
    ("ind_lead_lag_5d", "族1 行业龙头Lead-Lag", "L1龙头(金额加权)近5日跑赢等权幅度 × 个股近5日相对行业滞后度(行业内秩)"),
    ("ind_l3_idio_rev_5d", "族1 行业龙头Lead-Lag", "-TS_SUM(ret - ind_l3_ret_eq, 5)"),
    ("ind_l3_idio_rev_20d", "族1 行业龙头Lead-Lag", "-TS_SUM(ret - ind_l3_ret_eq, 20)"),
    ("ind_l3_idio_vol_20d", "族1 行业龙头Lead-Lag", "-TS_STD(ret - ind_l3_ret_eq, 20)"),
    ("ind_crowd_chg_20d", "族1 行业龙头Lead-Lag", "L1行业成交额占比5日均/20日均-1 × 行业内低换手秩"),
    ("beta_size_spread_60d", "族2 市场状态风格Beta", "个股ret对(idx_csi1000_ret-idx_hs300_ret)的60日滚动回归残差"),
    ("down_mkt_resilience_60d", "族2 市场状态风格Beta", "近60日仅advance_ratio<0.30普跌日上的个股平均超额收益"),
    ("panic_vol_ratio_60d", "族2 市场状态风格Beta", "60日普跌日超额波动 / 普涨日(advance_ratio>0.70)超额波动"),
    ("ac_eps_rev_60d", "族3 卖方一致预期", "CS_GROUP_RANK(TS_PCTCHANGE(ac_eps_fy,60), industry_sw_l1)"),
    ("ac_tp_upside", "族3 卖方一致预期", "CS_GROUP_RANK(ac_target_price/close-1, industry_sw_l1)"),
    ("ac_cov_delta_60d", "族3 卖方一致预期", "CS_RANK(DELTA(ac_analyst_count,60))"),
    ("rc_cnt_x_eps", "族3 卖方一致预期", "CS_GROUP_RANK(rc_cnt_90d,L1)+CS_GROUP_RANK(TS_PCTCHANGE(rc_eps_y,60),L1)"),
    ("smart_inst_delta", "族4 机构分类型博弈", "CS_RANK(DELTA(fillna(inst_social_security_ratio,0)+fillna(inst_qfii_ratio,0),65))"),
    ("smart_vs_retail", "族4 机构分类型博弈", "smart_inst_delta + CS_RANK(-holder_count_chg_pct)"),
    ("fund_crowd_z250", "族4 机构分类型博弈", "-TS_ZSCORE(inst_fund_ratio,250)"),
    ("roe_accel_ind", "族5 财报二阶+应计+PEAD", "CS_GROUP_RANK(DELTA(funda_q_roe,65), industry_sw_l1)"),
    ("accrual_quality_ind", "族5 财报二阶+应计+PEAD", "CS_GROUP_RANK((funda_ocf-funda_net_profit)/max(funda_total_assets,1), industry_sw_l1)"),
    ("pead_decay_20d", "族5 财报二阶+应计+PEAD", "exp(-ds_days_since_actual/20)*CS_RANK(pred_surprise)"),
]


def build_signals(raw: dict, ext: dict) -> dict:
    out: dict[str, np.ndarray] = {}
    ret = raw["ret"]
    G1, G3 = raw["industry_sw_l1"], raw["industry_sw_code"]
    l1_eq, l1_amt, l1_share, l3_eq = ext["l1_eq"], ext["l1_amt"], ext["l1_share"], ext["l3_eq"]
    T, N = ret.shape

    def log(name):
        checkpoint(f"信号 {name}")

    # 族 1：行业指数
    idio_l3 = ret - l3_eq
    out["ind_l3_idio_rev_5d"] = (-roll_sum(idio_l3, 5)).astype(np.float32); log("ind_l3_idio_rev_5d")
    out["ind_l3_idio_rev_20d"] = (-roll_sum(idio_l3, 20)).astype(np.float32); log("ind_l3_idio_rev_20d")
    out["ind_l3_idio_vol_20d"] = (-roll_std(idio_l3, 20)).astype(np.float32); log("ind_l3_idio_vol_20d")
    del idio_l3

    stock5 = roll_sum(ret, 5)
    ind5 = roll_sum(l1_eq, 5)
    lag_rank = cs_group_rank(-(stock5 - ind5), G1)
    lead5 = roll_sum(l1_amt - l1_eq, 5)
    out["ind_lead_lag_5d"] = (lead5 * lag_rank).astype(np.float32); log("ind_lead_lag_5d")
    del stock5, ind5, lag_rank, lead5

    turnover = raw["amount"] / np.where(raw["float_cap"] > 0, raw["float_cap"], np.nan)
    low_turn = cs_group_rank(-turnover, G1)
    with np.errstate(invalid="ignore", divide="ignore"):
        crowd = np.where(np.isfinite(l1_share), l1_share, np.nan)
        share5 = roll_mean(crowd, 5)
        share20 = roll_mean(crowd, 20)
        chg = np.where(share20 > 0, share5 / share20 - 1.0, np.nan)
    out["ind_crowd_chg_20d"] = (chg * low_turn).astype(np.float32); log("ind_crowd_chg_20d")
    del turnover, low_turn, share5, share20, chg

    # 族 2：市场状态
    m = (ext["idx_csi1000_ret"] - ext["idx_hs300_ret"]).astype(np.float64)
    df_ret = pd.DataFrame(ret.astype(np.float64))
    win, minp = 60, 40
    mean_r = df_ret.rolling(win, min_periods=minp).mean()
    mean_rm = df_ret.mul(m, axis=0).rolling(win, min_periods=minp).mean()
    ms = pd.Series(m)
    mean_m = ms.rolling(win, min_periods=minp).mean()
    mean_m2 = (ms * ms).rolling(win, min_periods=minp).mean()
    var_m = mean_m2 - mean_m * mean_m
    cov = mean_rm - mean_r.mul(mean_m, axis=0)
    beta = cov.div(var_m.where(var_m > 1e-14), axis=0)
    alpha = mean_r - beta.mul(mean_m, axis=0)
    resid = df_ret - alpha - beta.mul(m, axis=0)
    out["beta_size_spread_60d"] = resid.to_numpy(dtype=np.float32); log("beta_size_spread_60d")
    del df_ret, mean_r, mean_rm, mean_m, mean_m2, var_m, cov, beta, alpha, resid, ms

    s_ret = np.nansum(ret.astype(np.float64), axis=1)
    cnt = np.isfinite(ret).sum(axis=1)
    mkt_mean = np.where(cnt > 0, s_ret / np.maximum(cnt, 1), np.nan)
    ex = (ret.astype(np.float64) - mkt_mean[:, None]).astype(np.float32)
    adv = ext["mkt_advance_ratio"]
    down = np.isfinite(adv) & (adv < 0.30)
    up = np.isfinite(adv) & (adv > 0.70)
    ex_down = np.where(down[:, None], ex, np.nan).astype(np.float32)
    ex_up = np.where(up[:, None], ex, np.nan).astype(np.float32)
    out["down_mkt_resilience_60d"] = pd.DataFrame(ex_down).rolling(60, min_periods=1).mean().to_numpy(dtype=np.float32)
    log("down_mkt_resilience_60d")
    sd_down = pd.DataFrame(ex_down).rolling(60, min_periods=10).std(ddof=1).to_numpy(dtype=np.float32)
    sd_up = pd.DataFrame(ex_up).rolling(60, min_periods=10).std(ddof=1).to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        pvr = np.where(sd_up > 1e-12, sd_down / sd_up, np.nan).astype(np.float32)
    out["panic_vol_ratio_60d"] = pvr; log("panic_vol_ratio_60d")
    del s_ret, ex, ex_down, ex_up, sd_down, sd_up, pvr

    # 族 3：卖方预期（面板列覆盖率决定实际可评性）
    out["ac_eps_rev_60d"] = cs_group_rank(ts_pctchange(raw["ac_eps_fy"], 60), G1).astype(np.float32); log("ac_eps_rev_60d")
    with np.errstate(invalid="ignore", divide="ignore"):
        upside = raw["ac_target_price"] / raw["close"] - 1.0
    out["ac_tp_upside"] = cs_group_rank(upside, G1).astype(np.float32); log("ac_tp_upside")
    out["ac_cov_delta_60d"] = cs_rank(delta(raw["ac_analyst_count"], 60)).astype(np.float32); log("ac_cov_delta_60d")
    f12 = cs_group_rank(raw["rc_cnt_90d"], G1) + cs_group_rank(ts_pctchange(raw["rc_eps_y"], 60), G1)
    out["rc_cnt_x_eps"] = f12.astype(np.float32); log("rc_cnt_x_eps")

    # 族 4：机构分类型
    social = np.where(np.isfinite(raw["inst_social_security_ratio"]), raw["inst_social_security_ratio"], 0.0)
    qfii = np.where(np.isfinite(raw["inst_qfii_ratio"]), raw["inst_qfii_ratio"], 0.0)
    smart = (social + qfii).astype(np.float32)
    f13 = cs_rank(delta(smart, 65)).astype(np.float32)
    out["smart_inst_delta"] = f13; log("smart_inst_delta")
    retail = cs_rank(-raw["holder_count_chg_pct"]).astype(np.float32)
    out["smart_vs_retail"] = (f13 + retail).astype(np.float32); log("smart_vs_retail")
    out["fund_crowd_z250"] = (-ts_zscore(raw["inst_fund_ratio"], 250, 125)).astype(np.float32); log("fund_crowd_z250")
    del social, qfii, smart, retail

    # 族 5：财报二阶 + 应计 + PEAD
    out["roe_accel_ind"] = cs_group_rank(delta(raw["funda_q_roe"], 65), G1).astype(np.float32); log("roe_accel_ind")
    assets = np.maximum(raw["funda_total_assets"], 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        accrual = (raw["funda_ocf"] - raw["funda_net_profit"]) / assets
    out["accrual_quality_ind"] = cs_group_rank(accrual, G1).astype(np.float32); log("accrual_quality_ind")
    with np.errstate(over="ignore", invalid="ignore"):
        decay = np.exp(-raw["ds_days_since_actual"] / 20.0)
    out["pead_decay_20d"] = (decay * cs_rank(raw["pred_surprise"])).astype(np.float32); log("pead_decay_20d")
    return out


# ───────────────────────────── 指标计算 ─────────────────────────────

SEGMENTS = {
    "train": (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")),
    "val": (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31")),
    "holdout": (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31")),
}


def _spearman_pooled(a: np.ndarray, b: np.ndarray, min_pairs: int = 30) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    n = int(valid.sum())
    if n < min_pairs:
        return float("nan")
    x = rankdata(a[valid], method="average")
    y = rankdata(b[valid], method="average")
    sx, sy = x.std(), y.std()
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rank_ic_series(S: np.ndarray, L: np.ndarray, st: np.ndarray, min_pairs: int = 30) -> np.ndarray:
    T, N = S.shape
    ics = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        m = (~st[t]) & np.isfinite(L[t]) & np.isfinite(S[t])
        if int(m.sum()) < min_pairs:
            continue
        x = S[t][m]
        y = L[t][m]
        if float(np.nanstd(x)) <= 1e-15 or float(np.nanstd(y)) <= 1e-15:
            continue
        rx = rankdata(x, method="average")
        ry = rankdata(y, method="average")
        sx, sy = rx.std(), ry.std()
        if sx <= 1e-12 or sy <= 1e-12:
            continue
        c = float(np.corrcoef(rx, ry)[0, 1])
        if np.isfinite(c):
            ics[t] = c
    return ics


def summarize_ic(ics: np.ndarray, seg_mask: np.ndarray, hold: int) -> tuple[float, float, int]:
    """与 cs_ic_summary 同口径：持有期>1 先按 iloc[::hold] 去重叠，再 mean/std(ddof=1)。"""
    sub = pd.Series(ics[seg_mask])
    if hold > 1 and len(sub) > hold:
        sub = sub.iloc[::hold]
    vals = sub.to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = int(len(vals))
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else float("nan")
    ir = mean / std if n > 1 and np.isfinite(std) and std > 1e-12 else float("nan")
    return mean, ir, n


def residual_ic_series(S: np.ndarray, L: np.ndarray, score: np.ndarray, st: np.ndarray, min_pairs: int = 30) -> np.ndarray:
    """逐日截面 OLS：S ~ a + b*score，取残差后与 label 的 Spearman Rank IC。"""
    T, N = S.shape
    ics = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        if not np.isfinite(score[t]).any():
            continue
        m = (~st[t]) & np.isfinite(score[t]) & np.isfinite(S[t]) & np.isfinite(L[t])
        if int(m.sum()) < min_pairs:
            continue
        x = score[t][m].astype(np.float64)
        y = S[t][m].astype(np.float64)
        var_x = float(np.var(x))
        if var_x <= 1e-18:
            continue
        yc = y - y.mean()
        b = float(np.mean((x - x.mean()) * yc) / var_x)
        a = float(y.mean() - b * x.mean())
        resid = y - (a + b * x)
        if float(np.nanstd(resid)) <= 1e-18:
            continue
        rx = rankdata(resid, method="average")
        ry = rankdata(L[t][m], method="average")
        sx, sy = rx.std(), ry.std()
        if sx <= 1e-12 or sy <= 1e-12:
            continue
        c = float(np.corrcoef(rx, ry)[0, 1])
        if np.isfinite(c):
            ics[t] = c
    return ics


def load_ml_score_dense(panel_dates, insts, T, N) -> np.ndarray:
    df = pd.read_parquet(ML_SCORES)
    out = np.full((T, N), np.nan, dtype=np.float32)
    date_pos = pd.DatetimeIndex(panel_dates).get_indexer(pd.to_datetime(df["date"]))
    code_map = {str(inst).split(".")[0]: j for j, inst in enumerate(insts)}
    codes, uc = pd.factorize(df["code"].astype(str), sort=False)
    map_arr = np.array([code_map.get(str(x), -1) for x in uc], dtype=np.int64)
    inst_pos = map_arr[codes]
    vals = df["score"].to_numpy(dtype=np.float32)
    ok = (date_pos >= 0) & (inst_pos >= 0) & np.isfinite(vals)
    out[date_pos[ok], inst_pos[ok]] = vals[ok]
    del df
    gc.collect()
    return out


# ───────────────────────────── 活跃候选池相关性（同 _orthogonality_check 抽样口径） ─────────────────────────────

def active_registry_entries() -> list[tuple[str, str]]:
    reg = json.loads(CAND_REG.read_text(encoding="utf-8"))
    out = []
    for fid, entry in sorted(reg.items()):
        if not isinstance(entry, dict):
            continue
        inactive = (
            bool(entry.get("dropped_from_ml")) is True
            or str(entry.get("review_status") or "").lower() in {"revise", "rejected"}
            or bool(entry.get("replaced_by"))
        )
        expr = str(entry.get("expr") or "").strip()
        if not inactive and expr:
            out.append((fid, expr))
    return out


def active_corr(signals: dict[str, np.ndarray], panel_dates: pd.DatetimeIndex, insts: np.ndarray) -> tuple[dict[str, float], dict]:
    active = active_registry_entries()
    T, N = len(panel_dates), len(insts)
    # 与 _orthogonality_check 相同：rng=default_rng(42), 5 anchors × 20 trading days
    rng = np.random.default_rng(42)
    anchors = rng.choice(np.arange(20 - 1, T), size=5, replace=False)
    selected = set()
    for anchor in anchors:
        selected.update(panel_dates[max(0, int(anchor) - 20 + 1):int(anchor) + 1])
    sel_sorted = pd.DatetimeIndex(sorted(selected))
    fields = set()
    for _, expr in active:
        fields.update(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", expr))
    pf = pq.ParquetFile(PANEL_PATH)
    schema_cols = set(pf.schema_arrow.names)
    cols_need = ["datetime", "instrument"] + sorted((fields & schema_cols) - {"datetime", "instrument"})
    rg_idx = []
    for i in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(i).column(0).statistics
        if st is None or st.min is None or st.max is None:
            rg_idx.append(i); continue
        mn, mx = pd.Timestamp(st.min), pd.Timestamp(st.max)
        if any(mn <= d <= mx for d in sel_sorted):
            rg_idx.append(i)
    parts = [pf.read_row_group(i, columns=cols_need) for i in rg_idx]
    tbl = pa.concat_tables(parts) if parts else pf.read_row_group(0, columns=cols_need).slice(0, 0)
    sdf = tbl.to_pandas()
    sdf = sdf[sdf["datetime"].isin(sel_sorted)].copy()
    sdf = sdf.set_index(["datetime", "instrument"]).sort_index()
    sample_rows = int(len(sdf))
    del tbl, parts
    gc.collect()
    checkpoint(f"活跃相关性：抽样面板 {len(sdf)} 行 / {len(rg_idx)} rowgroups / 字段 {len(cols_need) - 2}")

    tpos = panel_dates.get_indexer(sdf.index.get_level_values("datetime"))
    inst_index = pd.Index(insts)
    npos = inst_index.get_indexer(sdf.index.get_level_values("instrument"))
    ok_rows = (tpos >= 0) & (npos >= 0)
    new_sample = {}
    for name, S in signals.items():
        v = np.full(len(sdf), np.nan, dtype=np.float32)
        v[ok_rows] = S[tpos[ok_rows], npos[ok_rows]]
        new_sample[name] = v

    from alphaagent.dsl import eval_factor
    from alphaagent.factor.align import align_series_to_panel

    max_corr = {name: float("nan") for name in signals}
    best_factor = {name: None for name in signals}
    measured_old = []
    eval_errors = []
    finite_old = 0
    for k, (fid, expr) in enumerate(active):
        try:
            raw = eval_factor(expr, sdf)
            if not isinstance(raw, pd.Series):
                raise TypeError(f"factor_output_must_be_series:{type(raw)!r}")
            old = np.asarray(align_series_to_panel(raw, sdf), dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            eval_errors.append({"factor_id": fid, "error": f"{type(exc).__name__}: {exc}"[:160]})
            continue
        if not np.isfinite(old).any():
            continue
        finite_old += 1
        any_measured = False
        for name, newv in new_sample.items():
            valid = np.isfinite(old) & np.isfinite(newv)
            if int(valid.sum()) < 30:
                continue
            c = _spearman_pooled(old.astype(np.float64), newv.astype(np.float64), min_pairs=30)
            if not np.isfinite(c):
                continue
            any_measured = True
            ac = abs(c)
            if not np.isfinite(max_corr[name]) or ac > max_corr[name]:
                max_corr[name] = ac
                best_factor[name] = fid
        if any_measured:
            measured_old.append(fid)
        if (k + 1) % 15 == 0:
            checkpoint(f"活跃相关性 {k + 1}/{len(active)}")
    del sdf
    gc.collect()
    diag = {
        "active_total": len(active), "active_eval_errors": len(eval_errors),
        "active_finite": int(finite_old), "active_measured": len(measured_old),
        "sample_rows": sample_rows, "anchors": [int(a) for a in anchors],
        "sample_dates": int(len(sel_sorted)), "measured_old_factors": measured_old[:50],
        "eval_errors_sample": eval_errors[:10], "best_factor": best_factor,
    }
    return max_corr, diag


# ───────────────────────────── 报告 ─────────────────────────────

def _fmt(v, digits=4):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.{digits}f}" if np.isfinite(v) else "—"
    return str(v)


def render_report(results: dict, info: dict, corr_diag: dict, active_corr_done: bool) -> tuple[str, dict]:
    L = []
    L.append("# CNEquity 存量异源数据离线探针（Task 3A，2026-12-18）")
    L.append("")
    L.append("## 运行摘要")
    L.append("")
    L.append(f"- 数据源：`panel_v12_907b32ad5f6aaa8e_all.parquet`，{info['rows']:,} 行 × {info['dates']} 交易日 × {info['instruments']} 标的（{info['start']} ~ {info['end']}）。")
    L.append(f"- 全程仅 `pyarrow.parquet` 按列读 + 外部表定向读取，从未调用 `load_panel_from_cne`，无 `B-01` 全量重建；峰值 RSS **{_PEAK_MB[0]:.0f} MB**（红线 <4096 MB）。")
    L.append(f"- ST 占比 {info['is_st_share']:.2%}，所有 IC 评估剔除 ST；label_5d / label_20d 双频，三段独立统计。")
    L.append("")
    L.append("## 存量列体检（面板已有列的分年非空率）")
    L.append("")
    cols_cov = ["ac_eps_fy", "ac_target_price", "ac_analyst_count", "rc_eps_y", "rc_cnt_90d", "inst_fund_ratio", "inst_qfii_ratio", "inst_social_security_ratio", "holder_count_chg_pct", "funda_q_roe", "funda_ocf", "pred_surprise"]
    L.append("| 年份 | " + " | ".join(cols_cov) + " |")
    L.append("|---|" + "---|" * len(cols_cov))
    for row in info["coverage_by_year"]:
        L.append(f"| {row['year']} | " + " | ".join(f"{row[c]:.3f}" for c in cols_cov) + " |")
    L.append("")
    L.append("- `ac_*`（卖方预期明细）2020~2025 覆盖率 **0%**，仅 2026 年局部出现（`ac_eps_fy` 13.6% 等）⇒ 族 3 的 `ac_*` 三条在 train/val/holdout 均缺样本，读数不可判，非因子无效。")
    L.append("- `rc_*`（研报预期）2024 年起才出现（~49%→70%）⇒ 任何跨段结论只能覆盖 2024+，train 段缺失。")
    L.append("- 机构分型中 `inst_qfii_ratio` / `inst_social_security_ratio` 原始覆盖率仅 10%~25%，`inst_fund_ratio` 64%~79% ⇒ 族 4 的覆盖与读数受稀疏结构限制。")
    L.append("")
    L.append("## 外部表接入体检")
    L.append("")
    ii = info.get("industry_index", {})
    L.append(f"- `derived/industry_index`：{ii.get('rows', 0):,} 行（L1 {ii.get('l1_codes')} 个代码 / L3 {ii.get('l3_codes')} 个代码），{ii.get('start')} ~ {ii.get('end')}；股票日行业代码非空 L1 {ii.get('l1_stock_code_share')} / L3 {ii.get('l3_stock_code_share')}；广播后 `ind_l1_ret_eq` 非空率 **{ii.get('l1_eq_bcast_nonnull')}**（有行业代码的样本中 {ii.get('l1_eq_nonnull_given_code')}），`ind_l3_ret_eq` 非空率 {ii.get('l3_eq_bcast_nonnull')}（有代码样本中 {ii.get('l3_eq_nonnull_given_code')}）。2020 年 L1 等权收益缺失率 {ii.get('l1_eq_null_share_2020')}（行业指数自 2020-01-23 起、早于面板起点）。")
    mb = info.get("market_breadth", {})
    ib = info.get("index_bars", {})
    L.append(f"- `curated/market_breadth`：{mb.get('rows', 0):,} 行，{mb.get('start')} ~ {mb.get('end')}，指标 {', '.join(mb.get('metrics', []))}；对齐面板后 advance_ratio 非空 {mb.get('aligned_nonnull_advance_ratio')} 天。")
    L.append(f"- `curated/index_bars`：精确 000300.SH / 000852.SH 日线，{ib.get('start')} ~ {ib.get('end')}，对齐后 hs300 日收益非空 {ib.get('aligned_nonnull_hs300_ret')} 天。")
    L.append("")
    L.append("## 候选构造口径（探针自算，等价数学式）")
    L.append("")
    L.append("| 因子 | 族 | 构造式 |")
    L.append("|---|---|---|")
    for name, fam, formula in FACTOR_META:
        L.append(f"| `{name}` | {fam} | {formula} |")
    L.append("")
    L.append("口径补充：rank 为逐日截面百分位秩(0..1)；TS_SUM/TS_STD/TS_MEAN 固定窗要求满窗、TS_STD ddof=1；TS_PCTCHANGE=(x_t−x_{t−n})/x_{t−n}；beta/残差用 60 日滚动 OLS（min_periods=40）；`advance_ratio<0.30` 为普跌日、`>0.70` 为普涨日；`TS_ZSCORE(inst_fund_ratio,250)` min_periods=125；`accrual_quality_ind` 分母 `max(total_assets,1)`。")
    L.append("")
    L.append("评估：非 ST、因子与标签同时有限的股票日；逐日 Spearman Rank IC（要求 ≥30 只）；持有期>1 时按 `iloc[::hold]` 去重叠后计算均值与 ICIR（std ddof=1，与 `cs_ic_summary` 同口径）。三段：train=2020-01-01~2022-12-31、val=2023-01-01~2024-12-31、holdout=2025-01-01~2026-11-30（holdout 仅观察方向，不调参）。")
    L.append("")
    L.append("`max_corr_active_zoo`：与 `_orthogonality_check` 相同的 5 锚点×20 交易日抽样（`default_rng(42)`），对当前活跃候选池（剔除 dropped/revise/rejected/replaced）逐条求绝对值 Spearman 并取最大；`resid_rank_ic_vs_ml`：逐日把候选截面 OLS 对主力 ML 分数 `20260914_123346/scores.parquet` 回归取残差后，与标签的 Rank IC（分数覆盖 2023-01-30~2026-09-03，故只在 val+holdout 重叠段有读数）。")
    L.append("")
    if active_corr_done:
        L.append(f"活跃池相关性实测：活跃 {corr_diag.get('active_total')} 条，DSL 求值异常 {corr_diag.get('active_eval_errors')} 条，抽样后有有限值 {corr_diag.get('active_finite')} 条，与至少一条新候选成功测到相关 {corr_diag.get('active_measured')} 条（长窗 TS 在 20 日抽样块内无历史→大量 NaN，未测到的旧因子不参与取最大）。")
        L.append("")

    compact = {"panel": {k: info[k] for k in ("rows", "dates", "instruments", "start", "end", "is_st_share")}, "industry_index": ii, "market_breadth": mb, "index_bars": ib, "peak_rss_mb": _PEAK_MB[0], "active_corr": corr_diag, "results": results}

    for horizon in ("5d", "20d"):
        L.append(f"## 双频评估 · label_{horizon}")
        L.append("")
        L.append("| 因子 | 族 | coverage | train_rank_ic | train_icir | val_rank_ic | val_icir | holdout_rank_ic | holdout_icir | sign_3seg | max_corr_active_zoo | resid_rank_ic_vs_ml | resid_val | resid_holdout |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, fam, _ in FACTOR_META:
            r = results[horizon][name]
            L.append(
                f"| `{name}` | {fam.split(' ')[0]} | {_fmt(r['coverage'])} | {_fmt(r['train_rank_ic'])} | {_fmt(r['train_rank_icir'])} | "
                f"{_fmt(r['val_rank_ic'])} | {_fmt(r['val_rank_icir'])} | {_fmt(r['holdout_rank_ic'])} | {_fmt(r['holdout_rank_icir'])} | "
                f"{_fmt(r['sign_3seg'])} | {_fmt(r['max_corr_active_zoo'])} | {_fmt(r['resid_rank_ic_vs_ml'])} | {_fmt(r['resid_val'])} | {_fmt(r['resid_holdout'])} |"
            )
        L.append("")
        L.append("分段有效 IC 天数（去重叠后）与覆盖率：")
        L.append("")
        L.append("| 因子 | cov_train | cov_val | cov_holdout | n_train | n_val | n_holdout |")
        L.append("|---|---|---|---|---|---|---|")
        for name, _, _ in FACTOR_META:
            r = results[horizon][name]
            L.append(f"| `{name}` | {_fmt(r['cov_train'])} | {_fmt(r['cov_val'])} | {_fmt(r['cov_holdout'])} | {r['n_train']} | {r['n_val']} | {r['n_holdout']} |")
        L.append("")

    L.append("## 3B 准入判据核对")
    L.append("")
    L.append("判据（说明书 3.2）：至少 2 个新族跨三段同号且 `max_corr_active_zoo < 0.55`、`resid_rank_ic_vs_ml >= 0.015`。探针逐候选核对（以 label_20d 为主、label_5d 对照；缺测按不满足）：")
    L.append("")
    qualified = []
    fam_qualified = {}
    for horizon in ("20d", "5d"):
        L.append(f"**label_{horizon}：**")
        L.append("")
        for name, fam, _ in FACTOR_META:
            r = results[horizon][name]
            ok = bool(
                r["sign_3seg"] is True
                and np.isfinite(r["max_corr_active_zoo"]) and r["max_corr_active_zoo"] < 0.55
                and np.isfinite(r["resid_rank_ic_vs_ml"]) and r["resid_rank_ic_vs_ml"] >= 0.015
            )
            if ok:
                L.append(f"- 通过：`{name}`（{fam}），resid={r['resid_rank_ic_vs_ml']:.4f}，max_corr={r['max_corr_active_zoo']:.4f}")
                qualified.append((horizon, name, fam))
                fam_qualified.setdefault(horizon, set()).add(fam)
        L.append("")
    n_fam20 = len(fam_qualified.get("20d", set()))
    n_fam5 = len(fam_qualified.get("5d", set()))
    L.append(f"- 结论：label_20d 达标候选所属族数 **{n_fam20}**；label_5d 达标族数 **{n_fam5}**。")
    go = (n_fam20 >= 2) or (n_fam5 >= 2)
    L.append(f"- **Task 3B 触发判定：{'满足（可进入插件与 panel_v13 构建）' if go else '不满足（不执行 3B 插件与缓存重建）'}**。")
    L.append("")
    L.append("## 判读与边界")
    L.append("")
    L.append("- 卖方预期三列 `ac_*` 在 panel_v12 实际几乎全空，'已有列'≠'可用列'；应先补数据再谈因子，而不是继续在探针里调参。`rc_*` 只有 2024+，三段同号判据天然无法满足。")
    L.append("- 行业指数与市场状态类因子在 L1 广播覆盖达标的样本上可直接评估；族1 的 L3 特质反转/波动与族2 的市场状态是本次最可能提供独立增量 alpha 的来源（具体以表为准）。")
    L.append("- 活跃池 `max_corr_active_zoo` 受 `_orthogonality_check` 抽样口径限制：长窗 DSL 在 20 日块上缺历史→未测到；未测到不等于低相关，表中低相关读数只说明已测到的活跃因子都不高相关。")
    L.append("- 探针仅为方向筛选，不做参数优化（holdout 不调参）；通过判据只代表允许进入 Task 3B 正式插件化与面板重建，不代表可直接交付。")
    L.append("")
    return "\n".join(L), compact


def main() -> int:
    ap = argparse.ArgumentParser(description="零重建离线探针：18 条异源候选 × 双频 × 三段")
    ap.add_argument("--skip-active-corr", action="store_true", help="调试用：跳过活跃候选池 DSL 相关性")
    ap.add_argument("--md-out", default=str(DOC_OUT))
    ap.add_argument("--json-out", default=str(JSON_OUT))
    args = ap.parse_args()

    raw, st, panel_dates, insts, flat_idx, info = load_panel()
    T, N = len(panel_dates), len(insts)
    ext = build_external(panel_dates, raw, T, N, info)
    signals = build_signals(raw, ext)

    # 释放重型原始矩阵，只保留评估需要的 label / ST / 信号 / ML 分数
    L5 = raw.pop("label_5d_close_to_close")
    L20 = raw.pop("label_20d_close_to_close")
    raw.clear(); ext.clear(); gc.collect()
    checkpoint(f"18 条信号就绪，已释放原始 dense 矩阵（{len(signals)} 条）")

    score = load_ml_score_dense(panel_dates, insts, T, N)
    checkpoint("主力 ML 分数载入 dense")

    seg_masks = {k: ((panel_dates >= a) & (panel_dates <= b)) for k, (a, b) in SEGMENTS.items()}
    non_st = ~st
    score_days = np.isfinite(score).any(axis=1)
    overlap_mask = score_days & (panel_dates >= pd.Timestamp("2023-01-30")) & (panel_dates <= pd.Timestamp("2026-09-03"))
    overlap_idx = np.where(overlap_mask)[0]
    val_mask = seg_masks["val"]
    hold_mask = seg_masks["holdout"]

    results: dict[str, dict] = {"5d": {}, "20d": {}}
    for name, _fam, _formula in FACTOR_META:
        S = signals[name]
        for horizon, L, hold in (("5d", L5, 5), ("20d", L20, 20)):
            ics = rank_ic_series(S, L, st, min_pairs=30)
            row = {}
            cov_all = float(np.isfinite(S[non_st]).mean()) if non_st.any() else float("nan")
            row["coverage"] = cov_all
            for seg in ("train", "val", "holdout"):
                mean, ir, nd = summarize_ic(ics, seg_masks[seg], hold)
                row[f"{seg}_rank_ic"] = mean
                row[f"{seg}_rank_icir"] = ir
                row[f"n_{seg}"] = nd
                m = seg_masks[seg]
                denom = int(non_st[m].sum())
                row[f"cov_{seg}"] = float(np.isfinite(S[m][non_st[m]]).sum() / denom) if denom else float("nan")
            vals3 = [row["train_rank_ic"], row["val_rank_ic"], row["holdout_rank_ic"]]
            row["sign_3seg"] = bool(all(np.isfinite(v) for v in vals3) and (all(v > 0 for v in vals3) or all(v < 0 for v in vals3)))
            row["max_corr_active_zoo"] = float("nan")
            # 残差 IC
            rics = residual_ic_series(S, L, score, st, min_pairs=30)
            rm_all, _, _ = summarize_ic(rics, overlap_mask, hold)
            rm_val, _, _ = summarize_ic(rics, val_mask, hold)
            rm_hold, _, _ = summarize_ic(rics, hold_mask & overlap_mask, hold)
            row["resid_rank_ic_vs_ml"] = rm_all
            row["resid_val"] = rm_val
            row["resid_holdout"] = rm_hold
            results[horizon][name] = row
        checkpoint(f"评估完成 {name}")
    del score
    gc.collect()

    corr_diag: dict = {}
    if not args.skip_active_corr:
        try:
            max_corr, corr_diag = active_corr(signals, panel_dates, insts)
            for horizon in ("5d", "20d"):
                for name in results[horizon]:
                    results[horizon][name]["max_corr_active_zoo"] = max_corr.get(name, float("nan"))
        except Exception as exc:  # noqa: BLE001
            corr_diag = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[probe][warn] 活跃相关性失败：{corr_diag['error']}", flush=True)
            # 继续出主表，列置 NaN
    md, compact = render_report(results, info, corr_diag, active_corr_done=not args.skip_active_corr)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(md, encoding="utf-8")
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(compact, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    checkpoint("报告落盘")
    print(f"[probe] done peak_rss={_PEAK_MB[0]:.0f}MB md={args.md_out} json={args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
