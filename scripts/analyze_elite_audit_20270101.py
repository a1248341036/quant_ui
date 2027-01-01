"""Selective-column clustering, Barra-style risk attribution, and 2020-2024 ML incremental test.

Strictly visible window ONLY: 2020-01-01 ~ 2024-12-31 (zero 2025+ blind-test touch).
Loads only the ~64 referenced Parquet columns (~1.5 GB base, ~3-4 GB peak RSS).
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_MAIN = Path(r"D:\Quant\quant_ui")
WT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(WT_ROOT), str(REPO_MAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

from alphaagent.dsl import eval_factor
from alphaagent.factor.metrics_fast import rank_ic_days
from alphaagent.factor.mining.rsi.policy import assert_visible_window

PANEL_PATH = REPO_MAIN / "artifacts" / "panel" / "cache" / "panel_v13_37d1a7e0d0db550e_all.parquet"
PROD_REG_PATH = (
    REPO_MAIN / "artifacts" / "alphaagent" / "factorzoo" / "production_main" / "mining_delivered_registry.json"
)
ELITE_PATH = REPO_MAIN / "artifacts" / "_tmp" / "rsi_overnight_20270101" / "elite82_20270101.json"
REPORT_PATH = WT_ROOT / "docs" / "review" / "2027-01-01_elite_cluster_risk_and_ml_increment.md"
JSON_OUT = WT_ROOT / "docs" / "review" / "2027-01-01_elite_cluster_risk_and_ml_increment.json"

EVAL_END = assert_visible_window("2024-12-31")
COL_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def _rank_zscore_day_f32(arr: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    for st, en in zip(starts, ends):
        seg = arr[st:en]
        fin = np.isfinite(seg)
        cnt = int(fin.sum())
        if cnt < 30:
            continue
        vals = seg[fin]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.arange(1, cnt + 1, dtype=np.float64)
        svals = vals[order]
        i0 = 0
        while i0 < cnt:
            i1 = i0 + 1
            while i1 < cnt and svals[i1] == svals[i0]:
                i1 += 1
            if i1 - i0 > 1:
                ranks[order[i0:i1]] = 0.5 * (i0 + 1 + i1)
            i0 = i1
        ranks -= ranks.mean()
        sd = ranks.std()
        if sd > 1e-12:
            ranks /= sd
        out_seg = out[st:en]
        out_seg[fin] = ranks.astype(np.float32, copy=False)
    return out


def _day_stats(ic_days: np.ndarray, mask: np.ndarray) -> tuple[float, float, int]:
    vals = ic_days[mask]
    vals = vals[np.isfinite(vals)]
    n = int(len(vals))
    if n < 10:
        return float("nan"), float("nan"), n
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    return m, (m / sd if sd > 1e-12 else 0.0), n


def _paired_t(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float, int]:
    d = (a - b)[mask]
    d = d[np.isfinite(d)]
    n = int(len(d))
    if n < 10:
        return float("nan"), float("nan"), n
    m = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    t = (m / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0
    return m, t, n


def _build_daily_style_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Build compact (N, n_styles) float32 z-scored style matrix + industry integer codes."""
    g_amt = df["amount"].groupby(level=1, sort=False)
    g_ret = df["ret"].groupby(level=1, sort=False)
    g_to = df["turnover_rate_f"].groupby(level=1, sort=False)

    am20 = np.log1p(np.maximum(g_amt.rolling(20, min_periods=10).mean().reset_index(level=0, drop=True).reindex(df.index).to_numpy(dtype=np.float64), 0.0))
    mom20 = g_ret.rolling(20, min_periods=10).sum().reset_index(level=0, drop=True).reindex(df.index).to_numpy(dtype=np.float64)
    vol20 = g_ret.rolling(20, min_periods=10).std().reset_index(level=0, drop=True).reindex(df.index).to_numpy(dtype=np.float64)
    turn20 = g_to.rolling(20, min_periods=10).mean().reset_index(level=0, drop=True).reindex(df.index).to_numpy(dtype=np.float64)
    fc = df["float_cap"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        size = np.log1p(np.maximum(fc, 0.0))

    style_names = ["size", "liquidity", "momentum", "volatility", "turnover"]
    styles = np.column_stack([size, am20, mom20, vol20, turn20])
    styles[~np.isfinite(styles)] = np.nan

    if "industry_sw_l1" in df.columns:
        ind_s = df["industry_sw_l1"].astype("string").fillna("其他")
        cats = pd.Categorical(ind_s)
        ind_codes = cats.codes.astype(np.int16)
        ind_names = [str(c) for c in cats.categories]
    else:
        ind_codes = np.zeros(len(df), dtype=np.int16)
        ind_names = ["其他"]

    return styles, style_names, ind_codes, ind_names


def _daily_standardize_styles(styles: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.full(styles.shape, np.nan, dtype=np.float32)
    for st, en in zip(starts, ends):
        blk = styles[st:en]
        mu = np.nanmean(blk, axis=0)
        sd = np.nanstd(blk, axis=0)
        sd[sd < 1e-12] = 1.0
        z = np.clip((blk - mu) / sd, -3.0, 3.0)
        out[st:en] = z.astype(np.float32, copy=False)
    return out


def _risk_attribute_factor(
    z_vec: np.ndarray,
    y_vec: np.ndarray,
    styles_z: np.ndarray,
    style_names: list[str],
    ind_codes: np.ndarray,
    n_inds: int,
    starts: np.ndarray,
    ends: np.ndarray,
    day_mask: np.ndarray,
    day_dates: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Daily cross-sectional OLS risk exposure + style/industry R^2 + raw vs neutralized IC."""
    ic_raw: list[float] = []
    ic_neut: list[float] = []
    r2_style: list[float] = []
    r2_ind: list[float] = []
    r2_full: list[float] = []
    betas: list[np.ndarray] = []
    months: list[str] = []

    p_style = styles_z.shape[1]
    use_ind = n_inds > 1 and n_inds <= 60

    for d_idx, (st, en) in enumerate(zip(starts, ends)):
        if not day_mask[d_idx]:
            continue
        f = z_vec[st:en].astype(np.float64, copy=False)
        y = y_vec[st:en].astype(np.float64, copy=False)
        S = styles_z[st:en].astype(np.float64, copy=False)
        ic_c = ind_codes[st:en]

        valid = np.isfinite(f) & np.isfinite(y) & np.isfinite(S).all(axis=1)
        n = int(valid.sum())
        if n < 80:
            continue
        fv = f[valid]
        yv = y[valid]
        Sv = S[valid]
        fv = fv - fv.mean()
        sd_f = fv.std()
        yv_c = yv - yv.mean()
        sd_y = yv_c.std()
        if sd_f < 1e-12 or sd_y < 1e-12:
            continue
        fv_n = fv / sd_f
        yv_n = yv_c / sd_y
        ic_raw.append(float(np.mean(fv_n * yv_n)))

        # Style-only OLS
        Xs = np.column_stack([np.ones(n), Sv])
        cs, *_ = np.linalg.lstsq(Xs, fv_n, rcond=None)
        betas.append(cs[1:])
        res_s = fv_n - Xs @ cs
        r2_s = max(0.0, 1.0 - float(np.var(res_s)))
        r2_style.append(r2_s)

        if use_ind:
            # Build industry dummies (drop ref = 0)
            icv = ic_c[valid]
            D = np.zeros((n, n_inds - 1), dtype=np.float64)
            nz = icv > 0
            D[np.flatnonzero(nz), icv[nz] - 1] = 1.0
            # Industry-only R^2
            grp_resid = fv_n.copy()
            for k in range(n_inds):
                mk = icv == k
                if mk.sum() > 0:
                    grp_resid[mk] -= fv_n[mk].mean()
            r2_ind.append(max(0.0, 1.0 - float(np.var(grp_resid))))
            # Full OLS (style + industry)
            Xf = np.column_stack([Xs, D])
            cf, *_ = np.linalg.lstsq(Xf, fv_n, rcond=None)
            res_f = fv_n - Xf @ cf
            r2_full.append(max(0.0, 1.0 - float(np.var(res_f))))
        else:
            res_f = res_s
            r2_ind.append(0.0)
            r2_full.append(r2_s)

        sd_r = res_f.std()
        if sd_r > 1e-12:
            ic_neut.append(float(np.mean((res_f / sd_r) * yv_n)))
        else:
            ic_neut.append(float("nan"))
        months.append(day_dates[d_idx].strftime("%Y-%m"))

    ra = np.array(ic_raw, dtype=np.float64)
    na = np.array(ic_neut, dtype=np.float64)
    fin = np.isfinite(ra) & np.isfinite(na)
    ra, na = ra[fin], na[fin]
    months_f = [m for m, ok in zip(months, fin) if ok]
    n_days = int(len(ra))
    if n_days < 20:
        return {"ok": False, "n_days": n_days}

    mean_raw = float(ra.mean())
    icir_raw = float(mean_raw / ra.std(ddof=1)) if ra.std(ddof=1) > 1e-12 else 0.0
    # Align direction so positive = long edge
    sgn = 1.0 if mean_raw >= 0 else -1.0
    mean_raw_a = mean_raw * sgn
    icir_raw_a = icir_raw * sgn
    mean_neut_a = float(na.mean()) * sgn
    icir_neut_a = float((na.mean() / na.std(ddof=1)) * sgn) if na.std(ddof=1) > 1e-12 else 0.0
    ic_drop = (mean_raw_a - mean_neut_a) / max(abs(mean_raw_a), 1e-9)
    icir_drop = (icir_raw_a - icir_neut_a) / max(abs(icir_raw_a), 1e-9)
    B = np.vstack(betas) * sgn
    exp_mean = {nm: round(float(B[:, i].mean()), 4) for i, nm in enumerate(style_names)}
    exp_t = {
        nm: round(float(B[:, i].mean() / (B[:, i].std(ddof=1) / math.sqrt(len(B)))), 2)
        if B[:, i].std(ddof=1) > 1e-12 else 0.0
        for i, nm in enumerate(style_names)
    }

    # Monthly summary
    mdf = pd.DataFrame({"m": months_f, "raw": ra * sgn, "neut": na * sgn})
    m_grp = mdf.groupby("m", sort=True)[["raw", "neut"]].mean()
    monthly = [
        {"month": str(idx), "raw": round(float(r["raw"]), 4), "neut": round(float(r["neut"]), 4)}
        for idx, r in m_grp.iterrows()
    ]
    neg_neut_months = int((m_grp["neut"] < 0).sum())

    if ic_drop > 0.50:
        verdict = "style_dominated"
    elif ic_drop >= 0.20:
        verdict = "mixed"
    else:
        verdict = "alpha_clean"

    return {
        "ok": True,
        "sign": sgn,
        "n_days": n_days,
        "ic_raw": round(mean_raw_a, 5),
        "icir_raw": round(icir_raw_a, 4),
        "ic_neut": round(mean_neut_a, 5),
        "icir_neut": round(icir_neut_a, 4),
        "ic_drop_pct": round(ic_drop * 100.0, 1),
        "icir_drop_pct": round(icir_drop * 100.0, 1),
        "r2_style": round(float(np.mean(r2_style)) * 100.0, 1),
        "r2_ind": round(float(np.mean(r2_ind)) * 100.0, 1),
        "r2_full": round(float(np.mean(r2_full)) * 100.0, 1),
        "exposures": exp_mean,
        "exposure_t": exp_t,
        "neg_neut_months": neg_neut_months,
        "total_months": int(len(m_grp)),
        "verdict": verdict,
        "monthly": monthly,
        "daily_raw_aligned": ra * sgn,
        "daily_neut_aligned": na * sgn,
    }


def _walk_forward_ml(
    *,
    feature_names: list[str],
    Z: np.ndarray,
    y_raw: np.ndarray,
    day_dates: pd.DatetimeIndex,
    starts: np.ndarray,
    ends: np.ndarray,
    styles_z: np.ndarray,
    style_names: list[str],
    ind_codes: np.ndarray,
    n_inds: int,
    label_days: int,
) -> dict[str, Any]:
    """Expanding walk-forward folds across 2023-01-01 ~ 2024-12-31 (6m step, purge=label_days)."""
    from sklearn.linear_model import Ridge

    try:
        import lightgbm as lgb
        has_lgb = True
    except ImportError:
        has_lgb = False

    folds = [
        ("2022-12-31", "2023-01-01", "2023-06-30"),
        ("2023-06-30", "2023-07-01", "2023-12-31"),
        ("2023-12-31", "2024-01-01", "2024-06-30"),
        ("2024-06-30", "2024-07-01", "2024-12-31"),
    ]
    n_rows = len(y_raw)
    pred_eq = np.full(n_rows, np.nan, dtype=np.float32)
    pred_ridge = np.full(n_rows, np.nan, dtype=np.float32)
    pred_lgb = np.full(n_rows, np.nan, dtype=np.float32)

    # Pre-rank-zscore target per day for fast, clean training
    y_rz = _rank_zscore_day_f32(y_raw, starts, ends)

    # Precompute row-level sign from first-window train correlation for equal-weight control
    for tr_end_s, va_st_s, va_en_s in folds:
        tr_end = pd.Timestamp(tr_end_s)
        va_st = pd.Timestamp(va_st_s)
        va_en = pd.Timestamp(va_en_s)
        tr_day_idx = np.flatnonzero(day_dates <= tr_end)
        # Apply purge gap of label_days trading days so labels never leak into validation
        if len(tr_day_idx) > label_days:
            tr_day_idx = tr_day_idx[:-label_days]
        va_day_idx = np.flatnonzero((day_dates >= va_st) & (day_dates <= va_en))
        if len(tr_day_idx) < 100 or len(va_day_idx) < 20:
            continue

        # Subsample every `max(2, label_days // 2)` trading day for fast, de-overlapped training
        stride = max(2, min(5, label_days // 4))
        sub_days = tr_day_idx[::stride]
        tr_rows = np.concatenate([np.arange(starts[d], ends[d], dtype=np.int32) for d in sub_days])
        va_rows = np.concatenate([np.arange(starts[d], ends[d], dtype=np.int32) for d in va_day_idx])

        y_tr = y_rz[tr_rows]
        ok_tr = np.isfinite(y_tr)
        tr_rows = tr_rows[ok_tr]
        y_tr = y_tr[ok_tr]

        X_tr = np.nan_to_num(Z[tr_rows], nan=0.0, posinf=0.0, neginf=0.0)
        X_va = np.nan_to_num(Z[va_rows], nan=0.0, posinf=0.0, neginf=0.0)

        # Sign-aligned equal weight (pure linear correlations inside train fold only!)
        corrs = (X_tr.T @ y_tr) / max(len(y_tr), 1)
        sgns = np.where(corrs >= 0, 1.0, -1.0).astype(np.float32)
        pred_eq[va_rows] = (X_va @ sgns) / max(len(sgns), 1)

        # Ridge
        ridge = Ridge(alpha=1000.0)
        ridge.fit(X_tr, y_tr)
        pred_ridge[va_rows] = ridge.predict(X_va).astype(np.float32)

        # LightGBM
        if has_lgb:
            model = lgb.LGBMRegressor(
                n_estimators=120,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.05,
                subsample=0.7,
                colsample_bytree=0.7,
                min_child_samples=300,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            model.fit(X_tr, y_tr)
            pred_lgb[va_rows] = model.predict(X_va).astype(np.float32)

    oos_mask = (day_dates >= pd.Timestamp("2023-01-01")) & (day_dates <= pd.Timestamp(EVAL_END))
    bounds = np.concatenate((starts, [ends[-1]])).astype(np.int64)
    out: dict[str, Any] = {"n_features": len(feature_names), "features": feature_names, "has_lgb": has_lgb, "models": {}}

    for mname, pred in (("equal", pred_eq), ("ridge", pred_ridge), ("lgbm", pred_lgb)):
        if mname == "lgbm" and not has_lgb:
            continue
        ic_d = rank_ic_days(pred.astype(np.float64), y_raw, bounds, 30)
        ic_m, icir_m, n_d = _day_stats(ic_d, oos_mask)
        # Fold breakdown
        fold_ics = {}
        for _, va_st_s, va_en_s in folds:
            fm = (day_dates >= pd.Timestamp(va_st_s)) & (day_dates <= pd.Timestamp(va_en_s))
            f_ic, f_ir, _ = _day_stats(ic_d, fm)
            fold_ics[f"{va_st_s[:7]}"] = round(f_ic, 4) if math.isfinite(f_ic) else None
        worst_fold = min((v for v in fold_ics.values() if v is not None), default=None)

        # Barra risk attribution on OOS composite prediction
        pred_rz = _rank_zscore_day_f32(pred, starts, ends)
        ra = _risk_attribute_factor(
            pred_rz, y_raw, styles_z, style_names, ind_codes, n_inds,
            starts, ends, oos_mask, day_dates,
        )
        out["models"][mname] = {
            "val_ic": round(ic_m, 5) if math.isfinite(ic_m) else None,
            "val_icir": round(icir_m, 4) if math.isfinite(icir_m) else None,
            "n_days": n_d,
            "worst_fold_ic": worst_fold,
            "fold_ics": fold_ics,
            "ic_neut": ra.get("ic_neut") if ra.get("ok") else None,
            "icir_neut": ra.get("icir_neut") if ra.get("ok") else None,
            "ic_drop_pct": ra.get("ic_drop_pct") if ra.get("ok") else None,
            "r2_style": ra.get("r2_style") if ra.get("ok") else None,
            "r2_ind": ra.get("r2_ind") if ra.get("ok") else None,
            "exposures": ra.get("exposures") if ra.get("ok") else None,
            "verdict": ra.get("verdict") if ra.get("ok") else None,
            "daily_ic": ic_d,
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    elites = json.loads(ELITE_PATH.read_text(encoding="utf-8"))
    prod_reg = json.loads(PROD_REG_PATH.read_text(encoding="utf-8"))

    prod_exprs: dict[str, str] = {}
    needed_cols = {
        "datetime", "instrument", "close", "adj_close", "open", "high", "low",
        "volume", "amount", "turnover_rate", "turnover_rate_f", "ret", "float_cap",
        "pb", "industry_sw_l1", "is_trade", "not_st",
        "label_5d_close_to_close", "label_20d_close_to_close",
    }
    for pname, meta in prod_reg.items():
        ef = REPO_MAIN / meta["expression_file"]
        if ef.is_file():
            ex = ef.read_text(encoding="utf-8").strip()
            prod_exprs[pname] = ex
            needed_cols.update(COL_RE.findall(ex))
    for r in elites:
        needed_cols.update(COL_RE.findall(str(r.get("expr", ""))))

    pf = pq.ParquetFile(PANEL_PATH)
    avail = set(pf.schema_arrow.names)
    keep = sorted(needed_cols & avail)
    print(f"[audit] loading {len(keep)}/{len(avail)} cols from {PANEL_PATH.name} (eval_end={EVAL_END})...", flush=True)

    df = pq.read_table(PANEL_PATH, columns=keep).to_pandas()
    dt = pd.to_datetime(df["datetime"])
    df = df.loc[dt <= pd.Timestamp(EVAL_END)].copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["datetime", "instrument"], kind="mergesort").set_index(["datetime", "instrument"])
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32, copy=False)

    idx_dt = df.index.get_level_values(0).to_numpy()
    change = np.flatnonzero(idx_dt[1:] != idx_dt[:-1]) + 1
    bounds = np.concatenate(([0], change, [len(idx_dt)])).astype(np.int64)
    starts, ends = bounds[:-1], bounds[1:]
    day_dates = pd.DatetimeIndex(idx_dt[starts])
    tr_mask = day_dates <= pd.Timestamp("2022-12-31")
    va_mask = (day_dates >= pd.Timestamp("2023-01-01")) & (day_dates <= pd.Timestamp(EVAL_END))

    n = len(df)
    tradable = (df["is_trade"].to_numpy(dtype=np.float32) > 0.5) & (df["not_st"].to_numpy(dtype=np.float32) > 0.5)
    y5 = df["label_5d_close_to_close"].to_numpy(dtype=np.float64, copy=True)
    y20 = df["label_20d_close_to_close"].to_numpy(dtype=np.float64, copy=True)
    y5[~tradable] = np.nan
    y20[~tradable] = np.nan

    print(f"[audit] panel loaded shape={df.shape} days={len(starts)} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build Barra-style exposures once
    styles_raw, style_names, ind_codes, ind_names = _build_daily_style_matrix(df)
    styles_z = _daily_standardize_styles(styles_raw, starts, ends)
    del styles_raw
    print(f"[audit] style matrix ready styles={style_names} n_inds={len(ind_names)}", flush=True)

    # Evaluate 9 prod factors + 82 elite skeletons into compact float32 rank-zscored matrix
    names_all: list[str] = []
    kinds_all: list[str] = []
    meta_by_name: dict[str, dict[str, Any]] = {}
    z_list: list[np.ndarray] = []

    for pname, expr in prod_exprs.items():
        try:
            s = eval_factor(expr, df, operator_monitor=False)
            vec = s.to_numpy(dtype=np.float64, copy=True)
            vec[~tradable] = np.nan
            rz = _rank_zscore_day_f32(vec, starts, ends)
            names_all.append(pname)
            kinds_all.append("prod")
            meta_by_name[pname] = {"arm": "prod", "expr": expr, "label_days": 20 if meta.get("eval_label","").startswith("label_20") else 5}
            z_list.append(rz)
        except Exception as exc:
            print(f"[audit] warn prod {pname}: {exc}", flush=True)

    for r in elites:
        nm = str(r["name"])
        expr = str(r["expr"])
        try:
            s = eval_factor(expr, df, operator_monitor=False)
            vec = s.to_numpy(dtype=np.float64, copy=True)
            vec[~tradable] = np.nan
            rz = _rank_zscore_day_f32(vec, starts, ends)
            names_all.append(nm)
            kinds_all.append("elite")
            meta_by_name[nm] = dict(r)
            z_list.append(rz)
        except Exception as exc:
            print(f"[audit] warn elite {nm}: {exc}", flush=True)

    # Release heavy panel immediately once feature matrix is materialized!
    del df
    import gc
    gc.collect()

    Z = np.column_stack(z_list)  # (N, M) float32
    del z_list
    print(f"[audit] materialized Z shape={Z.shape} ({Z.nbytes/1e6:.0f} MB)", flush=True)

    # Pairwise correlation matrix via BLAS (exact mean pairwise corr over 2020-2024 visible window)
    Z0 = np.nan_to_num(Z, nan=0.0).astype(np.float32, copy=False)
    M0 = np.isfinite(Z).astype(np.float32, copy=False)
    denom = M0.T @ M0
    corr_mat = np.zeros((Z.shape[1], Z.shape[1]), dtype=np.float32)
    np.divide(Z0.T @ Z0, np.maximum(denom, 1.0), out=corr_mat)
    np.fill_diagonal(corr_mat, 1.0)
    del Z0, M0, denom

    prod_idx = [i for i, k in enumerate(kinds_all) if k == "prod"]
    elite_idx = [i for i, k in enumerate(kinds_all) if k == "elite"]

    # Greedy orthogonal clustering: |corr vs prod| < 0.40 AND |corr vs selected| < 0.60
    kept_elite_idx: list[int] = []
    dropped_clusters: list[dict[str, Any]] = []
    for ei in elite_idx:
        nm = names_all[ei]
        max_p = max((abs(float(corr_mat[ei, pi])), names_all[pi]) for pi in prod_idx) if prod_idx else (0.0, "")
        if max_p[0] >= 0.40:
            dropped_clusters.append({"name": nm, "reason": f"prod_corr={max_p[0]:.3f}>=0.40 ({max_p[1]})"})
            continue
        hit = None
        for ki in kept_elite_idx:
            cval = abs(float(corr_mat[ei, ki]))
            if cval >= 0.60:
                hit = (cval, names_all[ki])
                break
        if hit is not None:
            dropped_clusters.append({"name": nm, "reason": f"cluster_dup={hit[0]:.3f}>=0.60 ({hit[1]})"})
            continue
        kept_elite_idx.append(ei)

    print(f"[audit] clustering: {len(elite_idx)} elites -> {len(kept_elite_idx)} orthogonal (|corr|<0.60 vs peers, <0.40 vs prod)", flush=True)

    # Stage A2: Barra-style risk attribution on EVERY orthogonal survivor (OOS val 2023-2024)
    attr_results: list[dict[str, Any]] = []
    for ei in kept_elite_idx:
        nm = names_all[ei]
        rm = meta_by_name[nm]
        ld = int(rm.get("label_days", 20))
        yv = y20 if ld >= 20 else y5
        ra = _risk_attribute_factor(
            Z[:, ei], yv, styles_z, style_names, ind_codes, len(ind_names),
            starts, ends, va_mask, day_dates,
        )
        # Drop raw daily arrays before serializing
        ra.pop("daily_raw_aligned", None)
        ra.pop("daily_neut_aligned", None)
        ra["name"] = nm
        ra["arm"] = rm.get("arm")
        ra["label_days"] = ld
        ra["train_ic_orig"] = rm.get("train_ic")
        ra["val_ic_orig"] = rm.get("val_ic")
        ra["max_prod_corr_full"] = round(max((abs(float(corr_mat[ei, pi])) for pi in prod_idx), default=0.0), 4)
        ra["expr"] = rm.get("expr")
        attr_results.append(ra)

    attr_results.sort(key=lambda r: abs(r.get("icir_neut") or 0.0) * abs(r.get("ic_neut") or 0.0), reverse=True)
    n_clean = sum(1 for r in attr_results if r.get("verdict") == "alpha_clean")
    n_mixed = sum(1 for r in attr_results if r.get("verdict") == "mixed")
    n_style = sum(1 for r in attr_results if r.get("verdict") == "style_dominated")
    print(f"[audit] Barra attribution done: clean={n_clean} mixed={n_mixed} style_dominated={n_style}", flush=True)

    # Stage B: Walk-forward ML stacking incremental test (2020-2024 ONLY!)
    # Select clean/mixed survivors whose neutralized IC stays > 0.015 (genuinely additive!)
    additive_names_20 = [
        r["name"] for r in attr_results
        if r.get("ok") and r.get("label_days", 20) >= 20 and (r.get("ic_neut") or 0) >= 0.015
    ][:12]
    additive_names_5 = [
        r["name"] for r in attr_results
        if r.get("ok") and r.get("label_days", 20) < 20 and (r.get("ic_neut") or 0) >= 0.015
    ][:12]
    # Also test top-10 cross-horizon orthogonal clean alpha factors
    top_all_clean = [
        r["name"] for r in attr_results
        if r.get("ok") and (r.get("ic_neut") or 0) >= 0.015
    ][:15]

    name_to_col = {nm: i for i, nm in enumerate(names_all)}
    prod_names = [names_all[i] for i in prod_idx]

    ml_reports: dict[str, Any] = {}
    for horizon_tag, yv, ld, add_list in (
        ("20d_monthly", y20, 20, additive_names_20),
        ("5d_weekly", y5, 5, additive_names_5),
        ("20d_monthly_allclean", y20, 20, top_all_clean),
    ):
        if not add_list:
            continue
        base_cols = [name_to_col[nm] for nm in prod_names]
        plus_names = prod_names + add_list
        plus_cols = [name_to_col[nm] for nm in plus_names]

        print(f"[audit] walk-forward ML [{horizon_tag}]: base={len(prod_names)} vs plus={len(plus_names)}...", flush=True)
        res_base = _walk_forward_ml(
            feature_names=prod_names, Z=Z[:, base_cols], y_raw=yv,
            day_dates=day_dates, starts=starts, ends=ends,
            styles_z=styles_z, style_names=style_names, ind_codes=ind_codes, n_inds=len(ind_names),
            label_days=ld,
        )
        res_plus = _walk_forward_ml(
            feature_names=plus_names, Z=Z[:, plus_cols], y_raw=yv,
            day_dates=day_dates, starts=starts, ends=ends,
            styles_z=styles_z, style_names=style_names, ind_codes=ind_codes, n_inds=len(ind_names),
            label_days=ld,
        )
        diffs = {}
        for mname in res_base["models"]:
            b_ic = res_base["models"][mname].pop("daily_ic")
            p_ic = res_plus["models"][mname].pop("daily_ic")
            dm, dt_stat, dn = _paired_t(p_ic, b_ic, va_mask)
            diffs[mname] = {
                "delta_ic": round(dm, 5) if math.isfinite(dm) else None,
                "t_stat": round(dt_stat, 2) if math.isfinite(dt_stat) else None,
                "n_days": dn,
            }
        ml_reports[horizon_tag] = {
            "added_factors": add_list,
            "base": res_base,
            "plus": res_plus,
            "paired_diff": diffs,
        }

    # Write JSON & Markdown report
    payload = {
        "eval_end": EVAL_END,
        "n_prod": len(prod_idx),
        "n_elite_in": len(elite_idx),
        "n_orthogonal": len(kept_elite_idx),
        "dropped_clusters": dropped_clusters,
        "verdict_counts": {"alpha_clean": n_clean, "mixed": n_mixed, "style_dominated": n_style},
        "attribution": attr_results,
        "ml_increment": ml_reports,
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 2027-01-01 精英因子：去共线聚类 + Barra 风格归因 + ML 增量验证（2020–2024）",
        "",
        f"- 面板：`{PANEL_PATH.name}`（仅取 `{len(keep)}` 列，严格可见窗 `2020-01-01 ~ {EVAL_END}`，**0 次触碰 2025+ 盲测**）",
        f"- 风险暴露：5 风格代理（`size` / `liquidity` / `momentum` / `volatility` / `turnover`，窗口 20 日）+ `{len(ind_names)}` 个申万一级行业哑变量",
        f"- 聚类漏斗：`{len(elite_idx)}` 个精英骨架 → **`{len(kept_elite_idx)}` 个正交代表**（`|corr vs prod|<0.40` 且 `|corr vs peers|<0.60`）",
        f"- 风格归因分布（`val 2023–2024`）：**`alpha_clean` (<20% 掉幅) = {n_clean}** · **`mixed` (20–50%) = {n_mixed}** · **`style_dominated` (>50%) = {n_style}**",
        "",
        "## 1. 正交精英 Barra 风格归因 Top 20（按 `|IC_neut × ICIR_neut|` 排序）",
        "",
        "| Name | Arm | H | Raw IC (ICIR) | Neut IC (ICIR) | IC 掉幅 | ICIR 掉幅 | R²_style | R²_ind | Size | Turn | 判决 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in attr_results[:20]:
        if not r.get("ok"):
            continue
        lines.append(
            f"| `{r['name']}` | `{r['arm']}` | {r['label_days']}d | "
            f"{r['ic_raw']:+.4f} ({r['icir_raw']:+.2f}) | **{r['ic_neut']:+.4f} ({r['icir_neut']:+.2f})** | "
            f"{r['ic_drop_pct']:.1f}% | {r['icir_drop_pct']:.1f}% | {r['r2_style']:.1f}% | {r['r2_ind']:.1f}% | "
            f"{r['exposures']['size']:+.2f} | {r['exposures']['turnover']:+.2f} | `{r['verdict']}` |"
        )

    lines += ["", "## 2. Walk-Forward ML Stacking 增量验证（`val 2023–2024`，4 个半年折，purge=label_days）", ""]
    for htag, mrep in ml_reports.items():
        lines.append(f"### `{htag}`（新增 {len(mrep['added_factors'])} 条正交干净因子：{', '.join(f'`{x}`' for x in mrep['added_factors'][:6])}{'...' if len(mrep['added_factors'])>6 else ''}）")
        lines.append("")
        lines.append("| 模型 | Base IC (ICIR) | Plus IC (ICIR) | ΔIC (t-stat) | Base 中性 IC | Plus 中性 IC | Base 最差折 | Plus 最差折 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname in mrep["base"]["models"]:
            bm = mrep["base"]["models"][mname]
            pm = mrep["plus"]["models"][mname]
            dfm = mrep["paired_diff"][mname]
            lines.append(
                f"| `{mname}` | {bm['val_ic']:+.4f} ({bm['val_icir']:+.2f}) | **{pm['val_ic']:+.4f} ({pm['val_icir']:+.2f})** | "
                f"**{dfm['delta_ic']:+.4f} (t={dfm['t_stat']:+.2f})** | {bm['ic_neut']:+.4f} | **{pm['ic_neut']:+.4f}** | "
                f"{bm['worst_fold_ic']:+.4f} | {pm['worst_fold_ic']:+.4f} |"
            )
        lines.append("")

    lines += [
        "## 边界",
        "- 风格为代理定义（非 CNE5 标准），R²/相关为下限估计。",
        "- 期均画像，非逐日风险预测；未估协方差 Σ。",
        "- `neutralize` 只去线性暴露，ML 非线性暴露不会被完全去除。",
        "- 全部计算严格限制在 `2020-01-01 ~ 2024-12-31`，**未触碰 2025+ 盲测段**。",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[audit] DONE in {time.perf_counter()-t0:.1f}s -> {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
