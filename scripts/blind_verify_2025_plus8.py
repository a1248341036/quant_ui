"""One-shot 2025-01-01 ~ 2026-11-30 blind verification of the 8 pre-registered
Barra-surviving orthogonal alphas from 2027-01-01 overnight RSI mining.

STRICT BLIND-TEST DISCIPLINE:
- Factor list (8 factors) and directions (signs) were frozen strictly on 2020-2024
  in docs/review/2027-01-01_elite_cluster_risk_and_ml_increment.json.
- Zero hyperparameter search, zero re-filtering, zero sign flipping on 2025+.
- Uses selective Parquet column loading (~35 cols) on panel_v13_a01b92b4ca0d58f3_all.parquet
  so peak RAM stays ~3 GB.
"""
from __future__ import annotations

import gc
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
from scripts.analyze_elite_audit_20270101 import (
    _build_daily_style_matrix,
    _daily_standardize_styles,
    _day_stats,
    _paired_t,
    _rank_zscore_day_f32,
)

BLIND_PANEL = REPO_MAIN / "artifacts" / "panel" / "cache" / "panel_v13_a01b92b4ca0d58f3_all.parquet"
PROD_REG_PATH = (
    REPO_MAIN / "artifacts" / "alphaagent" / "factorzoo" / "production_main" / "mining_delivered_registry.json"
)
AUDIT_JSON = WT_ROOT / "docs" / "review" / "2027-01-01_elite_cluster_risk_and_ml_increment.json"
REPORT_MD = WT_ROOT / "docs" / "review" / "2027-01-01_blind_2025_2026_verify_plus8.md"
REPORT_JSON = WT_ROOT / "docs" / "review" / "2027-01-01_blind_2025_2026_verify_plus8.json"
COL_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def _signed_risk_eval(
    z_vec: np.ndarray,
    y_vec: np.ndarray,
    sign_pre: float,
    styles_z: np.ndarray,
    style_names: list[str],
    ind_codes: np.ndarray,
    n_inds: int,
    starts: np.ndarray,
    ends: np.ndarray,
    day_mask: np.ndarray,
    day_dates: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Evaluate factor strictly with pre-registered 2020-2024 sign (NO sign flipping on blind)."""
    ic_raw: list[float] = []
    ic_neut: list[float] = []
    r2_style: list[float] = []
    r2_ind: list[float] = []
    r2_full: list[float] = []
    top_bot: list[float] = []
    dates_ok: list[pd.Timestamp] = []

    use_ind = n_inds > 1 and n_inds <= 60
    for d_idx, (st, en) in enumerate(zip(starts, ends)):
        if not day_mask[d_idx]:
            continue
        f = z_vec[st:en].astype(np.float64, copy=False) * sign_pre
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

        # Top-decile vs cross-sectional mean excess (20d forward return)
        q90 = np.quantile(fv_n, 0.90)
        top_bot.append(float(np.mean(yv[fv_n >= q90]) - np.mean(yv)))

        Xs = np.column_stack([np.ones(n), Sv])
        cs, *_ = np.linalg.lstsq(Xs, fv_n, rcond=None)
        res_s = fv_n - Xs @ cs
        r2_style.append(max(0.0, 1.0 - float(np.var(res_s))))

        if use_ind:
            icv = ic_c[valid]
            D = np.zeros((n, n_inds - 1), dtype=np.float64)
            nz = icv > 0
            D[np.flatnonzero(nz), icv[nz] - 1] = 1.0
            grp_resid = fv_n.copy()
            for k in range(n_inds):
                mk = icv == k
                if mk.sum() > 0:
                    grp_resid[mk] -= fv_n[mk].mean()
            r2_ind.append(max(0.0, 1.0 - float(np.var(grp_resid))))
            Xf = np.column_stack([Xs, D])
            cf, *_ = np.linalg.lstsq(Xf, fv_n, rcond=None)
            res_f = fv_n - Xf @ cf
            r2_full.append(max(0.0, 1.0 - float(np.var(res_f))))
        else:
            res_f = res_s
            r2_ind.append(0.0)
            r2_full.append(r2_style[-1])

        sd_r = res_f.std()
        ic_neut.append(float(np.mean((res_f / sd_r) * yv_n)) if sd_r > 1e-12 else float("nan"))
        dates_ok.append(day_dates[d_idx])

    ra = np.array(ic_raw, dtype=np.float64)
    na = np.array(ic_neut, dtype=np.float64)
    tb = np.array(top_bot, dtype=np.float64)
    fin = np.isfinite(ra) & np.isfinite(na)
    ra, na, tb = ra[fin], na[fin], tb[fin]
    dts = [d for d, ok in zip(dates_ok, fin) if ok]
    n_days = int(len(ra))
    if n_days < 20:
        return {"ok": False, "n_days": n_days}

    def _ir(v: np.ndarray) -> float:
        sd = v.std(ddof=1)
        return float(v.mean() / sd) if sd > 1e-12 else 0.0

    # Half-year breakdown (2025H1, 2025H2, 2026H1, 2026H2)
    hy: dict[str, dict[str, float]] = {}
    for label, s0, s1 in (
        ("2025H1", "2025-01-01", "2025-06-30"),
        ("2025H2", "2025-07-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
        ("2026H2", "2026-07-01", "2026-12-31"),
    ):
        idx = [i for i, d in enumerate(dts) if pd.Timestamp(s0) <= d <= pd.Timestamp(s1)]
        if len(idx) >= 10:
            hy[label] = {
                "raw": round(float(ra[idx].mean()), 4),
                "neut": round(float(na[idx].mean()), 4),
                "n": len(idx),
            }

    return {
        "ok": True,
        "n_days": n_days,
        "ic_raw": round(float(ra.mean()), 5),
        "icir_raw": round(_ir(ra), 4),
        "ic_neut": round(float(na.mean()), 5),
        "icir_neut": round(_ir(na), 4),
        "top10_excess_20d_bps": round(float(tb.mean()) * 10000.0, 1),
        "r2_style": round(float(np.mean(r2_style)) * 100.0, 1),
        "r2_ind": round(float(np.mean(r2_ind)) * 100.0, 1),
        "r2_full": round(float(np.mean(r2_full)) * 100.0, 1),
        "half_years": hy,
    }


def _blind_ml_eval(
    *,
    feature_names: list[str],
    Z: np.ndarray,
    y_raw: np.ndarray,
    y_rz: np.ndarray,
    day_dates: pd.DatetimeIndex,
    starts: np.ndarray,
    ends: np.ndarray,
    styles_z: np.ndarray,
    style_names: list[str],
    ind_codes: np.ndarray,
    n_inds: int,
    mode: str = "frozen_2024",
) -> dict[str, Any]:
    """Evaluate Equal / Ridge / LightGBM on 2025-01-01 ~ 2026-11-30 blind period.

    mode="frozen_2024": single fit strictly on 2020-01-01 ~ 2024-12-31 (purge 20d), frozen for all 2025-2026.
    mode="rolling_6m": production-realistic expanding refit every 6 months with 20d purge.
    """
    from sklearn.linear_model import Ridge
    import lightgbm as lgb

    if mode == "frozen_2024":
        folds = [("2024-12-31", "2025-01-01", "2026-11-30")]
    else:
        folds = [
            ("2024-12-31", "2025-01-01", "2025-06-30"),
            ("2025-06-30", "2025-07-01", "2025-12-31"),
            ("2025-12-31", "2026-01-01", "2026-06-30"),
            ("2026-06-30", "2026-07-01", "2026-11-30"),
        ]

    n_rows = len(y_raw)
    pred_eq = np.full(n_rows, np.nan, dtype=np.float32)
    pred_ridge = np.full(n_rows, np.nan, dtype=np.float32)
    pred_lgb = np.full(n_rows, np.nan, dtype=np.float32)

    for tr_end_s, va_st_s, va_en_s in folds:
        tr_days = np.flatnonzero((day_dates >= pd.Timestamp("2020-01-01")) & (day_dates <= pd.Timestamp(tr_end_s)))
        if len(tr_days) > 20:
            tr_days = tr_days[:-20]  # 20d purge gap
        va_days = np.flatnonzero((day_dates >= pd.Timestamp(va_st_s)) & (day_dates <= pd.Timestamp(va_en_s)))
        if len(tr_days) < 100 or len(va_days) < 20:
            continue

        sub_days = tr_days[::5]
        tr_rows = np.concatenate([np.arange(starts[d], ends[d], dtype=np.int32) for d in sub_days])
        va_rows = np.concatenate([np.arange(starts[d], ends[d], dtype=np.int32) for d in va_days])

        y_tr = y_rz[tr_rows]
        ok = np.isfinite(y_tr)
        tr_rows, y_tr = tr_rows[ok], y_tr[ok]
        X_tr = np.nan_to_num(Z[tr_rows], nan=0.0, posinf=0.0, neginf=0.0)
        X_va = np.nan_to_num(Z[va_rows], nan=0.0, posinf=0.0, neginf=0.0)

        corrs = (X_tr.T @ y_tr) / max(len(y_tr), 1)
        sgns = np.where(corrs >= 0, 1.0, -1.0).astype(np.float32)
        pred_eq[va_rows] = (X_va @ sgns) / max(len(sgns), 1)

        ridge = Ridge(alpha=1000.0)
        ridge.fit(X_tr, y_tr)
        pred_ridge[va_rows] = ridge.predict(X_va).astype(np.float32)

        model = lgb.LGBMRegressor(
            n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.7, colsample_bytree=0.7, min_child_samples=300,
            reg_alpha=1.0, reg_lambda=10.0, random_state=42, n_jobs=4, verbose=-1,
        )
        model.fit(X_tr, y_tr)
        pred_lgb[va_rows] = model.predict(X_va).astype(np.float32)

    blind_mask = (day_dates >= pd.Timestamp("2025-01-01")) & (day_dates <= pd.Timestamp("2026-11-30"))
    bounds = np.concatenate((starts, [ends[-1]])).astype(np.int64)
    out: dict[str, Any] = {"mode": mode, "n_features": len(feature_names), "models": {}}

    for mname, pred in (("equal", pred_eq), ("ridge", pred_ridge), ("lgbm", pred_lgb)):
        ic_d = rank_ic_days(pred.astype(np.float64), y_raw, bounds, 30)
        ic_m, icir_m, n_d = _day_stats(ic_d, blind_mask)
        pred_rz = _rank_zscore_day_f32(pred, starts, ends)
        ra = _signed_risk_eval(
            pred_rz, y_raw, 1.0, styles_z, style_names, ind_codes, n_inds,
            starts, ends, blind_mask, day_dates,
        )
        out["models"][mname] = {
            "blind_ic": round(ic_m, 5) if math.isfinite(ic_m) else None,
            "blind_icir": round(icir_m, 4) if math.isfinite(icir_m) else None,
            "n_days": n_d,
            "blind_ic_neut": ra.get("ic_neut") if ra.get("ok") else None,
            "blind_icir_neut": ra.get("icir_neut") if ra.get("ok") else None,
            "top10_excess_20d_bps": ra.get("top10_excess_20d_bps") if ra.get("ok") else None,
            "half_years": ra.get("half_years") if ra.get("ok") else {},
            "daily_ic": ic_d,
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    add8 = [r for r in audit["attribution"] if r.get("ok") and (r.get("ic_neut") or 0) >= 0.009]
    prod_reg = json.loads(PROD_REG_PATH.read_text(encoding="utf-8"))
    prod_exprs = {k: (REPO_MAIN / v["expression_file"]).read_text(encoding="utf-8").strip() for k, v in prod_reg.items()}

    needed = {
        "datetime", "instrument", "close", "amount", "turnover_rate_f", "ret",
        "float_cap", "industry_sw_l1", "is_trade", "not_st", "label_20d_close_to_close",
    }
    for ex in list(prod_exprs.values()) + [r["expr"] for r in add8]:
        needed.update(COL_RE.findall(ex))

    pf = pq.ParquetFile(BLIND_PANEL)
    avail = set(pf.schema_arrow.names)
    keep = sorted(needed & avail)
    print(f"[blind] loading {len(keep)}/{len(avail)} cols from {BLIND_PANEL.name} (2020-01-01 ~ 2026-11-30)...", flush=True)

    df = pq.read_table(BLIND_PANEL, columns=keep).to_pandas()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.loc[df["datetime"] >= pd.Timestamp("2020-01-01")].copy()
    df = df.sort_values(["datetime", "instrument"], kind="mergesort").set_index(["datetime", "instrument"])
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32, copy=False)

    idx_dt = df.index.get_level_values(0).to_numpy()
    change = np.flatnonzero(idx_dt[1:] != idx_dt[:-1]) + 1
    bounds = np.concatenate(([0], change, [len(idx_dt)])).astype(np.int64)
    starts, ends = bounds[:-1], bounds[1:]
    day_dates = pd.DatetimeIndex(idx_dt[starts])
    blind_mask = (day_dates >= pd.Timestamp("2025-01-01")) & (day_dates <= pd.Timestamp("2026-11-30"))

    tradable = (df["is_trade"].to_numpy(dtype=np.float32) > 0.5) & (df["not_st"].to_numpy(dtype=np.float32) > 0.5)
    y20 = df["label_20d_close_to_close"].to_numpy(dtype=np.float64, copy=True)
    y20[~tradable] = np.nan

    print(f"[blind] loaded shape={df.shape} total_days={len(starts)} blind_days={int(blind_mask.sum())} in {time.perf_counter()-t0:.1f}s", flush=True)

    styles_raw, style_names, ind_codes, ind_names = _build_daily_style_matrix(df)
    styles_z = _daily_standardize_styles(styles_raw, starts, ends)
    del styles_raw

    p_names = list(prod_exprs.keys())
    a_names = [r["name"] for r in add8]
    z_list: list[np.ndarray] = []
    for nm, ex in list(prod_exprs.items()) + [(r["name"], r["expr"]) for r in add8]:
        v = eval_factor(ex, df, operator_monitor=False).to_numpy(dtype=np.float64, copy=True)
        v[~tradable] = np.nan
        z_list.append(_rank_zscore_day_f32(v, starts, ends))
    del df
    gc.collect()
    Z = np.column_stack(z_list)
    del z_list
    y20_rz = _rank_zscore_day_f32(y20, starts, ends)

    # 1. Individual blind verification of all 8 pre-registered factors (STRICT pre-2025 sign!)
    nb = len(p_names)
    indiv_rows: list[dict[str, Any]] = []
    for j, r in enumerate(add8):
        col_i = nb + j
        sgn = float(r.get("sign", 1.0))
        res = _signed_risk_eval(
            Z[:, col_i], y20, sgn, styles_z, style_names, ind_codes, len(ind_names),
            starts, ends, blind_mask, day_dates,
        )
        val_raw = float(r["ic_raw"])
        val_neut = float(r["ic_neut"])
        ret_raw = round((res["ic_raw"] / val_raw) * 100.0, 1) if res.get("ok") and abs(val_raw) > 1e-6 else None
        ret_neut = round((res["ic_neut"] / val_neut) * 100.0, 1) if res.get("ok") and abs(val_neut) > 1e-6 else None
        rec = {
            "name": r["name"],
            "arm": r["arm"],
            "sign_pre2025": sgn,
            "val_ic_raw": val_raw,
            "val_ic_neut": val_neut,
            "val_icir_neut": r["icir_neut"],
            "blind": res,
            "retention_raw_pct": ret_raw,
            "retention_neut_pct": ret_neut,
            "expr": r["expr"],
        }
        indiv_rows.append(rec)
        if res.get("ok"):
            print(
                f"  [INDIV] {r['name']}: val_neut={val_neut:+.4f} -> blind_raw={res['ic_raw']:+.4f}({res['icir_raw']:+.2f}) "
                f"blind_neut={res['ic_neut']:+.4f}({res['icir_neut']:+.2f}) ret_neut={ret_neut}% top10={res['top10_excess_20d_bps']:+.1f}bp",
                flush=True,
            )

    # 2. Composite ML blind verification (Base 9 vs Base+r376 vs Base+8, both frozen_2024 & rolling_6m)
    ml_blind: dict[str, Any] = {}
    r376_idx = [i for i, nm in enumerate(a_names) if nm == "r376_revision_cheapness_interaction"]
    configs = [
        ("base9", list(range(nb)), p_names),
        ("plus1_r376", list(range(nb)) + [nb + r376_idx[0]], p_names + [a_names[r376_idx[0]]]),
        ("plus8_all", list(range(nb + len(a_names))), p_names + a_names),
    ]
    for mode in ("frozen_2024", "rolling_6m"):
        res_by_cfg = {}
        for cname, cols, fnames in configs:
            res_by_cfg[cname] = _blind_ml_eval(
                feature_names=fnames, Z=Z[:, cols], y_raw=y20, y_rz=y20_rz,
                day_dates=day_dates, starts=starts, ends=ends,
                styles_z=styles_z, style_names=style_names, ind_codes=ind_codes, n_inds=len(ind_names),
                mode=mode,
            )
        diffs = {}
        for cname in ("plus1_r376", "plus8_all"):
            diffs[cname] = {}
            for m in ("equal", "ridge", "lgbm"):
                bic = res_by_cfg["base9"]["models"][m]["daily_ic"]
                pic = res_by_cfg[cname]["models"][m]["daily_ic"]
                dm, dt_s, dn = _paired_t(pic, bic, blind_mask)
                diffs[cname][m] = {"delta_ic": round(dm, 5), "t_stat": round(dt_s, 2), "n_days": dn}
        # Strip daily_ic before JSON dump
        for cname in res_by_cfg:
            for m in res_by_cfg[cname]["models"]:
                res_by_cfg[cname]["models"][m].pop("daily_ic", None)
        ml_blind[mode] = {"configs": res_by_cfg, "paired_diff_vs_base9": diffs}
        print(f"\n=== BLIND ML [{mode}] (2025-01-01 ~ 2026-11-30) ===", flush=True)
        for m in ("equal", "ridge", "lgbm"):
            bm = res_by_cfg["base9"]["models"][m]
            p1 = res_by_cfg["plus1_r376"]["models"][m]
            p8 = res_by_cfg["plus8_all"]["models"][m]
            d1 = diffs["plus1_r376"][m]
            d8 = diffs["plus8_all"][m]
            print(
                f"  [{m}] base9={bm['blind_ic']:+.4f}({bm['blind_icir']:+.2f}, neut={bm['blind_ic_neut']:+.4f}) "
                f"| +r376={p1['blind_ic']:+.4f}(dIC={d1['delta_ic']:+.4f},t={d1['t_stat']:+.2f}, neut={p1['blind_ic_neut']:+.4f}) "
                f"| +8={p8['blind_ic']:+.4f}(dIC={d8['delta_ic']:+.4f},t={d8['t_stat']:+.2f}, neut={p8['blind_ic_neut']:+.4f})",
                flush=True,
            )

    payload = {
        "panel": BLIND_PANEL.name,
        "blind_window": "2025-01-01 ~ 2026-11-30",
        "blind_days": int(blind_mask.sum()),
        "individual_8": indiv_rows,
        "ml_blind": ml_blind,
    }
    REPORT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# 2025–2026 盲测一次性终审报告（8 条 Barra 存活正交因子 + ML 组合）",
        "",
        f"- 面板：`{BLIND_PANEL.name}`（仅取 `{len(keep)}` 列，盲测窗 **`2025-01-01 ~ 2026-11-30`**，`n={int(blind_mask.sum())}` 交易日，`label_20d_close_to_close`）",
        "- 纪律声明：全部 8 条因子及其多头方向（`sign_pre2025`）在 `2020–2024` 预先锁定，**盲测段零调参、零翻号、零事后筛选**。",
        "",
        "## 1. 单因子盲测表现（严格沿用 2020–2024 方向）",
        "",
        "| 因子 | Arm | Val Neut IC | Blind Raw IC (ICIR) | **Blind Neut IC (ICIR)** | 中性保留比 | Top10 20d超额(bp) | 2025H1 / 25H2 / 26H1 / 26H2 (Neut) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for rec in indiv_rows:
        b = rec["blind"]
        if not b.get("ok"):
            continue
        hy = b.get("half_years") or {}
        hy_s = " / ".join(f"{hy[k]['neut']:+.3f}" if k in hy else "—" for k in ("2025H1", "2025H2", "2026H1", "2026H2"))
        lines.append(
            f"| `{rec['name']}` | `{rec['arm']}` | {rec['val_ic_neut']:+.4f} | "
            f"{b['ic_raw']:+.4f} ({b['icir_raw']:+.2f}) | **{b['ic_neut']:+.4f} ({b['icir_neut']:+.2f})** | "
            f"{rec['retention_neut_pct']}% | {b['top10_excess_20d_bps']:+.1f} | {hy_s} |"
        )

    lines += ["", "## 2. 组合盲测增量（Base 9 线上 vs +r376 vs +8 新因子）", ""]
    for mode, label in (("frozen_2024", "冻结模型（仅用 2020–2024 训练，不重训）"), ("rolling_6m", "半年滚动重训（实盘口径，20d purge）")):
        mb = ml_blind[mode]
        lines.append(f"### `{mode}` — {label}")
        lines.append("")
        lines.append("| 模型 | Base9 Raw (Neut) | +r376 Raw (ΔIC / t) [Neut] | **+8 Raw (ΔIC / t) [Neut]** | Base9→+8 Top10 20d超额(bp) |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in ("equal", "ridge", "lgbm"):
            bm = mb["configs"]["base9"]["models"][m]
            p1 = mb["configs"]["plus1_r376"]["models"][m]
            p8 = mb["configs"]["plus8_all"]["models"][m]
            d1 = mb["paired_diff_vs_base9"]["plus1_r376"][m]
            d8 = mb["paired_diff_vs_base9"]["plus8_all"][m]
            lines.append(
                f"| `{m}` | {bm['blind_ic']:+.4f} ({bm['blind_ic_neut']:+.4f}) | "
                f"{p1['blind_ic']:+.4f} ({d1['delta_ic']:+.4f}, t={d1['t_stat']:+.2f}) [{p1['blind_ic_neut']:+.4f}] | "
                f"**{p8['blind_ic']:+.4f} ({d8['delta_ic']:+.4f}, t={d8['t_stat']:+.2f}) [{p8['blind_ic_neut']:+.4f}]** | "
                f"{bm['top10_excess_20d_bps']:+.1f} → **{p8['top10_excess_20d_bps']:+.1f}** |"
            )
        lines.append("")

    lines += [
        "## 边界",
        "- 本次盲测消费为一次性终审；未修改 `production_main` 正式库，不自动执行 `submit`。",
        "- `panel_v13` 无 `adjfactor` 除权记账调整，横向排名可比；风格暴露为 5 代理风格 + 申万一级行业哑变量线性中性化。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[blind] DONE in {time.perf_counter()-t0:.1f}s -> {REPORT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
