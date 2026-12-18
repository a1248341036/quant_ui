# -*- coding: utf-8 -*-
"""Task 1 受控 A/B：从各臂 report.json + scores.parquet 汇总必报指标（含十分位超额）。"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
WT = ROOT / ".worktrees" / "bottleneck"
RUNS = WT / "artifacts" / "alphaagent" / "stacking"
LOGS = WT / "artifacts" / "ab_logs"
PANEL = ROOT / "artifacts" / "panel" / "cache" / "panel_v12_907b32ad5f6aaa8e_all.parquet"
TAGS = ["t0_raw_mse", "t1_exw_mse", "t2_rg_mse", "t3_exw_huber", "t4_rank_lrank"]
LABEL = "label_5d_close_to_close"


def run_id_for(tag: str) -> str | None:
    log = LOGS / f"ab_{tag}.log"
    if not log.is_file():
        return None
    txt = log.read_text(encoding="utf-8", errors="ignore")
    ids = re.findall(r'"run_id"\s*:\s*"(\d{8}_\d{6})"', txt)
    return ids[-1] if ids else None


def load_labels() -> pd.DataFrame:
    t = pq.read_table(PANEL, columns=["datetime", "instrument", LABEL])
    df = t.to_pandas()
    df = df[(df["datetime"] >= "2024-01-01") & (df["datetime"] <= "2024-12-31")].copy()
    df["date"] = pd.to_datetime(df["datetime"])
    df["code"] = df["instrument"].astype(str).str.slice(0, 6)
    return df[["date", "code", LABEL]].dropna()


def decile_stats(scores: Path, labels: pd.DataFrame) -> dict:
    sc = pd.read_parquet(scores)
    sc["date"] = pd.to_datetime(sc["date"])
    sc["code"] = sc["code"].astype(str).str.zfill(6)
    df = sc.merge(labels, on=["date", "code"], how="inner")
    df = df[np.isfinite(df["score"].to_numpy()) & np.isfinite(df[LABEL].to_numpy())].copy()
    df["rank_in_day"] = df.groupby("date")["score"].rank(method="first")
    df["decile"] = np.ceil(df["rank_in_day"] / df.groupby("date")["rank_in_day"].transform("max") * 10).clip(1, 10).astype(int)
    gm = df.groupby(["date", "decile"])[LABEL].mean().unstack()
    mkt = df.groupby("date")[LABEL].mean()
    valid_days = gm.count(axis=1) == 10
    gm, mkt = gm[valid_days], mkt[valid_days]
    avg = gm.mean(axis=0)
    daily_d10 = gm[10] - mkt
    daily_d1 = gm[1] - mkt
    mono = spearmanr(np.arange(1, 11), avg.loc[1:10].to_numpy(dtype=float)).statistic
    daily_mono = gm.apply(lambda row: spearmanr(np.arange(1, 11), row.to_numpy(dtype=float)).statistic, axis=1)
    return {
        "n_days": int(len(gm)), "n_rows": int(len(df)),
        "d10_long_mean_label": float(avg.loc[10]), "d1_tail_mean_label": float(avg.loc[1]), "market_mean_label": float(mkt.mean()),
        "d10_daily_excess": float(daily_d10.mean()), "d1_daily_excess": float(daily_d1.mean()),
        "d10_minus_d1_daily": float((gm[10] - gm[1]).mean()),
        "monotonicity": float(mono), "daily_monotonicity_mean": float(daily_mono.mean()),
        "decile_mean_labels": {str(int(k)): float(v) for k, v in avg.loc[1:10].items()},
    }


def arm_metrics(tag: str, labels: pd.DataFrame) -> dict:
    rid = run_id_for(tag)
    if rid is None:
        return {"tag": tag, "status": "missing_or_running"}
    run = RUNS / rid
    rp, sp = run / "report.json", run / "scores.parquet"
    if not rp.is_file() or not sp.is_file():
        return {"tag": tag, "status": "artifacts_incomplete", "run_id": rid}
    r = json.loads(rp.read_text(encoding="utf-8"))
    oos = r.get("oos_ic_blended", {})
    gate = r.get("gate", {})
    m = gate.get("metrics", {})
    diag = gate.get("diagnostics", {})
    res = r.get("judgement_resolution", {})
    turn_daily = float(diag.get("avg_daily_side_turnover") or 0.0)
    fc = gate.get("ruler", {}).get("fee_caliber", {})
    buy = float(fc.get("buy_cost") or 0.0)
    sell = fc.get("sell_cost")
    if isinstance(sell, dict):
        sell_rate = float(sell.get("first") or 0.0)
    else:
        sell_rate = float(fc.get("sell_commission") or 0.0) + float(fc.get("stamp_duty") or 0.0)
    transfer = float(fc.get("transfer_fee") or 0.0)
    avg_fee = 0.5 * (buy + transfer + sell_rate + transfer)
    dec = decile_stats(sp, labels)
    return {
        "tag": tag, "status": "ok", "run_id": rid,
        "target_transform": r.get("target_transform"), "lgbm_objective": r.get("lgbm_objective"),
        "eval_mode": r.get("eval_mode"), "isolation": (r.get("time_isolation") or {}).get("mode") if isinstance(r.get("time_isolation"), dict) else r.get("time_isolation"),
        "folds_effective": r.get("folds_effective"),
        "oos_ic_mean": float(oos.get("ic_mean", float("nan"))), "oos_ic_ir": float(oos.get("ic_ir", float("nan"))),
        "oos_ic_n_days": oos.get("n_days"),
        "gate_passed": gate.get("passed"), "excess_annual": m.get("excess_annual"), "annual_return": m.get("annual_return"),
        "sharpe": m.get("sharpe"), "excess_sharpe": m.get("excess_sharpe"), "max_drawdown": m.get("max_drawdown"),
        "true_excess_sigma_ann": res.get("sigma_ann"), "true_z": res.get("z"), "judged": res.get("judged"),
        "avg_daily_side_turnover": turn_daily, "annual_side_turnover": turn_daily * 244.0,
        "annual_cost_est": turn_daily * 244.0 * avg_fee, "avg_fee_rate_used": avg_fee,
        "daily_overlap": m.get("daily_overlap"), "nav_days": m.get("nav_days"),
        **dec,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LOGS / "target_ab_metrics.json"))
    args = ap.parse_args()
    labels = load_labels()
    out = {}
    for tag in TAGS:
        m = arm_metrics(tag, labels)
        out[tag] = m
        if m.get("status") == "ok":
            print(f"{tag:16s} {m['run_id']} target={m['target_transform']:24s} obj={m['lgbm_objective']:10s} "
                  f"IC={m['oos_ic_mean']:.5f} IR={m['oos_ic_ir']:.4f} D10ex={m['d10_daily_excess']*100:+.4f}% "
                  f"D1ex={m['d1_daily_excess']*100:+.4f}% mono={m['monotonicity']:+.4f} "
                  f"exAnn={float(m['excess_annual'] or 0)*100:+.2f}% σ={float(m['true_excess_sigma_ann'] or 0)*100:.1f}% "
                  f"z={float(m['true_z'] or 0):+.2f} turn={m['annual_side_turnover']:.1f}x cost≈{m['annual_cost_est']*100:.2f}%")
        else:
            print(tag, m["status"])
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
