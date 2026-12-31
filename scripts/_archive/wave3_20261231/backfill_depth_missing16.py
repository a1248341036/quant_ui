#!/usr/bin/env python
"""动作②：重算 16 个缺 `depth_curve_tradable` 的存量候选（补上最后一块）。

## 背景

`docs/alphaagent_effect_diagnosis_20261203.md` §13.1 已把 **136/152** 的深度曲线
摊平回填（零重算）。剩下 **16 个**是真正缺曲线的——它们全部在
**2026-09-11 之前**入库，而「可成交域透镜」（`plugins.py:486-543`）是那一天之后
才上线的。

这 16 个里只有 4 个带 `error: insufficient_distinct_values`，另外 **12 个
`available=1.0`、无报错、纯粹是当时没有这个字段**。

## 口径（复刻 `plugins.py:486-543`，与存量曲线同源）

1. `eval_factor(expr, panel)` → factor
2. `mask_st_values` → ST 置 NaN
3. transforms：`cross_sectional_winsorize(lower_pct=1, upper_pct=99)` +
   `cross_sectional_zscore`（train_screen 的两条，见 `profile.py`）
4. `tradable_mask(panel, capital=GATE_CAPITAL=100000, target_count=GATE_TOP_N=5,
   lot_size=LOT_SIZE=100, min_am20_yuan=GATE_MIN_AM20_YUAN=5e6)`
5. `quantile_portfolio_metrics(..., depth_ks=(5,10,20,50,100),
   eligibility=mask, depth_only=True)` → `depth_curve` 即 `depth_curve_tradable`

`holding_days` 取 label_col 里第一个数字组（`engine.py:150-160`）：
`label_20d_*` → 20，`label_1d_*` → 1。

## ⚠ 口径警示

这 16 个的 `budget_per_name = 100000/5 = 20000`，**与现行 5 万实盘资本不同**。
补曲线只是让深度门能判读，不是 5 万口径结论。

## 用法

    .venv\\Scripts\\python.exe scripts\\backfill_depth_missing16.py            # dry-run
    .venv\\Scripts\\python.exe scripts\\backfill_depth_missing16.py --apply
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet"
REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"

MISSING = [
    "conc_ent_piecewise", "conc_gate_volshrunk", "conclvl_unstarted_diverge",
    "funda_ocfps_x_price_blend3p_cd5_ema3", "funda_oqual_x_lhbuy_gate_t90",
    "gaprank60_x_turn120_w25_x_volume", "holder_conc_x_price_div_v5",
    "holderlock_x_vol_ratio", "illiq_x_vwapprem_div_sm3", "ov_gap_w20_q05_e3",
    "ovdiv_div17_wnsz_neut", "ovdiv_sub_szneut_wma20", "ovdiv_vwap_wma20_noms",
    "peakclear_mom10_pw", "predsurp_x_lowattn_gate", "vp_corr_x_roe_grouprank",
]

BASE_COLS = [
    "open", "high", "low", "close", "amount", "turnover_rate", "volume",
    "is_trade", "not_st", "is_st",
    "adj_open", "adj_close", "adj_high", "adj_low", "adj_vwap", "vwap",
    "ret", "turnover_rate_f", "volume_ratio", "float_cap", "tot_cap",
    "industry_sw_l1", "style_state",
]


def _fields(exprs) -> set[str]:
    out: set[str] = set()
    for txt in exprs:
        for tok in (txt.replace("(", " ").replace(")", " ")
                       .replace(",", " ").replace("\n", " ").split()):
            if tok.startswith("$") and len(tok) > 1:
                out.add(tok[1:])
    return out


def _holding_days(label_col: str | None) -> int:
    """复刻 engine.py:150-160：label_col 里第一个数字组。"""
    digits = ""
    for ch in str(label_col or ""):
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    return max(1, int(digits) if digits else 1)


def _load_panel(cols: list[str], end: str) -> pd.DataFrame:
    import pyarrow.parquet as pq

    have = set(pq.read_schema(PANEL).names)
    keep = ["datetime", "instrument"] + [c for c in cols if c in have and c not in ("datetime", "instrument")]
    raw = pd.read_parquet(PANEL, columns=keep)
    raw = raw[raw["datetime"] <= pd.Timestamp(end)].reset_index(drop=True)
    panel = raw.drop(columns=["datetime", "instrument"])
    panel.index = pd.MultiIndex.from_arrays(
        [raw["datetime"].to_numpy(), raw["instrument"].to_numpy()],
        names=["datetime", "instrument"],
    )
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--only", default="", help="逗号分隔，只跑其中几个（冒烟）")
    args = ap.parse_args()

    from alphaagent.dsl.eval import eval_factor
    from alphaagent.factor.evaluation.context import EvaluationContext
    from alphaagent.factor.evaluation.plugins import get_transform
    from alphaagent.factor.evaluation.profile import default_evaluation_profiles
    from alphaagent.factor.metrics import quantile_portfolio_metrics
    from alphaagent.factor.metrics.tradable import tradable_mask
    from alphaagent.factor.mining.infra.registry_io import (
        load_mining_registry, save_mining_registry,
    )
    from core import trading_config

    targets = [t.strip() for t in args.only.split(",") if t.strip()] or MISSING

    reg = load_mining_registry(REGISTRY)
    todo = []
    for uid in targets:
        e = reg.get(uid)
        if not isinstance(e, dict):
            print("  ! 不在 registry: %s" % uid)
            continue
        if not (e.get("expr") or "").strip():
            print("  ! 无 expr: %s" % uid)
            continue
        todo.append((uid, e))
    print("待处理 %d 个候选" % len(todo), flush=True)

    # label 列全部收集
    label_cols = {(e.get("eval_label") or "label_1d_open_to_open") for _, e in todo}
    need = set(BASE_COLS) | _fields([e["expr"] for _, e in todo]) | label_cols
    print("载入 panel ...", flush=True)
    t0 = time.time()
    panel = _load_panel(sorted(need), args.end)
    print("  %d 行 / %d 列 (%.1fs)" % (len(panel), panel.shape[1], time.time() - t0), flush=True)

    profs = default_evaluation_profiles()
    prof = profs.get("train_screen")
    transforms = list(getattr(prof, "transforms", []) or [])

    print("算 tradable_mask（capital=%.0f target_count=%d lot=%d min_am20=%.0f）... "
          % (trading_config.GATE_CAPITAL, trading_config.GATE_TOP_N,
             trading_config.LOT_SIZE, trading_config.GATE_MIN_AM20_YUAN), flush=True)
    t0 = time.time()
    mask, mdiag = tradable_mask(
        panel,
        capital=float(trading_config.GATE_CAPITAL),
        target_count=int(trading_config.GATE_TOP_N),
        lot_size=int(trading_config.LOT_SIZE),
        min_am20_yuan=float(trading_config.GATE_MIN_AM20_YUAN),
    )
    elig = np.asarray(mask, dtype=bool)
    print("  可成交比例 %.3f  (%.1fs)" % (elig.mean(), time.time() - t0), flush=True)
    print("  diag: %s" % json.dumps({k: v for k, v in (mdiag or {}).items()
                                     if isinstance(v, (int, float, str, bool))},
                                    ensure_ascii=False)[:220], flush=True)

    results: list[dict] = []
    t_all = time.time()
    for i, (uid, e) in enumerate(todo, 1):
        label_col = e.get("eval_label") or "label_1d_open_to_open"
        rec = {"factor": uid, "label_col": label_col,
               "holding_days": _holding_days(label_col)}
        t1 = time.time()
        try:
            if label_col not in panel.columns:
                raise KeyError("panel_missing_label:%s" % label_col)
            raw = eval_factor(e["expr"], panel, operator_monitor=False)
            if not isinstance(raw, pd.Series):
                raise TypeError("factor_output_must_be_series")
            arr = np.asarray(raw, dtype=np.float64)
            if np.isfinite(arr).sum() < 1000:
                raise ValueError("insufficient_finite:%d" % int(np.isfinite(arr).sum()))
            factor = pd.Series(arr, index=panel.index, name=uid, dtype=np.float32)
            try:
                # engine.py:23 把 st_mask.mask_values 别名成 mask_st_values
                from alphaagent.factor.metrics.st_mask import mask_values as _mask_st
                factor = _mask_st(factor, panel, asset_type="stock")
            except Exception:  # noqa: BLE001 — 与 engine 的 fail-open 一致
                pass
            ctx = EvaluationContext(
                panel=panel, factor=factor, label=panel[label_col], profile=prof,
                factor_name=uid, label_holding_days=rec["holding_days"],
            )
            for item in transforms:
                get_transform(str(item["plugin"]))(ctx, dict(item.get("params") or {}))
            sub = quantile_portfolio_metrics(
                ctx.factor, ctx.label,
                n_groups=10, min_stocks=30, cost_bps=0.0,
                direction=None, holding_days=rec["holding_days"],
                depth_ks=(5, 10, 20, 50, 100),
                eligibility=elig, depth_only=True,
            )
            curve = sub.get("depth_curve")
            if not isinstance(curve, list) or not curve:
                raise ValueError("empty_depth_curve")
            rec.update({"ok": True, "curve": curve})
            k5 = next((r.get("net_excess_ann") for r in curve
                       if isinstance(r, dict) and r.get("k") == 5), None)
            rec["k5"] = k5
            print("  [%2d/%2d] %-42s k5=%s (%.1fs)" % (
                i, len(todo), uid[:42],
                ("%+.4f" % k5) if k5 is not None else "n/a", time.time() - t1), flush=True)
        except Exception as exc:  # noqa: BLE001
            rec.update({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                        "trace": traceback.format_exc()[-400:]})
            print("  [%2d/%2d] %-42s ERROR %s" % (i, len(todo), uid[:42],
                                                   rec["error"][:80]), flush=True)
        rec["secs"] = round(time.time() - t1, 1)
        results.append(rec)

    ok = [r for r in results if r.get("ok")]
    print("\n完成：%d 成功 / %d，用时 %.1f 分钟" % (len(ok), len(results), (time.time() - t_all) / 60))

    if not args.apply:
        print("[dry-run] 未写盘。加 --apply 写入 registry。")
        return 0
    if not ok:
        print("没有可用结果，不写盘。")
        return 0

    ts = time.strftime("%Y%m%d-%H%M%S")
    backup = REGISTRY.with_name(REGISTRY.name + ".bak-depthfill16-" + ts)
    shutil.copy2(REGISTRY, backup)
    print("已备份 -> %s" % backup.name)

    written = 0
    for rec in ok:
        uid = rec["factor"]
        entry = reg.get(uid) or {}
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        qp = metrics.get("quantile_portfolio")
        if not isinstance(qp, dict):
            qp = {}
        qp["depth_curve_tradable"] = rec["curve"]
        flat = {}
        for row in rec["curve"]:
            if isinstance(row, dict) and isinstance(row.get("k"), int):
                v = row.get("net_excess_ann")
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fv):
                    flat[f"k{row['k']}"] = fv
        if flat:
            qp["tradable_depth_excess"] = flat
        metrics["quantile_portfolio"] = qp
        entry["metrics"] = metrics
        reg[uid] = entry
        written += 1
    save_mining_registry(REGISTRY, reg)
    print("已写入 %d 个候选的 depth_curve_tradable + tradable_depth_excess" % written)

    reg2 = load_mining_registry(REGISTRY)
    n_curve = sum(1 for e in reg2.values()
                  if isinstance(e, dict)
                  and isinstance(((e.get("metrics") or {}).get("quantile_portfolio") or {})
                                 .get("depth_curve_tradable"), list))
    n_flat = sum(1 for e in reg2.values()
                 if isinstance(e, dict)
                 and isinstance(((e.get("metrics") or {}).get("quantile_portfolio") or {})
                                .get("tradable_depth_excess"), dict))
    print("自检：depth_curve_tradable %d/%d   tradable_depth_excess %d/%d"
          % (n_curve, len(reg2), n_flat, len(reg2)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
