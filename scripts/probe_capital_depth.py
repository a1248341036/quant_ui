"""实测：真实资金约束下，持仓只数 k 与可成交域超额的关系。

背景（docs/alphaagent_effect_diagnosis_20261203.md 第十二节）：
现有 `depth_curve_tradable` 的掩码是按 `capital=10万 / target_count=5` 算的固定掩码，
再拿去套 k=20/50/100 的曲线——口径不一致。本脚本按 (capital, k) 成对重算：

  tradable_mask(capital=CAPITAL, target_count=k)  ->  quantile_portfolio_metrics(
        eligibility=mask, depth_only=True, depth_ks=[k])

掩码里 `budget = capital / k`、`affordable_max_price = budget / lot_size`，
所以 k 越大预算越小、可买价格上限越低——这是必须实测的张力。

用法：
  python _probe_capital_depth.py --capital 50000 --ks 5,20,50 --limit 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ZOO = ROOT / "artifacts/alphaagent/factorzoo/candidate_main"
PANEL = ROOT / "artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet"
REG = ZOO / "mining_candidate_registry.json"


def build_panel_frame(end: str = "2025-12-31"):
    """读 panel 投影列，建立与 zoo 行序的对齐映射。"""
    t0 = time.time()
    cols = ["datetime", "instrument", "open", "close", "amount", "turnover_rate",
            "label_1d_open_to_open", "label_1d_close_to_close",
            "label_5d_close_to_close", "label_20d_close_to_close"]
    pc = pd.read_parquet(PANEL, columns=cols)
    pc = pc[pc["datetime"] <= pd.Timestamp(end)].reset_index(drop=True)
    pc["key"] = pc["datetime"].astype(str) + "|" + pc["instrument"].astype(str)

    rows = pd.read_parquet(ZOO / "index/rows.parquet", columns=["row_id", "datetime", "instrument"])
    rows["key"] = rows["datetime"].astype(str) + "|" + rows["instrument"].astype(str)
    m = pc[["key"]].merge(rows[["key", "row_id"]], on="key", how="left")
    zoo_row = m["row_id"].to_numpy()

    panel = pc.drop(columns=["key", "datetime", "instrument"])
    panel.index = pd.MultiIndex.from_arrays(
        [pc["datetime"].to_numpy(), pc["instrument"].to_numpy()],
        names=["datetime", "instrument"],
    )
    print("[panel] %d 行 / %d 列, zoo 覆盖率 %.4f, %.1fs"
          % (len(panel), panel.shape[1], 1.0 - np.isnan(zoo_row).mean(), time.time() - t0))
    return panel, zoo_row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=50000.0)
    ap.add_argument("--ks", default="5,20,50")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--end", default="2025-12-31")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    reg = json.load(open(REG, encoding="utf-8"))
    # 只取 metric 完整、label 为 1d_open_to_open 的候选，先跑 limit 个
    picks = []
    for name, it in reg.items():
        m = it.get("metrics") or {}
        if not isinstance(m.get("engine_gate"), dict):
            continue
        if m.get("label_col") != "label_1d_open_to_open":
            continue
        picks.append((name, m["engine_gate"].get("excess_annual")))
        if len(picks) >= args.limit:
            break
    print("[pick] %d 个因子: %s" % (len(picks), [p[0] for p in picks]))

    panel, zoo_row = build_panel_frame(args.end)

    from alphaagent.factor.metrics import quantile_portfolio_metrics
    from alphaagent.factor.metrics.tradable import tradable_mask
    from alphaagent.factor.zoo.zoo import FactorZoo

    zoo = FactorZoo.open(ZOO)
    label = panel["label_1d_open_to_open"] if "label_1d_open_to_open" in panel.columns else None
    if label is None:
        print("!! panel 缺 label_1d_open_to_open", file=sys.stderr)
        return 2

    out = []
    for name, eg_ex in picks:
        try:
            vals_full = zoo.read_factor(name)
        except KeyError as exc:
            print("  跳过 %s: %s" % (name, exc))
            continue
        if np.isnan(zoo_row).any():
            v = np.full(len(panel), np.nan, dtype=np.float64)
            ok = ~np.isnan(zoo_row)
            v[ok] = vals_full[zoo_row[ok].astype(np.int64)]
        else:
            v = vals_full[zoo_row.astype(np.int64)].astype(np.float64)
        factor = pd.Series(v, index=panel.index, name=name)

        rec = {"factor": name, "eg_excess_ann": eg_ex}
        for k in ks:
            t1 = time.time()
            mask, diag = tradable_mask(
                panel, capital=args.capital, target_count=k, lot_size=100,
                min_am20_yuan=5_000_000.0,
            )
            sub = quantile_portfolio_metrics(
                factor, label, cost_bps=0.0, holding_days=1,
                depth_ks=[k], eligibility=mask.to_numpy(dtype=bool), depth_only=True,
            )
            row = next((r for r in (sub.get("depth_curve") or []) if r.get("k") == k), {})
            rec["k%d" % k] = {
                "gross": row.get("gross_excess_ann"),
                "avg_names": row.get("avg_names"),
                "turnover": row.get("avg_rebalance_turnover"),
                "coverage": diag.get("coverage"),
                "max_price": diag.get("affordable_max_price"),
                "secs": round(time.time() - t1, 1),
            }
            print("  %-26s k=%-3d gross=%8s avg_names=%-6s cov=%.3f 价上限=%-7s %.1fs"
                  % (name[:26], k, ("%.4f" % row["gross_excess_ann"]) if row.get("gross_excess_ann") is not None else "n/a",
                     row.get("avg_names"), diag.get("coverage") or 0,
                     diag.get("affordable_max_price"), time.time() - t1))
        out.append(rec)

    dst = ROOT / ("_probe_capital_depth_%d.json" % int(args.capital))
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n[done] -> %s" % dst.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
