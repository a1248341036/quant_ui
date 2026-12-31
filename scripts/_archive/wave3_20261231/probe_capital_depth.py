"""实测：真实资金约束下，持仓只数 k 与可成交域超额的关系。

背景（docs/alphaagent_effect_diagnosis_20261203.md 第十二节）：
现有 `depth_curve_tradable` 的掩码是按 `capital=10万 / target_count=5` 算的**固定**掩码，
再拿去套 k=20/50/100 的曲线——掩码口径与持仓深度不一致，所以 12.1 表里
「可成交域 k 越大越好」只能当方向性证据。本脚本按 (capital, k) **成对**重算：

  tradable_mask(capital=CAPITAL, target_count=k)  ->  quantile_portfolio_metrics(
        eligibility=mask, depth_only=True, depth_ks=[k])

掩码里 `budget = capital / k`、`affordable_max_price = budget / lot_size`，
所以 k 越大预算越小、可买价格上限越低——这是必须实测的张力：
  5万/k=5  -> 1万/只 -> 100元以下
  5万/k=20 -> 2500/只 ->  25元以下
  5万/k=50 -> 1000/只 ->  10元以下

因子值来源：candidate_main 的 values/ 已被清理，改从 expressions/*.dsl 用
`alphaagent.dsl.eval.eval_factor` 重算。只取**纯技术字段**因子（不引用
funda_*/ff_*/holder_*/ann_*/dt_*/bt_*/exp_*/pred_*/mgn_*/unlock_*/ss_*/rc_*/
div_*/th_*/reg_*/inst_*/fsi_*），这样 panel 只需读约 20 个技术列。

用法：
  python scripts/probe_capital_depth.py --capital 50000 --ks 5,20,50 --limit 3
  python scripts/probe_capital_depth.py --capital 50000 --ks 5,20,50 --limit 40
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ZOO = ROOT / "artifacts/alphaagent/factorzoo/candidate_main"
PANEL = ROOT / "artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet"
REG = ZOO / "mining_candidate_registry.json"
DSL_DIR = ZOO / "expressions"

# 技术面字段白名单：命中即认为该因子可在窄 panel 上重算
TECH_COLS = {
    "open", "close", "high", "low", "vwap",
    "adj_open", "adj_close", "adj_high", "adj_low", "adj_vwap",
    "volume", "amount", "ret", "turnover_rate", "turnover_rate_f",
    "float_cap", "tot_cap", "volume_ratio", "industry_sw_l1",
}
# 执行/掩码必需列（tradable_mask + build_limit_flags + am20）
EXEC_COLS = {"is_trade", "not_st", "is_st"}
LABEL_COLS = {
    "label_1d_open_to_open", "label_1d_close_to_close",
    "label_5d_close_to_close", "label_20d_close_to_close",
}


def scan_expressions() -> dict[str, dict]:
    """返回 {name: {"expr":..., "cols": set, "tech_only": bool}}。"""
    out = {}
    for p in sorted(glob.glob(os.path.join(DSL_DIR, "*.dsl"))):
        name = os.path.basename(p)[:-4]
        s = open(p, encoding="utf-8").read()
        cols = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", s))
        out[name] = {"expr": s, "cols": cols, "tech_only": cols <= TECH_COLS}
    return out


def build_panel(end: str, need: list[str]):
    t0 = time.time()
    cols = ["datetime", "instrument"] + sorted(need)
    pc = pd.read_parquet(PANEL, columns=cols)
    pc = pc[pc["datetime"] <= pd.Timestamp(end)].reset_index(drop=True)
    panel = pc.drop(columns=["datetime", "instrument"])
    panel.index = pd.MultiIndex.from_arrays(
        [pc["datetime"].to_numpy(), pc["instrument"].to_numpy()],
        names=["datetime", "instrument"],
    )
    print("[panel] %d 行 / %d 列, %.1f MB, %.1fs"
          % (len(panel), panel.shape[1], panel.memory_usage(deep=False).sum() / 1e6,
             time.time() - t0))
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=50000.0)
    ap.add_argument("--ks", default="5,20,50")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--min-am20", type=float, default=5_000_000.0)
    ap.add_argument(
        "--fix-mask-k", type=int, default=0,
        help="实验 A：掩码固定用该 target_count 计算，depth_ks 仍取 --ks 全部档位。"
             "这样基准池与可选池都不变，只有 k 变，才能隔离深度效应。"
             "留 0 则按 (capital,k) 成对生成（不可比，见文档 12.10）。",
    )
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    reg = json.load(open(REG, encoding="utf-8"))
    exprs = scan_expressions()
    print("[dsl] %d 个表达式，其中纯技术字段 %d 个"
          % (len(exprs), sum(1 for v in exprs.values() if v["tech_only"])))

    # 选因子：有 engine_gate 真值 + 纯技术字段 + 表达式存在
    cand = []
    for name, it in reg.items():
        m = it.get("metrics") or {}
        eg = m.get("engine_gate")
        if not isinstance(eg, dict):
            continue
        e = exprs.get(name)
        if not e or not e["tech_only"]:
            continue
        cand.append((name, eg.get("excess_annual"), m.get("label_col")))
    # 按 engine_gate 真值排序做分层取样（正负各半），先保真伪可判定
    cand.sort(key=lambda x: (x[1] is None, x[1]))
    picks = cand[: args.limit]
    print("[pick] 纯技术候选 %d 个，本轮取 %d: %s"
          % (len(cand), len(picks), [p[0] for p in picks]))

    need = set()
    for name, _, _ in picks:
        need |= exprs[name]["cols"]
    need |= EXEC_COLS | LABEL_COLS | {"open", "close", "amount"}
    panel = build_panel(args.end, list(need))

    from alphaagent.dsl.eval import eval_factor
    from alphaagent.factor.metrics import quantile_portfolio_metrics
    from alphaagent.factor.metrics.tradable import tradable_mask

    out = []
    for name, eg_ex, label_col in picks:
        lbl = label_col if label_col in panel.columns else "label_1d_open_to_open"
        if lbl not in panel.columns:
            print("  跳过 %s: panel 缺 %s" % (name, lbl))
            continue
        label = panel[lbl]
        t0 = time.time()
        try:
            fv = eval_factor(exprs[name]["expr"], panel)
        except Exception as exc:  # noqa: BLE001
            print("  跳过 %s: eval 失败 %s: %s" % (name, type(exc).__name__, exc))
            continue
        fv = pd.Series(np.asarray(fv, dtype=np.float64), index=panel.index)
        t_eval = time.time() - t0
        rec = {"factor": name, "eg_excess_ann": eg_ex, "label": lbl,
               "eval_secs": round(t_eval, 1), "k": {}}
        if args.fix_mask_k:
            # 实验 A：一次算掩码，所有 k 共用 -> 基准池/可选池固定，只变 k
            t1 = time.time()
            mask, diag = tradable_mask(
                panel, capital=args.capital, target_count=args.fix_mask_k,
                lot_size=100, min_am20_yuan=args.min_am20,
            )
            elig = mask.to_numpy(dtype=bool)
            sub = quantile_portfolio_metrics(
                fv, label, cost_bps=0.0, holding_days=1,
                depth_ks=ks, eligibility=elig, depth_only=True,
            )
            for k in ks:
                row = next((r for r in (sub.get("depth_curve") or []) if r.get("k") == k), {})
                rec["k"]["k%d" % k] = {
                    "gross": row.get("gross_excess_ann"),
                    "avg_names": row.get("avg_names"),
                    "turnover": row.get("avg_rebalance_turnover"),
                    "coverage": diag.get("coverage"),
                    "max_price": diag.get("affordable_max_price"),
                    "secs": round(time.time() - t1, 1),
                }
                print("  %-30s k=%-3d gross=%9s names=%-6s (掩码固定k=%d cov=%.3f 上限=%s)"
                      % (name[:30], k,
                         ("%.4f" % row["gross_excess_ann"]) if row.get("gross_excess_ann") is not None else "n/a",
                         row.get("avg_names"), args.fix_mask_k, diag.get("coverage") or 0,
                         diag.get("affordable_max_price")))
            out.append(rec)
            continue
        for k in ks:
            t1 = time.time()
            mask, diag = tradable_mask(
                panel, capital=args.capital, target_count=k, lot_size=100,
                min_am20_yuan=args.min_am20,
            )
            sub = quantile_portfolio_metrics(
                fv, label, cost_bps=0.0, holding_days=1,
                depth_ks=[k], eligibility=mask.to_numpy(dtype=bool), depth_only=True,
            )
            row = next((r for r in (sub.get("depth_curve") or []) if r.get("k") == k), {})
            rec["k"]["k%d" % k] = {
                "gross": row.get("gross_excess_ann"),
                "avg_names": row.get("avg_names"),
                "turnover": row.get("avg_rebalance_turnover"),
                "coverage": diag.get("coverage"),
                "max_price": diag.get("affordable_max_price"),
                "reject_reason": diag.get("reject_reason"),
                "secs": round(time.time() - t1, 1),
            }
            print("  %-30s k=%-3d gross=%9s names=%-6s cov=%.3f 上限=%-8s %.1fs"
                  % (name[:30], k,
                     ("%.4f" % row["gross_excess_ann"]) if row.get("gross_excess_ann") is not None else "n/a",
                     row.get("avg_names"), diag.get("coverage") or 0,
                     diag.get("affordable_max_price"), time.time() - t1))
        out.append(rec)

    suffix = ("_fixk%d" % args.fix_mask_k) if args.fix_mask_k else ""
    dst = ROOT / ("_probe_capital_depth_%d%s.json" % (int(args.capital), suffix))
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n[done] %d 个因子 -> %s" % (len(out), dst.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
