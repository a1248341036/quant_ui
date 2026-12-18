# -*- coding: utf-8 -*-
"""Task 1 最优臂 vs raw 基线：四窗引擎回测（probe_postfix.run_default 同口径）+ 配对日差 HAC。

口径：main 当前默认 no_trade_band=0.25、adjust_corporate_actions=True、panel is_st；
资本10万、top_n=10、daily、amount_q=0、min_am20=500万、slippage=0、buffer=0.5、
max_participation=0.1；面板换用当前可用 panel_v12（probe_ec_engine 原写死 v11 路径不存在）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "artifacts" / "_tmp"))
import probe_postfix as PF  # noqa: E402
import probe_ec_engine as P  # noqa: E402

WT = ROOT / ".worktrees" / "bottleneck"
RUNS = WT / "artifacts" / "alphaagent" / "stacking"
P.PANEL = Path(r"D:\Quant\quant_ui\artifacts\panel\cache\panel_v12_907b32ad5f6aaa8e_all.parquet")
WINDOWS = list(P.WINDOWS)


def load_scores(path: Path) -> pd.DataFrame:
    s = pd.read_parquet(path)
    s["date"] = pd.to_datetime(s["date"])
    s["code"] = s["code"].astype(str).str.zfill(6)
    return s.pivot_table(index="date", columns="code", values="score", aggfunc="last").sort_index()


def one_arm(frame, wide_all: pd.DataFrame, start: str, end: str) -> dict:
    wide = P.align_codes(wide_all, frame)
    wide = wide.loc[(wide.index >= start) & (wide.index <= end)]
    res = PF.run_default(frame, wide, start, end)
    nav = res["nav"] if isinstance(res["nav"], pd.Series) else pd.Series(
        np.asarray(res["nav"], dtype=float), index=pd.to_datetime(res["dates"]))
    bench = res.get("bench")
    b = bench.reindex(nav.index) if isinstance(bench, pd.Series) else pd.Series(np.asarray(bench, dtype=float), index=nav.index)
    exc = (nav.pct_change() - b.pct_change()).dropna()
    ann_ex, se_ex, z = PF.zscore(exc)
    m = res.get("metrics") or {}
    tr = res.get("trades")
    tr = tr if isinstance(tr, pd.DataFrame) else pd.DataFrame(tr or [])
    det = res.get("trades_detail") or []
    fee = float(np.nansum([float(d.get("fee") or 0.0) for d in det]))
    years = len(nav) / 244.0
    bench_ann = float(b.iloc[-1] / b.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    return {
        "days": int(len(nav)), "T": float(years),
        "annual_return": m.get("年化收益"), "excess_annual": m.get("超额年化"), "excess_annual_raw": float(ann_ex),
        "bench_annual": float(bench_ann), "sharpe": m.get("夏普"),
        "max_drawdown": m.get("最大回撤"), "turnover": float(pd.to_numeric(tr.get("turnover"), errors="coerce").mean()),
        "annual_cost_exact": float((fee / P.BASE["capital"]) / years) if years > 0 else np.nan,
        "sigma": float(np.asarray(exc).std(ddof=1) * np.sqrt(244.0)), "se": float(se_ex), "z": float(z),
        "avg_hold": float(pd.to_numeric(tr.get("num_hold"), errors="coerce").mean()),
        "_exc": exc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", default=str(WT / "artifacts" / "ab_logs" / "target_ab_4window.json"))
    args = ap.parse_args()
    w0 = load_scores(RUNS / args.baseline / "scores.parquet")
    w1 = load_scores(RUNS / args.candidate / "scores.parquet")
    print(f"baseline={args.baseline} candidate={args.candidate} panel={P.PANEL.name}", flush=True)
    rows = []
    for label, start, end in WINDOWS:
        t0 = time.time()
        frame = P.load_frame(start, end)
        a = one_arm(frame, w0, start, end)
        b = one_arm(frame, w1, start, end)
        ea, eb = a.pop("_exc"), b.pop("_exc")
        idx = ea.index.intersection(eb.index)
        d = eb.reindex(idx) - ea.reindex(idx)
        mu, ann_d, t_hac = P.hac_t(d, lag=P.HAC_L)
        row = {"window": label, "start": start, "end": end, "baseline": a, "candidate": b,
               "diff_daily": float(mu), "diff_annual_raw": float(ann_d), "diff_hac_t": float(t_hac),
               "diff_days": int(len(d)),
               "diff_win_rate": float((d > 0).mean()) if len(d) else float("nan")}
        rows.append(row)
        print(f"[{label}] {time.time()-t0:.0f}s days {a['days']}/{b['days']} "
              f"超额 {a['excess_annual']*100:+.2f}% -> {b['excess_annual']*100:+.2f}% (差 {row['diff_annual_raw']*100:+.2f}pp, HAC t {t_hac:+.2f}) "
              f"年化 {a['annual_return']*100:+.2f}% -> {b['annual_return']*100:+.2f}% "
              f"σ {a['sigma']*100:.1f}/{b['sigma']*100:.1f}% z {a['z']:+.2f}/{b['z']:+.2f} "
              f"turn {a['turnover']:.3f}/{b['turnover']:.3f} cost {a['annual_cost_exact']*100:.2f}/{b['annual_cost_exact']*100:.2f}%", flush=True)
        del frame
    positive = sum(1 for r in rows if (r["diff_annual_raw"] or 0) > 0)
    out = {"baseline": args.baseline, "candidate": args.candidate, "panel": str(P.PANEL),
           "windows": rows, "n_windows": len(rows), "diff_positive_windows": positive}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"positive diff windows {positive}/{len(rows)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
