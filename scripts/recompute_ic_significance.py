# -*- coding: utf-8 -*-
"""从 `oos_pool_ic.parquet` 回算某个 run 的池化 IC 显著性，并与 `report.json` 里记的对账。

为什么需要这个脚本
    §70.244（缺陷 NH）把日频 IC 的 `z` 从 `mean/std·√n_days` 换成 Bartlett-HAC
    （尊重 `--label-days h` 造成的标签重叠）。但当时**存量 run 的新 `z` 不可回算**：
    `oos_pool.parquet` 只有分数没有标签，复核要另取面板标签，而重新成组会改变参与天数
    （同一批分数上 361 天 vs 307 天）⇒「回算的 z」与「run 里记的 z」不是同一个量。

    §70.245 的处置是把 `ic_significance` 的**输入**（逐日 IC 序列）落成
    `oos_pool_ic.parquet`。于是回算只需要一个文件 + `label_days`，不需要面板、不需要
    重建折、不受成组门槛影响。判据由本脚本给：**能逐位对上就说明这条 z 可审计**。

判读规则
    · 缺 `oos_pool_ic.parquet` ⇒ 该 run 落在 §70.245 之前，**口径未知**，退出码 2、不出数。
    · 缺 `report.json` / 缺 `label_days` ⇒ 同样退出码 2（没有 horizon 就没有 `lags`）。
    · 回算值与落盘值不一致 ⇒ 退出码 1（说明落盘序列与报出来的 z 不同源，是 bug）。
    · 一致 ⇒ 退出码 0，打印「可审计」与两个 z（HAC / iid）。

用法
    .venv\\Scripts\\python.exe scripts\\recompute_ic_significance.py 20261212_020929
    .venv\\Scripts\\python.exe scripts\\recompute_ic_significance.py --all
    .venv\\Scripts\\python.exe scripts\\recompute_ic_significance.py --all --limit 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaagent.factor.stacking import ic_significance  # noqa: E402

RUNS_DIR = ROOT / "artifacts" / "alphaagent" / "stacking"
IC_FILE = "oos_pool_ic.parquet"
TOL = 1e-9
_COMPARE_KEYS = ("ic_mean", "n_days", "z", "z_iid", "variance_inflation")


def _resolve(target: str) -> Path:
    p = Path(target)
    if p.is_dir():
        return p
    cand = RUNS_DIR / target
    if cand.is_dir():
        return cand
    raise SystemExit(f"找不到 run 目录：{target}（既不是目录，也不在 {RUNS_DIR} 下）")


def _load_report(run_dir: Path) -> dict | None:
    path = run_dir / "report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def audit(run_dir: Path) -> dict:
    """返回 {run, status, ...}；status ∈ ok / caliber_unknown / mismatch。"""
    run = run_dir.name
    ic_path = run_dir / IC_FILE
    report = _load_report(run_dir)
    if report is None:
        return {"run": run, "status": "caliber_unknown", "reason": "无 report.json"}
    if not ic_path.exists():
        return {"run": run, "status": "caliber_unknown",
                "reason": f"无 {IC_FILE}（落在 §70.245 之前，序列未落盘）"}
    horizon = report.get("label_days")
    if not isinstance(horizon, int) or horizon < 1:
        return {"run": run, "status": "caliber_unknown",
                "reason": f"report.label_days 不可用（{horizon!r}）⇒ 无法定 HAC lags"}
    recorded = (report.get("oos_pool") or {}).get("pooled_ic")
    if not isinstance(recorded, dict):
        return {"run": run, "status": "caliber_unknown", "reason": "report 无 oos_pool.pooled_ic"}

    frame = pd.read_parquet(ic_path)
    pooled = frame[frame["fold_id"] < 0]
    if not len(pooled):
        return {"run": run, "status": "caliber_unknown", "reason": "落盘序列无池化行（fold_id<0）"}
    series = pd.Series(
        pooled["ic"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(pooled["date"])),
    ).sort_index()
    # 截面宽度（缺陷 NU，§70.260）：`n_used` 只在 2026-12-12 之后的 run 里有，
    # 老文件缺列 ⇒ widths=None（宽度读数记「没测到」，不参与对账、也不编一个值）
    widths = None
    if "n_used" in pooled.columns:
        widths = pd.Series(
            pooled["n_used"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(pd.to_datetime(pooled["date"])),
        ).sort_index()
    recomputed = ic_significance(series, horizon_days=horizon, widths=widths)

    diffs: dict[str, tuple[float, float]] = {}
    for key in _COMPARE_KEYS:
        a, b = recomputed.get(key), recorded.get(key)
        if a is None or b is None:
            if (a is None) != (b is None):
                diffs[key] = (float("nan") if a is None else float(a),
                              float("nan") if b is None else float(b))
            continue
        if not np.isclose(float(a), float(b), rtol=0.0, atol=TOL):
            diffs[key] = (float(a), float(b))

    return {
        "run": run,
        "status": "ok" if not diffs else "mismatch",
        "label_days": horizon,
        "n_days_recomputed": recomputed["n_days"],
        "n_days_recorded": recorded.get("n_days"),
        "z_hac": recomputed["z"],
        "z_iid": recomputed["z_iid"],
        "vif": recomputed["variance_inflation"],
        "width_min": recomputed["width_min"],
        "width_median": recomputed["width_median"],
        "n_below_readable": recomputed["n_below_readable"],
        "readable_ratio": recomputed["readable_ratio"],
        "diffs": diffs,
    }


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:+.4f}"
    return str(v)


def _print_one(res: dict) -> None:
    run = res["run"]
    if res["status"] == "caliber_unknown":
        print(f"[口径未知] {run}：{res['reason']}")
        return
    head = (
        f"{'[可审计]' if res['status'] == 'ok' else '[不一致]'} {run}"
        f"  label_days={res['label_days']}  n_days={res['n_days_recomputed']}"
        f"（落盘 {res['n_days_recorded']}）"
        f"  z={_fmt(res['z_hac'])}  z_iid={_fmt(res['z_iid'])}  VIF={_fmt(res['vif'])}"
    )
    print(head)
    if res.get("n_below_readable") is not None:
        print(
            f"    截面宽度：最小 {res['width_min']} / 中位 {res['width_median']}"
            f"  窄于可读线的天 {res['n_below_readable']}"
            f"（readable_ratio={res['readable_ratio']:.3f}）"
        )
    for key, (a, b) in (res.get("diffs") or {}).items():
        print(f"    不一致 {key}: 回算 {a!r} vs 落盘 {b!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="从落盘逐日 IC 序列回算池化 IC 显著性")
    ap.add_argument("run", nargs="?", help="run id 或 run 目录")
    ap.add_argument("--all", action="store_true", help="遍历 artifacts/alphaagent/stacking")
    ap.add_argument("--limit", type=int, default=0, help="--all 时只看最近 N 个（按目录名倒序）")
    args = ap.parse_args(argv)

    if not args.all and not args.run:
        ap.error("给一个 run（或用 --all）")

    if args.all:
        dirs = sorted([d for d in RUNS_DIR.iterdir() if d.is_dir()], reverse=True)
        if args.limit > 0:
            dirs = dirs[: args.limit]
        results = [audit(d) for d in dirs]
        ok = [r for r in results if r["status"] == "ok"]
        bad = [r for r in results if r["status"] == "mismatch"]
        unknown = [r for r in results if r["status"] == "caliber_unknown"]
        for r in ok:
            _print_one(r)
        for r in bad:
            _print_one(r)
        print(f"\n汇总：可审计 {len(ok)} / 不一致 {len(bad)} / 口径未知 {len(unknown)}"
              f"（共 {len(results)} 个 run）")
        if unknown:
            print("口径未知的 run 落在 §70.245 之前（序列未落盘），不回填、不猜。")
        return 1 if bad else 0

    res = audit(_resolve(args.run))
    _print_one(res)
    return 0 if res["status"] == "ok" else (1 if res["status"] == "mismatch" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
