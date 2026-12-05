#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实验治理审计：把「这批 run 到底能不能证明有 alpha」量化成一个可复跑的数字。

诊断依据 docs §65：88 个 run 实算 t 值最大只有 +0.940，Bonferroni 阈值 3.440
高于全项目 t_max 上界 2.308 —— 结构上不可能显著。本脚本把那一节的每个数字
固化成工具，供每次新增 run 后复跑。

## 为什么需要它

项目的 88 个 report.json 各自为战：没有唯一实验 ID、没有多重检验校正、
没有把 t/p 落进 gate.metrics、gate.ruler 全空（缺陷 CE）。结果是**无法从产物
本身回答「这些实验里哪些是独立的、校正后还剩几个」**。本脚本只读产物，
反解出这些量，不改任何文件。

## 三个反解式（均为精确恒等式，见 §63/§65）

1. 交易日数：`ann = (1+tot)^(244/n) - 1`  ⇒  `n = 244*ln(1+tot)/ln(1+ann)`
2. 年化夏普标准误（Lo 2002）：`SE = sqrt((1 + SR^2/2) / T)`，`T = n/244`
   ⇒  `t = SR * sqrt(T) / sqrt(1 + SR^2/2)`
3. 上界：`t_max = sqrt(2T)`（SR→∞ 的极限，只由窗口长度决定）

## 用法

    python scripts/audit_experiment_governance.py                # 控制台报告
    python scripts/audit_experiment_governance.py --json out.json
    python scripts/audit_experiment_governance.py --min-rows 20  # 只显示长窗口

退出码恒为 0（这是诊断工具，不是门禁）。需要门禁语义时用 `--fail-under-t`。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOB = "artifacts/alphaagent/stacking/*/report.json"
PERIODS_PER_YEAR = 244.0


def _norm_sf(x: float) -> float:
    """标准正态上尾概率 1-CDF(x)，用 erfc 避免小 p 值下溢。

    不依赖 scipy：`0.5*erfc(x/sqrt(2))` 在 x 到 8 时仍精确到 1e-15，
    而 88 个 run 的 t 最大 0.94、Bonferroni 阈值 3.44，完全在射程内。
    """
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _norm_isf_abs(alpha: float) -> float:
    """双侧显著性阈值：返回 z 使 P(|Z|>z)=alpha。二分法，无需 scipy。"""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 2.0 * _norm_sf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def reverse_n_days(annual_return: float, total_return: float) -> float | None:
    """从 annual_return + total_return 反解交易日数（§63.1）。"""
    if total_return <= -1.0 or annual_return <= -1.0:
        return None
    denom = math.log1p(annual_return)
    if abs(denom) < 1e-12:
        return None
    n = PERIODS_PER_YEAR * math.log1p(total_return) / denom
    return n if n > 0 else None


def t_stat(sharpe: float, t_years: float) -> float | None:
    """Lo(2002) 的 Sharpe t 值：`t = SR*sqrt(T)/sqrt(1+SR^2/2)`。"""
    if t_years <= 0:
        return None
    return sharpe * math.sqrt(t_years) / math.sqrt(1.0 + sharpe * sharpe / 2.0)


def collect(reports: list[dict]) -> list[dict]:
    """把 report.json 列表提炼成审计用的一行行记录。

    `nav_days` 优先取 `gate.metrics.nav_days`（`a4d8725` 起落盘），缺失时用
    `annual_return` + `total_return` 反解。历史 86 个 report 全部属于「缺失」
    那一类（最新 report 是 2026-12-04，修复提交于 2026-12-05），所以反解是
    当前唯一可用路径；保留优先读取是为了让修复生效后自动切到精确值，
    不用改代码。两者的差异只在 ±1 交易日量级。
    """
    out: list[dict] = []
    for d in reports:
        gate = d.get("gate") or {}
        metrics = gate.get("metrics") or {}
        window = gate.get("window") or {}
        if not {"annual_return", "total_return", "excess_sharpe"} <= set(metrics):
            continue
        n_source = "nav_days"
        n = metrics.get("nav_days")
        if n is None:
            n_source = "reverse"
            n = reverse_n_days(metrics["annual_return"], metrics["total_return"])
        if n is None:
            continue
        n = float(n)
        if n <= 0:
            continue
        t_years = n / PERIODS_PER_YEAR
        sr = metrics["excess_sharpe"]
        t = t_stat(sr, t_years)
        out.append(
            {
                "run_id": str(d.get("run_id") or window.get("run_id") or "?"),
                "window": f"{window.get('start')}~{window.get('end')}",
                "freq": gate.get("freq"),
                "top_n": gate.get("top_n"),
                "selection_mode": gate.get("selection_mode"),
                "passed": bool(gate.get("passed")),
                "excess_sharpe": sr,
                "excess_annual": metrics.get("excess_annual"),
                "nav_days": round(n, 1),
                "n_source": n_source,
                "t_years": t_years,
                "t_stat": t,
                "t_max": math.sqrt(2.0 * t_years),
                "p_two_sided": (2.0 * _norm_sf(abs(t)) if t is not None else None),
                "p_one_sided": (_norm_sf(t) if t is not None else None),
            }
        )
    return out


def bh_pass(pvalues: list[float], q: float = 0.05) -> int:
    """Benjamini-Hochberg FDR，返回通过数。"""
    m = len(pvalues)
    if m == 0:
        return 0
    order = sorted(range(m), key=lambda i: pvalues[i])
    best = 0
    for rank, idx in enumerate(order, start=1):
        if pvalues[idx] <= q * rank / m:
            best = rank
    return best


def audit(rows: list[dict]) -> dict:
    if not rows:
        return {"error": "无可算记录（报告缺 annual_return/total_return/excess_sharpe）"}
    ts = [r["t_stat"] for r in rows if r["t_stat"] is not None]
    tmax = [r["t_max"] for r in rows]
    # 两个口径不能混：`pv_two` 取 |t|（负向显著也算），`pv_one` 只看正向。
    # 本项目的问题是「有没有正 alpha」，所以单侧才是决策口径；双侧只是完整性。
    # 混用会让最负的那个 run 冒充「最强证据」（本脚本第一版就踩了：t=-1.149 的
    # 双侧 p=0.2505 小于 t=+0.940 的 0.3472）。
    pv_two = [2.0 * _norm_sf(abs(t)) for t in ts]
    pv_one = [_norm_sf(t) for t in ts]
    es = [r["excess_sharpe"] for r in rows]
    m = len(ts)

    thresholds: dict[str, dict] = {}
    for label, alpha in (("0.10", 0.10), ("0.05", 0.05), ("0.01", 0.01)):
        z = _norm_isf_abs(alpha)
        thresholds[f"raw_{label}"] = {
            "t_threshold": z,
            "passed": sum(1 for t in ts if t > z),
            "structurally_reachable": sum(1 for x in tmax if x > z),
        }
    z_bonf = _norm_isf_abs(0.05 / m)
    thresholds["bonferroni_0.05"] = {
        "t_threshold": z_bonf,
        "passed": sum(1 for t in ts if t > z_bonf),
        "structurally_reachable": sum(1 for x in tmax if x > z_bonf),
    }

    # 独立性：去重维度越细，越接近真实独立实验数
    unique = {
        "window": len({r["window"] for r in rows}),
        "window_freq": len({(r["window"], r["freq"]) for r in rows}),
        "config": len({(r["window"], r["freq"], r["top_n"], r["selection_mode"]) for r in rows}),
    }

    # 窗内离散度 ⇒ 参数噪声相对门槛的大小（缺陷 DA）
    by_window: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_window[r["window"]].append(r["excess_sharpe"])
    within_stds = [st.pstdev(v) for v in by_window.values() if len(v) >= 3]
    global_std = st.pstdev(es)
    within_share = (
        st.median(within_stds) ** 2 / global_std**2 if within_stds and global_std > 0 else None
    )

    mean_es = st.mean(es)
    needed: dict[str, int | None] = {}
    for label, alpha in (("0.10", 0.10), ("0.05", 0.05), ("0.01", 0.01)):
        z = _norm_isf_abs(alpha)
        needed[label] = (
            int(math.ceil((z * global_std / mean_es) ** 2)) if mean_es > 0 else None
        )

    return {
        "n_rows": len(rows),
        "n_t": m,
        "t": {
            "min": min(ts),
            "p50": st.median(ts),
            "max": max(ts),
            "mean": st.mean(ts),
            "std": st.pstdev(ts),
        },
        "t_max": {"min": min(tmax), "p50": st.median(tmax), "max": max(tmax)},
        "excess_sharpe": {
            "mean": mean_es,
            "std": global_std,
            "passed_true_n": sum(1 for r in rows if r["passed"]),
        },
        "thresholds": thresholds,
        "bh_fdr_q0.05_passed": bh_pass(pv_one, 0.05),
        "min_p_one_sided_positive": min(pv_one),
        "min_p_two_sided": min(pv_two),
        "t_at_min_p_one_sided": ts[pv_one.index(min(pv_one))],
        "t_at_min_p_two_sided": ts[pv_two.index(min(pv_two))],
        "unique_experiments": unique,
        "variance_decomposition": {
            "within_window_std_median": st.median(within_stds) if within_stds else None,
            "global_std": global_std,
            "within_share": within_share,
            "windows_used": len(by_window),
        },
        "independent_runs_needed": needed,
        "window_reuse_top5": Counter(r["window"] for r in rows).most_common(5),
    }


def render(a: dict, rows: list[dict]) -> str:
    if "error" in a:
        return f"[ERROR] {a['error']}"
    lines: list[str] = []
    t = a["t"]
    lines.append("=" * 78)
    lines.append("实验治理审计（读 artifacts/alphaagent/stacking/*/report.json，不改文件）")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"可算记录 {a['n_rows']} 条（需 gate.metrics 含 annual_return/total_return/excess_sharpe）")
    src = Counter(r["n_source"] for r in rows)
    detail = "、".join(f"{k} {v}" for k, v in sorted(src.items()))
    lines.append(f"  nav_days 来源：{detail}"
                 + ("  <- reverse = gate.metrics 未落 nav_days，用 ann/tot 反解（±1 交易日）"
                    if src.get("reverse") else "  <- 全部读自落盘值"))
    lines.append("")
    lines.append("--- t 值分布 ---")
    lines.append(
        f"  min {t['min']:+.3f}  p50 {t['p50']:+.3f}  max {t['max']:+.3f}"
        f"  mean {t['mean']:+.3f}  std {t['std']:.3f}"
    )
    tm = a["t_max"]
    lines.append(
        f"  t_max（结构上界） min {tm['min']:.3f}  p50 {tm['p50']:.3f}  max {tm['max']:.3f}"
    )
    if t["max"] < 1.0:
        lines.append("  !! 最大 t 值 < 1.0 —— 全部记录与零无显著差别")
    lines.append("")
    lines.append("--- 显著性标准 ---")
    lines.append(
        f"  {'标准':<18s} {'t 阈值':>8s} {'通过':>6s} {'t_max 够得着':>13s}"
    )
    for k, v in a["thresholds"].items():
        reach = v["structurally_reachable"]
        flag = "  <- 结构上不可能" if reach == 0 else ""
        lines.append(
            f"  {k:<18s} {v['t_threshold']:>8.3f} {v['passed']:>4d}/{a['n_t']:<3d}"
            f" {reach:>6d}/{a['n_t']:<3d}{flag}"
        )
    lines.append(
        f"  BH FDR q=0.05 通过 {a['bh_fdr_q0.05_passed']}（单侧、只看正 alpha）"
    )
    lines.append(
        f"  最小单侧 p（正向）= {a['min_p_one_sided_positive']:.4f}"
        f"  对应 t={a['t_at_min_p_one_sided']:+.3f}"
    )
    lines.append(
        f"  最小双侧 p（含负向）= {a['min_p_two_sided']:.4f}"
        f"  对应 t={a['t_at_min_p_two_sided']:+.3f}"
        f"  <- 负向的 run 也会出现在这里，不是「有 alpha」的证据"
    )
    lines.append("")
    lines.append("--- 独立性（86 个 run 的实际信息量）---")
    u = a["unique_experiments"]
    lines.append(f"  唯一 window                 {u['window']}")
    lines.append(f"  唯一 (window, freq)         {u['window_freq']}")
    lines.append(f"  唯一 (window,freq,topn,sel) {u['config']}")
    lines.append("  窗口复用 Top5（重复 = 不独立）:")
    for w, c in a["window_reuse_top5"]:
        lines.append(f"    {c:3d} 个 run 共用 {w}")
    lines.append("")
    lines.append("--- 需要多少独立实验（才能让 es 均值显著为正）---")
    need = a["independent_runs_needed"]
    for k, v in need.items():
        lines.append(
            f"  alpha={k}  ⇒  需要 {v if v is not None else 'N/A（均值为负或无解）'} 个独立 run"
        )
    lines.append(f"  当前唯一配置数 {u['config']} 个")
    lines.append("")
    lines.append("--- 方差分解（缺陷 DA：参数噪声 vs 门槛）---")
    vd = a["variance_decomposition"]
    if vd["within_share"] is not None:
        lines.append(f"  窗内 es std 中位  {vd['within_window_std_median']:.4f}")
        lines.append(f"  全局 es std       {vd['global_std']:.4f}")
        lines.append(
            f"  窗内方差占比      {vd['within_share'] * 100:.1f}%"
            f"  ⇒ 其余 {100 - vd['within_share'] * 100:.1f}% 来自选了哪段行情"
        )
    lines.append("")
    lines.append("--- 明细（按 t 降序，前 15）---")
    lines.append(
        f"  {'run_id':<40s} {'window':<24s} {'T':>5s} {'es':>8s} {'t':>7s} {'t_max':>6s} {'P':>3s}"
    )
    for r in sorted(rows, key=lambda x: -(x["t_stat"] or -9))[:15]:
        lines.append(
            f"  {r['run_id'][:40]:<40s} {r['window']:<24s} {r['t_years']:>5.2f}"
            f" {r['excess_sharpe']:>+8.4f} {r['t_stat']:>+7.3f} {r['t_max']:>6.3f}"
            f" {'Y' if r['passed'] else '.':>3s}"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="实验治理审计（只读产物，不改文件）")
    ap.add_argument("--glob", default=DEFAULT_GLOB, help="报告 glob（相对仓库根）")
    ap.add_argument("--json", default="", help="把审计结果写成 JSON")
    ap.add_argument("--min-rows", type=int, default=1, help="少于这么多条的窗口不参与统计")
    ap.add_argument("--fail-under-t", type=float, default=None,
                    help="若最大 t 低于该值则返回退出码 1（默认不启用）")
    args = ap.parse_args(argv)

    paths = sorted(ROOT.glob(args.glob))
    if not paths:
        print(f"[ERROR] 没匹配到报告：{args.glob}", file=sys.stderr)
        return 2
    reports = []
    for p in paths:
        try:
            reports.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[WARN] 跳过 {p}: {exc}", file=sys.stderr)
    rows = collect(reports)
    if args.min_rows > 1:
        keep = {w for w, c in Counter(r["window"] for r in rows).items() if c >= args.min_rows}
        rows = [r for r in rows if r["window"] in keep]
    a = audit(rows)
    print(render(a, rows))
    if args.json:
        Path(args.json).write_text(
            json.dumps({"audit": a, "rows": rows}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"[OK] 审计结果 -> {args.json}")
    if args.fail_under_t is not None and "t" in a and a["t"]["max"] < args.fail_under_t:
        print(f"[FAIL] 最大 t={a['t']['max']:.3f} < {args.fail_under_t}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
