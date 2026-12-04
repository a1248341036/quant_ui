#!/usr/bin/env python
"""动作④：用落盘真值复算「哪把尺子有判别力」——含内生性对照。

## 为什么需要这个脚本

`docs/alphaagent_effect_diagnosis_20261203.md` §12.19 有两个互相纠缠的结论：

1. **内生性假象**：拿 `quantile_portfolio.top_group_annualized_excess_return`
   当目标时，depth 门的 p 值能到 0.0000。但 `top_group_*` 与
   `depth_curve_tradable` 出自**同一次** `quantile_portfolio` 排序
   （`plugins.py:455-542`），等于用尺子量它自己。这个 p 值不可引用。
2. **独立目标下所有尺子都弱**：改用 `engine_gate` 真实净值（T+1/整手/
   涨跌停/费率/滑点全约束，独立代码路径）后，`k5` 的 ρ=+0.286（p=0.063,
   n=43）、`train_icir` +0.258（p=0.073），全部落在 0.07~0.29，无一显著。

结论是**样本量不够**：Fisher z 反推 ρ=0.286 需要 n=48 才过 0.05。
`scripts/engine_gate_full_pool.py`（动作③）把样本从 49 推到 152 之后，
这个脚本负责把两张表一次算清。

## 它与 §11.3 的关系

§11.3 记的是 `trad_k5` AUC 0.739、`trad_k20` ρ=+0.470（n=132，对
`engine_gate.excess_annual > 0`），但那 132 个真值**从未落盘**（缺陷 R），
无法复核。本脚本用落盘真值重算同样的量，**要么复现它，要么推翻它**——
无论哪个结果都比「引用一个查不到出处的数字」强。

## 用法

    .venv\\Scripts\\python.exe scripts\\recompute_ruler_power.py
    .venv\\Scripts\\python.exe scripts\\recompute_ruler_power.py --truth _engine_gate_full152_aq0.json
    .venv\\Scripts\\python.exe scripts\\recompute_ruler_power.py --no-endogenous   # 只跑独立目标
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"


# ── 统计工具（不引 sklearn/scipy 之外的重依赖）──────────────────────────

def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Spearman ρ + 双侧 p（t 近似）+ n。去 NaN 后计算。"""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = int(x.size)
    if n < 5:
        return float("nan"), float("nan"), n
    rx = _rank(x)
    ry = _rank(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if not math.isfinite(rho) or abs(rho) >= 1.0:
        return rho, 0.0 if abs(rho) >= 1.0 else float("nan"), n
    t = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    return rho, float(_t_two_sided_p(t, n - 2)), n


def _rank(a: np.ndarray) -> np.ndarray:
    """平均秩（处理 ties）。"""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    # ties → 平均秩
    s = a[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def _t_two_sided_p(t: float, df: int) -> float:
    """t 分布双侧 p（不完全贝塔，用 mpmath 替代；无 mpmath 时用正态近似）。"""
    try:
        from scipy import stats as _st
        return float(2.0 * _st.t.sf(abs(t), df))
    except Exception:  # noqa: BLE001
        # 正态近似（df>30 时误差 <2%）
        return float(math.erfc(abs(t) / math.sqrt(2.0)))


def auc_score(scores: np.ndarray, labels: np.ndarray) -> tuple[float, int, int]:
    """AUC = P(score_pos > score_neg)，用秩公式，容忍 ties。"""
    m = np.isfinite(scores)
    scores, labels = scores[m], labels[m]
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos < 3 or n_neg < 3:
        return float("nan"), n_pos, n_neg
    r = _rank(scores)
    auc = (r[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc), n_pos, n_neg


def mannwhitney(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int, int]:
    """Mann-Whitney U 双侧 p（正态近似 + tie 校正）。"""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = a.size, b.size
    if n1 < 3 or n2 < 3:
        return float("nan"), float("nan"), int(n1), int(n2)
    try:
        from scipy import stats as _st
        u, p = _st.mannwhitneyu(a, b, alternative="two-sided")
        return float(u), float(p), int(n1), int(n2)
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan"), int(n1), int(n2)


def fisher_n_for_p(rho: float, alpha: float = 0.05) -> float:
    """双侧 Fisher z：达到 p=alpha 所需的 n（近似）。"""
    if not math.isfinite(rho) or abs(rho) >= 1.0 or rho == 0:
        return float("nan")
    z = 0.5 * math.log((1 + abs(rho)) / (1 - abs(rho)))
    z_crit = 1.959963985
    return float((z_crit / z) ** 2 + 3)


# ── 数据装配 ──────────────────────────────────────────────────────────

def _load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _qp(entry: dict) -> dict:
    m = entry.get("metrics")
    if isinstance(m, str):
        try:
            m = json.loads(m)
        except Exception:  # noqa: BLE001
            return {}
    qp = (m or {}).get("quantile_portfolio") if isinstance(m, dict) else None
    if isinstance(qp, str):
        try:
            qp = json.loads(qp)
        except Exception:  # noqa: BLE001
            return {}
    return qp if isinstance(qp, dict) else {}


def _depth_by_k(entry: dict) -> dict[str, float]:
    """从 depth_curve_tradable（list of dict）抽 {k5: net_excess_ann, ...}。"""
    qp = _qp(entry)
    curve = qp.get("depth_curve_tradable")
    out: dict[str, float] = {}
    if isinstance(curve, list):
        for row in curve:
            if not isinstance(row, dict):
                continue
            k = row.get("k")
            v = row.get("net_excess_ann")
            if isinstance(k, int) and v is not None:
                try:
                    out[f"k{k}"] = float(v)
                except (TypeError, ValueError):
                    continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="_engine_gate_full152_aq0.json")
    ap.add_argument("--no-endogenous", action="store_true",
                    help="跳过同源目标（top_group）对照")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    truth_path = ROOT / args.truth
    if not truth_path.exists():
        print("真值文件不存在: %s（先跑 scripts/engine_gate_full_pool.py）" % truth_path)
        return 1
    payload = json.loads(truth_path.read_text(encoding="utf-8"))
    rows = payload.get("rows") or []
    params = payload.get("params") or {}
    reg = _load_registry()

    # ── 装配对齐表 ──
    recs: list[dict] = []
    for r in rows:
        if not r.get("ok"):
            continue
        uid = r.get("factor")
        entry = reg.get(uid)
        if not isinstance(entry, dict):
            continue
        m = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        qp = _qp(entry)
        rec = {
            "factor": uid,
            "truth": r.get("excess_annual"),
            "truth_dd": r.get("max_drawdown"),
            "truth_pass": r.get("passed"),
            "train_ic": m.get("train_ic"),
            "train_icir": m.get("train_icir"),
            "val_long_excess": m.get("val_long_excess"),
            "top_group": qp.get("top_group_annualized_excess_return"),
            "top_sharpe": qp.get("top_group_excess_sharpe"),
            "monotonicity": qp.get("monotonicity"),
            "promotion_status": r.get("promotion_status"),
        }
        rec.update(_depth_by_k(entry))
        recs.append(rec)

    n_all = len(recs)
    print("=" * 78)
    print("真值来源: %s" % truth_path.name)
    print("口径: amount_q=%s  enforce_nav=%s  capital=%s  top_n=%s  pct=%s  %s~%s" % (
        params.get("amount_q"), params.get("enforce_nav_gates"), params.get("capital"),
        params.get("top_n"), params.get("selection_pct"),
        params.get("val_start"), params.get("val_end")))
    print("可用配对样本: %d 个候选" % n_all)
    print("=" * 78)

    rulers = ["train_ic", "train_icir", "k5", "k10", "k20", "k50", "k100",
              "top_group", "top_sharpe", "monotonicity"]
    rulers = [r for r in rulers if any(rec.get(r) is not None for rec in recs)]
    labels = np.array([1 if (rec["truth"] or 0) > 0 else 0 for rec in recs], dtype=int)
    print("真值分布: 正超额 %d / %d (%.1f%%)" % (
        int(labels.sum()), n_all, 100.0 * labels.sum() / max(n_all, 1)))
    tvals = np.array([rec["truth"] for rec in recs], dtype=float)
    print("超额年化: 中位 %+.4f  均值 %+.4f  p25 %+.4f  p75 %+.4f" % (
        np.nanmedian(tvals), np.nanmean(tvals),
        np.nanpercentile(tvals, 25), np.nanpercentile(tvals, 75)))
    if not args.no_endogenous:
        tg = np.array([rec["top_group"] for rec in recs if rec.get("top_group") is not None])
        if tg.size:
            print("同源目标 top_group: 中位 %+.4f（与真值同源？否——不同代码路径，"
                  "但与 depth 同源）" % np.nanmedian(tg))
    print()

    # ── 表 1：AUC（目标 = 真值正负）────────────────────────────────
    print("-" * 78)
    print("表1  AUC（判别 engine_gate 真实超额的正负）")
    print("-" * 78)
    print("%-14s %8s %6s %6s %8s %s" % ("尺子", "AUC", "n_pos", "n_neg", "ρ", "Fisher n(p=.05)"))
    auc_rows = []
    for r in rulers:
        s = np.array([rec.get(r) if rec.get(r) is not None else np.nan for rec in recs], dtype=float)
        auc, npos, nneg = auc_score(s, labels)
        rho, p, n = spearman(s, tvals)
        need = fisher_n_for_p(rho)
        auc_rows.append((r, auc, npos, nneg, rho, p, n, need))
        print("%-14s %8s %6d %6d %8.3f %s" % (
            r,
            ("%.3f" % auc) if math.isfinite(auc) else "n/a",
            npos, nneg,
            rho if math.isfinite(rho) else float("nan"),
            ("%.1f" % need) if math.isfinite(need) else "n/a"))
    print()

    # ── 表 2：与独立目标 vs 同源目标的 ρ 对照 ───────────────────────
    print("-" * 78)
    print("表2  Spearman ρ：(A) 对独立真值 engine_gate  (B) 对同源目标 top_group")
    print("-" * 78)
    print("%-14s %20s %20s %10s" % ("尺子", "A 独立 engine_gate", "B 同源 top_group", "A/B"))
    tg_arr = np.array([rec.get("top_group") if rec.get("top_group") is not None else np.nan
                       for rec in recs], dtype=float)
    for r in rulers:
        s = np.array([rec.get(r) if rec.get(r) is not None else np.nan for rec in recs], dtype=float)
        ra, pa, na = spearman(s, tvals)
        rb, pb, nb = spearman(s, tg_arr)
        ratio = (abs(rb) / abs(ra)) if (math.isfinite(ra) and math.isfinite(rb) and ra != 0) else float("nan")
        print("%-14s %9.3f(p=%.3f,n=%3d) %9.3f(p=%.3f,n=%3d) %10s" % (
            r, ra, pa, na, rb, pb, nb,
            ("%.2fx" % ratio) if math.isfinite(ratio) else "n/a"))
    print()
    print("读法：B 列显著强于 A 列 ⇒ 该尺子与 top_group 共享同一次排序（内生性），")
    print("      其 B 列 p 值不可作为「能预测真实收益」的证据。")
    print()

    # ── 表 3：门通过 vs 不通过，真值中位对比 ───────────────────────
    print("-" * 78)
    print("表3  门效果：过门组 vs 不过门组 的真实超额中位（engine_gate，独立）")
    print("-" * 78)
    print("%-34s %18s %18s %10s" % ("门", "过门中位(n)", "不过门中位(n)", "MWU p"))
    gates = []
    ic = np.array([abs(rec.get("train_ic") or 0.0) for rec in recs], dtype=float)
    icir = np.array([abs(rec.get("train_icir") or 0.0) for rec in recs], dtype=float)
    gates.append(("|train_ic| >= 0.025", ic >= 0.025))
    gates.append(("|train_icir| >= 0.30", icir >= 0.30))
    if math.isfinite(np.nanpercentile(ic, 75)):
        gates.append(("|train_ic| >= Q75(%.4f)" % np.nanpercentile(ic, 75),
                      ic >= np.nanpercentile(ic, 75)))
    for k in ("k5", "k10", "k20", "k50", "k100"):
        kv = np.array([rec.get(k) if rec.get(k) is not None else np.nan for rec in recs], dtype=float)
        if np.isfinite(kv).sum() >= 10:
            gates.append(("%s >= 0" % k, np.nan_to_num(kv, nan=-9e9) >= 0))
    for name, mask in gates:
        a = tvals[mask]
        b = tvals[~mask]
        _, p, n1, n2 = mannwhitney(a, b)
        print("%-34s %11.4f(%3d) %11.4f(%3d) %10s" % (
            name,
            np.nanmedian(a) if n1 else float("nan"), n1,
            np.nanmedian(b) if n2 else float("nan"), n2,
            ("%.4f" % p) if math.isfinite(p) else "n/a"))
    print()

    # ── 表 4：把最好的尺子推到显著需要多少样本 ─────────────────────
    print("-" * 78)
    print("表4  检验力：当前 ρ 需要多少配对样本才能过 p=0.05（双侧 Fisher z）")
    print("-" * 78)
    best = sorted([x for x in auc_rows if math.isfinite(x[6])], key=lambda t: -abs(t[4]))[:5]
    for r, auc, npos, nneg, rho, p, n, need in best:
        print("  %-14s ρ=%+.3f (n=%d, p=%.4f)  需要 n=%.0f  %s" % (
            r, rho, n, p, need,
            "← 已够" if n >= need else "← 还差 %.0f 个" % (need - n)))
    print()
    print("=" * 78)

    if args.out_md:
        out = ROOT / args.out_md
        lines = ["# 尺子判别力复算（落盘真值）", "",
                 "真值: `%s`，n=%d，正超额 %d" % (truth_path.name, n_all, int(labels.sum())),
                 "", "| 尺子 | AUC | ρ | p | n | 需要 n |", "|---|---|---|---|---|---|"]
        for r, auc, npos, nneg, rho, p, n, need in auc_rows:
            lines.append("| `%s` | %s | %+.3f | %.4f | %d | %s |" % (
                r, ("%.3f" % auc) if math.isfinite(auc) else "n/a",
                rho, p, n, ("%.0f" % need) if math.isfinite(need) else "n/a"))
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("markdown 表已写 -> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
