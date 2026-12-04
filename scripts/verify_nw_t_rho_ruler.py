"""验证 `mls_fmb.nw_t_rho` 能否作为交付门槛尺子。

§17 把 `k20` 定为唯一经得起样本外的尺子（OOS AUC 0.656）。本轮全量扫描
（`scripts/factor_health_auc_scan.py`）发现 `mls_fmb.nw_t_rho` 的 OOS AUC 是
**0.699**，更高，且它来自 `train_screen` profile ⇒ 2020-2022 段算出，与
engine_gate 的 val 窗口（2023-2024）完全不重叠，是纯先验。

本脚本给出三件实证：
1. `nw_t_rho` 分桶 → OOS 超额（单调性）
2. 阈值扫描 → 通过数 / OOS 超额中位 / 正比例
3. 与 `k20` 的组合（两条尺子是互补还是冗余）

全部输出以 OOS（2025-2026）为准，IS（2023-2024）只做对照。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
IS_FILE = ROOT / "_engine_gate_full152_aq0.json"
OOS_FILE = ROOT / "_engine_gate_full152_oos.json"


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        v = float(obj)
        if math.isfinite(v):
            out[prefix] = v
    return out


def _rank(a):
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt), dtype=float)
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 8 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    rho = float(np.corrcoef(_rank(a), _rank(b))[0, 1])
    if abs(rho) > 0.9999 or len(a) <= 3:
        return rho, float("nan")
    z = 0.5 * math.log((1 + rho) / (1 - rho))
    p = math.erfc(abs(z * math.sqrt(len(a) - 3)) / math.sqrt(2))
    return rho, p


def main():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    is_rows = {r["factor"]: r for r in json.loads(IS_FILE.read_text(encoding="utf-8"))["rows"] if r.get("ok")}
    oos_rows = {r["factor"]: r for r in json.loads(OOS_FILE.read_text(encoding="utf-8"))["rows"] if r.get("ok")}
    uids = [u for u in is_rows if u in oos_rows]

    M = {u: flatten((reg.get(u) or {}).get("metrics") or {}) for u in uids}
    nw = {u: M[u].get("mls_fmb.nw_t_rho", float("nan")) for u in uids}
    k20 = {u: M[u].get("quantile_portfolio.tradable_depth_excess.k20", float("nan")) for u in uids}
    g10 = {u: M[u].get("portfolio_by_segment.train.group_means.10", float("nan")) for u in uids}

    def ex(u, which):
        src = is_rows if which == "IS" else oos_rows
        return float(src[u]["excess_annual"])

    def dd(u, which):
        src = is_rows if which == "IS" else oos_rows
        return float(src[u]["max_drawdown"])

    def block(name, vals):
        v = [vals[u] for u in uids]
        print(f"{name:<46} 覆盖 {sum(1 for x in v if np.isfinite(x))}/{len(uids)}")

    print("=" * 100)
    print("零、覆盖与相关性")
    print("=" * 100)
    block("mls_fmb.nw_t_rho", nw)
    block("quantile_portfolio.tradable_depth_excess.k20", k20)
    block("portfolio_by_segment.train.group_means.10", g10)
    a = [nw[u] for u in uids]
    b = [k20[u] for u in uids]
    rho, p = spearman(a, b)
    print(f"\nnw_t_rho 与 k20 的 Spearman ρ = {rho:+.3f}  (p={p:.3g})"
          f"  → {'高度冗余' if abs(rho) > 0.7 else '中等相关，有互补价值' if abs(rho) > 0.3 else '近乎正交，互补'}")

    # ── 一、nw_t_rho 分桶 ────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("一、nw_t_rho 分桶（train 2020-2022 单调性 NW t 值）")
    print("=" * 100)
    edges = [-1e9, 0.0, 1.0, 1.645, 1.96, 2.576, 1e9]
    labels = ["t<0（方向反）", "0≤t<1", "1≤t<1.645", "1.645≤t<1.96", "1.96≤t<2.576", "t≥2.576"]
    print(f"{'桶':<18}{'n':>5}{'IS超额中位':>12}{'IS正比':>9}{'OOS超额中位':>13}{'OOS正比':>10}{'OOS回撤中位':>13}")
    print("-" * 100)
    for lo, hi, lb in zip(edges[:-1], edges[1:], labels):
        sel = [u for u in uids if np.isfinite(nw[u]) and lo <= nw[u] < hi]
        if not sel:
            print(f"{lb:<18}{0:>5}")
            continue
        eis = [ex(u, "IS") for u in sel]
        eoos = [ex(u, "OOS") for u in sel]
        doos = [dd(u, "OOS") for u in sel]
        print(f"{lb:<18}{len(sel):>5}{np.median(eis):>+12.2%}"
              f"{sum(1 for x in eis if x > 0)/len(sel):>9.0%}"
              f"{np.median(eoos):>+13.2%}"
              f"{sum(1 for x in eoos if x > 0)/len(sel):>10.0%}"
              f"{np.median(doos):>+13.2%}")

    # ── 二、阈值扫描 ─────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("二、nw_t_rho 阈值扫描（OOS 为准）")
    print("=" * 100)
    print(f"{'阈值':<12}{'n':>5}{'IS超额中位':>12}{'OOS超额中位':>13}{'OOS正比':>10}{'OOS回撤中位':>13}")
    print("-" * 100)
    for th in (-99.0, -1.0, 0.0, 0.5, 1.0, 1.645, 1.96, 2.0, 2.576):
        sel = [u for u in uids if np.isfinite(nw[u]) and nw[u] >= th]
        if not sel:
            continue
        eis = [ex(u, "IS") for u in sel]
        eoos = [ex(u, "OOS") for u in sel]
        doos = [dd(u, "OOS") for u in sel]
        print(f"{'>=%.3f' % th:<12}{len(sel):>5}{np.median(eis):>+12.2%}"
              f"{np.median(eoos):>+13.2%}"
              f"{sum(1 for x in eoos if x > 0)/len(sel):>10.0%}"
              f"{np.median(doos):>+13.2%}")

    # ── 三、与 k20 组合 ──────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("三、nw_t_rho × k20 组合（OOS 为准）")
    print("=" * 100)
    def report(tag, sel):
        if not sel:
            print(f"{tag:<34} n=0")
            return
        eis = [ex(u, "IS") for u in sel]
        eoos = [ex(u, "OOS") for u in sel]
        doos = [dd(u, "OOS") for u in sel]
        print(f"{tag:<34}{len(sel):>4}  IS {np.median(eis):>+8.2%}"
              f"  OOS {np.median(eoos):>+8.2%}"
              f"  正比 {sum(1 for x in eoos if x > 0)/len(sel):>4.0%}"
              f"  回撤 {np.median(doos):>+8.2%}")

    ok = lambda u: np.isfinite(nw[u]) and np.isfinite(k20[u])
    report("全池", uids)
    report("nw_t_rho >= 0", [u for u in uids if ok(u) and nw[u] >= 0])
    report("nw_t_rho >= 1.645 (95%)", [u for u in uids if ok(u) and nw[u] >= 1.645])
    report("k20 >= 0", [u for u in uids if ok(u) and k20[u] >= 0])
    report("k20 >= 0.10", [u for u in uids if ok(u) and k20[u] >= 0.10])
    report("两者都过 (nw>=0 & k20>=0)", [u for u in uids if ok(u) and nw[u] >= 0 and k20[u] >= 0])
    report("两者都过 (nw>=1.645 & k20>=0)", [u for u in uids if ok(u) and nw[u] >= 1.645 and k20[u] >= 0])
    report("两者都过 (nw>=1.645 & k20>=0.03)", [u for u in uids if ok(u) and nw[u] >= 1.645 and k20[u] >= 0.03])
    report("反向对照 (nw<0 & k20<0)", [u for u in uids if ok(u) and nw[u] < 0 and k20[u] < 0])

    # ── 四、两者都过的名单 ───────────────────────────────────────────
    print("\n" + "=" * 100)
    print("四、nw_t_rho >= 1.645 且 k20 >= 0 的因子（按 OOS 超额降序）")
    print("=" * 100)
    sel = [u for u in uids if ok(u) and nw[u] >= 1.645 and k20[u] >= 0]
    sel.sort(key=lambda u: -ex(u, "OOS"))
    print(f"{'因子':<40}{'nw_t_rho':>10}{'k20':>9}{'IS超额':>10}{'OOS超额':>10}{'OOS回撤':>10}")
    print("-" * 100)
    for u in sel:
        print(f"{u:<40}{nw[u]:>+10.2f}{k20[u]:>+9.3f}"
              f"{ex(u,'IS'):>+10.2%}{ex(u,'OOS'):>+10.2%}{dd(u,'OOS'):>+10.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
