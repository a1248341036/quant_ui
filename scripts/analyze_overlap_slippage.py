"""持仓重叠门槛（`min_daily_overlap` / 原因串 `hold_overlap`）的滑点敏感性对照。

回答一个问题（docs §70.11 五、六）：`hold_overlap` 拒掉的那批因子在 OOS 上超额中位
比留下来的高 +14.31pp——**这部分差额里有多少是真实净 alpha，有多少只是零滑点假设
造出来的**。换手类门槛只能用净收益说话；本项目没有冲击成本模型，所以只能扫滑点。

用法（先由 `scripts/engine_gate_full_pool.py` 产出三档滑点的结果）:

    .venv\\Scripts\\python.exe scripts\\engine_gate_full_pool.py ^
        --out artifacts\\_tmp\\overlap_slip0.json --factors FACTORS.txt ^
        --val-start 2025-01-01 --val-end 2026-11-30 --end 2026-11-30 ^
        --amount-q 0 --slippage-bps 0 --no-resume
    # ... 再跑 10 / 20 bps

    .venv\\Scripts\\python.exe scripts\\analyze_overlap_slippage.py ^
        --runs artifacts\\_tmp\\overlap_slip0.json artifacts\\_tmp\\overlap_slip10.json ^
                artifacts\\_tmp\\overlap_slip20.json ^
        --split-from _engine_gate_full152_oos.json

`--split-from` 提供分组依据（哪 40 个被 `hold_overlap` 拒），因为扫滑点的子集产物
自己只带结果、不带原始分组。两组都只含**抽样子集**，所以中位数与全池（+9.79% vs
−4.52%）不会数值相同——看的是**差额随滑点怎么变**，不是绝对值。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_rows(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {r["factor"]: r for r in payload.get("rows") or [] if r.get("ok")}


def _group_map(path: Path) -> dict[str, str]:
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows") or []
    out: dict[str, str] = {}
    for r in rows:
        if not r.get("ok"):
            continue
        out[r["factor"]] = ("rejected" if "hold_overlap" in (r.get("fail_reasons") or [])
                            else "kept")
    return out


def _mannwhitney(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.stats import mannwhitneyu
    except Exception:  # noqa: BLE001
        return float("nan")
    if a.size < 3 or b.size < 3:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="按滑点从小到大给出 engine_gate 结果 JSON")
    ap.add_argument("--split-from", required=True, help="提供 hold_overlap 分组依据的 JSON")
    args = ap.parse_args()

    groups = _group_map(Path(args.split_from))
    levels: list[tuple[float, dict[str, dict]]] = []
    for p in args.runs:
        path = Path(p)
        payload = json.loads(path.read_text(encoding="utf-8"))
        slip = payload.get("params", {}).get("slippage_bps")
        if slip is None:
            slip = float("nan")
        levels.append((float(slip), _load_rows(path)))
    levels.sort(key=lambda x: x[0])

    print("=" * 100)
    print("持仓重叠门槛 · 滑点敏感性（%d 档滑点 / 每组抽样子集）" % len(levels))
    print("=" * 100)

    header = "%-8s %-9s %5s %10s %10s %10s %10s" % (
        "滑点bps", "组", "n", "超额中位", "超额均值", "正超额占比", "换手中位")
    print(header)
    table: list[tuple[float, float, float, float]] = []
    for slip, rows in levels:
        per_group: dict[str, list[dict]] = {"rejected": [], "kept": []}
        for f, r in rows.items():
            g = groups.get(f)
            if g:
                per_group[g].append(r)
        med: dict[str, float] = {}
        for g in ("rejected", "kept"):
            rs = per_group[g]
            ea = np.array([r["excess_annual"] for r in rs
                           if r.get("excess_annual") is not None], dtype=float)
            to = np.array([r["avg_daily_turnover"] for r in rs
                           if r.get("avg_daily_turnover") is not None], dtype=float)
            if not ea.size:
                continue
            med[g] = float(np.median(ea))
            print("%-8.1f %-9s %5d %+10.4f %+10.4f %9.0f%% %10s" % (
                slip, g, ea.size, np.median(ea), ea.mean(),
                100.0 * float((ea > 0).mean()),
                ("%.4f" % np.median(to)) if to.size else "n/a"))
        if len(med) == 2:
            gap = med["rejected"] - med["kept"]
            ea_rej = np.array([r["excess_annual"] for r in per_group["rejected"]
                               if r.get("excess_annual") is not None], dtype=float)
            ea_keep = np.array([r["excess_annual"] for r in per_group["kept"]
                                if r.get("excess_annual") is not None], dtype=float)
            p = _mannwhitney(ea_rej, ea_keep)
            table.append((slip, med["rejected"], med["kept"], gap))
            print("%-8s %-9s %5s %+10.4f %10s %10s %10s" % (
                "", "⇒ 差额", "", gap, "MW p=%.4f" % p, "", ""))
        print("-" * 100)

    if len(table) >= 2:
        s0, r0, k0, g0 = table[0]
        sN, rN, kN, gN = table[-1]
        print("\n差额随滑点：")
        for slip, r, k, g in table:
            print("  %5.1f bps  rejected %+9.4f  kept %+9.4f  差 %+9.4f（相对 %.1f bps：%+.1f%%）"
                  % (slip, r, k, g, s0, 100.0 * (g / g0 - 1.0) if g0 else float("nan")))
        if g0 and gN and sN != s0:
            slope = (gN - g0) / (sN - s0)
            if slope < 0:
                be = s0 - g0 / slope
                print("\n  差额线性外推归零点：约 %.1f bps 固定滑点" % be)
                print("  （<- 真实冲击成本高于此值时，这条门槛丢弃的就不再是净 alpha；"
                      "反之门槛纯属错杀）")
            else:
                print("\n  差额没有随滑点收窄（斜率 %+.2e），说明两组换手差异没有进入成本"
                      % slope)

    print("\n换手 × 滑点 的年化成本粗算（每单位换手单边 s，双边约 2s；"
          "年调仓次数按 freq 计）：")
    for slip, rows in levels:
        if not rows:
            continue
        per_group: dict[str, list[dict]] = {"rejected": [], "kept": []}
        for f, r in rows.items():
            g = groups.get(f)
            if g:
                per_group[g].append(r)
        parts = []
        for g in ("rejected", "kept"):
            rs = per_group[g]
            # 口径说明（缺陷 GS / GR，docs §70.119-120）：`avg_daily_turnover` 是**每次调仓**
            # 的单边换手，所以这里必须乘**年调仓次数** `n_yr` 才能得到年换手——两个量
            # 当下是配套的，不构成混装。**不要**把它改用日频键（`avg_daily_side_turnover`）
            # 却继续乘 `n_yr`，那会把年成本低估 244/n_yr 倍。
            to = np.array([r["avg_daily_turnover"] for r in rs
                           if r.get("avg_daily_turnover") is not None], dtype=float)
            if not to.size:
                continue
            n_yr = np.array([52.0 if r.get("freq") == "weekly"
                             else (244.0 if r.get("freq") == "daily" else 12.0)
                             for r in rs if r.get("avg_daily_turnover") is not None])
            cost = float(np.median(to * n_yr * 2.0 * slip / 1e4))
            parts.append("%s %.2fpp" % (g, 100.0 * cost))
        print("  %5.1f bps：%s" % (slip, "  |  ".join(parts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
