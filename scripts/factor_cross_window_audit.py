# -*- coding: utf-8 -*-
"""跨窗一致性审计：把「两窗同号为正」从复盘统计变成可复跑的判据（docs §70.22 二）。

**为什么需要这个脚本**（缺陷 DQ 的直接后果）：净值层的三个门在 2026-12-05 全部降级为
记录量之后，`engine_gate` 对单因子这批因子已经没有分辨力 —— 四角通过数都是 151/151。
剩下的、目前**唯一有实测支撑**的单因子准入条件是：

    「在两个互不重叠的裁决窗口里，净超额年化**同号且为正**」

实测依据（`docs/alphaagent_effect_diagnosis_20261203.md` §70.14 / §70.22）：
val(2023-01-01~2024-12-31) 40/151 正超额、OOS(2025-01-01~2026-11-30) 63/151 正超额，
两窗**同时**为正 21 个，且这 21 个在 val 中位 +21.28% / OOS 中位 +29.98%。

**这个脚本不做的事**：不跑回测、不碰 panel、不改 registry。它只吃两份
`scripts/engine_gate_full_pool.py` 产出的 JSON，做事后对账 + 出判据名单。
所以它可以在面板被别的任务占住时安全运行，也可以被 CI 拿去当回归。

**口径纪律（本脚本的第一职责）**：两份 JSON 的 `ruler` 必须是同一把尺子 ——
`st_mask` / `materialize` / `amount_q` / `slippage_bps` 四项逐一比对，不一致就直接拒绝
并打印差异（口径分叉是 §68.8 / §70.19 / §70.21 反复踩的坑：同一个因子在
`materialize` 一维上 val 差 +23.8pp、OOS 差 −22.9pp，符号跟窗口翻）。
确需跨口径对照时显式加 `--allow-caliber-mismatch`，此时报告头会标 `caliber_mismatch: true`。

用法：

    .venv\\Scripts\\python.exe scripts\\factor_cross_window_audit.py `
        --val artifacts\\_tmp\\eg_cur_val_ep.json `
        --oos artifacts\\_tmp\\eg_cur_oos_ep.json `
        --out artifacts\\_tmp\\cross_window_cur.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

# 判定「同一把尺子」的必比字段（缺一即视为口径不明，按不一致处理）
CALIBER_KEYS: tuple[str, ...] = ("st_mask", "materialize", "amount_q", "slippage_bps")


# ─────────────────────────── 读盘 / 口径 ───────────────────────────
def load_pool(path: str | Path) -> dict[str, Any]:
    """读一份全池 JSON；结构不对就明确报错，不静默降级。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到全池文件：{p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "rows" not in data:
        raise ValueError(f"{p} 不是 engine_gate_full_pool 的产物（缺 rows）")
    return data


def row_caliber(row: dict[str, Any]) -> dict[str, Any]:
    """从一行的 ruler 里取出口径四要素（缺失记 None，不猜）。"""
    ruler = row.get("ruler") or {}
    return {k: ruler.get(k) for k in CALIBER_KEYS}


def pool_caliber(pool: dict[str, Any]) -> dict[str, Any]:
    """整池口径 = 行级 ruler 的唯一非空值；无值或行间冲突时分别记 None / `__mixed__`。

    同一池内不同因子理论上可以带不同 `freq`，但 `st_mask` / `materialize` /
    `amount_q` / `slippage_bps` 是**整池一致的**；出现两个以上不同非空值说明池子被拼过，
    同样按口径不明处理（记 `__mixed__`）。

    **缺失 ≠ 不一致**：早期（加 `st_mask` 标记之前）落盘的行的 ruler 没有这些键，
    读出来是 `None`。把 `None` 当成一个"不同的口径"会把整池误判成混口径 ——
    所以这里只统计非空值的分歧。
    """
    params = pool.get("params") or {}
    out: dict[str, Any] = {}
    seen: dict[str, set] = {k: set() for k in CALIBER_KEYS}
    for row in pool.get("rows") or []:
        for k, v in row_caliber(row).items():
            if v is None:
                continue
            seen[k].add(json.dumps(v, ensure_ascii=False))
    option_map = {
        "st_mask": params.get("st_mask"),
        "amount_q": params.get("amount_q"),
        "slippage_bps": params.get("slippage_bps"),
    }
    for k in CALIBER_KEYS:
        vals = seen[k]
        if len(vals) > 1:
            out[k] = "__mixed__"
        elif len(vals) == 1:
            out[k] = json.loads(next(iter(vals)))
        else:
            out[k] = option_map.get(k)
    return out


def caliber_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """返回口径差异的人类可读清单；空列表 = 同一把尺子。"""
    lines: list[str] = []
    for k in CALIBER_KEYS:
        if a.get(k) != b.get(k):
            lines.append(f"{k}: val={a.get(k)!r} vs oos={b.get(k)!r}")
    return lines


# ─────────────────────────── 统计小工具 ───────────────────────────
def _rank(values: list[float]) -> list[float]:
    """平均秩（并列取均值），避免引入 scipy 依赖。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Iterable[float], ys: Iterable[float]) -> float | None:
    """秩相关；样本 < 3 或任一侧常数时返回 None（不下结论）。"""
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _rank(xs), _rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


# ─────────────────────────── 核心判定 ───────────────────────────
def same_sign(a: float | None, b: float | None, eps: float = 0.0) -> int:
    """两窗符号一致性：+1 同正、-1 同负、0 异号或缺失或贴零。

    `eps` 用来把「数值上基本是零」的样本排除在「正」之外 —— 默认 0（严格 >0），
    因为在噪声分区里 +0.001% 的年化没有资格算「为正」。
    """
    if a is None or b is None:
        return 0
    if a > eps and b > eps:
        return 1
    if a < -eps and b < -eps:
        return -1
    return 0


def audit(
    val_pool: dict[str, Any],
    oos_pool: dict[str, Any],
    *,
    min_excess: float = 0.0,
    min_sharpe: float | None = None,
    eps: float = 0.0,
    require_both_passed: bool = False,
) -> dict[str, Any]:
    """两份全池 → 逐因子跨窗判定 + 汇总。纯函数，无 IO。

    `require_both_passed=True` 把判定收紧成「两窗的 `passed` 都为真 **且** 同号为正」。
    注意 `passed` 的语义随产出文件的参数而变：2026-12-05 之前 `enforce_nav=1` 的文件里
    `passed` 只代表净值门，降级后恒为真；`enforce_nav=0` 的文件里它代表非净值那一组
    （投资比例/换手重叠/窗口天数）。所以这条开关只用于**复现历史口径的名单**
    （§70.14 的 40 ∩ 63 = 21），不是默认判据。
    """
    val_rows = {r.get("factor"): r for r in (val_pool.get("rows") or []) if r.get("factor")}
    oos_rows = {r.get("factor"): r for r in (oos_pool.get("rows") or []) if r.get("factor")}
    common = sorted(set(val_rows) & set(oos_rows))

    rows: list[dict[str, Any]] = []
    for fid in common:
        vr, orow = val_rows[fid], oos_rows[fid]
        val_ea = vr.get("excess_annual")
        oos_ea = orow.get("excess_annual")
        val_es = vr.get("excess_sharpe")
        oos_es = orow.get("excess_sharpe")
        sign = same_sign(val_ea, oos_ea, eps=eps)
        floor = min_excess if min_excess > 0 else eps
        above = (
            val_ea is not None
            and oos_ea is not None
            and val_ea > floor
            and oos_ea > floor
        )
        sharpe_ok = True
        if min_sharpe is not None:
            sharpe_ok = (
                val_es is not None
                and oos_es is not None
                and min(val_es, oos_es) >= min_sharpe
            )
        gate_ok = True
        if require_both_passed:
            gate_ok = bool(vr.get("passed")) and bool(orow.get("passed"))
        rows.append(
            {
                "factor": fid,
                "freq": vr.get("freq") or orow.get("freq"),
                "val_excess_annual": val_ea,
                "oos_excess_annual": oos_ea,
                "val_excess_sharpe": val_es,
                "oos_excess_sharpe": oos_es,
                "val_passed_gate": vr.get("passed"),
                "oos_passed_gate": orow.get("passed"),
                "val_avg_names": vr.get("avg_names"),
                "oos_avg_names": orow.get("avg_names"),
                "same_sign_excess": sign,
                "min_excess_annual": None
                if val_ea is None or oos_ea is None
                else min(val_ea, oos_ea),
                "admit": bool(sign == 1 and above and sharpe_ok and gate_ok),
            }
        )

    admitted = [r for r in rows if r["admit"]]
    ea_pairs = [
        (r["val_excess_annual"], r["oos_excess_annual"])
        for r in rows
        if r["val_excess_annual"] is not None and r["oos_excess_annual"] is not None
    ]
    passed_both = [r for r in rows if r.get("val_passed_gate") and r.get("oos_passed_gate")]
    summary = {
        "n_common": len(rows),
        "n_same_sign_positive": sum(1 for r in rows if r["same_sign_excess"] == 1),
        "n_same_sign_negative": sum(1 for r in rows if r["same_sign_excess"] == -1),
        "n_mixed_sign": sum(1 for r in rows if r["same_sign_excess"] == 0),
        "n_admit": len(admitted),
        "admit_ratio": (len(admitted) / len(rows)) if rows else None,
        "val_positive": sum(1 for r in rows if (r["val_excess_annual"] or 0) > 0),
        "oos_positive": sum(1 for r in rows if (r["oos_excess_annual"] or 0) > 0),
        "admit_val_median": median_or_none([r["val_excess_annual"] for r in admitted]),
        "admit_oos_median": median_or_none([r["oos_excess_annual"] for r in admitted]),
        "admit_min_excess_median": median_or_none([r["min_excess_annual"] for r in admitted]),
        "admit_avg_names_median": median_or_none(
            [r["val_avg_names"] for r in admitted if r["val_avg_names"] is not None]
        ),
        "spearman_val_oos_excess_annual": spearman(
            [a for a, _ in ea_pairs], [b for _, b in ea_pairs]
        ),
        # 旧的「过门名单」在新口径下是 151/151 全过 ⇒ 交集自然等于两边都 ok 的数量；
        # 这里只作对照，不作为判据（判据是 admit）。
        "n_passed_gate_both": len(passed_both),
        "n_passed_gate_both_and_positive": sum(
            1 for r in passed_both if r["same_sign_excess"] == 1
        ),
        "require_both_passed": require_both_passed,
        "min_excess": min_excess,
        "min_sharpe": min_sharpe,
        "eps": eps,
    }
    rows.sort(key=lambda r: (r["admit"], r["min_excess_annual"] or -9e9), reverse=True)
    return {"rows": rows, "summary": summary}


# ─────────────────────────── 入口 ───────────────────────────
def _fmt_pct(x: float | None) -> str:
    return "  n/a " if x is None else f"{x * 100:6.2f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨窗一致性审计：两窗同号为正的因子名单")
    ap.add_argument("--val", required=True, help="验证窗全池 JSON")
    ap.add_argument("--oos", required=True, help="样本外窗全池 JSON")
    ap.add_argument("--min-excess", type=float, default=0.0, help="两窗净超额年化都要超过该值（默认 0）")
    ap.add_argument("--min-sharpe", type=float, default=None, help="可选：两窗超额夏普都要 ≥ 该值")
    ap.add_argument("--eps", type=float, default=0.0, help="贴零死区（默认 0 = 严格大于零）")
    ap.add_argument("--out", default=None, help="结果写盘路径（JSON）")
    ap.add_argument("--top", type=int, default=10, help="表格里展示前 N 名")
    ap.add_argument(
        "--require-both-passed",
        action="store_true",
        help="收紧为「两窗 passed 都为真 且 同号为正」（复现 §70.14 的 40∩63=21 名单；语义随文件参数变）",
    )
    ap.add_argument(
        "--allow-caliber-mismatch",
        action="store_true",
        help="允许两窗口径不同（报告头会标 caliber_mismatch=true，数字不可直接对账）",
    )
    args = ap.parse_args(argv)

    val_pool = load_pool(args.val)
    oos_pool = load_pool(args.oos)
    cal_val, cal_oos = pool_caliber(val_pool), pool_caliber(oos_pool)
    diffs = caliber_diff(cal_val, cal_oos)
    if diffs and not args.allow_caliber_mismatch:
        print("[FAIL] 两窗不是同一把尺子，拒绝出判据：", file=sys.stderr)
        for line in diffs:
            print(f"       {line}", file=sys.stderr)
        print(
            "       先确认两份 JSON 是同一口径产出的；确要跨口径对照加 --allow-caliber-mismatch",
            file=sys.stderr,
        )
        return 2
    if diffs:
        print("[WARN] 跨口径对照：", file=sys.stderr)
        for line in diffs:
            print(f"       {line}", file=sys.stderr)

    report = audit(
        val_pool,
        oos_pool,
        min_excess=args.min_excess,
        min_sharpe=args.min_sharpe,
        eps=args.eps,
        require_both_passed=args.require_both_passed,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "caliber": {"val": cal_val, "oos": cal_oos, "mismatch": bool(diffs)},
        "windows": {
            "val": (val_pool.get("params") or {}).get("val_start"),
            "val_end": (val_pool.get("params") or {}).get("val_end"),
            "oos": (oos_pool.get("params") or {}).get("val_start"),
            "oos_end": (oos_pool.get("params") or {}).get("val_end"),
        },
        "summary": report["summary"],
        "rows": report["rows"],
    }

    s = report["summary"]
    print(f"口径: val={cal_val}  oos={cal_oos}" + ("  [MISMATCH]" if diffs else ""))
    print(
        f"公共因子 {s['n_common']}｜同号为正 {s['n_same_sign_positive']}｜同号为负 "
        f"{s['n_same_sign_negative']}｜异号/缺失 {s['n_mixed_sign']}"
    )
    print(
        f"判据通过 {s['n_admit']}"
        + (
            f"（val 中位 {_fmt_pct(s['admit_val_median'])} / oos 中位 "
            f"{_fmt_pct(s['admit_oos_median'])} / 名数中位 "
            f"{'n/a' if s['admit_avg_names_median'] is None else round(s['admit_avg_names_median'], 2)}）"
            if s["n_admit"]
            else ""
        )
    )
    rho = s["spearman_val_oos_excess_annual"]
    print(f"两窗超额年化秩相关 {('n/a' if rho is None else f'{rho:+.3f}')}（只作参考，不参与判定）")
    print()
    show = report["rows"][: max(0, args.top)]
    if show:
        print(f"{'因子':<34}{'val':>9}{'oos':>9}  同号 判定")
        for r in show:
            mark = {1: " 正 ", -1: " 负 ", 0: " 混 "}[r["same_sign_excess"]]
            print(
                f"{r['factor'][:33]:<34}{_fmt_pct(r['val_excess_annual']):>9}"
                f"{_fmt_pct(r['oos_excess_annual']):>9}  {mark} {'通过' if r['admit'] else '——'}"
            )

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
        )
        print(f"\n已写 {outp}（{len(report['rows'])} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
