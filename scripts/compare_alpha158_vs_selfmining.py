"""Alpha158 基线 vs 自研因子：同口径对比。

两个结果文件都出自同一个 `run_engine_gate`（同 panel、同 val 窗口、同
`amount_q=0`、同 `capital=100000`、同 `top_n=5` / `selection_pct=0.001`），
唯一差别是因子来源。因此这里的差值就是「因子产能」的差值，不含交付口径噪声。

用法：
    python scripts/compare_alpha158_vs_selfmining.py
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
A158 = ROOT / "_alpha158_baseline.json"
SELF = ROOT / "_engine_gate_full152_aq0.json"
REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"

# registry 里出现即说明因子用了基本面/另类数据；不出现 = 纯价量技术因子
TECH_COLS = {
    "open", "high", "low", "close", "volume", "amount", "vwap", "turnover_rate",
    "turnover_rate_f", "volume_ratio", "float_cap", "tot_cap", "ret", "adj_close",
    "adj_open", "adj_high", "adj_low", "adj_vwap",
}


def _fam(name: str) -> str:
    m = re.match(r"^([A-Z]+?)(\d+)$", name)
    return m.group(1) if m else name


def _stats(vals: list[float]) -> dict:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=float)
    return {
        "n": len(a),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "min": float(a.min()),
        "max": float(a.max()),
        "pos_rate": float((a > 0).mean()),
    }


def _norm(rows: list[dict]) -> list[dict]:
    """把两个来源统一成 (factor, excess, dd, sharpe, ex_sharpe, passed, ok, aux)。"""
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        out.append({
            "factor": r.get("factor"),
            "excess": r.get("excess_annual"),
            "dd": r.get("max_drawdown"),
            "sharpe": r.get("sharpe"),
            "ex_sharpe": r.get("excess_sharpe"),
            "passed": bool(r.get("passed")),
            "ic": r.get("ic") if r.get("ic") is not None else r.get("train_ic"),
            "invested": (r.get("invested_ratio") if r.get("invested_ratio") is not None
                         else r.get("avg_invested_ratio")),
            "names": r.get("avg_names"),
            # 缺陷 GS（docs §70.120）：`avg_daily_turnover` 是**每次调仓**的单边换手，
            # 两臂 freq 不同就没有共同刻度。这里不再「缺日频就顶 legacy」地混装（纪律 91），
            # 而是两档各自成列 + 一个口径标签，缺值就留 None。
            "turnover": r.get("avg_daily_side_turnover"),
            "turnover_per_rebalance": r.get("avg_rebalance_side_turnover"),
            "turnover_legacy": r.get("avg_daily_turnover"),
            "turnover_caliber": (
                "per_trading_day" if r.get("avg_daily_side_turnover") is not None
                else ("per_rebalance_legacy" if r.get("avg_daily_turnover") is not None
                      else "unavailable")
            ),
        })
    return out


def _pure_tech(expr: str) -> bool:
    fields = set(re.findall(r"\$([a-z_0-9]+)", expr or ""))
    return bool(fields) and fields <= TECH_COLS


def main() -> int:
    a158 = _norm(json.loads(A158.read_text(encoding="utf-8"))["rows"])
    selfd = _norm(json.loads(SELF.read_text(encoding="utf-8"))["rows"])

    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    exprs = {}
    for uid, rec in reg.items():
        if isinstance(rec, dict):
            exprs[uid] = rec.get("expr") or ""
    tech_self = [r for r in selfd if _pure_tech(exprs.get(r["factor"], ""))]

    def block(title: str, rows: list[dict]) -> None:
        ex = _stats([r["excess"] for r in rows])
        dd = _stats([r["dd"] for r in rows])
        sh = _stats([r["ex_sharpe"] for r in rows])
        npass = sum(1 for r in rows if r["passed"])
        print(f"\n### {title}")
        print(f"- n = {ex['n']}")
        print(f"- 超额年化 中位 {ex['median']:+.2%} / 均值 {ex['mean']:+.2%} / "
              f"P25 {ex['p25']:+.2%} / P75 {ex['p75']:+.2%}")
        print(f"- 超额正比例 {ex['pos_rate']:.0%}   最强 {ex['max']:+.2%}   最弱 {ex['min']:+.2%}")
        print(f"- 最大回撤 中位 {dd['median']:+.2%} / 最差 {dd['min']:+.2%}")
        print(f"- 超额夏普 中位 {sh['median']:+.3f}")
        print(f"- `passed` {npass}/{ex['n']} = {npass/max(1,ex['n']):.1%}")

    print("=" * 78)
    print("Alpha158 基线 vs 自研因子（同 panel / 同 engine_gate 口径 / val 2023-2024）")
    print("=" * 78)
    block("Alpha158（158 个，qlib 0.9.7 公开表达式）", a158)
    block("自研全池（151 个候选，来自 FactorZoo candidate_main）", selfd)
    block(f"自研纯技术子集（{len(tech_self)} 个，只引用价量列）", tech_self)

    # ---- 按族汇总（Alpha158）
    fams: dict[str, list[dict]] = OrderedDict()
    for r in a158:
        fams.setdefault(_fam(r["factor"]), []).append(r)
    print("\n" + "=" * 78)
    print("Alpha158 按算子族汇总（按超额中位排序）")
    print("=" * 78)
    print(f"{'族':<8}{'n':>4}{'超额中位':>11}{'正比例':>9}{'回撤中位':>11}{'最强因子':>22}")
    print("-" * 78)
    order = sorted(fams.items(),
                   key=lambda kv: -_stats([r["excess"] for r in kv[1]])["median"])
    for fam, rows in order:
        ex = _stats([r["excess"] for r in rows])
        dd = _stats([r["dd"] for r in rows])
        best = max(rows, key=lambda r: r["excess"] if r["excess"] is not None else -9)
        print(f"{fam:<8}{ex['n']:>4}{ex['median']:>+11.2%}{ex['pos_rate']:>9.0%}"
              f"{dd['median']:>+11.2%}{best['factor'] + ' ' + format(best['excess'], '+.1%'):>22}")

    # ---- 头部因子
    print("\n" + "=" * 78)
    print("Alpha158 超额前 15")
    print("=" * 78)
    top = sorted(a158, key=lambda r: -(r["excess"] or -9))[:15]
    print(f"{'因子':<10}{'超额':>9}{'回撤':>9}{'超额夏普':>10}{'train_ic':>10}{'持仓':>7}")
    for r in top:
        print(f"{r['factor']:<10}{r['excess']:>+9.2%}{r['dd']:>+9.2%}"
              f"{(r['ex_sharpe'] or 0):>10.3f}{(r['ic'] or 0):>10.4f}"
              f"{(r['names'] or 0):>7.1f}")

    print("\n" + "=" * 78)
    print("自研纯技术子集超额前 15")
    print("=" * 78)
    print(f"{'因子':<38}{'超额':>9}{'回撤':>9}{'超额夏普':>10}{'train_ic':>10}")
    for r in sorted(tech_self, key=lambda r: -(r["excess"] or -9))[:15]:
        print(f"{r['factor']:<38}{r['excess']:>+9.2%}{r['dd']:>+9.2%}"
              f"{(r['ex_sharpe'] or 0):>10.3f}{(r['ic'] or 0):>10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
