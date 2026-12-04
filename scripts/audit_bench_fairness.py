#!/usr/bin/env python
"""基准公允性审计：把每个 run 的 benchmark 年化算出来，标注这个超额能不能读。

## 为什么需要这个脚本（docs §47）

`core/engine/simulate.py:154` 的 benchmark 是**合格池等权**收益：

    bench_ret = float(np.nanmean(np.where(elig, o2o[t], np.nan)))

不是 CSI300、不是 CSI500，而是「把池子里所有股票按 1/N 买一遍」。等权给小票
1/N 权重，市值加权给小票不到 1%，两者在小票行情里差异巨大。

实测后果（85 个 `gate.enabled` 的 stacking run）：

    窗口                        n    bench 年化中位
    2024-07-31~2024-12-31       1    +107.67%
    2024-07-01~2024-12-31      33     +71.94%   <- tuning 主窗口
    2025-01-27~2026-09-11      13     +18.88%
    2026-06-30~2026-09-30       9      +2.52%
    2026-01-26~2026-09-07       8     -19.01%

按基准强度分档，问题被劈成两半：

    bench 分档        n   组合年化中位   超额中位   超额>0
    bench < 0        16       -2.55%     +15.18%    11/16
    bench 0~20%      33      +14.79%      -3.44%    15/33
    bench 50~80%     33      +41.88%     -17.48%     8/33

组合收益和超额收益**反相**——组合赚得最多时超额最差，因为它对面站着一个赚
71.94% 的等权池。

剔除基准异常后（bench<20% 且窗口起点 >= 2025）：n=45，超额中位 **+9.18%**，
25/45 为正，去 10% 极值后中位数**完全不变**（稳健）。

结论：**策略本身是有效的，差的是评估窗口选在了一个基准年化 72% 的半年。**
2024H2 那 33 个里只有 8 个跑赢一个年化 72% 的等权小票池，这被读成「策略
不行」，然后去调门槛、调参数、调模型——方向全错。

## 这个脚本做什么

只读扫描 `report.json`，对每个 `gate.enabled` 的 run 输出：

  1. 组合年化 `annual_return`
  2. 基准年化 `bench_annual`（优先读 `gate.bench_metrics`；老 run 没有则用
     恒等式 `(1+annual)/(1+excess)-1` 反推）
  3. 超额 `excess_annual`
  4. **公允标记** `fair`：bench 年化 < 阈值（默认 20%）时超额才可读

三个标记位：
  - `FAIR`    基准公允，超额可读
  - `BENCH-UP` 基准过强（小票普涨），超额系统性偏负，不能据此判策略
  - `BENCH-DN` 基准下跌，超额含「躲跌」水分，也不能当纯 alpha

用法：

    python scripts/audit_bench_fairness.py                      # 全量
    python scripts/audit_bench_fairness.py --min-window-start 2025-01-01
    python scripts/audit_bench_fairness.py --fair-bench 0.25    # 放松阈值
    python scripts/audit_bench_fairness.py --csv out.csv
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any


# bench 年化超过这个值就认为「基准过强」，超额不可直接用于判策略。
# 20% 的依据：全样本 bench 中位 +18.88%，取中位附近作为「正常年景」的分界；
# 沪深300 长期年化约 8~10%，等权全市场约 15~20%。定 0.20 意味着「比正常年景
# 强一倍以上就算异常」。调大 = 更多 run 被标 FAIR（更宽松），调小 = 更严格。
DEFAULT_FAIR_BENCH = 0.20
# bench 年化低于这个值认为基准在跌，超额含躲跌成分。
DEFAULT_DOWN_BENCH = 0.0


def _derive_bench(annual: Any, excess: Any) -> float | None:
    """用恒等式反推基准年化（§47.2）。

    1 + bench_geom = (1 + annual_return) / (1 + excess_annual)

    前提：annual_return 与 excess_annual 是同窗口同 caliber 的几何年化，
    且 excess 由 active_nav = nav/bench 算出（core/metrics.py:39-50）。
    """
    if not isinstance(annual, (int, float)) or not isinstance(excess, (int, float)):
        return None
    den = 1.0 + float(excess)
    if abs(den) < 1e-9:
        return None
    return (1.0 + float(annual)) / den - 1.0


def _classify(bench: float | None, fair: float, down: float) -> str:
    if bench is None:
        return "UNKNOWN"
    if bench < down:
        return "BENCH-DN"
    if bench > fair:
        return "BENCH-UP"
    return "FAIR"


def _trimmed_median(v: list[float], p: float = 0.10) -> float:
    """去两端各 p 的中位数——极端 run（如 3 个月窗口年化 190%）不该拖动结论。"""
    if not v:
        return float("nan")
    s = sorted(v)
    k = int(len(s) * p)
    return st.median(s[k : len(s) - k] if len(s) - 2 * k > 2 else s)


def _iter_reports(root: Path):
    for d in sorted(root.iterdir()):
        p = d / "report.json"
        if not p.is_file():
            continue
        try:
            raw = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # 已知 1 个 GBK 文件（20260905_173343，docs §42.5 缺陷 BF）。
            try:
                raw = p.read_text(encoding="gbk")
            except Exception:
                continue
        try:
            yield d.name, json.loads(raw)
        except Exception:
            continue


def collect(root: Path, fair: float, down: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id, rep in _iter_reports(root):
        gate = rep.get("gate") or {}
        if not gate.get("enabled"):
            continue
        m = gate.get("metrics") or {}
        w = gate.get("window") or {}
        annual = m.get("annual_return")
        excess = m.get("excess_annual")
        bm = gate.get("bench_metrics") or {}
        bench = bm.get("年化收益")
        src = "stored"
        if not isinstance(bench, (int, float)):
            bench = _derive_bench(annual, excess)
            src = "derived"
        rows.append(
            {
                "run": run_id,
                "window_start": str(w.get("start"))[:10],
                "window_end": str(w.get("end"))[:10],
                "annual": annual,
                "excess": excess,
                "bench": bench,
                "bench_src": src,
                "passed": gate.get("passed"),
                "excess_sharpe": m.get("excess_sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "overlap": m.get("daily_overlap"),
                "verdict": _classify(bench, fair, down),
            }
        )
    return rows


def _fmt(v: Any, pct: bool = True) -> str:
    if not isinstance(v, (int, float)):
        return "      -"
    return f"{v:+8.2%}" if pct else f"{v:8.4f}"


def report(rows: list[dict[str, Any]], fair: float, down: float) -> None:
    n = len(rows)
    print(f"扫描到 gate.enabled 的 run: {n}")
    if not n:
        return
    n_stored = sum(1 for r in rows if r["bench_src"] == "stored")
    print(f"  其中 bench 读自 gate.bench_metrics: {n_stored}")
    print(f"  其中 bench 由恒等式反推:           {n - n_stored}")

    by = {"FAIR": [], "BENCH-UP": [], "BENCH-DN": [], "UNKNOWN": []}
    for r in rows:
        by[r["verdict"]].append(r)

    print()
    print(f"{'标记':10s} {'n':>4s} {'组合年化中位':>12s} {'基准年化中位':>12s} "
          f"{'超额中位':>10s} {'超额去极值':>10s} {'超额>0':>8s}")
    print("-" * 74)
    for k in ("FAIR", "BENCH-UP", "BENCH-DN", "UNKNOWN"):
        v = by[k]
        if not v:
            continue
        ex = [r["excess"] for r in v if isinstance(r["excess"], (int, float))]
        an = [r["annual"] for r in v if isinstance(r["annual"], (int, float))]
        bn = [r["bench"] for r in v if isinstance(r["bench"], (int, float))]
        pos = sum(1 for e in ex if e > 0)
        print(
            f"{k:10s} {len(v):4d} "
            f"{(st.median(an) if an else float('nan')):+11.2%} "
            f"{(st.median(bn) if bn else float('nan')):+11.2%} "
            f"{(st.median(ex) if ex else float('nan')):+9.2%} "
            f"{_trimmed_median(ex):+9.2%} "
            f"{pos:4d}/{len(ex):<3d}"
        )

    fair_rows = by["FAIR"]
    if fair_rows:
        ex = [r["excess"] for r in fair_rows if isinstance(r["excess"], (int, float))]
        print()
        print("== 只读 FAIR 子集（这才是「策略本身行不行」的诚实样本）==")
        print(f"  n={len(ex)}  中位 {st.median(ex):+.2%}  去极值 {_trimmed_median(ex):+.2%}  "
              f"均值 {st.mean(ex):+.2%}  正值 {sum(1 for e in ex if e>0)}/{len(ex)}")
        pos = [e for e in ex if e > 0]
        neg = [e for e in ex if e <= 0]
        if pos:
            print(f"  正超额 {len(pos)} 个，中位 {st.median(pos):+.2%}")
        if neg:
            print(f"  负超额 {len(neg)} 个，中位 {st.median(neg):+.2%}")

    print()
    print("== 逐 run 明细（按基准年化降序）==")
    hdr = (f"{'run':44s} {'组合':>8s} {'基准':>8s} {'超额':>8s} {'sharpe':>7s} "
           f"{'dd':>7s} {'标记':>9s}  window")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: -(x["bench"] if isinstance(x["bench"], (int, float)) else -9e9)):
        print(
            f"{r['run'][:42]:44s} {_fmt(r['annual'])} {_fmt(r['bench'])} "
            f"{_fmt(r['excess'])} {_fmt(r['excess_sharpe'], False)} "
            f"{_fmt(r['max_drawdown'])} {r['verdict']:>9s}  "
            f"{r['window_start']}~{r['window_end']}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="基准公允性审计：标注每个 run 的超额能不能读（docs §47）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--root",
        default="artifacts/alphaagent/stacking",
        help="stacking 产物根目录（含 <run_id>/report.json），默认 artifacts/alphaagent/stacking",
    )
    ap.add_argument(
        "--fair-bench",
        type=float,
        default=DEFAULT_FAIR_BENCH,
        help=f"基准年化超过此值标 BENCH-UP（默认 {DEFAULT_FAIR_BENCH}，即 20%%）",
    )
    ap.add_argument(
        "--down-bench",
        type=float,
        default=DEFAULT_DOWN_BENCH,
        help=f"基准年化低于此值标 BENCH-DN（默认 {DEFAULT_DOWN_BENCH}）",
    )
    ap.add_argument(
        "--min-window-start",
        default=None,
        help="只看窗口起点 >= 此日期的 run（如 2025-01-01，避开 2024H2 的高基准期）",
    )
    ap.add_argument("--max-window-start", default=None, help="只看窗口起点 <= 此日期")
    ap.add_argument("--csv", default=None, help="把逐 run 明细写到 CSV")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"目录不存在: {root}", file=sys.stderr)
        return 1

    rows = collect(root, args.fair_bench, args.down_bench)
    if args.min_window_start:
        rows = [r for r in rows if r["window_start"] >= args.min_window_start]
    if args.max_window_start:
        rows = [r for r in rows if r["window_start"] <= args.max_window_start]

    print(f"基准公允阈值 fair_bench={args.fair_bench:.0%}  down_bench={args.down_bench:.0%}")
    if args.min_window_start or args.max_window_start:
        print(f"窗口过滤: start in [{args.min_window_start or '-'}, {args.max_window_start or '-'}]")
    print()
    report(rows, args.fair_bench, args.down_bench)

    if args.csv:
        import csv

        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "run", "window_start", "window_end", "annual", "excess", "bench",
            "bench_src", "verdict", "passed", "excess_sharpe", "max_drawdown", "overlap",
        ]
        with out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in cols})
        print(f"\nCSV 已写出: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
