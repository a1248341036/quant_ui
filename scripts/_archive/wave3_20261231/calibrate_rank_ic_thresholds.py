# -*- coding: utf-8 -*-
"""重标定 Rank IC 主尺子阈值（2026-12-18，Task 2B）。

读取存量 candidate registry（默认 candidate_main），按 label 持有期
（label_1d / label_5d / label_20d）分组输出：
  |ic|、|rank_ic|、|icir|、|rank_icir| 的 p25/p50/p75/p90 与 |rank_ic|/|ic| 倍率，
并按「当前 Pearson 通过率」与「35% 通过率」两个锚点给出推荐 rank 阈值。

只读 registry，不修改任何门槛/配置。真实存量条目多数没有 train_rank_icir
（旧评估未落盘），脚本用同口径恒等式近似 rank_icir ≈ rank_ic * icir / ic
并在输出里标注为 proxy，不把它冒充实测值。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

QUANTILES = (25, 50, 75, 90)


def _abs_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return abs(f) if np.isfinite(f) else None


def _quantile_table(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {f"p{q}": None for q in QUANTILES}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{q}": float(np.percentile(arr, q)) for q in QUANTILES}


def _label_group(entry: dict[str, Any]) -> str:
    metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
    cfg = entry.get("ingest_config") if isinstance(entry.get("ingest_config"), dict) else {}
    label = str(metrics.get("label_col") or entry.get("eval_label") or cfg.get("label_col") or "")
    m = re.search(r"label[_-]?(\d+)d", label.lower())
    return f"label_{m.group(1)}d" if m else "unknown"


def collect_rows(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for fid, entry in registry.items():
        if not isinstance(entry, dict):
            continue
        m = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        ic = _abs_float(m.get("train_ic", m.get("ic")))
        icir = _abs_float(m.get("train_icir", m.get("icir")))
        rank_ic = _abs_float(m.get("train_rank_ic", m.get("rank_ic")))
        rank_icir = _abs_float(m.get("train_rank_icir", m.get("rank_icir")))
        rank_icir_source = "measured"
        if rank_icir is None and rank_ic is not None and ic is not None and icir is not None and ic > 1e-12:
            # 仅 proxy：假设日频 rank / pearson 的波动尺度同阶，用恒等式 icir=ic/std 反推
            rank_icir = rank_ic * icir / ic
            rank_icir_source = "proxy"
        row = {
            "factor_id": fid,
            "ic": ic, "icir": icir, "rank_ic": rank_ic, "rank_icir": rank_icir,
            "rank_icir_source": rank_icir_source if rank_icir is not None else "missing",
            "val_ic": _abs_float(m.get("val_ic")),
            "val_rank_ic": _abs_float(m.get("val_rank_ic")),
        }
        groups.setdefault(_label_group(entry), []).append(row)
    return groups


def _joint_pass(rows: list[dict[str, Any]], ic_key: str, icir_key: str,
                ic_thr: float, icir_thr: float) -> float:
    usable = [r for r in rows if r.get(ic_key) is not None and r.get(icir_key) is not None]
    if not usable:
        return float("nan")
    return float(np.mean([(r[ic_key] >= ic_thr) and (r[icir_key] >= icir_thr) for r in usable]))


def recommend_rank_thresholds(rows: list[dict[str, Any]], target_pass_rate: float) -> dict[str, Any]:
    """在 |rank_ic| / |rank_icir| 的同一分位 q 上取阈值，使联合通过率最接近目标。"""
    usable = [r for r in rows if r.get("rank_ic") is not None and r.get("rank_icir") is not None]
    if not usable:
        return {"min_abs_ic": None, "min_icir": None, "pass_rate": None, "target_pass_rate": target_pass_rate}
    ric = np.asarray([r["rank_ic"] for r in usable], dtype=np.float64)
    rir = np.asarray([r["rank_icir"] for r in usable], dtype=np.float64)
    best: dict[str, Any] | None = None
    for q in np.arange(0.0, 100.0, 0.25):
        t_ic = float(np.percentile(ric, q))
        t_ir = float(np.percentile(rir, q))
        rate = float(np.mean((ric >= t_ic) & (rir >= t_ir)))
        score = abs(rate - target_pass_rate)
        if best is None or score < best["_score"]:
            best = {
                "_score": score, "quantile": float(q),
                "min_abs_ic": t_ic, "min_icir": t_ir, "pass_rate": rate,
                "target_pass_rate": target_pass_rate,
            }
    assert best is not None
    best.pop("_score", None)
    return best


def calibrate(registry: dict[str, Any], *, default_ic: float = 0.020, default_icir: float = 0.28) -> dict[str, Any]:
    groups = collect_rows(registry)
    report: dict[str, Any] = {"total_entries": sum(len(v) for v in groups.values()), "defaults": {"min_abs_ic": default_ic, "min_icir": default_icir}, "groups": {}}
    for g in sorted(groups, key=lambda x: (x == "unknown", int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 9999, x)):
        rows = groups[g]
        q = {key: _quantile_table([r[key] for r in rows if r.get(key) is not None])
             for key in ("ic", "rank_ic", "icir", "rank_icir")}
        ratios = [r["rank_ic"] / r["ic"] for r in rows
                  if r.get("rank_ic") is not None and r.get("ic") is not None and r["ic"] > 1e-12]
        current_rate = _joint_pass(rows, "ic", "icir", default_ic, default_icir)
        rank_rate_same_thr = _joint_pass(rows, "rank_ic", "rank_icir", default_ic, default_icir)
        anchored = (current_rate if np.isfinite(current_rate) and 0.0 < current_rate < 1.0 else 0.35)
        report["groups"][g] = {
            "n": len(rows),
            "n_rank_icir_measured": sum(1 for r in rows if r["rank_icir_source"] == "measured"),
            "n_rank_icir_proxy": sum(1 for r in rows if r["rank_icir_source"] == "proxy"),
            "quantiles": q,
            "abs_rank_over_pearson_ratio": {**_quantile_table(ratios), "median": float(np.median(ratios)) if ratios else None},
            "pearson_pass_rate_current_thresholds": current_rate,
            "rank_pass_rate_using_old_pearson_thresholds": rank_rate_same_thr,
            "recommended_rank_align_observed": recommend_rank_thresholds(rows, anchored),
            "recommended_rank_align_35pct": recommend_rank_thresholds(rows, 0.35),
        }
    return report


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Rank IC 阈值重标定（存量 candidate registry 分位对照）",
        "",
        f"- 样本：{report['total_entries']} 条存量候选；当前 Pearson 默认门槛 min_abs_ic={report['defaults']['min_abs_ic']}、min_icir={report['defaults']['min_icir']}。",
        "- 说明：旧条目未落盘 train_rank_icir，表中 |rank_icir| 除实测外以 proxy（|rank_ic|×|icir|/|ic|）估计并标出数量；结论供人工定调，不自动改默认门槛。",
        "",
        "## 分组分位表",
        "",
        "| 分组 | n | rank_icir 实测/代理 | 指标 | p25 | p50 | p75 | p90 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g, d in report["groups"].items():
        q = d["quantiles"]
        for key, label in (("ic", "abs(ic)"), ("rank_ic", "abs(rank_ic)"), ("icir", "abs(icir)"), ("rank_icir", "abs(rank_icir)")):
            lines.append(
                f"| {g} | {d['n']} | {d['n_rank_icir_measured']}/{d['n_rank_icir_proxy']} | {label} | "
                + " | ".join(_fmt(q[key][f'p{x}']) for x in QUANTILES) + " |"
            )
        rq = d["abs_rank_over_pearson_ratio"]
        lines.append(f"| {g} | 倍率 | — | abs(rank_ic/ic) | " + " | ".join(_fmt(rq[f'p{x}']) for x in QUANTILES) + f" |")
    lines += [
        "",
        "## 推荐 Rank 阈值（候选门 min_abs_ic / min_icir）",
        "",
        "| 分组 | 当前 Pearson 通过率 | 旧阈值直接套 Rank 通过率 | 锚点 | 推荐 min_abs_ic(rank) | 推荐 min_icir(rank_icir) | 实际联合通过率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g, d in report["groups"].items():
        for anchor_key, name in (("recommended_rank_align_observed", "对齐当前观测"), ("recommended_rank_align_35pct", "对齐 35%")):
            r = d[anchor_key]
            lines.append(
                f"| {g} | {_fmt(d['pearson_pass_rate_current_thresholds'])} | {_fmt(d['rank_pass_rate_using_old_pearson_thresholds'])} | {name} | "
                f"{_fmt(r.get('min_abs_ic'), 5)} | {_fmt(r.get('min_icir'), 4)} | {_fmt(r.get('pass_rate'))} |"
            )
    lines += [
        "",
        "## 判读",
        "",
        "- 存量 registry 是已经过筛选的幸存者，Pearson 通过率高只说明池子已被筛过，不代表全市场自然通过率；按当前通过率锚定会偏松，按 35% 锚定更接近重新定档的保守刻度。",
        "- 分组倍率中位显示月频（20d）的 |rank_ic| 明显高于 |ic|，说明原始 Pearson 对月频厚尾标签存在系统性压低；是否对 fundamental / technical_monthly / technical_event_monthly 启用 rank 需结合重放后的组合层 A/B 由人工定调。",
        "- 默认保持 ic_metric=pearson（旧行为逐位不变）；本表仅作启用前的分布依据。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="重标定 Rank IC 阈值（只读 candidate registry）")
    ap.add_argument("--registry", default="", help="candidate registry JSON 路径（默认 candidate_main）")
    ap.add_argument("--default-ic", type=float, default=0.020)
    ap.add_argument("--default-icir", type=float, default=0.28)
    ap.add_argument("--json-out", default="", help="可选：另存 JSON 结果")
    ap.add_argument("--md-out", default="", help="可选：另存 Markdown 表")
    args = ap.parse_args()
    if args.registry:
        path = Path(args.registry)
    else:
        from core import factor_categories
        path = factor_categories.candidate_registry_path("technical")
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(registry, dict):
        raise SystemExit(f"registry 不是对象：{path}")
    report = calibrate(registry, default_ic=args.default_ic, default_icir=args.default_icir)
    md = render_markdown(report)
    print(md)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
