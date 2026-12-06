# -*- coding: utf-8 -*-
"""对比两次 ML 组合 run 的**口径**与**读数**，回答「这两个数字为什么不一样」。

为什么需要这个脚本
    §70.62 定的规矩是「跨口径不得同表、不得换算」，可 corpus 里 96 份 `report.json`
    的 `gate` 段本来就带齐了口径（`ruler` / `eval_params` / `bench_metrics` /
    `thresholds`，缺陷 DL/CY/GN 陆续补齐的），却**没有任何工具把它读出来做差**
    —— 于是「A 的 +43.9% 和 B 的 +6.5% 谁更好」仍然靠肉眼比对 `run_id` 和记忆，
    而这恰恰是成熟项目（MLflow `runs compare` / qlib `recorder`）的标准能力。
    本脚本只做一件事：把两份 report 的同一批键摊开做差，并**明确判断这两条读数
    到底能不能比**。

判读规则（唯一真源，别在别处再写一份）
    · `ruler` / `eval_params` / `fee_caliber` 有差 ⇒ **口径不同**：读数可记录、
      不可同表、不可换算。
    · 只有 `bench_metrics` / `metrics` 有差 ⇒ **口径相同**：差异是读数差异，可直接比。
    · `thresholds` 有差 ⇒ 口径相同但**判定线不同**，`passed` 不可直接比。

    `fee_caliber` 为什么单列一段（缺陷 IB，§70.152）：`ruler` / `eval_params` 里的
    `sell_cost` 是**入参**（万12.5 常数），而引擎在 `statutory_stamp_duty=True` 时
    会把它换成按日期解析的法定日程（2023-08-28 印花税减半 ⇒ 万7.5）。两条 run 的
    参数逐位相同、实际扣的钱不同；不做差这一格就会把它们判成「同口径可比」。

用法
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py <runA> <runB>
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py 20261206_121740 20261206_172139
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py --list          # 列最近 20 个 run
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py A B --json       # 机读

    `<runA>` 可以是 run_id（相对 `artifacts/alphaagent/stacking/`）、run 目录、
    或任意 `report.json` 路径。

退出码：0 = 口径相同（可直接比）；2 = 口径不同（禁止同表）；1 = 输入有问题。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "artifacts" / "alphaagent" / "stacking"

# 口径段：这些键有差 ⇒ 读数不可比（§70.62 / 纪律 116「口径唯一真源」）
CALIBER_SECTIONS = ("ruler", "eval_params", "fee_caliber")
# 判定线段：口径相同但门槛不同 ⇒ `passed` 不可直接比
THRESHOLD_SECTION = "thresholds"
# 读数段：这些键有差是**正常**的，就是我们要看的差异
READING_SECTIONS = ("metrics", "bench_metrics")
# run 级元数据（决定「同一批数据、同一份分数」的前提）
META_KEYS = (
    "run_id", "eval_mode", "label_days", "score_smooth", "blend_weight",
    "panel_start", "panel_end", "mining_end", "isolation",
)

_MISSING = object()


def resolve_report(target: str, root: Path = DEFAULT_ROOT) -> Path:
    """把 run_id / 目录 / report.json 路径统一解成一个现存的 report.json。"""
    p = Path(target)
    if p.is_file():
        return p
    if p.is_dir():
        cand = p / "report.json"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"{p} 下没有 report.json")
    cand = root / target / "report.json"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"找不到 run：{target}（试过 {p} 与 {cand}）")


def load_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 不是 report 字典")
    return data


def _gate(rep: dict[str, Any]) -> dict[str, Any]:
    gate = rep.get("gate")
    return gate if isinstance(gate, dict) else {}


def _flat(rep: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """把两份 report 压成同一层：段名 -> {键: 值}。

    `ruler` / `eval_params` / `fee_caliber` / `thresholds` / `metrics` /
    `bench_metrics` 都在 `gate` 段里；run 级元数据单独成段 `meta`。缺段返回空字典，
    **不返回 None**（否则下游要判两种「没有」）。
    """
    gate = _gate(rep)
    out: dict[str, dict[str, Any]] = {}
    for name in (*CALIBER_SECTIONS, THRESHOLD_SECTION, *READING_SECTIONS):
        sec = gate.get(name)
        out[name] = dict(sec) if isinstance(sec, dict) else {}
    out["meta"] = {k: rep[k] for k in META_KEYS if k in rep}
    return out


def diff_section(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """逐键做差，返回 `(键, A 值, B 值)`；缺键用 `_MISSING` 而不是 None（纪律 134）。"""
    rows: list[tuple[str, Any, Any]] = []
    for key in sorted(set(a) | set(b)):
        va = a.get(key, _MISSING)
        vb = b.get(key, _MISSING)
        if va is _MISSING or vb is _MISSING or va != vb:
            rows.append((key, va, vb))
    return rows


def _fmt(value: Any) -> str:
    if value is _MISSING:
        return "—"
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return f"[{len(value)} 项]"
    if isinstance(value, dict):
        return f"{{{len(value)} 键}}"
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "…"


def verdict(diffs: dict[str, list[tuple[str, Any, Any]]]) -> tuple[str, list[str]]:
    """判读：口径是否相同。返回 `(结论代码, 说明行)`。

    结论代码是机读的（`same_caliber` / `different_caliber` / `different_threshold`），
    说明行是给人看的。**口径不同时不给「谁更好」**——那不是本脚本能回答的问题。
    """
    notes: list[str] = []
    caliber_diff = {s: diffs.get(s) or [] for s in CALIBER_SECTIONS}
    if any(caliber_diff.values()):
        for name, rows in caliber_diff.items():
            if rows:
                notes.append(f"{name} 有 {len(rows)} 处不同：{', '.join(r[0] for r in rows)}")
        notes.append(
            "结论：**口径不同** ⇒ 两条读数可以记录，不可同表比较、不可换算"
            "（§70.62 纪律；换算会把窗口内送转/ST/基准边界混成常数偏移）")
        return "different_caliber", notes
    if diffs.get(THRESHOLD_SECTION):
        rows = diffs[THRESHOLD_SECTION]
        notes.append(f"thresholds 有 {len(rows)} 处不同：{', '.join(r[0] for r in rows)}")
        notes.append("结论：口径相同、**判定线不同** ⇒ 读数可直接比，`passed` 不可直接比")
        return "different_threshold", notes
    notes.append("结论：口径与判定线均相同 ⇒ 读数差异可直接比较")
    return "same_caliber", notes


def build_diff(rep_a: dict[str, Any], rep_b: dict[str, Any]) -> dict[str, Any]:
    flat_a, flat_b = _flat(rep_a), _flat(rep_b)
    sections = sorted(set(flat_a) | set(flat_b))
    diffs = {name: diff_section(flat_a.get(name, {}), flat_b.get(name, {})) for name in sections}
    code, notes = verdict(diffs)
    return {"verdict": code, "notes": notes, "diffs": diffs}


def format_report(diff: dict[str, Any], name_a: str, name_b: str) -> str:
    lines = [f"A = {name_a}", f"B = {name_b}", ""]
    for section, rows in diff["diffs"].items():
        if not rows:
            lines.append(f"[{section}] 无差异（{0}）")
            continue
        lines.append(f"[{section}] {len(rows)} 处不同")
        for key, va, vb in rows:
            lines.append(f"  {key:26s} A={_fmt(va):24s} B={_fmt(vb)}")
    lines.append("")
    lines.extend(f"· {n}" for n in diff["notes"])
    return "\n".join(lines)


def _list_runs(root: Path, limit: int = 20) -> list[str]:
    if not root.is_dir():
        return []
    runs = sorted((p for p in root.iterdir() if (p / "report.json").is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in runs[:limit]]


def _escape_pipes(text: str) -> str:
    """输出常被贴进 markdown 报告，`|` 会打散表格列，统一换成 `/`。"""
    return text.replace("|", "/")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="对比两次 run 的口径与读数")
    ap.add_argument("run_a", nargs="?", help="run_id / run 目录 / report.json")
    ap.add_argument("run_b", nargs="?", help="同上")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="run 根目录")
    ap.add_argument("--list", action="store_true", help="列出最近的 run 后退出")
    ap.add_argument("--json", action="store_true", help="机读输出")
    args = ap.parse_args(argv)
    root = Path(args.root)

    if args.list or not (args.run_a and args.run_b):
        runs = _list_runs(root)
        if not runs:
            print(f"{root} 下没有 run（report.json 全缺）", file=sys.stderr)
            return 1
        print("最近的 run（新→旧）：")
        for name in runs:
            print(f"  {name}")
        if not (args.run_a and args.run_b):
            print("\n用法：diff_run_caliber.py <runA> <runB>", file=sys.stderr)
            return 1 if not args.list else 0

    try:
        path_a = resolve_report(args.run_a, root)
        path_b = resolve_report(args.run_b, root)
        diff = build_diff(load_report(path_a), load_report(path_b))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.json:
        payload = {
            "a": str(path_a), "b": str(path_b), "verdict": diff["verdict"],
            "notes": diff["notes"],
            "diffs": {s: [[k, None if va is _MISSING else va,
                           None if vb is _MISSING else vb] for k, va, vb in rows]
                      for s, rows in diff["diffs"].items()},
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(_escape_pipes(format_report(diff, path_a.parent.name, path_b.parent.name)))

    return 0 if diff["verdict"] == "same_caliber" else 2


if __name__ == "__main__":
    raise SystemExit(main())
