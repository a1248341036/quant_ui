"""代码体量度量器 —— 「-90% 代码量」目标的唯一尺子。

为什么需要它：没有固定口径的尺子，任何「瘦身 90%」的讨论都会变成各说各话
（原始行数 / 代码行数 / 是否含测试 / 是否含一次性考古脚本 / 是否含第三方 vendored）。
本脚本把口径写死在代码里，产物是 JSON，可直接进 CI 当回归门槛。

口径定义
--------
raw   : 文件物理行数（含空行、注释、docstring）。反映仓库体积。
sloc  : 去掉空行、`#` 注释、模块/类/函数 docstring 后的有效行数。反映真实代码量。
范围  : 只统计 **git 跟踪的** 文件。未跟踪的临时目录（.temp/.worktrees/artifacts 等）
        不是仓库代码，把它们算进来只会让分母虚高、结论失真。
tier  : 按「删掉它会不会少功能」分组，这是唯一有意义的分组方式：
        product      产品代码：功能载体，删=掉功能
        tests        测试：功能保障，删=失去回归保护
        archaeology  一次性诊断/考古脚本与数据修补脚本：零运行时功能
        vendored     第三方/上游项目（CNEquity 等）：不是本项目代码

用法
----
    python scripts/measure_code_volume.py                 # 打印表格
    python scripts/measure_code_volume.py --json out.json # 落盘
    python scripts/measure_code_volume.py --check base.json  # 与基线比，超出容差则退出码 1
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = re.compile(r"(node_modules|\.venv|/dist/|__pycache__|site-packages|/\.git/|/\.worktrees/|/artifacts/)")

PY, WEB = ".py", (".ts", ".vue", ".js")


def tier_of(rel: str) -> str:
    top = rel.split("/")[0]
    if top in ("CNEquity", "sentiment-mvp"):
        return "vendored"
    if top == "tests":
        return "tests"
    if top in ("alphaagent", "core", "backend", "mcp_server") or rel.startswith("static/src/"):
        return "product"
    return "archaeology"


def walk() -> list[Path]:
    """git 跟踪的源码文件；无 git 时退回文件系统遍历。"""
    try:
        raw = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT, capture_output=True, check=True,
        ).stdout.decode("utf-8", "replace")
        rels = [r for r in raw.split("\0") if r]
    except (OSError, subprocess.CalledProcessError):
        rels = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file() and not SKIP.search("/" + p.relative_to(ROOT).as_posix())
        ]
    out = []
    for rel in rels:
        if SKIP.search("/" + rel) or not rel.endswith((PY, *WEB)):
            continue
        p = ROOT / rel
        if p.is_file():
            out.append(p)
    return out


def count(p: Path) -> tuple[int, int]:
    try:
        src = p.read_text("utf-8", errors="replace")
    except OSError:
        return (0, 0)
    lines = src.splitlines()
    raw = len(lines)
    if p.suffix != PY:
        return (raw, sum(1 for ln in lines if ln.strip() and not ln.lstrip().startswith(("//", "/*", "*", "<!--"))))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return (raw, sum(1 for ln in lines if ln.strip() and not ln.lstrip().startswith("#")))
    doc: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                d = body[0]
                doc.update(range(d.lineno, getattr(d, "end_lineno", d.lineno) + 1))
    sloc = sum(1 for i, ln in enumerate(lines, 1)
               if ln.strip() and not ln.strip().startswith("#") and i not in doc)
    return (raw, sloc)


def measure() -> dict:
    agg: dict[str, list[int]] = {}
    for p in walk():
        rel = p.relative_to(ROOT).as_posix()
        t = tier_of(rel)
        raw, sloc = count(p)
        a = agg.setdefault(t, [0, 0, 0])
        a[0] += 1
        a[1] += raw
        a[2] += sloc
    # 产品内部再按子系统拆一刀，方便按功能取舍
    sub: dict[str, int] = {}
    for p in walk():
        rel = p.relative_to(ROOT).as_posix()
        if tier_of(rel) != "product":
            continue
        parts = rel.split("/")
        key = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        sub[key] = sub.get(key, 0) + count(p)[1]
    total_raw = sum(v[1] for v in agg.values())
    total_sloc = sum(v[2] for v in agg.values())
    return {
        "tiers": {k: {"files": v[0], "raw": v[1], "sloc": v[2]} for k, v in sorted(agg.items())},
        "product_subsystems": dict(sorted(sub.items(), key=lambda kv: -kv[1])),
        "totals": {"files": sum(v[0] for v in agg.values()), "raw": total_raw, "sloc": total_sloc},
        "product_sloc": agg.get("product", [0, 0, 0])[2],
    }


def print_table(m: dict) -> None:
    print(f"{'tier':<12}{'files':>7}{'raw':>10}{'sloc':>10}")
    for k, v in m["tiers"].items():
        print(f"{k:<12}{v['files']:>7}{v['raw']:>10}{v['sloc']:>10}")
    t = m["totals"]
    print(f"{'TOTAL':<12}{t['files']:>7}{t['raw']:>10}{t['sloc']:>10}")
    print("\nproduct 子系统（sloc）:")
    for k, v in m["product_subsystems"].items():
        print(f"  {v:>7}  {k}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="把结果写到该路径")
    ap.add_argument("--check", help="与该基线 JSON 比较；sloc 超出容差返回 1")
    ap.add_argument("--tolerance", type=float, default=0.0, help="允许的 sloc 增长比例，默认 0")
    args = ap.parse_args()
    m = measure()
    print_table(m)
    if args.json:
        Path(args.json).write_text(json.dumps(m, indent=1, ensure_ascii=False), "utf-8")
        print(f"\nwrote {args.json}")
    if args.check:
        base = json.loads(Path(args.check).read_text("utf-8"))
        b, cur = base["totals"]["sloc"], m["totals"]["sloc"]
        delta = (cur - b) / b if b else 0.0
        print(f"\nbaseline sloc={b} current={cur} delta={delta:+.2%} (tolerance {args.tolerance:.2%})")
        if delta > args.tolerance:
            print("FAIL: 代码量超出基线容差")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
