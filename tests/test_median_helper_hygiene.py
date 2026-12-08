# -*- coding: utf-8 -*-
"""「印成中位 / p50 就必须是 median」——全仓尺子卫生（缺陷 LH/LI，纪律 216）。

背景（docs §70.204 / §70.205）：`sorted(x)[len(x) // 2]` 是**上中位**，n 为偶数时比真中位
偏高半格；而它被写进 `median_decision` 这类字段名、被报表标成「中位」、被前端标成
「(中位)」「P50(s)」。这不是舍入差，是「名字说的量」和「算出来的量」不是同一个量。

本文件做两件事：
1. **静态扫描**（AST，不看文本）——源码树里不允许再出现 `sorted(...)[len(...) // 2]`
   这种手写上中位；注释与文档字符串里的示例不算（它们不是 Subscript 节点）。
2. **行为断言**——几个入口的中位数必须是真 median（偶数取中间两个的平均）、
   没有读数必须是 `None`/`—` 而不是 `0.0`。
"""
from __future__ import annotations

import ast
import io
import re
import statistics
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# 只扫源码目录（`artifacts/`、`logs/`、`.venv/`、`node_modules/` 一律不碰，见 AGENTS.md）
SCAN_ROOTS = ("alphaagent", "backend", "core", "scripts")


# ─────────────────────────── 1. 静态扫描 ───────────────────────────

def _is_len_half(node: ast.AST) -> bool:
    """`len(x) // 2` 形状。"""
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.FloorDiv)
        and isinstance(node.left, ast.Call)
        and isinstance(node.left.func, ast.Name)
        and node.left.func.id == "len"
        and isinstance(node.right, ast.Constant)
        and node.right.value == 2
    )


def _is_sorted_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sorted"
    )


def _offenders(path: Path) -> list[tuple[int, str]]:
    """返回 (行号, 片段)：`sorted(...)[len(...) // 2]` 手写上中位。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):  # 非源码/损坏文件不参与判定
        return []
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        if not _is_sorted_call(node.value):
            continue
        if not _is_len_half(node.slice):
            continue
        out.append((getattr(node, "lineno", 0), "sorted(...)[len(...) // 2]"))
    return out


def test_no_upper_median_in_source_tree():
    """源码树里不再有手写上中位（再用就是名字与量对不上）。"""
    bad: list[str] = []
    for root in SCAN_ROOTS:
        for p in (REPO / root).rglob("*.py"):
            for line, snippet in _offenders(p):
                bad.append(f"{p.relative_to(REPO)}:{line}  {snippet}")
    assert not bad, "手写上中位（上中位 ≠ median）：\n" + "\n".join(bad)


def test_scanner_actually_detects_the_pattern(tmp_path):
    """阳性对照：扫描器不是永远为真。"""
    probe = tmp_path / "probe.py"
    probe.write_text("x = sorted(v)[len(v) // 2]\n", encoding="utf-8")
    assert _offenders(probe), "扫描器对已知上中位样本零命中 ⇒ 上一条断言是假绿"


def test_scanner_ignores_correct_median(tmp_path):
    """阴性对照：真 median 写法不被误报。"""
    probe = tmp_path / "ok.py"
    probe.write_text(
        "import statistics\n"
        "a = statistics.median(v)\n"
        "b = sorted(v)[len(v) // 2 - 1]\n",
        encoding="utf-8",
    )
    assert not _offenders(probe)


# ─────────────────────────── 2. 行为断言 ───────────────────────────

def _load_script(name: str):
    """按路径加载 scripts/ 下的脚本（它们不是包的一部分）。"""
    import importlib.util

    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"_probe_{path.stem}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "vals, expect",
    [
        ([3.0], 3.0),
        ([1.0, 3.0], 2.0),          # 上中位会给 3.0
        ([1.0, 2.0, 3.0], 2.0),
        ([1.0, 2.0, 3.0, 4.0], 2.5),  # 上中位会给 3.0
        ([-0.10, 0.0, 0.10, 0.20], 0.05),  # 上中位会给 0.10
    ],
)
def test_admit_median_is_true_median(vals, expect):
    mod = _load_script("admit_ml_runs.py")
    assert mod._median(vals) == pytest.approx(expect)


def test_admit_median_empty_is_none_not_zero():
    mod = _load_script("admit_ml_runs.py")
    assert mod._median([]) is None


def test_night_summary_median_and_render():
    mod = _load_script("night_summary_report.py")
    assert mod._median([0.02, 0.04]) == pytest.approx(0.03)
    assert mod._median([0.02, 0.04, 0.06]) == pytest.approx(0.04)
    # 空列表曾经返回 0.0 ⇒ 报表印 0.0，读起来像「实测为零」
    assert mod._median([]) is None
    assert mod._fmt_med(None) == "—"
    assert mod._fmt_med(0.03) == "0.0300"


def _row(run: str, excess: float, gross: float, **kw) -> dict:
    row = {
        "run": run,
        "window": "2025-01-01~2026-01-01",
        "freq": "daily",
        "folds": 4,
        "excess": excess,
        "gross": gross,
        "state": "ADMIT",
        "caliber": {"adjust_corporate_actions": True, "bench_basis_cash": "close",
                    "labeled": True, "missing": [], "ruler_present": True},
        "caliber_label": "CA/close",
    }
    row.update(kw)
    return row


def test_admit_status_table_uses_true_median():
    """状态表四行的「净α中位」也必须是真 median（修前它与头条用了两把尺子）。"""
    mod = _load_script("admit_ml_runs.py")
    rows = [
        _row("r1", 0.10, 0.20),
        _row("r2", 0.20, 0.30),
        _row("r3", -0.10, 0.00, state="REJECT:bench"),
        _row("r4", 0.00, 0.10, state="REJECT:bench"),
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.report(rows, min_folds=2, fair=0.20, down=0.0)
    text = buf.getvalue()
    # 通过行：净α 0.10/0.20 ⇒ 真中位 +15.00%，上中位会是 +20.00%
    admit_line = next(ln for ln in text.splitlines() if ln.startswith("通过"))
    assert "+15.00%" in admit_line, admit_line
    assert "+20.00%" not in admit_line, admit_line
    reject_line = next(ln for ln in text.splitlines() if ln.startswith("基准不合格"))
    assert "-5.00%" in reject_line, reject_line  # (−10% + 0%) / 2


def test_backend_v4_aggregates_use_statistics_median():
    """API 的 `median_*` 三个字段必须来自 `statistics.median`（源码级锁定）。"""
    src = (REPO / "backend" / "routers" / "alphaagent.py").read_text(encoding="utf-8")
    for key in ("median_effective_novelty_rate", "median_facet_coverage",
                "median_family_coverage"):
        line = next((ln for ln in src.splitlines() if f'v4_agg["{key}"]' in ln), None)
        assert line is not None, key
        assert "statistics.median" in line, f"{key} 没用 statistics.median: {line}"


def test_bench_and_run_metrics_use_statistics_median():
    """`max_corr_median` / `eval_latency_p50_s` / `gap_med` / `median_retention` 同一条规矩。"""
    ext = (REPO / "alphaagent" / "factor" / "mining" / "bench"
           / "extended_metrics.py").read_text(encoding="utf-8")
    for pat in (r"max_corr_med = .*statistics\.median",
                r"p50_lat = .*statistics\.median",
                r"gap_med = .*statistics\.median"):
        assert re.search(pat, ext), pat
    rm = (REPO / "alphaagent" / "factor" / "mining" / "run_metrics.py").read_text(encoding="utf-8")
    assert re.search(r"median_retention = .*statistics\.median", rm)


def test_median_agrees_with_stdlib_across_random_samples():
    """两个脚本的 `_median` 与 `statistics.median` 在整个小样本域上逐点一致。"""
    import random

    mod_admit = _load_script("admit_ml_runs.py")
    mod_night = _load_script("night_summary_report.py")
    rng = random.Random(20261209)
    for _ in range(200):
        n = rng.randint(1, 9)
        vals = [round(rng.uniform(-1, 1), 4) for _ in range(n)]
        assert mod_admit._median(vals) == pytest.approx(statistics.median(vals))
        assert mod_night._median(vals) == pytest.approx(statistics.median(vals))
