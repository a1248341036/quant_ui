"""分位尺子守卫（缺陷 LJ / 纪律 219）。

三组判据：
1. **数值**：``alphaagent.core.stats.percentile`` 与 ``np.percentile``（linear）逐点一致、
   q=50 与 ``statistics.median`` 一致、空样本 → ``None``。
2. **小样本不许退化成极值**：n=5 的「P90」、n=10 的「P95」/「P10」在修前分别是
   max / max / min（``sorted(x)[int(n*q)]`` 的下标截断），这里逐档钉住。
3. **源码**：``alphaagent/ backend/ core/ scripts/`` 里不许再出现「下标算式当分位」的写法，
   并对四个已收口的调用点做源码锁（防止有人改回手写）。
"""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

import numpy as np
import pytest

from alphaagent.core.stats import median, percentile

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("alphaagent", "backend", "core", "scripts")


# ── 1. 数值 ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("pct", [0.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 100.0])
def test_percentile_matches_numpy_linear(pct: float) -> None:
    rng = np.random.default_rng(20261209)
    for n in (2, 3, 5, 10, 17, 24, 101):
        x = rng.normal(size=n) * 3.7 + 0.4
        got = percentile(x, pct)
        want = float(np.percentile(x, pct, method="linear"))
        assert got is not None
        assert math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12), (n, pct, got, want)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 10, 11, 24])
def test_p50_is_statistics_median(n: int) -> None:
    rng = np.random.default_rng(n)
    x = list(rng.normal(size=n))
    assert median(x) == pytest.approx(statistics.median(x), rel=0, abs=1e-12)
    assert percentile(x, 50) == pytest.approx(statistics.median(x), rel=0, abs=1e-12)


def test_empty_is_none_not_zero() -> None:
    """纪律 218：没有读数不许印成读数等于零。"""
    assert percentile([], 90) is None
    assert median([]) is None
    assert percentile([float("nan")], 50) is None


def test_single_value_and_bounds() -> None:
    assert percentile([0.42], 90) == pytest.approx(0.42)
    assert percentile([1.0, 3.0], 0.0) == pytest.approx(1.0)
    assert percentile([1.0, 3.0], 100.0) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], 101.0)


# ── 2. 小样本不许退化成极值 ─────────────────────────────────────────────
def test_small_n_percentiles_are_not_extremes() -> None:
    xs = [10.0, 20.0, 30.0, 40.0, 50.0]          # n=5
    assert percentile(xs, 90) < max(xs)          # 修前 int(5*0.9)=4 ⇒ 返回 50.0
    assert percentile(xs, 90) > percentile(xs, 50)

    x10 = sorted(float(v) for v in range(1, 11))  # n=10
    assert percentile(x10, 95) < max(x10)        # 修前 int(10*0.95)=9 ⇒ 返回 10.0
    assert percentile(x10, 10) > min(x10)        # 修前 int(10*0.1)=0 ⇒ 返回 1.0
    assert percentile(x10, 75) < max(x10)        # 修前 int(10*0.75)=7 ⇒ 8.0（此处不退化，仅钉住单调）


def test_old_formula_would_have_collapsed() -> None:
    """把旧写法当对照写死在测试里：它能通过就意味着公式没换。"""
    xs = sorted([10.0, 20.0, 30.0, 40.0, 50.0])
    old = xs[int(len(xs) * 0.9)]
    assert old == max(xs)
    assert percentile(xs, 90) != old


# ── 3. 源码守卫 ─────────────────────────────────────────────────────────
def _flag_index_percentiles(src: str) -> list[int]:
    """返回「用下标算式当分位」的行号：``x[int(<含 len 的乘法>)]`` / ``x[round(...)]``。"""
    hits: list[int] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return hits

    def _looks_like_quantile_index(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        if not isinstance(node.func, ast.Name) or node.func.id not in {"int", "round"}:
            return False
        inner = node.args[0] if node.args else None
        if inner is None:
            return False
        has_float = any(
            isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(inner)
        )
        has_len = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "len"
            for n in ast.walk(inner)
        )
        if has_float and has_len:
            return True
        # `round(p * (len(v) - 1))`：len 与减一相乘也算「下标式分位」
        has_minus_one = any(
            isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) for n in ast.walk(inner)
        )
        return has_float and has_minus_one

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and any(
            _looks_like_quantile_index(n) for n in ast.walk(node.slice)
        ):
            hits.append(getattr(node, "lineno", 0))
    return sorted(set(hits))


def test_scanner_positive_control(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        "def f(v):\n"
        "    a = sorted(v)[int(len(v) * 0.9)]\n"
        "    b = v[min(len(v) - 1, round(0.5 * (len(v) - 1)))]\n"
        "    return a, b\n",
        encoding="utf-8",
    )
    assert len(_flag_index_percentiles(probe.read_text(encoding="utf-8"))) == 2


def test_scanner_negative_controls() -> None:
    for src in (
        "x = len(v)\n",
        "y = [float(i) for i in range(int(3 * 4))]\n",
        "z = v[int(0.5)]\n",
        "w = percentile(v, 90)\n",
    ):
        assert _flag_index_percentiles(src) == [], src


def test_no_index_percentiles_in_source() -> None:
    offenders: list[str] = []
    for sub in SCAN_DIRS:
        for p in (ROOT / sub).rglob("*.py"):
            hits = _flag_index_percentiles(p.read_text(encoding="utf-8", errors="ignore"))
            if hits:
                offenders.append(f"{p.relative_to(ROOT)}:{hits}")
    assert offenders == [], f"仍有下标式分位：{offenders}"


def test_call_sites_use_single_source() -> None:
    em = (ROOT / "alphaagent/factor/mining/bench/extended_metrics.py").read_text(encoding="utf-8")
    for frag in (
        "percentile(novelty_max_corrs, 90)",
        "percentile(eval_wall_times, 95)",
        "percentile(attempt_gaps, 10)",
    ):
        assert frag in em, frag
    assert "from alphaagent.core.stats import percentile" in em

    bf = (ROOT / "scripts/backfill_run_metrics.py").read_text(encoding="utf-8")
    for frag in ("percentile(vals, 50)", "percentile(vals, 25)", "percentile(vals, 75)"):
        assert frag in bf, frag

    cal = (ROOT / "scripts/calibrate_slow_tier_thresholds.py").read_text(encoding="utf-8")
    assert "from alphaagent.core.stats import percentile" in cal
    assert "min(len(v) - 1, int(round(" not in cal


def test_compare_labels_still_paired() -> None:
    """P50/P95 是并排展示的同一张表：两个字段都必须存在，且同一估计量。"""
    src = (ROOT / "alphaagent/factor/mining/bench/compare.py").read_text(encoding="utf-8")
    assert "eval_latency_p50_s" in src
    assert "eval_latency_p95_s" in src
    assert "statistics.median" in (ROOT / "alphaagent/factor/mining/bench/extended_metrics.py").read_text(
        encoding="utf-8"
    )
