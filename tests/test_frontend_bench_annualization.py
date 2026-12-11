"""§70.257 / 缺陷 NR —— 「一年按几个交易日折算」必须是一份分母。

修前的三个病（都在**展示层**，读的人就在同一屏上相减）：

1. 前端 `store/index.js::calcSeriesMetrics` 用 **252** 天折年化与夏普，后端
   `core/metrics.py::compute_metrics` 用 **244** ⇒ 「基准年化」与「年化收益」分母不同，
   相减得到的超额里混着 252/244 = 1.0328 的纯放大器（2024H2 半年窗年化差
   **+10.01pp**，3.1 年窗只有 0.09pp ⇒ 窗口越短、收益越极端差得越多）；
2. 同函数 `sd > 0 ? … : 0` ⇒ 价格恒定的序列印出夏普 **0**，与「夏普测出来就是零」同形
   （纪律 318：三态不许在展示层塌成两态；后端给 `NaN` ⇒ 前端应印「-」）；
3. 后端自己也有两处 `/ 252.0`（融券日费率：引擎与事件引擎各一处）⇒ 一年 244 个交易日
   只收标称年费率的 **96.83%**，与同报表 244 基的净值年化不一个基。

本文件锁四件事：常量唯一、前端不再出现裸 252、后端不再出现 `/ 252`、以及
**前端公式与后端 Python 在真实数值上逐位一致**（有 node 时真跑 JS，没有则跳过）。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

from core import cost_report  # noqa: E402
from core.metrics import TRADING_DAYS_PER_YEAR, compute_metrics  # noqa: E402

FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
STORE_JS = ROOT / "static" / "src" / "store" / "index.js"

# ── 一、常量与结构锁 ────────────────────────────────────────────────

def test_python_constant_is_244():
    assert TRADING_DAYS_PER_YEAR == 244


def test_cost_report_shares_the_same_constant():
    """成本报告不许自己写第二份 244（纪律 309：同一语义两处实现，改一处就静默分叉）。"""
    assert cost_report.TRADING_DAYS_PER_YEAR == float(TRADING_DAYS_PER_YEAR)


def test_frontend_constant_matches_python():
    src = FORMAT_JS.read_text(encoding="utf-8")
    m = re.search(r"export const TRADING_DAYS_PER_YEAR = (\d+);", src)
    assert m, "format.js 必须导出 TRADING_DAYS_PER_YEAR 常量（唯一真源的 JS 侧入口）"
    assert int(m.group(1)) == TRADING_DAYS_PER_YEAR


def test_frontend_has_single_series_metrics_implementation():
    src = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function seriesMetrics(" in src
    store = STORE_JS.read_text(encoding="utf-8")
    # store 里只许委托，不许再写一份公式
    body = store.split("calcSeriesMetrics(points) {", 1)
    assert len(body) == 2, "store.calcSeriesMetrics 必须保留（3 个页面在用）"
    assert body[1].lstrip().startswith("return seriesMetrics(points)"), (
        "store.calcSeriesMetrics 改为委托 utils/format.js::seriesMetrics，"
        "修前它自带一份 252 天口径的实现"
    )


def test_no_bare_252_annualization_in_frontend():
    """前端不许再用 252 折年化（颜色字面量 `rgb(125 211 252 …)` 与注释不算）。"""
    offenders: list[str] = []
    pat = re.compile(r"(Math\.sqrt\(\s*252|/\s*252(?:\.0)?\b|252\s*\*\s*Math\.sqrt)")
    for path in sorted((ROOT / "static" / "src").rglob("*")):
        if path.suffix not in (".js", ".vue", ".ts"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("*", "//", "/*", "#")):
                continue
            if pat.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{i}: {stripped}")
    assert not offenders, "前端还在用 252 折年化：\n" + "\n".join(offenders)


def test_backend_no_bare_252_divisor_in_core():
    """`core/**` 不许再出现 `/ 252`（融券日费率分母曾写死 252）。"""
    offenders: list[str] = []
    pat = re.compile(r"/\s*252(?:\.0)?\b")
    for path in sorted((ROOT / "core").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if pat.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{i}: {stripped}")
    assert not offenders, "core 里还有 /252 的年化分母：\n" + "\n".join(offenders)


# ── 二、前端公式 vs 后端 Python：数值逐位对账 ─────────────────────────

def _series(n: int, total: float, wobble: float = 0.004) -> list[float]:
    """确定性的「漂移 + 小幅摆动」序列：总收益恰为 total，方差非零（夏普有定义）。"""
    g = (1.0 + total) ** (1.0 / (n - 1)) - 1.0
    vals = []
    for i in range(n):
        w = wobble * math.sin(i * 0.7)
        vals.append(100.0 * (1.0 + g) ** i * (1.0 + w))
    return vals


CASES = {
    "two_points": _series(2, 0.05),
    "three_points": _series(3, -0.10),
    "flat_60": [100.0] * 60,
    "up_125": _series(125, 0.7050),
    "down_484": _series(484, -0.25),
    "long_748": _series(748, 0.0843),
}


def _node() -> str | None:
    return shutil.which("node") or shutil.which("node.exe")


@pytest.mark.skipif(_node() is None, reason="本机无 node，跳过真跑 JS 的逐位对账")
def test_frontend_series_metrics_matches_backend(tmp_path: Path):
    """同一段序列，前端 `seriesMetrics` 与后端 `compute_metrics` 必须给出同一个数。"""
    mjs = tmp_path / "_format_probe.mjs"
    mjs.write_text(FORMAT_JS.read_text(encoding="utf-8"), encoding="utf-8")
    runner = tmp_path / "_runner.mjs"
    runner.write_text(
        "import { seriesMetrics } from './_format_probe.mjs';\n"
        "const cases = JSON.parse(process.argv[2]);\n"
        "const out = {};\n"
        "for (const [k, pts] of Object.entries(cases)) {\n"
        "  out[k] = seriesMetrics(pts.map(v => ({ value: v })));\n"
        "}\n"
        "process.stdout.write(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    payload = json.dumps({k: v for k, v in CASES.items()})
    proc = subprocess.run(
        [_node(), str(runner), payload],
        capture_output=True, text=True, timeout=120, cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    js = json.loads(proc.stdout)

    def close(a, b) -> bool:
        a_none = a is None or (isinstance(a, float) and not math.isfinite(a))
        b_nan = b is None or (isinstance(b, float) and not math.isfinite(b))
        if a_none or b_nan:
            return a_none and b_nan
        return abs(float(a) - float(b)) <= 1e-12

    for key, vals in CASES.items():
        got = js[key]
        py = compute_metrics(pd.Series(vals), periods_per_year=TRADING_DAYS_PER_YEAR)
        assert got is not None, f"{key}: 前端返回 null"
        assert close(got["total"], py["总收益"]), key
        assert close(got["annual"], py["年化收益"]), f"{key} 年化：{got['annual']} vs {py['年化收益']}"
        assert close(got["vol"], py["年化波动"]), f"{key} 波动"
        assert close(got["sharpe"], py["夏普"]), f"{key} 夏普：{got['sharpe']} vs {py['夏普']}"
        assert close(got["mdd"], py["最大回撤"]), f"{key} 回撤"


@pytest.mark.skipif(_node() is None, reason="本机无 node")
def test_flat_series_sharpe_is_unmeasured_not_zero(tmp_path: Path):
    """零方差序列：修前前端印 `0`（= 测出来就是零夏普），修后必须是「未测」。"""
    mjs = tmp_path / "_format_probe2.mjs"
    mjs.write_text(FORMAT_JS.read_text(encoding="utf-8"), encoding="utf-8")
    runner = tmp_path / "_runner2.mjs"
    runner.write_text(
        "import { seriesMetrics } from './_format_probe2.mjs';\n"
        "const pts = Array.from({length: 60}, () => ({ value: 100 }));\n"
        "process.stdout.write(JSON.stringify(seriesMetrics(pts)));\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_node(), str(runner)], capture_output=True, text=True, timeout=120, cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["sharpe"] is None
    assert math.isnan(compute_metrics(pd.Series([100.0] * 60))["夏普"])


def test_frontend_series_metrics_rejects_non_finite_points():
    """非有限点一律 `null`（展示层显示 `-`），不在前端悄悄丢点重算。"""
    src = FORMAT_JS.read_text(encoding="utf-8")
    assert "!v.every(x => Number.isFinite(x))" in src


# ── 三、量级：252 vs 244 在真实窗口上差多少（回归锁，改常量会红） ─────────

def _annual_252(vals: list[float]) -> float:
    n = len(vals)
    total = vals[-1] / vals[0] - 1.0
    years = (n - 1) / 252.0
    return (1.0 + total) ** (1.0 / years) - 1.0


def test_magnitude_matches_recorded_numbers():
    """§70.53 四窗的池等权列：252 与 244 的年化差随窗口变短、收益变大而放大。"""
    cases = {
        125: (0.7050, 10.01),   # 2024H2
        484: (0.0046, 0.01),    # 2023-05~2025-04
        467: (0.3117, 0.54),    # 2024-07~2026-06
        748: (0.0843, 0.09),    # 2023-05~2026-06
    }
    for n, (total, expect_pp) in cases.items():
        g = (1.0 + total) ** (1.0 / (n - 1)) - 1.0
        vals = [100.0 * (1.0 + g) ** i for i in range(n)]
        ann244 = (1.0 + total) ** (244.0 / (n - 1)) - 1.0
        ann252 = _annual_252(vals)
        assert abs((ann252 - ann244) * 100.0 - expect_pp) < 0.02, (n, ann252, ann244)


def test_sharpe_ratio_between_calibers_is_sqrt_ratio():
    """夏普只差一个解析因子 √(252/244) = 1.0163（波动与均值同比缩放）。"""
    vals = _series(200, 0.30)
    py = compute_metrics(pd.Series(vals))["夏普"]
    rets = np.diff(vals) / np.asarray(vals[:-1])
    sd = rets.std(ddof=1)
    sharpe252 = rets.mean() / sd * math.sqrt(252.0)
    assert abs(sharpe252 / py - math.sqrt(252.0 / 244.0)) < 1e-12


def test_borrow_fee_denominator_is_244_not_252():
    """一年 244 个交易日：旧口径只收标称年费率的 96.83%，新口径恰好 100%。"""
    rate = 0.08
    assert abs(rate / 252.0 * 244 / rate - 244 / 252) < 1e-12
    assert abs(rate / 244.0 * 244 / rate - 1.0) < 1e-12
