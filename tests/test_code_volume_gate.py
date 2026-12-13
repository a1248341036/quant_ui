"""体积回归门：仓库代码量不得超过 `scripts/code_volume_baseline.json` 的容差。

为什么要有这道门：2026-12-13 的瘦身审计（docs/refactor_slim_audit_20261213.md）证明本仓库的
代码量不可能靠「去重 / 删死代码」大幅下降，能守住的只有「不再无声膨胀」。历史教训是
一次性诊断脚本与数据修补脚本 419 个文件、5.3 万行进了主干，没有门就没人拦得住。

口径与 `scripts/measure_code_volume.py` 完全同源（git 跟踪文件 + SLOC 去空行/注释/docstring），
不在测试里另立一套计数，避免两把尺子。

容差默认 2%（约 4,700 行的正常演进余量），可用环境变量 `CODE_VOLUME_TOLERANCE` 调整：
    CODE_VOLUME_TOLERANCE=0            # 零增长：任何增加都失败
    CODE_VOLUME_TOLERANCE=0.05         # 放宽到 5%

注意：基线锁的是**当前工作区状态**。若回滚掉 165 个考古脚本的删除（`git checkout -- .`），
本门会随之报红——那是预期行为，此时应重新落基线而不是调大容差。
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_FILE = ROOT / "scripts" / "code_volume_baseline.json"
TOLERANCE = float(os.environ.get("CODE_VOLUME_TOLERANCE", "0.02"))


def _load_measure():
    spec = importlib.util.spec_from_file_location(
        "measure_code_volume", ROOT / "scripts" / "measure_code_volume.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def within_baseline(current: int, baseline: int, tolerance: float = TOLERANCE) -> bool:
    """纯比较函数：当前代码量是否仍在基线容差内（独立可测，不碰文件系统）。"""
    return current <= baseline * (1 + tolerance)


def test_gate_logic_rejects_growth():
    """门的两个方向都得成立：容差内放行、超容差拦截。"""
    assert within_baseline(1_000_000, 1_000_000, 0.02)
    assert within_baseline(1_010_000, 1_000_000, 0.02)
    assert not within_baseline(1_030_000, 1_000_000, 0.02)
    assert not within_baseline(1_000_001, 1_000_000, 0.0)


def test_repo_within_baseline():
    """整仓实测代码量必须在基线容差内。"""
    assert BASELINE_FILE.exists(), f"缺少基线文件 {BASELINE_FILE}，先跑 measure_code_volume.py --json"
    baseline = json.loads(BASELINE_FILE.read_text("utf-8"))["totals"]["sloc"]
    current = _load_measure().measure()["totals"]["sloc"]
    assert within_baseline(current, baseline), (
        f"代码量 {current:,} 超出基线 {baseline:,} 的 {TOLERANCE:.0%} 容差（多 {current - baseline:+,} 行）。"
        "先确认新增是否为产品所需；确认后重落基线："
        ".venv\\Scripts\\python.exe scripts\\measure_code_volume.py --json scripts\\code_volume_baseline.json"
    )
