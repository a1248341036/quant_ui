"""`amount_q` 单一真源护栏（2026-12-04，docs §20.6）。

缺陷 M 的收口回归：改前 `amount_q` 在全仓有四个值在漂——

  - `core/engine/config.py` 的 `BacktestConfig` / `run_backtest` 签名默认 **0.3**
  - `core/walkforward.py` 五个函数签名默认 **0.3**
  - `core/event_engine/runner.py` 签名默认 **0.3**
  - `core/paper/rebalance.py` / `core/event_engine/jq/entry.py` /
    `backend/alphaagent_service.py` / `backend/qweave_runner.py` 裸字面量 **0.2**
  - `core/trading_config.py` 的 `AMOUNT_Q` = **0.2**
  - ML 门禁要求显式 **0.0**

同一批候选、同一窗口，仅改这一个参数，超额年化中位差 **9.77pp**
（`aq=0.3` 中位 −9.35% vs `aq=0` 中位 +3.42%，`aq0` 更好 98/133 = 74%）。
极端案例 `sml_f_np_yoy_atc` 三个口径差 120pp。

本文件锁三件事：
1. `trading_config.AMOUNT_Q` 是唯一真源，各入口签名默认值必须与它相等；
2. `EngineGateCriteria.amount_q` 保持 `None`（沿用引擎默认），语义不变；
3. 源码层扫描：`core/` / `backend/` 下不允许再出现 `amount_q=0.x` 一类裸字面量。
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from core import trading_config
from core.engine.config import BacktestConfig, run_backtest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("core", "backend")
# 允许出现裸数字的位置：本测试自身、注释行
_ALLOW_FILES = {"test_amount_q_single_source.py"}
_PATTERN = re.compile(r"amount_q\s*=\s*(?:float\(\s*)?\d")


def _source_hits() -> list[str]:
    """扫描 core/ backend/ 下所有 .py，返回疑似硬编码 amount_q 的位置。"""
    hits: list[str] = []
    for d in SCAN_DIRS:
        for path in (REPO_ROOT / d).rglob("*.py"):
            if path.name in _ALLOW_FILES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if _PATTERN.search(line) and "trading_config" not in line:
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {stripped}")
    return hits


def test_trading_config_is_single_source() -> None:
    """真源本身的值与档位（0.2 = 配置中心口径，非 ML 的 0.0）。"""
    assert trading_config.AMOUNT_Q == pytest.approx(0.2)
    assert 0.0 <= trading_config.AMOUNT_Q < 1.0


def test_run_backtest_default_matches_single_source() -> None:
    """缺陷 M 主体：run_backtest 签名默认此前硬编码 0.3。"""
    default = inspect.signature(run_backtest).parameters["amount_q"].default
    assert default == pytest.approx(trading_config.AMOUNT_Q)


def test_backtest_config_field_matches_single_source() -> None:
    """BacktestConfig 与 run_backtest 必须同源，否则内部构造会再次分叉。"""
    field_default = inspect.signature(BacktestConfig).parameters["amount_q"].default
    assert field_default == pytest.approx(trading_config.AMOUNT_Q)


def test_walkforward_defaults_match_single_source() -> None:
    """walkforward 的五个公开函数此前各自写死 0.3。"""
    from core import walkforward

    checked = 0
    for name, obj in vars(walkforward).items():
        if not callable(obj) or inspect.isclass(obj):
            continue
        try:
            params = inspect.signature(obj).parameters
        except (TypeError, ValueError):
            continue
        if "amount_q" not in params:
            continue
        assert params["amount_q"].default == pytest.approx(
            trading_config.AMOUNT_Q
        ), f"core.walkforward.{name} 的 amount_q 默认值与真源不一致"
        checked += 1
    # 已知至少 5 个函数带该参数；为 0 说明扫描逻辑失效，同样算失败
    assert checked >= 5, f"walkforward 中只找到 {checked} 个带 amount_q 的函数"


def test_event_engine_runner_default_matches_single_source() -> None:
    from core.event_engine.runner import run_event_backtest

    default = inspect.signature(run_event_backtest).parameters["amount_q"].default
    assert default == pytest.approx(trading_config.AMOUNT_Q)


def test_engine_gate_criteria_stays_none() -> None:
    """门禁层语义不变：None = 沿用引擎默认，不是自己再抄一个数字。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import (
        EngineGateCriteria,
    )

    field_default = inspect.signature(EngineGateCriteria).parameters["amount_q"].default
    assert field_default is None


def test_no_hardcoded_amount_q_outside_single_source() -> None:
    """防回归：core/ 与 backend/ 下不允许再出现 amount_q=0.x 裸字面量。"""
    hits = _source_hits()
    assert hits == [], "发现 amount_q 硬编码，应改用 trading_config.AMOUNT_Q：\n" + "\n".join(
        hits
    )
