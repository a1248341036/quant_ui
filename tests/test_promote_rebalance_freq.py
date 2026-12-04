"""`scripts/promote_candidates._entry_rebalance_freq` 单测（docs §33.3 缺陷 AG）。

## 背景

`promote_candidates._promote_one` 重放候选时必须把因子**自身**的 `rebalance_freq`
传给 `FactorSubmitService.submit`。此前不传，`submit.py:586` 的

    chosen_freq = str(rebalance_freq or engine_cfg.get("freq") or "daily").lower()

回落到 spec 的 `engine_gate.freq`（活跃值 `"weekly"`），于是 `technical_monthly`
因子被按周频回测。实测（`artifacts/_tmp/_r33_freq_probe.json`，只切 freq、其他全同）：

    monthly: excess_annual 0.5276 / max_dd −0.2298 / excess_sharpe 1.3024
    weekly : excess_annual 0.3758 / max_dd −0.2667 / excess_sharpe 1.0167

影响面：候选池 152 个里 92 个（60.5%）的 `rebalance_freq` 不是 weekly。

## 本测试守的边界

1. 合法三档原样返回（大小写/空白归一）；
2. 缺失、空串、`None`、非法值一律返回 `None`（= 沿用 spec 回落，不越权改写口径）；
3. 不把 `research_mode` 当频率用（两者是不同字段，映射会踩 R26 的口径污染）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "promote_candidates.py"


def _load_module():
    """独立加载 promote_candidates，避免 pytest 收集期 import 副作用。"""
    spec = importlib.util.spec_from_file_location("_promote_candidates_under_test", _SCRIPT)
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        pytest.skip(f"无法加载 {_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pc():
    return _load_module()


@pytest.mark.parametrize("freq", ["daily", "weekly", "monthly"])
def test_valid_freq_passthrough(pc, freq):
    assert pc._entry_rebalance_freq({"rebalance_freq": freq}) == freq


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  MONTHLY  ", "monthly"),
        ("Weekly", "weekly"),
        ("DAILY", "daily"),
    ],
)
def test_normalizes_case_and_whitespace(pc, raw, expected):
    assert pc._entry_rebalance_freq({"rebalance_freq": raw}) == expected


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"rebalance_freq": None},
        {"rebalance_freq": ""},
        {"rebalance_freq": "   "},
        {"rebalance_freq": "hourly"},
        {"rebalance_freq": "quarterly"},
        {"rebalance_freq": 1},
        {"research_mode": "technical_monthly"},  # 不得由 mode 反推频率
    ],
)
def test_invalid_or_missing_returns_none(pc, entry):
    assert pc._entry_rebalance_freq(entry) is None


def test_none_means_fall_back_to_spec(pc):
    """`None` 是「沿用 spec 回落」的显式信号，submit 侧据此走 `engine_cfg["freq"]`。"""
    assert pc._entry_rebalance_freq({}) is None
    # 对照：活跃 spec 的 freq 是 weekly，所以 None 会让因子按周频回测
    assert pc._entry_rebalance_freq({"rebalance_freq": "monthly"}) == "monthly"
