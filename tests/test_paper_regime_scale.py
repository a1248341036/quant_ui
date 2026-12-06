"""缺陷 FR（§70.94）：模拟盘的 `regime_scale=0.0`（弱市清仓）不得被 `or` 抹成 0.5。

背景：`core/paper/rebalance.py` 因子腿原写成
`regime_scale=float(risk.get("regime_scale", 0.5) or 0.5)`，
`or` 会把显式的 0.0 判为假值 ⇒ 清仓配置静默变成半仓。这与 AGENTS 红线 2
（`... or 1.0` 把清仓变满仓）是同一个坑的第三次出现（前两次都是 `equity_weight`）。

本组守卫：
1. `resolve_regime_scale` 缺键 / None → 引擎默认值，且与两处引擎真源 parity；
2. 显式 0.0 → 0.0（核心回归）；
3. 越界夹到 [0, 1]；
4. 引擎确实把 0.0 当真（`scale_for_regime` → `build_targets` 目标权重全 0 = 清仓）；
5. 结构守卫：rebalance.py 里不许再出现 `regime_scale` 的 `or` 写法。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from core.paper.allocation import (
    DEFAULT_REGIME_SCALE,
    resolve_position_scale,
    resolve_regime_scale,
)
from core.selection import SelectionPolicy

REBALANCE_SRC = (
    Path(__file__).resolve().parents[1] / "core" / "paper" / "rebalance.py"
)


def test_default_regime_scale_matches_engine_sources():
    """默认值只有一份真源：引擎 dataclass 与 SelectionPolicy 都必须等于它。"""
    import dataclasses

    from core.engine.config import BacktestConfig

    engine_default = {
        f.name: f.default for f in dataclasses.fields(BacktestConfig)
    }["regime_scale"]
    assert DEFAULT_REGIME_SCALE == 0.5
    assert engine_default == DEFAULT_REGIME_SCALE
    assert SelectionPolicy().regime_scale == DEFAULT_REGIME_SCALE


def test_missing_or_none_falls_back_to_default():
    assert resolve_regime_scale(None) == DEFAULT_REGIME_SCALE
    assert resolve_regime_scale({}) == DEFAULT_REGIME_SCALE
    assert resolve_regime_scale({"regime_scale": None}) == DEFAULT_REGIME_SCALE


def test_explicit_zero_survives():
    """核心回归：清仓语义必须逐位保留（修复前这里是 0.5）。"""
    assert resolve_regime_scale({"regime_scale": 0.0}) == 0.0
    assert resolve_regime_scale({"regime_scale": 0}) == 0.0
    assert resolve_regime_scale({"regime_scale": "0.0"}) == 0.0


def test_out_of_range_is_clamped():
    assert resolve_regime_scale({"regime_scale": 1.7}) == 1.0
    assert resolve_regime_scale({"regime_scale": -0.3}) == 0.0


def test_regime_scale_does_not_disturb_position_scale():
    """两个旋钮各自独立：改一个不许影响另一个（纪律 65）。"""
    risk = {"regime_scale": 0.0, "equity_weight": 0.6}
    assert resolve_regime_scale(risk) == 0.0
    assert resolve_position_scale(risk) == 0.6
    # 反过来同样成立：equity_weight=0.0 不该让 regime_scale 掉档
    risk2 = {"equity_weight": 0.0, "regime_scale": 1.0}
    assert resolve_position_scale(risk2) == 0.0
    assert resolve_regime_scale(risk2) == 1.0


def test_engine_treats_zero_regime_scale_as_liquidation():
    """引擎侧语义取证：policy.regime_scale=0.0 + ADX 门触发 ⇒ 目标权重全 0（清仓）。"""
    from core.selection import PortfolioBuilder

    builder = PortfolioBuilder(codes=["600000.SH", "600001.SH"])
    candidates = np.array([0, 1])
    scores = np.array([-3.0, -1.0])  # ascending：越小越先选

    def targets_for(regime_scale: float) -> dict:
        policy = SelectionPolicy(top_n=2, regime_adx=50.0, regime_scale=regime_scale)
        _chosen, targets = builder.build_targets(
            policy, candidates, scores, market_adx=10.0,
        )
        return targets

    zero = targets_for(0.0)
    half = targets_for(0.5)
    assert zero and all(v == 0.0 for v in zero.values()), zero
    assert half and all(abs(v - 0.25) < 1e-12 for v in half.values()), half


def test_rebalance_has_no_truthiness_on_regime_scale():
    """结构守卫：`risk.get("regime_scale", ...) or ...` 这种写法不许回来（忽略注释）。"""
    src = REBALANCE_SRC.read_text(encoding="utf-8")
    assert "resolve_regime_scale(risk)" in src
    code_lines = [
        ln for ln in src.splitlines() if not ln.lstrip().startswith("#")
    ]
    code = "\n".join(code_lines)
    bad = re.findall(r"regime_scale[^\n]*\bor\b", code)
    assert not bad, f"regime_scale 上仍有 `or` 回落：{bad}"
    # 同族的 slippage_bps 也不许再用 `or`（显式 0.0 = 零滑点）
    assert not re.findall(r'slippage_bps[^\n]*SLIPPAGE_BPS\)\s*or\b', code)
