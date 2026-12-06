"""回撤目标 → 策略仓位反推。

本系统内部择时门已被实证证伪（见 docs/drawdown_gate_research_20261129.md），
唯一可靠的回撤控制手段是策略仓位：回撤近似按仓位线性缩放，而夏普随仓位
下降单调上升。因此正确的用法是反推——先定能承受的回撤，再算仓位。

用法：
    >>> suggest_equity_weight(0.15)          # 目标回撤 15% → 建议仓位
    0.37
    >>> suggest_equity_weight(0.15, hist_max_drawdown=0.30)
    0.5
"""
from __future__ import annotations

from .storage import DEFAULT_RISK


def suggest_equity_weight(
    target_drawdown: float,
    hist_max_drawdown: float | None = None,
) -> float:
    """按目标最大回撤反推策略仓位。

    target_drawdown: 可承受的最大回撤（正数，如 0.15 表示 -15%）。
    hist_max_drawdown: 满仓口径的历史最大回撤（正数）。默认取
        DEFAULT_RISK["hist_max_drawdown"]（6 年真实成本 -40.7%）。

    返回 equity_weight ∈ (0, 1]，可直接写进账户 risk_config["equity_weight"]。

    注意：回撤与仓位近似线性（实测 100%/70%/50% → -26.7%/-18.7%/-13.2%，
    线性度良好），但仓位压得越低，现金拖累越大，年化也近似线性下降。
    想要"回撤减半、年化不减半"是不存在的——加杠杆/加择时都做不到。
    """
    tgt = float(target_drawdown)
    if tgt <= 0:
        raise ValueError("target_drawdown 必须为正数（表示回撤幅度）")
    base = (float(hist_max_drawdown) if hist_max_drawdown is not None
            else float(DEFAULT_RISK["hist_max_drawdown"]))
    if base <= 0:
        raise ValueError("hist_max_drawdown 必须为正数")
    w = tgt / base
    return round(min(max(w, 0.0), 1.0), 4)


DEFAULT_REGIME_SCALE = 0.5
"""弱市叠加系数 `regime_scale` 的默认值。**必须与引擎真源一致**：

- `core.selection.SelectionPolicy.regime_scale` 默认 0.5
- `core.engine.config.BacktestConfig.regime_scale` 默认 0.5

`tests/test_paper_regime_scale.py` 有 parity 守卫，改任一处不同步会红。
"""


def resolve_regime_scale(risk: dict | None) -> float:
    """把账户 risk_config 解析成引擎的 `regime_scale` ∈ [0, 1]。

    与 `resolve_position_scale` 同一条纪律：**禁止** `risk.get("regime_scale", 0.5) or 0.5`
    —— 那是 `or` 家族第三次踩同一个坑（前两次是 `equity_weight`）：`regime_scale=0.0`
    是「弱市 ADX 门触发时**清仓**」的合法语义（`core/selection.py::scale_for_regime`
    返回 0.0 ⇒ `build_targets` 把全部目标权重乘成 0 ⇒ `sell_down_to_target` 减到零），
    被 `or 0.5` 抹成半仓后，风险承诺静默落空且不报错。

    risk 为 None / 缺键 / 值为 None → DEFAULT_REGIME_SCALE（向后兼容）。
    越界值夹到 [0, 1]。
    """
    if not risk:
        return DEFAULT_REGIME_SCALE
    raw = risk.get("regime_scale")
    if raw is None:
        return DEFAULT_REGIME_SCALE
    return min(max(float(raw), 0.0), 1.0)


def resolve_position_scale(risk: dict | None) -> float:
    """把账户 risk_config 解析成引擎的 position_scale ∈ [0, 1]。

    唯一入口：所有要走「策略仓位」的调用方都必须经过这里，避免各处自己写
    `risk.get("equity_weight", 1.0) or 1.0` —— 那个写法会把 0.0 变成 1.0
    （清仓配置被静默当成满仓），本仓库已经踩过两次。

    risk 为 None / 缺键 / 值为 None → 1.0（满仓，向后兼容）。
    越界值夹到 [0, 1]。
    """
    if not risk:
        return 1.0
    raw = risk.get("equity_weight")
    if raw is None:
        return 1.0
    return min(max(float(raw), 0.0), 1.0)
