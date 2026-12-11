"""评估结果的指标视图——**唯一真源**（缺陷 MW / §70.233）。

引擎输出的评估指标有三种形状，读侧必须用同一条规则取：

1. `summary` 是扁平字典、直接带 `ic` / `icir`（`train_screen` / `full` 等 profile）；
2. `summary` 为空、指标落在 `metrics.cross_sectional_core`（实测 421 条 `evaluate_factor`）；
3. `summary` 里既有顶层键又有 `cross_sectional_core` 子字典（`cross_sectional_core` 与
   `size_neutral_decay` 等插件并列时）。

历史上有三份各抄一遍的实现（`factor_reviewer._precheck_summary`、
`bench/extended_metrics` 的 `summary or metrics`、`tools/_dispatch` 的
`metrics.cross_sectional_core or summary`），其中只有第一份在 §70.217 里修对
（会展开 `cross_sectional_core`），另外两份读不到 core 里的 `ic`。本模块收口规则，
其余调用点全部委托到这里（纪律 239/258：重复实现要删，不要对齐）。

**缺值语义**：没有值就是 `None`——`eval_metric_num` 只回答「有没有一个数」，
不回答「这个数够不够大」。`bool` 不算数值（`True` 不是 IC），非数值字符串同样 `None`。
"""

from __future__ import annotations

from typing import Any

CORE_BLOCK = "cross_sectional_core"


def eval_metric_view(payload: dict[str, Any] | None) -> dict[str, Any]:
    """返回归并后的指标视图，不抛异常。

    优先级：`summary` → `metrics`（前者为空时）；随后把 `cross_sectional_core`
    子字典**展开进同一层**，顶层已有的同名键优先（§70.217 定的口径）。
    任何一层不是 `dict` 都按「没有」处理。
    """
    if not isinstance(payload, dict):
        return {}
    view = payload.get("summary")
    if not isinstance(view, dict) or not view:
        view = payload.get("metrics")
    if not isinstance(view, dict):
        return {}
    core = view.get(CORE_BLOCK)
    if isinstance(core, dict):
        merged = dict(core)
        merged.update({k: v for k, v in view.items() if k != CORE_BLOCK})
        return merged
    return view


def eval_metric_num(payload: dict[str, Any] | None, key: str) -> float | None:
    """取一个**数值**指标；缺失 / `None` / `bool` / 非数值串都返回 `None`。"""
    raw = eval_metric_view(payload).get(key)
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None
