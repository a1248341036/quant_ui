"""Generic metric rule evaluator used by frozen evaluation profiles."""

from __future__ import annotations

import math
from typing import Any


def metric_at(metrics: dict[str, Any], path: str) -> Any:
    current: Any = metrics
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def evaluate_rules(metrics: dict[str, Any], rules: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    """逐条求值。``expected`` 缺失/非数值恒判 fail。

    ``on_missing``（2026-12-03 新增，默认 ``"fail"``）：当 **actual** 取不到或非有限
    数值时的处置。

    - ``"fail"``（默认，历史行为）：判不通过。适用于「指标必然存在」的规则。
    - ``"skip"``：判通过并打 ``skipped=True``。用于指标只在部分 profile 生产的规则
      ——例如 ``quantile_portfolio.tradable_depth_excess.k5`` 只存在于挂了完整
      `_BASE_METRICS` 的档位，`train_screen_lite` / `train_screen_turnover` 刻意
      关掉深度曲线（保吞吐）；若在这些档位按 fail 处理会**误拒全部因子**。
      注意 skip 只豁免 actual 缺失，``expected`` 非法仍判 fail（配置写错必须暴露）。
    """
    out: list[dict[str, Any]] = []
    for rule in rules:
        path = str(rule.get("metric") or "")
        op = str(rule.get("op") or "")
        expected = rule.get("value")
        actual = metric_at(metrics, path)
        try:
            actual_num = float(actual)
            expected_num = float(expected)
            valid = math.isfinite(actual_num) and math.isfinite(expected_num)
        except (TypeError, ValueError):
            actual_num = expected_num = float("nan")
            valid = False
        if not valid and str(rule.get("on_missing") or "fail") == "skip":
            try:
                expected_ok = math.isfinite(float(expected))
            except (TypeError, ValueError):
                expected_ok = False
            if expected_ok:
                out.append({
                    "metric": path, "op": op, "expected": expected,
                    "actual": actual, "passed": True, "skipped": True,
                })
                continue
        if op == "gte":
            passed = valid and actual_num >= expected_num
        elif op == "lte":
            passed = valid and actual_num <= expected_num
        elif op == "abs_gte":
            passed = valid and abs(actual_num) >= expected_num
        elif op == "abs_lte":
            passed = valid and abs(actual_num) <= expected_num
        else:
            passed = False
        out.append({"metric": path, "op": op, "expected": expected, "actual": actual, "passed": passed})
    return out
