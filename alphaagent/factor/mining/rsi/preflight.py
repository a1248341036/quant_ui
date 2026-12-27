"""RSI 表达式预检：DSL 语法/字段校验 + 算子白名单 + 结构风险告警。

纯文本静态检查，不加载任何面板或数据文件。
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

from alphaagent.dsl.core.guard import _strip_string_literals
from alphaagent.dsl.core.parser import (
    check_for_invalid_operators,
    check_parentheses_balance,
)
from alphaagent.dsl.eval import (
    _operator_names,
    compile_multi_line_factor,
    referenced_column_names,
)
from alphaagent.factor.mining.tools._precheck import precheck_expression

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_KEYWORDS = {"if", "else", "elif", "for", "while", "and", "or", "not", "in", "is", "lambda", "return"}


def legal_operators() -> frozenset[str]:
    """动态获取合法算子集合（不硬编码副本）。"""
    try:
        names = set(_operator_names())
    except Exception:  # noqa: BLE001
        names = set()
    if not names:
        try:
            from alphaagent.dsl.core import operators as _ops

            names = {n for n in dir(_ops) if n.isupper() and not n.startswith("_")}
        except Exception:  # noqa: BLE001
            names = set()
    return frozenset(names)


def _extract_calls(expr: str) -> list[str]:
    cleaned = _strip_string_literals(expr)
    seen: list[str] = []
    for m in _CALL_RE.finditer(cleaned):
        name = m.group(1)
        if name.lower() in _KEYWORDS:
            continue
        if name not in seen:
            seen.append(name)
    return seen


def _empty_result() -> dict[str, Any]:
    return {"ok": False, "errors": [], "warnings": [], "referenced_fields": [], "unknown_ops": []}


def _apply_extra_rules(
    expr: str, res: dict[str, Any], extra_rules: Sequence[Any] | None
) -> None:
    """逐条正则匹配基因组扩展规则；正则异常安全降级为 warning。"""
    if not extra_rules:
        return
    for idx, rule in enumerate(extra_rules):
        if not isinstance(rule, dict):
            res["warnings"].append(f"扩展规则[{idx}] 非法跳过")
            continue
        rid = str(rule.get("id") or f"rule_{idx}")
        pattern = rule.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            res["warnings"].append(f"扩展规则[{rid}] 缺少 pattern 跳过")
            continue
        try:
            matched = re.search(pattern, expr)
        except re.error as exc:
            res["warnings"].append(f"扩展规则[{rid}] 正则非法跳过: {exc}")
            continue
        if not matched:
            continue
        message = str(rule.get("message") or rid)
        if rule.get("severity") == "error":
            res["errors"].append(f"[{rid}] {message}")
        else:
            res["warnings"].append(f"[{rid}] {message}")


def preflight_dsl(
    expr: str,
    known_columns: Sequence[str] | None = None,
    extra_rules: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """对 DSL 表达式做静态预检，返回结构化结果（extra_rules=None 完全兼容旧行为）。"""
    res = _empty_result()
    text = (expr or "").strip() if isinstance(expr, str) else ""
    if not text:
        res["errors"].append("表达式为空")
        return res

    res["referenced_fields"] = referenced_column_names(text)

    try:
        check_parentheses_balance(text)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"括号检查失败: {exc}")
        _apply_extra_rules(text, res, extra_rules)
        return res

    try:
        check_for_invalid_operators(text)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"非法运算符: {exc}")
        _apply_extra_rules(text, res, extra_rules)
        return res

    try:
        compile_multi_line_factor(
            text,
            columns=list(known_columns) if known_columns is not None else None,
        )
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"编译失败: {exc}")
        _apply_extra_rules(text, res, extra_rules)
        return res

    legal = legal_operators()
    unknown = [c for c in _extract_calls(text) if c not in legal]
    if unknown:
        res["unknown_ops"] = unknown
        res["errors"].append(f"未知算子: {', '.join(unknown)}")
        _apply_extra_rules(text, res, extra_rules)
        return res

    try:
        pre = precheck_expression(text)
    except Exception as exc:  # noqa: BLE001
        res["warnings"].append(f"结构预检异常跳过: {exc}")
        pre = None
    if isinstance(pre, dict):
        payload = pre.get("result", pre) if pre.get("ok", True) else pre
        risks = payload.get("risks") or []
        for risk in risks:
            if isinstance(risk, dict):
                hint = risk.get("hint") or risk.get("kind") or "结构风险"
                res["warnings"].append(f"{risk.get('kind', 'risk')}: {hint}")
            else:
                res["warnings"].append(str(risk))

    _apply_extra_rules(text, res, extra_rules)
    res["ok"] = not res["errors"]
    return res


def _item_expr(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("expr", "expression"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return ""


def preflight_batch(
    items: Iterable[Any],
    known_columns: Sequence[str] | None = None,
    extra_rules: Sequence[Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """批量预检，返回 (passed, rejected)。每项带原 item 与预检结果。"""
    passed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        expr = _item_expr(item)
        result = preflight_dsl(expr, known_columns=known_columns, extra_rules=extra_rules)
        record = {"index": idx, "item": item, "expr": expr, "result": result}
        (passed if result["ok"] else rejected).append(record)
    return passed, rejected
