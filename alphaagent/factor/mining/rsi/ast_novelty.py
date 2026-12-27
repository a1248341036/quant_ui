"""Pure-Python AST structural novelty checks for AlphaAgent DSL expressions.

Borrowed design from QuantaAlpha's FactorRegulator (subtree duplication +
complexity regularisation: SL / free-arg ratio / unique-vars ratio).
Zero third-party dependencies: parses DSL via ``ast`` after rewriting
``$col`` to ``__col_col``; multi-line ``a = ...\\nb = ...\\na + b`` is
inlined before canonicalisation.
"""
from __future__ import annotations

import ast
import copy
import re
from typing import Any

_COL_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_COL_TOKEN = "__col_"
_BINOPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
    ast.Pow: "**", ast.Mod: "%",
}
_UNARY = {ast.UAdd: "+", ast.USub: "-", ast.Not: "not"}
_EMPTY: tuple = ("empty",)


def _to_python(expr: Any) -> str:
    return _COL_RE.sub(lambda m: f"{_COL_TOKEN}{m.group(1)}", str(expr or ""))


class _Inliner(ast.NodeTransformer):
    def __init__(self, env: dict[str, ast.AST], seen: frozenset[str] = frozenset()):
        self.env = env
        self.seen = seen

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load) and node.id in self.env and node.id not in self.seen:
            bound = copy.deepcopy(self.env[node.id])
            return _inline(bound, self.env, self.seen | {node.id})
        return node


def _inline(node: ast.AST, env: dict[str, ast.AST], seen: frozenset[str] = frozenset()) -> ast.AST:
    return _Inliner(env, seen).visit(copy.deepcopy(node))


def _parse_node(expr: Any) -> ast.AST | None:
    text = _to_python(expr).strip()
    if not text:
        return None
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError:
        pass
    try:
        mod = ast.parse(text, mode="exec")
    except SyntaxError:
        return None
    env: dict[str, ast.AST] = {}
    last: ast.AST | None = None
    for stmt in mod.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            env[stmt.targets[0].id] = _inline(stmt.value, env)
        elif isinstance(stmt, ast.Expr):
            last = _inline(stmt.value, env)
        else:
            return None
    return last


def _norm(node: ast.AST, normalized_cols: bool) -> tuple:
    if isinstance(node, ast.Call):
        func = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "?")
        parts = [_norm(a, normalized_cols) for a in node.args]
        parts += [("kw", kw.arg, _norm(kw.value, normalized_cols)) for kw in node.keywords]
        return ("call", func, *parts)
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op), type(node.op).__name__)
        return ("binop", op, _norm(node.left, normalized_cols), _norm(node.right, normalized_cols))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op), type(node.op).__name__)
        return ("unop", op, _norm(node.operand, normalized_cols))
    if isinstance(node, ast.Name):
        if node.id.startswith(_COL_TOKEN):
            col = node.id[len(_COL_TOKEN):]
            return ("col", "$COL" if normalized_cols else col)
        return ("name", node.id)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return ("const", node.value)
        if isinstance(node.value, (int, float)):
            return ("num", round(float(node.value), 12))
        return ("const", repr(node.value))
    return ("other", ast.dump(node))


def _tree(expr: Any, normalized_cols: bool = False) -> tuple:
    node = _parse_node(expr)
    if node is None:
        return _EMPTY
    try:
        return _norm(node, normalized_cols)
    except Exception:  # noqa: BLE001
        return _EMPTY


def parse_dsl_tree(expr: str) -> tuple:
    """Canonical hashable AST tuple; ``("empty",)`` on empty/unparseable input."""
    return _tree(expr, normalized_cols=False)


def _children(tree: tuple) -> list[tuple]:
    return [x for x in tree[1:] if isinstance(x, tuple)]


def _size(tree: tuple) -> int:
    return 1 + sum(_size(c) for c in _children(tree))


def _walk(tree: tuple):
    yield tree
    for c in _children(tree):
        yield from _walk(c)


def ast_subtrees(expr: str, min_size: int = 2, normalized_cols: bool = False) -> set[tuple]:
    """Normalized AST subtrees with node count >= min_size."""
    tree = _tree(expr, normalized_cols=normalized_cols)
    if tree == _EMPTY:
        return set()
    return {t for t in _walk(tree) if _size(t) >= max(1, int(min_size))}


def complexity_metrics(expr: str) -> dict[str, Any]:
    """Structural complexity metrics (depth / nodes / ops / cols / ratios / SL)."""
    tree = _tree(expr)
    if tree == _EMPTY:
        return {
            "depth": 0, "node_count": 0, "op_count": 0, "unique_cols": 0,
            "free_num_ratio": 0.0, "symbolic_length": 0,
        }
    nodes = list(_walk(tree))
    n = len(nodes)
    cols = {t[1] for t in nodes if t and t[0] == "col"}
    ops = sum(1 for t in nodes if t[0] in ("call", "binop", "unop"))
    nums = sum(1 for t in nodes if t[0] == "num")

    def _depth(t: tuple) -> int:
        kids = _children(t)
        return 1 + (max(_depth(c) for c in kids) if kids else 0)

    return {
        "depth": _depth(tree),
        "node_count": n,
        "op_count": ops,
        "unique_cols": len(cols),
        "free_num_ratio": round(nums / n, 6) if n else 0.0,
        "symbolic_length": len(re.sub(r"\s+", "", str(expr or "").strip())),
    }


def subtree_overlap(
    expr_a: str, expr_b: str, *, min_size: int = 2, ignore_cols: bool = False
) -> float:
    """Jaccard similarity of normalized AST subtree sets in [0, 1]."""
    sa = ast_subtrees(expr_a, min_size=min_size, normalized_cols=ignore_cols)
    sb = ast_subtrees(expr_b, min_size=min_size, normalized_cols=ignore_cols)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment_overlap(
    expr_a: str, expr_b: str, *, min_size: int = 2, ignore_cols: bool = False
) -> float:
    """Fraction of expr_a's subtrees that also appear in expr_b, in [0, 1]."""
    sa = ast_subtrees(expr_a, min_size=min_size, normalized_cols=ignore_cols)
    sb = ast_subtrees(expr_b, min_size=min_size, normalized_cols=ignore_cols)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa)


def check_structural_novelty(
    expr: str,
    reference_exprs: list[str] | dict[str, str],
    *,
    max_overlap: float = 0.75,
    min_size: int = 2,
    ignore_cols: bool = False,
) -> dict[str, Any]:
    """Reject structurally duplicated expressions against reference library."""
    complexity = complexity_metrics(expr)
    refs: list[tuple[str, str]] = (
        list(reference_exprs.items()) if isinstance(reference_exprs, dict)
        else [(e, e) for e in reference_exprs]
    )
    best = 0.0
    closest: str | None = None
    for label, ref_expr in refs:
        ov = subtree_overlap(expr, ref_expr, min_size=min_size, ignore_cols=ignore_cols)
        if ov > best or (ov == best and closest is None and ov > 0):
            best, closest = ov, label
    novel = best <= float(max_overlap)
    if closest is None:
        reason = "no reference expressions; structurally novel"
    elif novel:
        reason = f"max subtree Jaccard {best:.3f} <= {max_overlap:.3f}"
    else:
        reason = f"max subtree Jaccard {best:.3f} > {max_overlap:.3f} (ref={closest})"
    return {
        "novel": novel,
        "max_overlap": round(best, 6),
        "closest_ref": closest,
        "complexity": complexity,
        "reason": reason,
    }
