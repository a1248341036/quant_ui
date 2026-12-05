"""train_ml_composite.py 的 argparse 默认值守卫（docs §50，缺陷 BZ）。

`--train-months` 在 2026-12-06 由 18 改为 12。这个默认值不是随手可换的调参：
它直接决定 holdout 口径下能出几折，进而决定 OOS IC 是否可用。

holdout 口径可用 OOS = end − mining_end = 638 天（2026-09-30 − 2024-12-31）：

    train_months  训练日历天  剩OOS  完整折  总折  年化指数
         18          550       88     0      1     4.14
         12          366      272     1      2     1.34
          9          275      363     1      2     1.00
          6          184      454     2      3     0.81

18 个月只剩 88 天，连一个完整 6 个月折都不到，只能出截断折。实测 325 条
fold 级 OOS IC 里 folds=1 的 8 条中位 −0.0310（仅 1/8 为正），folds>=2 的
317 条中位 +0.0683（84/86 为正）——同一个指标在 1 折上是负的。

**这里用 AST 读源码而不 import 模块**：`train_ml_composite.py` 的 argparse
建在 `main()` 内部，import 拿不到 parser；而 import 该模块会拉起
alphaagent / core 的一大串依赖，单测不该付这个成本。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_ml_composite.py"


def _int_defaults() -> dict[str, object]:
    """扫所有 add_argument 调用，返回 {选项名: default}（只收有 default= 的）。"""
    tree = ast.parse(_SCRIPT.read_text(encoding="utf-8"))
    out: dict[str, object] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        flags = [
            a.value
            for a in node.args
            if isinstance(a, ast.Constant) and isinstance(a.value, str)
        ]
        if not flags:
            continue
        default = None
        has_default = False
        for kw in node.keywords:
            if kw.arg == "default":
                has_default = True
                if isinstance(kw.value, ast.Constant):
                    default = kw.value.value
                else:
                    default = ast.unparse(kw.value)
        if has_default:
            for f in flags:
                if f.startswith("--"):
                    out[f] = default
    return out


def test_train_months_default_is_12():
    """--train-months 默认必须是 12：18 只出 1 个截断折（IC 中位 −0.031）。

    要改这个值，先读 docs §50.3 的表，并确认新的值仍能出 ≥2 折。
    """
    assert _int_defaults()["--train-months"] == 12


def test_min_oos_months_default_is_12():
    """--min-oos-months 默认 12（只告警不改折生成，别把它当折数开关）。"""
    assert _int_defaults()["--min-oos-months"] == 12


def test_step_months_default_is_6():
    """--step-months 默认 6（OOS 折长）。改小会让折变多但每折样本变薄。"""
    assert _int_defaults()["--step-months"] == 6


def test_train_months_is_not_less_than_step_months():
    """训练窗不应短于单折长度：否则每折训练样本比 OOS 还少。"""
    d = _int_defaults()
    assert d["--train-months"] >= d["--step-months"]


def test_dsr_args_default_to_off():
    """多重比较校正（缺陷 DW）默认必须是「不算」：不传 `--dsr-trials` 就不出 DSR。

    这三个默认值是 None 而不是 0/1 —— `--dsr-trials 0` 与「没传」必须语义不同
    （前者是「这批只算 1 个试验」的退化写法，后者是「不做多重比较校正」）。
    """
    d = _int_defaults()
    assert d["--dsr-trials"] is None
    assert d["--dsr-sr-std"] is None
    assert d["--dsr-mean-sharpe"] is None


def test_dsr_is_guarded_and_recorded_not_passed():
    """DSR 只在传了 `--dsr-trials` 时算，且只落 report、不进 passed（与 DU 同纪律）。"""
    src = _SCRIPT.read_text(encoding="utf-8")
    assert "if args.dsr_trials:" in src
    # 两条 report 分支（split / 合并）都要落这个键，否则口径随分支漂移
    assert src.count('"judgement_significance": gate_significance') == 2
    # 兜底初始化：--no-gate 时报告段仍引用这两个键（原实现会 NameError）
    assert "gate_resolution = None" in src and "gate_significance = None" in src


def test_no_bare_percent_in_argparse_help():
    """argparse help 里的裸 % 会让整个 --help 变成 traceback（缺陷 BA）。

    只查 add_argument 的 help 字面量；`%%` 是合法转义。
    """
    tree = ast.parse(_SCRIPT.read_text(encoding="utf-8"))
    bad: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        for kw in node.keywords:
            if kw.arg != "help":
                continue
            if not isinstance(kw.value, ast.Constant):
                continue
            text = kw.value.value
            if not isinstance(text, str):
                continue
            # 去掉合法转义 %%，剩下的 % 都是裸的
            if "%" in text.replace("%%", ""):
                bad.append(text[:60])
    assert not bad, f"help 里有裸 %（应写 %%）：{bad}"
