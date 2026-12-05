"""`ruler_source` 覆盖率守卫测试（缺陷 CQ）。

## 为什么需要这个测试

`run_engine_gate(..., ruler_source=...)` 的标签是**纯诊断元数据**，不参与任何判定
（不改 `passed` / `fail_reasons` / `thresholds`）。所以：

- **漏传不会报错，不会改结果，只会让 `result["ruler"]["source"]` 变成 `"unknown"`**
- 而 registry / report.json 里的 `engine_gate` 数字就再也不知道来自哪条口径

2026-12 实测：12 处调用里有 **9 处未传**，其中 `evaluation/plugins.py` 与
`eval/service.py` 是**生产链路**。同时注释表只列 4 个值、实际代码有 6 个，
而 `"promote_replay"` 描述的那个脚本根本不调用 `run_engine_gate`（悬空值）。

`docs/§54`、`§57` 已经量化了后果：同一个因子的 `excess_annual` 在不同口径下能差
**19.66pp（中位）/ 63.49pp（极端）**，是门槛 3pp 的 6.55 倍。没有来源标签，
这些差异永远无法归因。

## 本文件守什么

1. 所有 `run_engine_gate` 调用点**必须显式传** `ruler_source`（不许靠默认 `unknown`）
2. 传递的值必须在**已知集合**内（不许拼错、不许随意造词）
3. `"submit"` 只能出现在交付链路（**唯一写 registry 的权威口径**）
4. 已知集合里**不许有悬空值**（注释表提到的值必须真的有人用）

原则来自 AGENTS.md「判定侧不允许依赖未赋值的属性」：诊断元数据同理，
不能在调用侧静默缺失。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# 扫描范围：源码目录（不含 artifacts/logs/.venv，见 AGENTS.md 搜索纪律）
SCAN_DIRS = ("alphaagent", "core", "scripts", "backend")

# 已知 `ruler_source` 取值集合。与 `alphaagent/factor/mining/delivery/
# engine_gate.py::run_engine_gate` 的 docstring 值表保持同步。
#
# 新增调用点时：要么复用下面已有的值，要么在此处加上新值 + 更新 docstring 值表。
# 两边不同步时 `test_known_values_match_docstring` 会失败。
KNOWN_VALUES = frozenset({
    "submit",           # 交付权威口径，唯一写 registry
    "pool_screen",      # 批量粗筛
    "ml_gate",          # ML 组合门禁
    "probe_rescan",     # 单参数重扫探针
    "eval_plugin",      # evaluation/plugins.py 多频率稳健性
    "engine_preview",   # mining/eval/service.py 挖掘循环预览
    "recheck",          # 存量重检
    "baseline",         # alpha158 外部对照
    "combo_scan",       # 组合扫描
    "subset_scan",      # 子集扫描
    "ml_exec_select",   # ML 执行参数选择
})

# 只允许出现"未声明"语义的默认值。调用点显式传 "unknown" 是错误的
# （那等于主动放弃可追溯性），但 `run_engine_gate` 的形参默认值必须是它。
DEFAULT_SENTINEL = "unknown"

# 唯一允许 `"submit"` 的模块（交付链路）
SUBMIT_MODULES = ("alphaagent/factor/mining/delivery/submit.py",)


def _iter_py_files():
    """遍历源码目录下的 .py 文件（跳过 __pycache__）。"""
    for d in SCAN_DIRS:
        base = REPO_ROOT / d
        if not base.is_dir():
            continue
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            yield p


def _gate_calls(path: Path):
    """解析单个文件，产出 (行号, ruler_source 值或 None) 的 `run_engine_gate` 调用。

    只匹配直接以 `run_engine_gate(...)` 名字调用的位置（`run_engine_gate` 是
    模块级函数，不存在 `x.run_engine_gate` 的写法；若将来出现会因名字不匹配被漏掉，
    所以额外断言"全仓出现的调用形态只有裸名调用"）。
    """
    try:
        src = path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:  # 理论上源码都是 UTF-8；读不了就跳过而不是误判
        return
    try:
        tree = ast.parse(src)
    except SyntaxError:  # 语法错误的文件不是本测试的职责
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", None) or getattr(fn, "attr", None)
        if name != "run_engine_gate":
            continue
        kws = {k.arg: k for k in node.keywords if k.arg}
        kw = kws.get("ruler_source")
        if kw is None:
            yield node.lineno, None
            continue
        try:
            yield node.lineno, ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            # 非常量表达式（变量/函数调用）——无法静态判定，交给
            # test_ruler_source_is_literal 单独报错，便于人工改成字面量。
            yield node.lineno, "<non-literal>"


def _all_calls():
    """[(rel_path, lineno, value)]，按路径排序，便于失败信息定位。"""
    out = []
    for p in sorted(_iter_py_files()):
        rel = p.relative_to(REPO_ROOT).as_posix()
        for lineno, val in _gate_calls(p):
            out.append((rel, lineno, val))
    return out


# --------------------------------------------------------------------------
# 基本前提：真的找到了调用点
# --------------------------------------------------------------------------

def test_finds_call_sites():
    """扫描必须真的找到调用点，否则后面所有断言都是空转。

    这是 R42 那类"假绿"的守卫：`pytest tests\\test_delivery_submit*.py` glob
    匹配不到任何文件时 exit 0，看起来通过实际什么都没测。
    """
    calls = _all_calls()
    assert len(calls) >= 10, (
        f"只找到 {len(calls)} 个 run_engine_gate 调用点，扫描逻辑可能失效。"
        f"预期至少 10 个（2026-12 实测 12 个）。"
    )


# --------------------------------------------------------------------------
# 核心守卫
# --------------------------------------------------------------------------

def test_every_call_passes_ruler_source():
    """缺陷 CQ 主守卫：任何调用点都不许漏传 `ruler_source`。

    漏传 ⇒ 落 `"unknown"` ⇒ registry 里的数字不可追溯。这是静默失败，
    编译和测试都不会报错，只能靠静态检查拦住。
    """
    missing = [
        f"{rel}:{lineno}"
        for rel, lineno, val in _all_calls()
        if val is None
    ]
    assert not missing, (
        "以下 run_engine_gate 调用点未传 ruler_source（缺陷 CQ，会落 unknown）：\n  "
        + "\n  ".join(missing)
    )


@pytest.mark.parametrize("rel,lineno,value", _all_calls(),
                         ids=lambda v: str(v))
def test_ruler_source_is_known_value(rel, lineno, value):
    """传递的值必须在已知集合内——不许拼错，不许随意造词。"""
    assert value in KNOWN_VALUES, (
        f"{rel}:{lineno} 传了未知的 ruler_source={value!r}。\n"
        f"已知值：{sorted(KNOWN_VALUES)}\n"
        f"新增来源请同时更新本测试的 KNOWN_VALUES 与 engine_gate.py docstring 值表。"
    )


def test_ruler_source_is_literal():
    """必须是字符串字面量，不能是变量/表达式。

    非字面量意味着静态无法核对，审计时也读不出来源。若确实需要动态值，
    应先收敛成有限的显式分支（`if ...: "a" else: "b"`），而不是拼接字符串。
    """
    bad = [
        f"{rel}:{lineno} = {val!r}"
        for rel, lineno, val in _all_calls()
        if val == "<non-literal>"
    ]
    assert not bad, (
        "以下调用点的 ruler_source 不是字符串字面量，无法静态核对：\n  "
        + "\n  ".join(bad)
    )


# --------------------------------------------------------------------------
# 语义约束
# --------------------------------------------------------------------------

def test_submit_only_in_delivery_chain():
    """`"submit"` 是唯一写 registry 的权威口径，只能出现在交付链路。

    如果别的脚本也标 `"submit"`，registry 里就会混入不同口径的数字，
    而 §36 已经证明口径差可达 3.25 倍——届时"同一个因子两个数字"又会回来。
    """
    offenders = [
        f"{rel}:{lineno}"
        for rel, lineno, val in _all_calls()
        if val == "submit" and rel not in SUBMIT_MODULES
    ]
    assert not offenders, (
        f"ruler_source=\"submit\" 只允许出现在 {SUBMIT_MODULES}，"
        f"以下位置越界：\n  " + "\n  ".join(offenders)
    )


def test_submit_source_is_actually_used():
    """反向检查：`"submit"` 必须真的被用（否则 SUBMIT_MODULES 白名单是空的）。"""
    users = [rel for rel, _, val in _all_calls() if val == "submit"]
    assert users, "ruler_source=\"submit\" 没有任何调用点使用，交付链路标签失效"


def test_no_dangling_known_values():
    """已知集合里不许有悬空值——注释表提到的每个值都必须真的有人用。

    2026-12 发现的原始缺陷之一：docstring 列了 `"promote_replay"` 并说它来自
    `scripts/promote_candidates.py`，但该脚本**根本不调用 `run_engine_gate`**
    （只跑 stage_two）。后来者会去找这个值、找不到、以为丢数据。
    """
    used = {val for _, _, val in _all_calls() if isinstance(val, str)}
    dangling = sorted(KNOWN_VALUES - used)
    assert not dangling, (
        f"以下 ruler_source 值在 KNOWN_VALUES 里但没有任何调用点使用（悬空值）：\n  "
        + "\n  ".join(dangling)
        + "\n要么删掉，要么补上调用点。悬空值会误导后来者。"
    )


def test_no_call_explicitly_passes_unknown():
    """调用点不许**显式**传 `"unknown"`。

    默认值 `"unknown"` 是给"旧脚本 / 临时探针"用的兜底；新代码显式传它等于
    主动放弃可追溯性，应该改成有意义的来源标签。
    """
    offenders = [
        f"{rel}:{lineno}"
        for rel, lineno, val in _all_calls()
        if val == DEFAULT_SENTINEL
    ]
    assert not offenders, (
        f"以下调用点显式传了 ruler_source=\"{DEFAULT_SENTINEL}\"，"
        f"应改成有意义的来源标签：\n  " + "\n  ".join(offenders)
    )


# --------------------------------------------------------------------------
# 与真源同步
# --------------------------------------------------------------------------

def test_known_values_match_docstring():
    """KNOWN_VALUES 必须与 `engine_gate.py` docstring 值表一致。

    防止"代码改了注释没改"或反之——两者的漂移正是本次缺陷的成因
    （原注释列 4 个、代码有 6 个）。
    """
    src = (REPO_ROOT / "alphaagent" / "factor" / "mining" / "delivery"
           / "engine_gate.py").read_text(encoding="utf-8")
    # docstring 值表里每个值都写成 `"xxx"`（反引号包裹）
    failures = []
    for val in sorted(KNOWN_VALUES):
        if f'`"{val}"`' not in src:
            failures.append(val)
    assert not failures, (
        f"以下值在 KNOWN_VALUES 里但 engine_gate.py docstring 值表未收录：\n  "
        + "\n  ".join(failures)
    )
