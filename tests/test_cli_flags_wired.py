"""缺陷 FI（docs §70.87）：CLI 死参数守卫。

背景：10 个脚本开关「进了 help、能被 argparse 解析、但全脚本零引用」——传了既不生效也不报错。
最贵的两个是 `--start`（4 个读数脚本恒按分数缓存全区间算）与 `--mining-end`
（`select_ml_exec_params.py` 里它就是盲测段界线）。

本测试是**结构守卫**，不看运行时：对 `scripts/*.py` 的每个 `add_argument`，要求它的 dest 在
同一文件里至少被读一次。判定口径（三条都算「被读」）：
1. `args.<dest>`；
2. 文件里出现 `"<dest>"` 字面量 —— 覆盖 `getattr(args, k)` 循环、`("a","b")` 键元组、
   `dict(k=v)` 这类间接读法（harness_mine 的 `_win` 就是这种）；
3. 文件里出现 `vars(args)` —— 整包转发（code.py 的 `req.model_dump()` 同型）。

新增开关如果只想「先占位」，必须在这里显式登记并写理由；登记表只允许变短。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# 明知未接线且短期不接的开关 -> 理由。只允许变短（见 docs §70.87 七）。
KNOWN_UNWIRED: dict[tuple[str, str], str] = {}


def _iter_flags(path: Path):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        opts = [a.value for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not any(o.startswith("--") for o in opts):
            continue
        dest = None
        for kw in node.keywords:
            if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
                dest = kw.value.value
        if not dest:
            longs = [o for o in opts if o.startswith("--")]
            dest = (longs[-1] if longs else opts[0]).lstrip("-").replace("-", "_")
        yield dest, node.lineno, src


def _is_read(dest: str, src: str) -> bool:
    if "vars(args)" in src:
        return True
    if re.search(rf"args\.{re.escape(dest)}\b", src):
        return True
    return bool(re.search(rf"[\"']{re.escape(dest)}[\"']", src))


def test_no_dead_cli_flags_in_scripts():
    dead: list[tuple[str, str, int]] = []
    for path in sorted(SCRIPTS.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "add_argument" not in text:
            continue
        for dest, lineno, src in _iter_flags(path):
            if (path.name, dest) in KNOWN_UNWIRED:
                continue
            if not _is_read(dest, src):
                dead.append((path.name, dest, lineno))
    assert not dead, (
        "以下开关进了 help 但全脚本零引用（传了不生效、也不报警，缺陷 FI）：\n"
        + "\n".join(f"  {f}:{ln} --{d.replace('_', '-')}" for f, d, ln in dead)
    )


def test_known_unwired_entries_still_dead():
    """登记表不许留僵尸条目：条目对应的文件/dest 不存在时必须删掉。"""
    stale: list[tuple[str, str]] = []
    for fname, dest in KNOWN_UNWIRED:
        path = SCRIPTS / fname
        if not path.exists():
            stale.append((fname, dest))
            continue
        if not any(d == dest for d, _ln, _src in _iter_flags(path)):
            stale.append((fname, dest))
    assert not stale, f"KNOWN_UNWIRED 里有过期条目（该开关已不存在）：{stale}"


def test_window_flags_are_actually_sliced():
    """4 个读数脚本的 `--start` 必须参与「调仓日/采样日」的切片，而不是只进面板加载。

    修前它们只把 `--end` 传进 `load_panel_from_cne`，`args.start` 零引用 ⇒ 读数恒为
    分数缓存全区间。这条守卫盯的是「窗口语义真的落到评估段」。
    """
    targets = [
        "blind_drawdown_attribution.py",
        "execution_waterfall.py",
        "full_period_sharpe.py",
        "test_signal_lag.py",
    ]
    bad = []
    for name in targets:
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        if "args.start" not in src:
            bad.append(f"{name}: args.start 零引用")
            continue
        # 必须出现「按窗口裁日期」的比较（`_lo <= d <= _hi` 或等价），而不只是打印
        if not (re.search(r"_lo\s*<=|<=\s*_hi", src)
                or re.search(r">=\s*pd\.Timestamp\(args\.start", src)):
            bad.append(f"{name}: 未按 args.start 切片日期")
        if "_hi" in src and "args.end" not in src:
            bad.append(f"{name}: _hi 存在但 args.end 未参与")
    assert not bad, "窗口参数没落到评估段：\n" + "\n".join(f"  {b}" for b in bad)
