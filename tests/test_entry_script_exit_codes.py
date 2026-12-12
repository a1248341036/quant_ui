"""入口脚本的退出码契约（缺陷 OV 之二，审计 §2）。

修前 `blind_test_factors` / `promote_candidates` / `rescreen_candidate_pool` 三个入口
无论如何都 `return 0`：桌面快捷方式与 cron 只能靠 grep stdout 才知道这一轮跑成没跑成，
「一条都没评到」与「全部通过」在退出码上同形。

约定：
- `blind_test_factors`：0 = 全部评估成功；1 = 部分失败或台账未记；2 = 一个都没成功。
- `promote_candidates`：0 = 全部无报错；1 = 部分因子报错；2 = 全报错 / 没有结果。
- `rescreen_candidate_pool`：0 = 正常（含 dry-run）；2 = 一条记录都没读到。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


blind = _load("blind_test_factors")
promote = _load("promote_candidates")
rescreen = _load("rescreen_candidate_pool")


@pytest.mark.parametrize("n_total,n_ok,warn,expect", [
    (10, 10, False, 0),
    (10, 9, False, 1),
    (10, 10, True, 1),     # 台账没记上：评估成功也要能被看见
    (10, 0, False, 2),
    (0, 0, False, 2),      # 一条都没评到 ≠ 全部通过
    (1, 1, False, 0),
])
def test_blind_exit_code_table(n_total, n_ok, warn, expect) -> None:
    assert blind._exit_code(n_total, n_ok, warn) == expect


@pytest.mark.parametrize("results,expect", [
    ([], 2),
    ([{"promotion_status": "promoted"}], 0),
    ([{"error_type": "RuntimeError"}, {"stored": True}], 1),
    ([{"error_type": "RuntimeError"}], 2),
    ([{"skipped_reason": "skipped_mode_mismatch"}], 0),   # 跳过不算失败
])
def test_promote_exit_code_table(results, expect) -> None:
    assert promote._exit_code(results) == expect


def test_rescreen_exit_constants() -> None:
    assert (rescreen.EXIT_OK, rescreen.EXIT_NOTHING_CHECKED) == (0, 2)


def test_three_entry_scripts_propagate_exit_code() -> None:
    """结构锁：三处 `__main__` 必须把 main() 的返回值交给 SystemExit。"""
    for name in ("blind_test_factors", "promote_candidates", "rescreen_candidate_pool"):
        src = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        assert "raise SystemExit(main())" in src, f"{name} 未透传退出码"
        assert "def main() -> int:" in src, f"{name} 的 main 未声明返回 int"


def test_rescreen_main_declares_int_return() -> None:
    src = (ROOT / "scripts" / "rescreen_candidate_pool.py").read_text(encoding="utf-8")
    assert "def main() -> str" not in src
    assert "return EXIT_OK" in src
