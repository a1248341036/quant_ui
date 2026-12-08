"""`scripts/promote_candidates` 定向重放三件套单测（docs §70.18）。

## 背景

`promote_candidates.py` 原本只有「全量重放 152 条」与「不跑」两档：验证一条口径改动
要付改全库的代价。2026-12-05 补齐 `--factors` / `--limit` / `--out`，并加了两道保护：

1. **`_load_factor_filter`**：`--factors` 支持逗号串或文件路径（`#` 注释、空行跳过）；
2. **`_promote_one` 的重建闸**：`include_fundamentals=False` 且请求区间盘上单份缓存没
   同时覆盖时，**跳过而不是静默触发 `B-01 全量重建`**（峰值 ≥14GB）；
3. **`_resolve_funda` 默认 `True`**：panel 是超集，technical 表达式也可能引用
   `$fsi_revenue` / `$holder_count` 等基本面列——按模式猜成分会直接命中不了缓存。

## 本测试守的边界

- 逗号串 / 文件 / 空输入三种解析路径，且不把 `#` 注释当因子名；
- `_resolve_funda` 的默认值就是 `True`，显式 `False` 才关。

## 重建闸的守卫已搬家（缺陷 KY / §70.196）

本文件原有一条 `_funda_cache_floor` 的四项断言（「只认 funda=False 的 meta」「取最早」
「一份都没有 → 失败关闭」「目录不存在 → 失败关闭」）。**那个辅助函数已不存在**：
缺陷 KQ（§70.188）把它换成了 `_funda_cache_would_hit`，因为「起点最早 + 右端最远」会
拼出一份盘上并不存在的缓存，闸门与 loader 不同尺。

替换时只改了 `scripts/`、没改本文件 ⇒ 这四项自 `56d328ad` 起**一直是红的**
（`AttributeError: has no attribute '_funda_cache_floor'`），而新判据的守卫已经写在
`tests/test_promote_funda_cache_gate.py`（区间判据 + 失败关闭 + 调用点 AST 检查）。
留着它们等于常驻假红（纪律 202 的同一条病：守卫固化已删除的旧实现），故删除，
口径以那个文件为唯一真源；本文件只留 `--factors` 解析与 `_resolve_funda` 默认值。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "promote_candidates.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("_promote_candidates_replay_under_test", _SCRIPT)
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        pytest.skip(f"无法加载 {_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


# ── `_load_factor_filter` ────────────────────────────────────────────────


def test_factor_filter_none_and_blank(mod):
    assert mod._load_factor_filter(None) is None
    assert mod._load_factor_filter("") is None
    assert mod._load_factor_filter("   ") is None


def test_factor_filter_comma_list(mod):
    got = mod._load_factor_filter(" a, b ,,c ")
    assert got == {"a", "b", "c"}


def test_factor_filter_from_file(mod, tmp_path):
    p = tmp_path / "want.txt"
    p.write_text("# 注释行\nsml_fsirev_atc3\n\n  m_perm60_v20_ret5  # 行尾注释\n", encoding="utf-8")
    got = mod._load_factor_filter(str(p))
    assert got == {"sml_fsirev_atc3", "m_perm60_v20_ret5"}


def test_factor_filter_file_of_only_comments_is_none(mod, tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("# nothing\n\n", encoding="utf-8")
    assert mod._load_factor_filter(str(p)) is None


# ── 重建闸：守卫在 tests/test_promote_funda_cache_gate.py ────────────────
#
# 这里曾有四条 `_funda_cache_floor` 断言，该函数已由缺陷 KQ（§70.188）替换成
# `_funda_cache_would_hit`（闸门必须与 loader 同尺：单份缓存包含整个请求区间、
# 右端 `_CACHE_MAX_STALE_DAYS` 容忍、区间取数据实际覆盖）。替换时只改了 `scripts/`，
# 这四条从此常红 —— 见本文件顶部「重建闸的守卫已搬家（缺陷 KY / §70.196）」。
# 新判据的端到端守卫（含失败关闭、funda=True meta 不算数、调用点传 coverage_range）
# 全部在 `tests/test_promote_funda_cache_gate.py`，不要在这里重建第二份。


# ── `_resolve_funda` ────────────────────────────────────────────────────


def test_resolve_funda_defaults_true(mod):
    """panel 是超集：technical 表达式也可能引用基本面列（§70.18 实测）。"""
    assert mod._resolve_funda("technical_monthly", None) is True
    assert mod._resolve_funda("technical", None) is True
    assert mod._resolve_funda("fundamental", None) is True


def test_resolve_funda_explicit_false(mod):
    assert mod._resolve_funda("fundamental_weekly", False) is False
    assert mod._resolve_funda("technical", True) is True
