"""`scripts/promote_candidates` 定向重放三件套单测（docs §70.18）。

## 背景

`promote_candidates.py` 原本只有「全量重放 152 条」与「不跑」两档：验证一条口径改动
要付改全库的代价。2026-12-05 补齐 `--factors` / `--limit` / `--out`，并加了两道保护：

1. **`_load_factor_filter`**：`--factors` 支持逗号串或文件路径（`#` 注释、空行跳过）；
2. **`_funda_cache_floor` + `_promote_one` 的重建闸**：`include_fundamentals=False` 且
   `train_start` 早于盘上最老的 funda=False 缓存起点时，**跳过而不是静默触发
   `B-01 全量重建`**（峰值 ≥14GB）；
3. **`_resolve_funda` 默认 `True`**：panel 是超集，technical 表达式也可能引用
   `$fsi_revenue` / `$holder_count` 等基本面列——按模式猜成分会直接命中不了缓存。

## 本测试守的边界

- 逗号串 / 文件 / 空输入三种解析路径，且不把 `#` 注释当因子名；
- `_funda_cache_floor` 只认 `include_fundamentals=False` 的 meta，且返回
  `(floor, has_any)` 二元组：**盘上一份都没有时必须当"必拦"**（失败关闭），
  不能当"未知放行"——那正是任何 funda=False 重放都会付 14GB 重建的场合；
- `_resolve_funda` 的默认值就是 `True`，显式 `False` 才关；
- 重建闸的判定是**纯函数级**的（早于 floor 才拦，等于 floor 放行）。
"""
from __future__ import annotations

import importlib.util
import json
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


# ── `_funda_cache_floor` ────────────────────────────────────────────────


def _write_meta(dirpath: Path, *, start: str, funda: bool) -> None:
    cache = dirpath / "artifacts" / "panel" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"panel_{start}_{int(funda)}_all.meta.json").write_text(
        json.dumps({"start": start, "end": "2026-11-30", "include_fundamentals": funda}),
        encoding="utf-8",
    )


def _reset(mod, monkeypatch) -> None:
    """`_funda_cache_floor` 有模块级缓存（含 loaded 哨兵），测试之间必须清掉。"""
    monkeypatch.setattr(mod, "_FUNDA_FALSE_FLOOR", None, raising=False)
    monkeypatch.setattr(mod, "_FUNDA_FALSE_SEEN", False, raising=False)
    monkeypatch.setattr(mod, "_FUNDA_FALSE_LOADED", False, raising=False)


def test_funda_floor_ignores_funda_true_metas(mod, tmp_path, monkeypatch):
    """funda=True 的缓存再老也不能当下界 —— 它命中的是另一条路径。"""
    _write_meta(tmp_path, start="2019-10-01", funda=True)
    _write_meta(tmp_path, start="2024-12-13", funda=False)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    _reset(mod, monkeypatch)
    assert mod._funda_cache_floor() == ("2024-12-13", True)


def test_funda_floor_takes_earliest(mod, tmp_path, monkeypatch):
    _write_meta(tmp_path, start="2024-12-13", funda=False)
    _write_meta(tmp_path, start="2026-06-01", funda=False)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    _reset(mod, monkeypatch)
    assert mod._funda_cache_floor() == ("2024-12-13", True)


def test_funda_floor_absent_is_fail_closed(mod, tmp_path, monkeypatch):
    """没有任何 funda=False 缓存 ⇒ `has_any=False`（调用方据此**拦截**，不是放行）。

    这是 OCR 复审的 medium（2026-12-05）：`None` 同时表示「读不到」和「盘上没有」，
    而后者恰恰是任何 funda=False 重放都会付 14GB 重建的**最危险**情形，不能当"未知"放过。
    """
    _write_meta(tmp_path, start="2019-10-01", funda=True)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    _reset(mod, monkeypatch)
    assert mod._funda_cache_floor() == (None, False)


def test_funda_floor_missing_dir_is_fail_closed(mod, tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ROOT", tmp_path)  # 连 artifacts/panel/cache 都没建
    _reset(mod, monkeypatch)
    assert mod._funda_cache_floor() == (None, False)


# ── `_resolve_funda` ────────────────────────────────────────────────────


def test_resolve_funda_defaults_true(mod):
    """panel 是超集：technical 表达式也可能引用基本面列（§70.18 实测）。"""
    assert mod._resolve_funda("technical_monthly", None) is True
    assert mod._resolve_funda("technical", None) is True
    assert mod._resolve_funda("fundamental", None) is True


def test_resolve_funda_explicit_false(mod):
    assert mod._resolve_funda("fundamental_weekly", False) is False
    assert mod._resolve_funda("technical", True) is True
