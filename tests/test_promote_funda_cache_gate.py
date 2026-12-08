"""`promote_candidates._funda_cache_would_hit` 的区间判据（缺陷 KQ / docs §70.188）。

被保护的行为是**闸门与 loader 用同一把尺子**：旧实现只拿盘上 funda=False 缓存的
``start`` 取一个最小值当「地板」，等于把「起点最早的那份」与「右端最远的那份」拼成
一份盘上并不存在的缓存；而 loader 的命中判据是**单份缓存同时包含请求区间**，右端还带
``_CACHE_MAX_STALE_DAYS``（默认 3）天容忍。差别不是理论上的：起点够早、右端不够远的
请求会被旧闸放行，随后照样触发 `B-01 全量重建`（峰值 ≥14GB）。

外层（`_promote_one`）还会把请求区间换成 `ctx.coverage_range()`——train ∪ val ∪ test，
右端由 `resolved_test_end()` 动态推到最后交易日。这两件事在这里分开测：本文件测区间判据，
`test_promote_uses_session_coverage_range` 测调用点取的是会话真正加载的那一段。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "promote_candidates.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("promote_candidates_under_test", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PC = _load_script()


def _write_cache(
    root: Path,
    key: str,
    *,
    declared_start: str,
    declared_end: str,
    actual_start: str,
    actual_end: str,
    include_fundamentals: bool = False,
    board_filter: str | None = None,
    write_parquet: bool = True,
) -> None:
    """落一份「meta 声明区间」与「数据实际区间」可以不一致的缓存。"""
    stem = f"panel_v11_{key}_all"
    if write_parquet:
        pd.DataFrame(
            {
                "datetime": pd.to_datetime([actual_start, actual_end]),
                "instrument": ["000001.SZ", "000001.SZ"],
                "close": [1.0, 1.0],
            }
        ).to_parquet(root / f"{stem}.parquet", index=False)
    meta = {
        "signature": "all",
        "include_fundamentals": include_fundamentals,
        "board_filter": PC._board_filter_flag() if board_filter is None else board_filter,
        "start": declared_start,
        "end": declared_end,
    }
    (root / f"{stem}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_no_cache_blocks_fail_closed(tmp_path: Path) -> None:
    """盘上一份 funda=False 缓存都没有 ⇒ 必拦（失败关闭，不是「未知放行」）。"""
    hit, why = PC._funda_cache_would_hit("2025-01-01", "2026-01-01", cache_dir=tmp_path)
    assert hit is False
    assert "没有任何 include_fundamentals=False 面板缓存" in why


def test_cache_covering_request_hits(tmp_path: Path) -> None:
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-13", declared_end="2026-11-24",
        actual_start="2024-12-13", actual_end="2026-11-24",
    )
    hit, why = PC._funda_cache_would_hit("2025-01-01", "2026-11-24", cache_dir=tmp_path)
    assert hit is True, why


def test_start_ok_but_end_beyond_cache_blocks(tmp_path: Path) -> None:
    """KQ 的核心：起点完全够，但右端超出容忍 ⇒ 旧闸放行、loader 未命中。"""
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-13", declared_end="2026-10-27",
        actual_start="2024-12-13", actual_end="2026-10-27",
    )
    hit, why = PC._funda_cache_would_hit("2025-01-01", "2026-11-24", cache_dir=tmp_path)
    assert hit is False
    assert "2026-11-24" in why and "2026-10-27" in why  # 报出实际区间，人能自己核对


def test_end_within_stale_tolerance_hits(tmp_path: Path) -> None:
    """右端容忍与 loader 同值（`_CACHE_MAX_STALE_DAYS`），不是另设一个数。"""
    tol = PC._CACHE_MAX_STALE_DAYS
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-13", declared_end="2026-10-27",
        actual_start="2024-12-13", actual_end="2026-10-27",
    )
    ok_end = (pd.Timestamp("2026-10-27") + pd.Timedelta(days=tol)).date().isoformat()
    too_far = (pd.Timestamp("2026-10-27") + pd.Timedelta(days=tol + 1)).date().isoformat()
    assert PC._funda_cache_would_hit("2025-01-01", ok_end, cache_dir=tmp_path)[0] is True
    assert PC._funda_cache_would_hit("2025-01-01", too_far, cache_dir=tmp_path)[0] is False


def test_start_same_month_tolerated(tmp_path: Path) -> None:
    """缓存首日是交易日，请求起点常写月初自然日 ⇒ 同月容差与 loader 一致。"""
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-16", declared_end="2026-11-24",
        actual_start="2024-12-16", actual_end="2026-11-24",
    )
    assert PC._funda_cache_would_hit("2024-12-01", "2026-11-24", cache_dir=tmp_path)[0] is True


def test_start_earlier_cross_month_blocks(tmp_path: Path) -> None:
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-16", declared_end="2026-11-24",
        actual_start="2024-12-16", actual_end="2026-11-24",
    )
    hit, why = PC._funda_cache_would_hit("2024-11-01", "2026-11-24", cache_dir=tmp_path)
    assert hit is False
    assert "2024-11-01" in why


def test_declared_meta_is_not_trusted(tmp_path: Path) -> None:
    """meta 声明到 2026-11-30，数据实际只到 2026-10-27 ⇒ 按实际判（缺陷 KP 的尺子）。"""
    _write_cache(
        tmp_path, "aaaa", declared_start="2019-10-01", declared_end="2026-11-30",
        actual_start="2019-10-01", actual_end="2026-10-27",
    )
    assert PC._funda_cache_would_hit("2020-01-01", "2026-11-24", cache_dir=tmp_path)[0] is False


def test_no_single_cache_spans_the_request(tmp_path: Path) -> None:
    """两份缓存并集覆盖、单份都不覆盖 ⇒ 必拦（旧「最小值地板」会放行）。"""
    _write_cache(
        tmp_path, "early", declared_start="2024-12-13", declared_end="2025-12-31",
        actual_start="2024-12-13", actual_end="2025-12-31",
    )
    _write_cache(
        tmp_path, "late", declared_start="2026-06-01", declared_end="2026-11-24",
        actual_start="2026-06-01", actual_end="2026-11-24",
    )
    # 起点落在 early 的区间内、右端落在 late 的区间内，但没有任何一份同时包含两端
    hit, why = PC._funda_cache_would_hit("2025-01-01", "2026-11-24", cache_dir=tmp_path)
    assert hit is False
    assert "2024-12-13" in why and "2026-06-01" in why


def test_fundamentals_cache_is_not_counted(tmp_path: Path) -> None:
    """funda=True 的缓存不能给 funda=False 的重放作保。"""
    _write_cache(
        tmp_path, "funda", declared_start="2019-10-01", declared_end="2026-11-30",
        actual_start="2019-10-01", actual_end="2026-11-30", include_fundamentals=True,
    )
    assert PC._funda_cache_would_hit("2020-01-01", "2026-11-24", cache_dir=tmp_path)[0] is False


def test_board_filter_mismatch_is_not_counted(tmp_path: Path) -> None:
    """板块开关不同的缓存 loader 直接跳过，闸门不能比 loader 乐观。"""
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-13", declared_end="2026-11-24",
        actual_start="2024-12-13", actual_end="2026-11-24", board_filter="bse0|kc1|cyb1",
    )
    if PC._board_filter_flag() == "bse0|kc1|cyb1":  # pragma: no cover - 环境开关恰好一致
        pytest.skip("当前板块开关与该夹具相同，无法构造不匹配")
    assert PC._funda_cache_would_hit("2025-01-01", "2026-11-24", cache_dir=tmp_path)[0] is False


def test_meta_without_parquet_is_not_counted(tmp_path: Path) -> None:
    """读不出实际区间 ⇒ loader 也不可能命中 ⇒ 按不覆盖处理。"""
    _write_cache(
        tmp_path, "aaaa", declared_start="2024-12-13", declared_end="2026-11-24",
        actual_start="2024-12-13", actual_end="2026-11-24", write_parquet=False,
    )
    hit, why = PC._funda_cache_would_hit("2025-01-01", "2026-11-24", cache_dir=tmp_path)
    assert hit is False
    assert "没有任何 include_fundamentals=False 面板缓存" in why


def test_promote_uses_session_coverage_range() -> None:
    """调用点必须问 `coverage_range()`（train ∪ val ∪ test），不是只看 train_start。

    结构判据从源码 AST 取，不从字面量取：`_promote_one` 里出现 `coverage_range()`
    且 `_funda_cache_would_hit(` 的实参不是 `train_start` 单独一项。
    """
    import ast

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_promote_one"
    )
    src = ast.get_source_segment(SCRIPT.read_text(encoding="utf-8"), fn) or ""
    assert "coverage_range()" in src
    calls = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_funda_cache_would_hit"
    ]
    assert len(calls) == 1
    assert len(calls[0].args) == 2, "必须同时传请求起点与右端"
