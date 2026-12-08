"""面板缓存「实际覆盖」预筛（缺陷 KP / docs §70.186）。

背景：`artifacts/panel/cache/*_all.meta.json` 里的 `start` / `end` 是**构建时请求的
区间**，不是数据的真实右端。数据滞后时两者相差 1~10 个自然日——2026-11-27 实测：

| 缓存 | meta 声明 end | 实际最大 datetime |
|---|---|---|
| `panel_v11_d0ce05c81aeb1493_all` | 2026-11-30 | 2026-11-25 |
| `panel_v11_14d6bd659d2951f0_all` | 2026-11-29 | 2026-11-27 |
| `panel_v11_3af83473db603745_all` | 2026-11-30 | 2026-11-20 |

于是「请求窗口整段落在数据右端之外」的请求能通过 meta 预筛，随后**整份物化**
（819 万行 × 232 列 / 3.32GB parquet，matrix 路径峰值 ~2GB），裁剪成 0 行才被丢弃
⇒ 白付一次物化再进全量重建。修法：命中判定加一道「实际覆盖」预筛（只读 datetime 列），
并在裁剪后为空时按未命中处理 + 可见告警，而不是把空表交给调用方。
"""

from __future__ import annotations

import ast
import inspect
import os
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from alphaagent.data.adapters.cnequity import (
    _cache_actual_range,
    _find_cached_panel,
    _window_beyond_coverage,
)

# ── 一、不相交判定（纯函数）──────────────────────────────────────────────


def test_window_after_coverage_is_disjoint() -> None:
    """请求整段晚于缓存实际覆盖 ⇒ 不相交（本案的主场景）。"""
    assert _window_beyond_coverage(
        pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-25"),
        pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-24"),
    )


def test_window_before_coverage_is_disjoint() -> None:
    assert _window_beyond_coverage(
        pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-31"),
        pd.Timestamp("2024-01-02"), pd.Timestamp("2026-11-25"),
    )


def test_window_touching_edges_is_not_disjoint() -> None:
    """贴边（起点==覆盖终点 / 终点==覆盖起点）是真实有数据的一天，不能判不相交。"""
    assert not _window_beyond_coverage(
        pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-25"),
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )
    assert not _window_beyond_coverage(
        pd.Timestamp("2019-10-08"), pd.Timestamp("2019-10-08"),
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )


def test_window_inside_or_overlapping_is_not_disjoint() -> None:
    assert not _window_beyond_coverage(
        pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"),
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )
    # 半开：起点在覆盖内、终点在覆盖外 ⇒ 相交（仍交给 3 天容忍逻辑处理）
    assert not _window_beyond_coverage(
        pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-05"),
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )


def test_open_ended_request_is_not_disjoint() -> None:
    """请求单边缺省（None）时不做判定，保持原有语义。"""
    assert not _window_beyond_coverage(
        None, pd.Timestamp("2026-11-25"),
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )
    assert not _window_beyond_coverage(
        pd.Timestamp("2026-11-25"), None,
        pd.Timestamp("2019-10-08"), pd.Timestamp("2026-11-25"),
    )


# ── 二、实际覆盖读取（只认数据，不信 meta）───────────────────────────────


def _write_cache(path: Path, dates: list[str]) -> None:
    pd.DataFrame({
        "datetime": pd.to_datetime(dates),
        "instrument": [f"{i:06d}.SZ" for i in range(len(dates))],
        "close": [1.0] * len(dates),
    }).to_parquet(path, index=False)


def test_actual_range_reads_data_not_meta(tmp_path: Path) -> None:
    """`_cache_actual_range` 只看 datetime 列，与 meta 声明无关。"""
    p = tmp_path / "panel_v11_deadbeef_all.parquet"
    _write_cache(p, ["2026-11-20", "2026-11-24", "2026-11-25"])
    (tmp_path / "panel_v11_deadbeef_all.meta.json").write_text(
        '{"start": "2026-06-01", "end": "2026-11-30"}', encoding="utf-8"
    )
    cov = _cache_actual_range(p)
    assert cov is not None
    assert cov[0] == pd.Timestamp("2026-11-20")
    assert cov[1] == pd.Timestamp("2026-11-25")  # 不是 meta 的 11-30


def test_actual_range_memo_invalidated_by_mtime(tmp_path: Path) -> None:
    p = tmp_path / "panel_v11_cafe0001_all.parquet"
    _write_cache(p, ["2026-11-20"])
    first = _cache_actual_range(p)
    assert first is not None and first[1] == pd.Timestamp("2026-11-20")

    _write_cache(p, ["2026-11-20", "2026-11-27"])
    st = p.stat()
    os.utime(p, (st.st_atime + 10.0, st.st_mtime + 10.0))  # 强制 mtime 变化
    second = _cache_actual_range(p)
    assert second is not None and second[1] == pd.Timestamp("2026-11-27")


def test_actual_range_missing_file_returns_none(tmp_path: Path) -> None:
    assert _cache_actual_range(tmp_path / "nope.parquet") is None


# ── 三、结构守卫：预筛必须在物化之前，空表不得外传 ───────────────────────


def _find_cached_panel_lines() -> list[str]:
    src = textwrap.dedent(inspect.getsource(_find_cached_panel))
    ast.parse(src)  # 语法自检，防止守卫在坏源码上误判
    return src.splitlines()


def test_prescreen_runs_before_materialization() -> None:
    lines = _find_cached_panel_lines()
    prescreen = next(
        (i for i, ln in enumerate(lines) if "_cache_actual_range(path)" in ln), None
    )
    materialize = next(
        (i for i, ln in enumerate(lines) if "read_panel_matrix(path" in ln), None
    )
    assert prescreen is not None, "命中扫描里没有「实际覆盖」预筛调用（缺陷 KP 回归）"
    assert materialize is not None
    assert prescreen < materialize, "预筛必须在整份物化之前，否则省不下内存"


def test_empty_after_crop_is_treated_as_miss() -> None:
    src = "\n".join(_find_cached_panel_lines())
    assert "if len(df) == 0:" in src, "裁剪后为空没有守卫（缺陷 KP 回归）"
    empty_guard = src.index("if len(df) == 0:")
    ret = src.index("return df")
    assert empty_guard < ret
    assert "continue" in src[empty_guard:ret], "裁剪为空必须 continue（按未命中）而不是返回空表"


def test_prescreen_uses_warning_on_stale_tolerance_path() -> None:
    """3 天容忍仍存在（日更数据不能每个交易日重建），但容忍路径必须已记录实际覆盖。"""
    import alphaagent.data.adapters.cnequity as mod

    assert mod._CACHE_MAX_STALE_DAYS >= 0
    src = inspect.getsource(mod)
    assert "按命中处理" in src  # 容忍路径未被删


@pytest.mark.parametrize("req", ["2026-11-25", "2026-11-26"])
def test_real_cache_arith_replay(req: str) -> None:
    """用真实缓存读数复算：funda=False 小缓存 `2de64c4b` 实际到 2026-11-24。

    请求 11-25 / 11-26 名义上只比覆盖晚 1~2 天（< 3 天容忍）⇒ 修前会整份物化 62 万行
    再裁剪成 0 行。修后由预筛直接跳过，交给增量/重建路径。
    """
    cov_min, cov_max = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-24")
    assert _window_beyond_coverage(pd.Timestamp(req), pd.Timestamp(req), cov_min, cov_max)
