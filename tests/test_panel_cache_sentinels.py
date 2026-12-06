"""panel 磁盘缓存列族哨兵校验。

背景：建缓存当天某个辅助插件加载失败（如 CNE 同步占用 parquet 文件锁）会把
缺列面板固化，之后每次命中都返回残缺面板，下游 funda_*/dt_* 因子集体报
"不可用字段"。命中与写入两侧都必须拒绝缺哨兵列的面板。
"""
from __future__ import annotations

import pandas as pd
import pytest

from alphaagent.data.adapters import cnequity


# 缺列场景固定用这两列（`funda_` 家族，用于触发「有 funda_ 列但残缺」的旧语义）
_DEFICIENT_COLUMNS = ("funda_ocf", "funda_netprofit_yoy")


def _make_panel(*, complete: bool, with_funda: bool = True) -> pd.DataFrame:
    """哨兵夹具：列集合**从真源派生**，不再手挑。

    手挑清单必然漏第 N+1 个（纪律 102）：`rc_eps_y` 加进
    `_FUNDAMENTAL_SENTINEL_COLUMNS` 之后，本夹具仍只给 13 列，于是「完整面板」
    被判定缺 `rc_eps_y`、四项哨兵测试集体变红，而它们本该守护的正是「新增哨兵
    立刻被校验到」这件事。⇒ 完整夹具 = 真源集合本身。
    """
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), ["000001.SZ", "000002.SZ", "000003.SZ"]],
        names=["datetime", "instrument"],
    )
    sentinels = set(cnequity._FUNDAMENTAL_SENTINEL_COLUMNS)
    if with_funda:
        cols = set(sentinels)
        if not complete:
            cols -= set(_DEFICIENT_COLUMNS)
    else:
        # 基本面开关关闭：没有任何 funda_ 列（非 funda_ 哨兵列照旧存在）
        cols = {c for c in sentinels if not c.startswith("funda_")}
    cols.add("close")
    n = len(idx)
    return pd.DataFrame({c: [1.0] * n for c in sorted(cols)}, index=idx)


def test_missing_funda_sentinels_complete_panel() -> None:
    assert cnequity._missing_funda_sentinels(_make_panel(complete=True)) == frozenset()


def test_missing_funda_sentinels_deficient_panel() -> None:
    missing = cnequity._missing_funda_sentinels(_make_panel(complete=False))
    assert missing == frozenset({"funda_ocf", "funda_netprofit_yoy"})


def test_missing_funda_sentinels_no_funda_family() -> None:
    # include_fundamentals=False 的面板无任何 funda_ 列：不算残缺
    assert cnequity._missing_funda_sentinels(_make_panel(complete=False, with_funda=False)) == frozenset()


def test_missing_funda_sentinels_requires_ebitda() -> None:
    """v9 新增列 funda_ebitda 必须是哨兵：只缺它也算残缺（否则缺列面板会被静默命中）。"""
    panel = _make_panel(complete=True).drop(columns=["funda_ebitda"])
    assert cnequity._missing_funda_sentinels(panel) == frozenset({"funda_ebitda"})


def test_fixture_covers_every_declared_sentinel() -> None:
    """夹具必须覆盖真源声明的每一列（否则下面那条守卫会静默失效）。"""
    assert set(_make_panel(complete=True).columns) >= set(cnequity._FUNDAMENTAL_SENTINEL_COLUMNS)


@pytest.mark.parametrize("column", sorted(cnequity._FUNDAMENTAL_SENTINEL_COLUMNS))
def test_every_declared_sentinel_is_enforced(column: str) -> None:
    """逐个哨兵单独抽掉都必须被报出——新增哨兵无需再改测试（纪律 102）。"""
    panel = _make_panel(complete=True).drop(columns=[column])
    assert cnequity._missing_funda_sentinels(panel) == frozenset({column})


@pytest.fixture()
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    root.mkdir()
    monkeypatch.setattr(cnequity, "_CACHE_ROOT", root)
    return root


def _write_cache(root, name: str, panel: pd.DataFrame, *, focus=None, include_fundamentals: bool = True) -> None:
    """写当前 schema 版本缓存（parquet + 旁注 meta，命中判定依赖 meta 签名）。"""
    path = root / name
    panel.reset_index().to_parquet(path, index=False)
    import json

    meta = {
        "schema": cnequity._CACHE_SCHEMA_VERSION,
        "signature": cnequity._facet_signature(focus),
        "focus_facets": sorted(focus) if focus else [],
        "include_fundamentals": include_fundamentals,
        "board_filter": cnequity._board_filter_flag(),
        "rows": int(len(panel)),
        "columns": int(panel.shape[1]),
    }
    cnequity._meta_path(path).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _cache_name(tag: str) -> str:
    """缓存文件名带当前 schema 版本前缀（_find_cached_panel 按版本 glob 匹配）。"""
    return f"panel_v{cnequity._CACHE_SCHEMA_VERSION}_{tag}.parquet"


def test_find_skips_deficient_cache(cache_root) -> None:
    _write_cache(cache_root, _cache_name("deficient"), _make_panel(complete=False))
    assert cnequity._find_cached_panel("2024-01-02", "2024-01-03", include_fundamentals=True) is None


def test_find_hits_complete_cache(cache_root) -> None:
    _write_cache(cache_root, _cache_name("complete"), _make_panel(complete=True))
    hit = cnequity._find_cached_panel("2024-01-02", "2024-01-03", include_fundamentals=True)
    assert hit is not None and len(hit) == 6


def test_find_no_funda_cache_never_serves_funda_request(cache_root) -> None:
    _write_cache(
        cache_root, _cache_name("nofunda"),
        _make_panel(complete=False, with_funda=False), include_fundamentals=False,
    )
    assert cnequity._find_cached_panel("2024-01-02", "2024-01-03", include_fundamentals=True) is None


def test_find_requires_matching_facet_signature(cache_root) -> None:
    """不同数据面签名的缓存互不服务（聚焦 run 不吃全量缓存，避免 mmap
    fault 全量列页）。"""
    _write_cache(cache_root, _cache_name("x"), _make_panel(complete=True), focus=["基本面"])
    hit = cnequity._find_cached_panel("2024-01-02", "2024-01-03", include_fundamentals=True)
    assert hit is None  # 请求全量（sig=all）≠ 缓存（sig=f-...）
    hit2 = cnequity._find_cached_panel(
        "2024-01-02", "2024-01-03", include_fundamentals=True, focus_facets=["基本面"]
    )
    assert hit2 is not None and len(hit2) == 6


def test_find_without_meta_is_ignored(cache_root) -> None:
    """无旁注 meta 的缓存不可命中（保守：无法判定签名/覆盖来源）。"""
    root = cache_root
    _make_panel(complete=True).reset_index().to_parquet(root / _cache_name("nometa"), index=False)
    assert cnequity._find_cached_panel("2024-01-02", "2024-01-03", include_fundamentals=True) is None
