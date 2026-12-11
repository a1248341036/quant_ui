"""st_mask 数据源根的解析：worktree 里必须能找到主检出的 ``stock_st``（缺陷 NI，§70.247）。

背景
    ``dataset_dir()`` 原先只认 ``_repo_root()``（= ``Path(__file__).parents[3]``）。在
    ``<主检出>/.worktrees/<name>`` 里跑时，那个 ``CNEquity`` **只有源码没有数据** ⇒
    ``dataset_dir()`` 返回 ``None`` ⇒ ``st_row_mask`` 返回 ``None`` ⇒
    ``_enrich_trade_flags`` 回落 CNE 面板 ``is_st``（2018–2024 全是 0，缺陷 EQ）⇒
    引擎按板块 10% 判涨跌停（ED）+ ``exclude_st`` 一只也剔不掉（GG），**两条默认同时
    静默空转**，症状与「这批票本来没有 ST」完全同形。

本文件锁三件事
    1. 自动发现必须走**候选根列表**（当前检出 → 主检出 → 上一层），不是单一根；
    2. ``ALPHA_ST_MASK_PATH`` 的白名单覆盖全部候选根，且**不进缓存**（中途改要生效）；
    3. 数据源缺失时的降级必须留下可见告警（不许静默）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from alphaagent.core import paths as core_paths
from alphaagent.factor import metrics
from alphaagent.factor.metrics import st_mask

DATASET = st_mask.DATASET


@pytest.fixture(autouse=True)
def _reset_caches(monkeypatch):
    """每个用例都从「未解析」开始，并清掉可能影响白名单的环境变量。"""
    monkeypatch.delenv("ALPHA_ST_MASK_PATH", raising=False)
    monkeypatch.setattr(st_mask, "_DATASET_DIR", False, raising=False)
    # 主检出根的唯一实现与缓存都在 ``alphaagent.core.paths``（§70.249 起与数据插件共用）
    monkeypatch.setattr(core_paths, "_MAIN_ROOT", False, raising=False)
    monkeypatch.setattr(st_mask, "_MAIN_ROOT", False, raising=False)
    # 告警是「同原因只打一次」的进程级去重：不清掉这一组，后面的用例一条都收不到
    monkeypatch.setattr(st_mask, "_WARNED", set(), raising=False)
    yield
    st_mask._DATASET_DIR = False
    core_paths._MAIN_ROOT = False
    st_mask._MAIN_ROOT = False
    st_mask._WARNED.clear()


def _make_st(root: Path) -> Path:
    """在 root 下造一份最小 ``stock_st`` 数据集目录，返回该目录。"""
    d = root / "CNEquity" / "data" / "quant_dataset" / "_cnequity" / "curated" / DATASET
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fake_checkout(tmp_path: Path, monkeypatch, *, current: Path, main: Path | None):
    """把「当前检出 / 主检出」替换成临时目录。

    唯一实现与缓存都在 ``alphaagent.core.paths``（``st_mask`` 只是同名委托），
    所以**必须从实现处打补丁**，否则委托函数会绕过补丁去问真 git。
    """
    monkeypatch.setattr(core_paths, "repo_root", lambda: current, raising=True)
    monkeypatch.setattr(core_paths, "main_checkout_root", lambda: main, raising=True)


def test_dataset_dir_falls_back_to_main_checkout(tmp_path, monkeypatch, caplog):
    """当前检出（worktree）没有数据，主检出有时必须用它，并留一行可见记录。"""
    worktree = tmp_path / "repo" / ".worktrees" / "main-merge"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    want = _make_st(main)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)

    with caplog.at_level(logging.INFO, logger=st_mask.__name__):
        got = st_mask.dataset_dir()

    assert got == want
    assert any("主检出" in r.getMessage() for r in caplog.records), (
        "换数据源根必须留可见记录，否则口径来源变了也追不到"
    )


def test_current_checkout_wins_when_it_has_data(tmp_path, monkeypatch):
    """两处都有数据时用当前检出（worktree 里自己建了数据就不该跑去主检出）。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    own = _make_st(worktree)
    _make_st(main)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)

    assert st_mask.dataset_dir() == own


def test_data_roots_order_and_dedup(tmp_path, monkeypatch):
    """候选根：当前检出优先、去重、含主检出。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    main.mkdir(exist_ok=True)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)

    roots = st_mask._data_roots()
    assert roots[0] == worktree
    assert main in roots
    assert len({str(r) for r in roots}) == len(roots), "候选根必须去重"


def test_data_roots_without_worktree_has_no_duplicate(tmp_path, monkeypatch):
    """不在 worktree 里（主检出自身）时候选根不该重复自己。"""
    main = tmp_path / "repo"
    main.mkdir()
    _fake_checkout(tmp_path, monkeypatch, current=main, main=None)

    roots = st_mask._data_roots()
    assert roots[0] == main
    assert roots.count(main) == 1


def test_dataset_dir_none_when_nothing_available(tmp_path, monkeypatch):
    """任何候选根都没有数据 ⇒ ``None``（调用方 fail-open），不抛。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=tmp_path / "repo")
    (tmp_path / "repo").mkdir(exist_ok=True)

    assert st_mask.dataset_dir() is None
    assert st_mask.st_row_mask(_panel()) is None


def test_env_path_inside_candidate_root_accepted(tmp_path, monkeypatch):
    """``ALPHA_ST_MASK_PATH`` 指向候选根内的合法数据目录 ⇒ 直接用。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    extra = _make_st(main / "elsewhere")
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)
    monkeypatch.setenv("ALPHA_ST_MASK_PATH", str(extra))

    assert st_mask.dataset_dir() == extra


def test_env_path_outside_roots_rejected(tmp_path, monkeypatch, caplog):
    """候选根之外的路径拒绝（防注入读任意 parquet），并留告警。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    main.mkdir(exist_ok=True)
    outside = _make_st(tmp_path / "outside")
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)
    monkeypatch.setenv("ALPHA_ST_MASK_PATH", str(outside))

    with caplog.at_level(logging.WARNING, logger=st_mask.__name__):
        assert st_mask.dataset_dir() is None
    assert any("ALPHA_ST_MASK_PATH" in r.getMessage() for r in caplog.records)


def test_env_path_change_takes_effect_without_cache(tmp_path, monkeypatch):
    """环境变量路径**不进缓存**：先解析成主检出、再改环境变量必须立刻生效。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    auto = _make_st(main)
    other = _make_st(main / "alt")
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)

    assert st_mask.dataset_dir() == auto
    monkeypatch.setenv("ALPHA_ST_MASK_PATH", str(other))
    assert st_mask.dataset_dir() == other


def test_auto_discovery_is_cached(tmp_path, monkeypatch, caplog):
    """自动发现的路径缓存一次（热路径反复调用，不该每次扫目录/起 git）。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    main = tmp_path / "repo"
    _make_st(main)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=main)

    assert st_mask.dataset_dir() is not None
    calls = []

    def _boom():
        calls.append(1)
        raise AssertionError("第二次调用不该再解析")

    monkeypatch.setattr(st_mask, "_resolve_dataset_dir", _boom)
    assert st_mask.dataset_dir() is not None
    assert calls == []


def test_missing_source_returns_none_and_warns(tmp_path, monkeypatch, caplog):
    """数据源缺失：``st_row_mask`` 返回 ``None`` 且打可见告警（fail-open 但不静默）。"""
    worktree = tmp_path / "repo" / ".worktrees" / "x"
    worktree.mkdir(parents=True)
    _fake_checkout(tmp_path, monkeypatch, current=worktree, main=tmp_path / "repo")
    (tmp_path / "repo").mkdir(exist_ok=True)

    monkeypatch.setattr(st_mask, "_MEMBERSHIP", False, raising=False)
    with caplog.at_level(logging.WARNING, logger=st_mask.__name__):
        assert st_mask.st_row_mask(_panel()) is None
    assert caplog.records, "缺数据源必须留告警"


def _panel():
    import numpy as np
    import pandas as pd

    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-06-03"]), ["000001.SZ", "600000.SH"]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame({"close": np.arange(2.0)}, index=idx)


def test_module_exposes_dataset_constant():
    """``DATASET`` 是目录名真源（测试与文档都引用它，改名要一起改）。"""
    assert DATASET == "stock_st"
    assert metrics.st_mask is st_mask
