"""`FactorZoo.open_cached` 的复用与失效判据（2026-12-13）。

背景：大库索引 `index/rows.parquet` 实测 77MB / 14.3M 行，`FactorZoo.open` 单次解析
2~4s、常驻 ~1GB RSS，而 `delivery/submit.py::_ensure_factorzoo` **每次 submit 都调用**
⇒ 12 路并发跑同一批 submit ≈ 12GB 纯重复解析。`open_cached` 用三个文件的
(mtime_ns, size) 当戳复用实例。

这组用例钉住两件相反的事：
1. 库没变 ⇒ 不重新解析（缓存真的生效，否则优化无效）；
2. 库变了（入库/重建索引/重新建库）⇒ 必须重新打开（否则「刚入库的因子看不到」、
   `factor_id 已存在` 校验失效，比慢得多的问题严重）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _panel(n_days: int = 30, n_codes: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    codes = [f"{i:06d}.SZ" for i in range(n_codes)]
    rows = [(d, c) for d in dates for c in codes]
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "datetime": [r[0] for r in rows],
        "instrument": [r[1] for r in rows],
        "close": rng.random(len(rows)) * 10 + 5,
    })
    return df.set_index(["datetime", "instrument"]).sort_index()


@pytest.fixture()
def library(tmp_path):
    from alphaagent.factor.zoo.index import init_library

    root = tmp_path / "zoo"
    init_library(root, panel=_panel(), n_sample_rows=200, max_factors=32)
    return root


def test_open_cached_reuses_instance_when_library_unchanged(library, monkeypatch):
    from alphaagent.factor.zoo import FactorZoo

    calls = {"n": 0}
    real_open = FactorZoo.open.__func__

    def _counting_open(cls, root, **kw):
        calls["n"] += 1
        return real_open(cls, root, **kw)

    monkeypatch.setattr(FactorZoo, "open", classmethod(_counting_open))

    a = FactorZoo.open_cached(library)
    b = FactorZoo.open_cached(library)
    assert calls["n"] == 1, "库没变时不应重新解析 rows.parquet"
    assert a is b, "同一份未变动的库必须复用同一个实例"

    # 未命中过的新目录仍要真的打开（缓存不能把别的库的实例串过来）
    other = library.parent / "zoo2"
    other.mkdir()
    with pytest.raises(FileNotFoundError):
        FactorZoo.open_cached(other)


def test_open_cached_refreshes_after_append(library):
    """入库后必须看到新因子——否则 submit 会把同一因子重复入库或判成不存在。"""
    from alphaagent.factor.zoo import FactorZoo

    zoo = FactorZoo.open_cached(library)
    assert zoo.catalog.list_factor_ids() == []
    n_rows = zoo.manifest.n_rows
    zoo.append_factor(factor_id="f0", name="f0", expr="$close",
                      values=np.full(n_rows, 1.0, dtype=np.float32))

    fresh = FactorZoo.open_cached(library)
    assert fresh.catalog.list_factor_ids() == ["f0"], "factors.parquet 变动后必须失效重开"
    # 同一实例上的 catalog 也已更新（append 的返回值仍可用）
    assert zoo.catalog.list_factor_ids() == ["f0"]

    # 重复入库必须仍然报「已存在」，不能被缓存吞掉
    with pytest.raises(ValueError, match="已存在"):
        FactorZoo.open_cached(library).append_factor(
            factor_id="f0", name="f0", expr="$close",
            values=np.full(n_rows, 1.0, dtype=np.float32))


def test_open_cached_distinguishes_verify_hash(library, monkeypatch):
    """`verify_hash` 是打开语义的一部分，两种口径不能共用同一条缓存。"""
    from alphaagent.factor.zoo import FactorZoo

    calls = {"n": 0}
    real_open = FactorZoo.open.__func__

    def _counting_open(cls, root, **kw):
        calls["n"] += 1
        return real_open(cls, root, **kw)

    monkeypatch.setattr(FactorZoo, "open", classmethod(_counting_open))

    a = FactorZoo.open_cached(library, verify_hash=True)
    b = FactorZoo.open_cached(library, verify_hash=False)
    assert calls["n"] == 2
    assert a is not b


def test_submit_ensure_factorzoo_uses_cache(library):
    """submit 链路必须走缓存版本（源码结构锁，防止回退成每次 `FactorZoo.open`）。"""
    src = (ROOT / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py").read_text(
        encoding="utf-8"
    )
    assert "open_cached" in src
    body = src.split("def _ensure_factorzoo", 1)[1].split("\n    @property", 1)[0]
    assert "FactorZoo.open(" not in body, "_ensure_factorzoo 不许退回非缓存的 open"
