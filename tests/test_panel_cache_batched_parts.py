"""分批重建 panel 缓存的两条低危缺陷（审计 §2）。

1. **分片复用不校验区间**：修前只要 `part_00i.parquet` 存在就复用，改了
   `--start/--end/--batch-days/--warmup-days` 之后仍会拿旧分片当新段 ⇒ 最终缓存缺日期
   而 meta.json 声明的是新区间，全程不报错。
2. **parquet 与 meta 非原子对**：合并产物原子替换，meta 却是先截断再写；崩在两步之间
   会留下「新 parquet + 旧 meta」，loader 拿旧 start/end 去命中新数据。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load():
    path = ROOT / "scripts" / "build_panel_cache_batched.py"
    spec = importlib.util.spec_from_file_location("build_panel_cache_batched", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("build_panel_cache_batched", mod)
    spec.loader.exec_module(mod)
    return mod


bpc = _load()


def _write_part(path: Path, lo: str, hi: str) -> None:
    import polars as pl

    dates = [pd.Timestamp(lo), pd.Timestamp(hi)]
    pl.DataFrame({
        "datetime": dates,
        "instrument": ["000001.SZ", "000001.SZ"],
        "close": [1.0, 2.0],
    }).write_parquet(str(path))


SEG_S, SEG_E = pd.Timestamp("2023-04-01"), pd.Timestamp("2023-06-29")


def test_missing_part_is_not_reusable(tmp_path: Path) -> None:
    ok, why = bpc._part_reusable(tmp_path / "part_001.parquet", SEG_S, SEG_E, 400)
    assert ok is False
    assert "不存在" in why


def test_sidecar_match_is_reusable(tmp_path: Path) -> None:
    part = tmp_path / "part_001.parquet"
    _write_part(part, "2023-04-01", "2023-06-29")
    bpc._write_json_atomic(bpc._part_meta_path(part), {
        "start": "2023-04-01", "end": "2023-06-29", "warmup_days": 400,
    })
    ok, why = bpc._part_reusable(part, SEG_S, SEG_E, 400)
    assert ok is True
    assert "sidecar" in why


@pytest.mark.parametrize("mutation,expect_field", [
    ({"start": "2022-01-01"}, "start"),
    ({"end": "2023-12-31"}, "end"),
    ({"warmup_days": 200}, "warmup_days"),
])
def test_sidecar_mismatch_forces_rebuild(tmp_path: Path, mutation, expect_field) -> None:
    part = tmp_path / "part_001.parquet"
    _write_part(part, "2023-04-01", "2023-06-29")
    payload = {"start": "2023-04-01", "end": "2023-06-29", "warmup_days": 400}
    payload.update(mutation)
    bpc._write_json_atomic(bpc._part_meta_path(part), payload)
    ok, why = bpc._part_reusable(part, SEG_S, SEG_E, 400)
    assert ok is False
    # 理由必须点名是哪个字段变了，否则「为什么重建」无从追
    assert expect_field in why


def test_corrupt_sidecar_is_not_reusable(tmp_path: Path) -> None:
    part = tmp_path / "part_001.parquet"
    _write_part(part, "2023-04-01", "2023-06-29")
    bpc._part_meta_path(part).write_text("{not json", encoding="utf-8")
    ok, why = bpc._part_reusable(part, SEG_S, SEG_E, 400)
    assert ok is False
    assert "sidecar" in why


def test_legacy_part_without_sidecar_checked_by_actual_range(tmp_path: Path) -> None:
    part = tmp_path / "part_001.parquet"
    _write_part(part, "2023-04-01", "2023-06-29")
    ok, why = bpc._part_reusable(part, SEG_S, SEG_E, 400)
    assert ok is True
    assert "实际日期范围" in why


def test_legacy_part_with_wrong_range_is_rejected(tmp_path: Path) -> None:
    part = tmp_path / "part_001.parquet"
    _write_part(part, "2021-01-01", "2021-03-31")   # 旧区间，且没有 sidecar
    ok, why = bpc._part_reusable(part, SEG_S, SEG_E, 400)
    assert ok is False
    assert "2023-04-01" in why and "2021-01-01" in why


def test_write_json_atomic_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    bpc._write_json_atomic(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_meta_written_after_parquet_and_old_meta_removed_first() -> None:
    """结构锁：先删旧 meta → 再原子替换 parquet → 最后原子写 meta。"""
    src = (ROOT / "scripts" / "build_panel_cache_batched.py").read_text(encoding="utf-8")
    i_unlink = src.index("meta_path.unlink(missing_ok=True)")
    i_replace = src.index("os.replace(tmp_final, path)")
    i_write = src.index("_write_json_atomic(meta_path, meta)")
    assert i_unlink < i_replace < i_write
    # 分片 sidecar：写新 parquet 之前先删旧 sidecar，避免半截文件配旧 sidecar
    i_part_unlink = src.index("_part_meta_path(out).unlink(missing_ok=True)")
    i_part_write = src.index("cne._write_panel_parquet_chunked(df, str(out), 200_000)")
    assert i_part_unlink < i_part_write
    assert "write_text(\n            __import__(\"json\")" not in src


def test_merge_only_requires_all_parts() -> None:
    src = (ROOT / "scripts" / "build_panel_cache_batched.py").read_text(encoding="utf-8")
    assert "raise FileNotFoundError(" in src
    assert "if args.merge_only:" in src
