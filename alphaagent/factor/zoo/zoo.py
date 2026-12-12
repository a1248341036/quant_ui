"""因子库：全量 memmap + 抽样摘要。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from alphaagent.factor.zoo.catalog import FactorCatalog
from alphaagent.factor.zoo.index import RowIndex, verify_index_hash
from alphaagent.factor.zoo.types import (
    FactorLibraryPaths,
    FactorStatus,
    LibraryManifest,
    RowSlice,
)

# `append_factor` 的列号分配是 read-modify-write（读 sample_summary_meta → 取 next_col_idx
# → 写 memmap 列 → 回写 meta）。并发入库不互斥就会两次拿到同一个 col_idx：
# 后写的因子静默覆盖前一列的样本值，而 meta 里两个 factor_id 指着同一个列号，
# 相似度/覆盖率/占比全部算错且不报错。锁放在模块级而不是实例上——同一份库会被
# 多个 FactorZoo 实例打开（`delivery/submit.py` 每轮 submit 都重开一次）。
_APPEND_LOCK = threading.RLock()

# `FactorZoo.open` 会整份读 `index/rows.parquet`（大库实测 77MB / 14.3M 行，
# 解析 2~4s、常驻 ~1GB RSS）与 `factors.parquet`。挖掘链路里**每次 submit**
# 都要打开一次同一份库，12 并发 ≈ 12GB ⇒ 必须复用。
#
# 复用必须带失效判据：库会被别的进程/实例写入（submit 自己就在写），
# 光凭路径缓存会把「刚入库的因子」判成不存在，也让 catalog 的
# `factor_id 已存在` 校验失效。这里用三个文件的 (mtime_ns, size) 当戳：
# manifest（建库/扩容）、rows.parquet（索引重建）、factors.parquet（入库）。
# `sample_summary_meta` 不参与——它每次入库都变，而列号映射由 catalog 决定。
_ZOO_OPEN_LOCK = threading.RLock()
_ZOO_OPEN_CACHE: dict[tuple[str, bool], tuple[tuple[int, int, int, int, int, int], "FactorZoo"]] = {}
_ZOO_OPEN_CACHE_MAX = 4


def _file_stamp(path: Path) -> tuple[int, int]:
    """(mtime_ns, size)；文件不存在给 (-1, -1)（不等于任何真实戳）。"""
    try:
        st = path.stat()
    except OSError:
        return (-1, -1)
    return (int(st.st_mtime_ns), int(st.st_size))


def _library_stamp(paths: FactorLibraryPaths) -> tuple[int, int, int, int, int, int]:
    return (
        *_file_stamp(paths.manifest),
        *_file_stamp(paths.rows_parquet),
        *_file_stamp(paths.factors_parquet),
    )


def _load_manifest(path: Path) -> LibraryManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    return LibraryManifest.from_dict(data)


def _finite_count(values: np.ndarray) -> int:
    v = np.asarray(values, dtype=np.float32)
    return int(np.isfinite(v).sum())


def _create_memmap_1d(path: Path, n_rows: int, values: np.ndarray | None = None) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=(n_rows,))
    arr[:] = np.nan
    if values is not None:
        if len(values) != n_rows:
            raise ValueError(f"values 长度 {len(values)} != n_rows {n_rows}")
        arr[:] = np.asarray(values, dtype=np.float32)
    arr.flush()
    return arr


def _open_memmap_1d(path: Path, n_rows: int, mode: str = "r") -> np.memmap:
    return np.memmap(path, dtype=np.float32, mode=mode, shape=(n_rows,))


def _create_sample_summary_memmap(path: Path, max_factors: int, n_sample_rows: int) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(path, dtype=np.float32, mode="w+", shape=(max_factors, n_sample_rows))
    arr[:] = np.nan
    arr.flush()
    return arr


def _open_sample_summary_memmap(
    path: Path, max_factors: int, n_sample_rows: int, mode: str = "r"
) -> np.memmap:
    return np.memmap(path, dtype=np.float32, mode=mode, shape=(max_factors, n_sample_rows))


def _normalize_sample_meta(meta: dict, *, n_sample_rows: int, max_factors: int) -> dict:
    out = dict(meta)
    if "n_sample_rows" not in out and "n_sketch" in out:
        out["n_sample_rows"] = out["n_sketch"]
    out.setdefault("n_sample_rows", n_sample_rows)
    out.setdefault("max_factors", max_factors)
    out.setdefault("n_factors", 0)
    out.setdefault("factor_id_to_col", {})
    return out


class FactorZoo:
    def __init__(
        self,
        paths: FactorLibraryPaths,
        manifest: LibraryManifest,
        index: RowIndex,
        catalog: FactorCatalog,
    ) -> None:
        self.paths = paths
        self.manifest = manifest
        self.index = index
        self.catalog = catalog

    @classmethod
    def open(cls, root: Path, *, verify_hash: bool = True) -> FactorZoo:
        paths = FactorLibraryPaths(root=Path(root).expanduser().resolve())
        if not paths.manifest.is_file():
            raise FileNotFoundError(f"因子库未初始化: {paths.manifest}")
        manifest = _load_manifest(paths.manifest)
        index = RowIndex.load(paths)
        if verify_hash:
            verify_index_hash(manifest, index)
        catalog = FactorCatalog(paths.factors_parquet)
        # 板块口径一致性检测：面板开关与建库时不一致时警告（不阻断）
        try:
            from alphaagent.factor.zoo.consistency import warn_if_inconsistent

            warn_if_inconsistent(paths.root)
        except Exception:  # noqa: BLE001  检测失败不阻断打开
            pass
        return cls(paths, manifest, index, catalog)

    @classmethod
    def open_cached(cls, root: Path, *, verify_hash: bool = True) -> FactorZoo:
        """按文件戳复用的 `open`：同一份未变动的库只解析一次。

        语义与 `open` 完全一致（含 FileNotFoundError），差别只在命中缓存时不重新
        读 `rows.parquet` / `factors.parquet`。三个文件任一变动（manifest 建库/扩容、
        rows.parquet 重建索引、factors.parquet 入库）即视为新库重新打开 ⇒
        「刚入库的因子看不到」与 `factor_id 已存在` 校验失效这两个坑都不会出现。
        """
        paths = FactorLibraryPaths(root=Path(root).expanduser().resolve())
        if not paths.manifest.is_file():
            raise FileNotFoundError(f"因子库未初始化: {paths.manifest}")
        key = (str(paths.root), bool(verify_hash))
        stamp = _library_stamp(paths)
        with _ZOO_OPEN_LOCK:
            hit = _ZOO_OPEN_CACHE.get(key)
            if hit is not None and hit[0] == stamp:
                return hit[1]
            zoo = cls.open(paths.root, verify_hash=verify_hash)
            if len(_ZOO_OPEN_CACHE) >= _ZOO_OPEN_CACHE_MAX:
                _ZOO_OPEN_CACHE.pop(next(iter(_ZOO_OPEN_CACHE)))
            _ZOO_OPEN_CACHE[key] = (stamp, zoo)
            return zoo

    def _ensure_sample_summary_files(self) -> None:
        memmap_path = self.paths.resolve_sample_summary_memmap()
        if not memmap_path.is_file():
            _create_sample_summary_memmap(
                self.paths.sample_summary_memmap,
                self.manifest.max_factors,
                self.index.n_sample_rows,
            )
            meta = {
                "max_factors": self.manifest.max_factors,
                "n_sample_rows": self.index.n_sample_rows,
                "n_factors": 0,
                "factor_id_to_col": {},
            }
            self.paths.sample_summary_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _load_sample_summary_meta(self) -> dict:
        self._ensure_sample_summary_files()
        meta_path = self.paths.resolve_sample_summary_meta()
        if meta_path.is_file():
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return _normalize_sample_meta(
                raw,
                n_sample_rows=self.index.n_sample_rows,
                max_factors=self.manifest.max_factors,
            )
        return {
            "max_factors": self.manifest.max_factors,
            "n_sample_rows": self.index.n_sample_rows,
            "n_factors": 0,
            "factor_id_to_col": {},
        }

    def _save_sample_summary_meta(self, meta: dict) -> None:
        self.paths.sample_summary_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def append_factor(
        self,
        *,
        factor_id: str,
        name: str,
        expr: str,
        values: np.ndarray,
        status: FactorStatus = FactorStatus.full,
        extra: dict[str, Any] | None = None,
    ) -> int:
        n_rows = self.manifest.n_rows
        values = np.asarray(values, dtype=np.float32)
        if len(values) != n_rows:
            raise ValueError(f"values 长度 {len(values)} != n_rows {n_rows}")

        # 整段是 read-modify-write（读 meta → 分配 col_idx → 写 memmap 列 → 回写 meta）。
        # 无锁时并发入库会拿到同一个 col_idx：两个因子互相覆盖同一列，
        # meta 里却记着两个不同 factor_id 指向同一列名 ⇒ 相似度/占比静默算错。
        # 用模块级锁而不是实例锁：同一目录可能被多个 FactorZoo 实例打开（submit 每轮重开）。
        with _APPEND_LOCK:
            meta = self._load_sample_summary_meta()
            col_map: dict[str, int] = {str(k): int(v) for k, v in meta.get("factor_id_to_col", {}).items()}
            if factor_id in col_map:
                raise ValueError(f"factor_id 已存在: {factor_id}")

            col_idx = int(meta.get("next_col_idx", meta.get("n_factors", 0)))
            if col_idx >= self.manifest.max_factors:
                raise RuntimeError(
                    f"因子列数已达 max_factors={self.manifest.max_factors}，需扩容或 compact"
                )

            out_path = self.paths.factor_values_path(factor_id)
            if out_path.is_file():
                raise ValueError(f"全量存储文件已存在: {out_path}")
            _create_memmap_1d(out_path, n_rows, values)

            summary = _open_sample_summary_memmap(
                self.paths.resolve_sample_summary_memmap(),
                self.manifest.max_factors,
                self.index.n_sample_rows,
                mode="r+",
            )
            summary[col_idx, :] = values[self.index.sample_row_ids]
            summary.flush()

            col_map[factor_id] = col_idx
            meta["factor_id_to_col"] = col_map
            meta["next_col_idx"] = col_idx + 1
            meta["n_factors"] = len(col_map)
            self._save_sample_summary_meta(meta)

            # catalog.append 是「内存 concat + 整份 parquet 重写」，同样必须串行：
            # 并发时后写者用旧内存快照覆盖文件 ⇒ 丢行（且与上面分配列号必须是同一次
            # 临界区，否则列号与 catalog 行可以来自两次不同快照）。
            self.catalog.append(
                factor_id=factor_id,
                name=name,
                expr=expr,
                col_idx=col_idx,
                status=status,
                finite_count=_finite_count(values),
                extra=extra,
            )
        return col_idx

    def overwrite_factor(
        self,
        *,
        factor_id: str,
        name: str,
        expr: str,
        values: np.ndarray,
        status: FactorStatus = FactorStatus.full,
        extra: dict[str, Any] | None = None,
    ) -> int:
        entry = self.catalog.get(factor_id)
        if entry is None:
            raise KeyError(f"因子不存在，无法覆盖: {factor_id}")

        n_rows = self.manifest.n_rows
        values = np.asarray(values, dtype=np.float32)
        if len(values) != n_rows:
            raise ValueError(f"values 长度 {len(values)} != n_rows {n_rows}")

        col_idx = entry.col_idx
        out_path = self.paths.factor_values_path(factor_id)
        if out_path.is_file():
            mmap = _open_memmap_1d(out_path, n_rows, mode="r+")
            mmap[:] = values
            mmap.flush()
        else:
            _create_memmap_1d(out_path, n_rows, values)

        summary = _open_sample_summary_memmap(
            self.paths.resolve_sample_summary_memmap(),
            self.manifest.max_factors,
            self.index.n_sample_rows,
            mode="r+",
        )
        summary[col_idx, :] = values[self.index.sample_row_ids]
        summary.flush()

        self.catalog.update(
            factor_id,
            name=name,
            expr=expr,
            status=status,
            finite_count=_finite_count(values),
            extra=extra,
        )
        return col_idx

    def extend_factor_values(
        self,
        factor_id: str,
        tail: np.ndarray,
        *,
        old_n: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """尾部追加因子值：保留 [0:old_n) 前缀，写入 tail 至新 manifest.n_rows。"""
        entry = self.catalog.get(factor_id)
        if entry is None:
            raise KeyError(f"因子不存在: {factor_id}")

        tail = np.asarray(tail, dtype=np.float32)
        new_n = self.manifest.n_rows
        if old_n + len(tail) != new_n:
            raise ValueError(
                f"extend 长度不匹配: old_n={old_n} + tail={len(tail)} != n_rows={new_n}"
            )

        path = self.paths.factor_values_path(factor_id)
        if path.is_file():
            file_n = path.stat().st_size // np.dtype(np.float32).itemsize
            if file_n != old_n:
                raise ValueError(f"memmap 文件长度 {file_n} != old_n {old_n}")
            prefix = np.array(
                np.memmap(path, dtype=np.float32, mode="r", shape=(old_n,)),
                dtype=np.float32,
                copy=True,
            )
        else:
            prefix = np.full(old_n, np.nan, dtype=np.float32)

        full = np.concatenate([prefix, tail.astype(np.float32, copy=False)])
        _create_memmap_1d(path, new_n, full)

        col_idx = entry.col_idx
        summary = _open_sample_summary_memmap(
            self.paths.resolve_sample_summary_memmap(),
            self.manifest.max_factors,
            self.index.n_sample_rows,
            mode="r+",
        )
        summary[col_idx, :] = full[self.index.sample_row_ids]
        summary.flush()

        update_extra = dict(entry.extra or {})
        if extra is not None:
            update_extra.update(extra)
        self.catalog.update(
            factor_id,
            name=entry.name,
            expr=entry.expr,
            status=entry.status,
            finite_count=_finite_count(full),
            extra=update_extra,
        )

    @property
    def n_factors(self) -> int:
        return self.catalog.n_factors

    def read_factor(
        self,
        factor_id: str,
        *,
        row_slice: RowSlice | None = None,
        stride: int = 1,
    ) -> np.ndarray:
        path = self.paths.factor_values_path(factor_id)
        if not path.is_file():
            raise KeyError(f"因子不存在: {factor_id}")
        mmap = _open_memmap_1d(path, self.manifest.n_rows, mode="r")
        if row_slice is None:
            data = mmap[::stride]
        else:
            if row_slice.stop <= row_slice.start:
                return np.array([], dtype=np.float32)
            data = mmap[row_slice.start : row_slice.stop : stride]
        return np.array(data, dtype=np.float32, copy=True)

    def read_factors(
        self,
        factor_ids: list[str],
        *,
        row_slice: RowSlice | None = None,
        stride: int = 1,
    ) -> np.ndarray:
        cols = [self.read_factor(fid, row_slice=row_slice, stride=stride) for fid in factor_ids]
        if not cols:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(cols, axis=0)

    def read_sample_summaries(
        self, factor_ids: list[str] | None = None
    ) -> tuple[np.ndarray, list[str]]:
        meta = self._load_sample_summary_meta()
        col_map: dict[str, int] = {str(k): int(v) for k, v in meta["factor_id_to_col"].items()}
        if factor_ids is None:
            factor_ids = sorted(col_map.keys(), key=lambda x: col_map[x])
        summary = _open_sample_summary_memmap(
            self.paths.resolve_sample_summary_memmap(),
            self.manifest.max_factors,
            self.index.n_sample_rows,
            mode="r",
        )
        rows = []
        order: list[str] = []
        for fid in factor_ids:
            if fid not in col_map:
                raise KeyError(f"因子不在抽样摘要中: {fid}")
            order.append(fid)
            rows.append(np.array(summary[col_map[fid], :], dtype=np.float32, copy=True))
        if not rows:
            return np.zeros((0, self.index.n_sample_rows), dtype=np.float32), []
        return np.stack(rows, axis=0), order

    def extract_sample_from_values(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if len(values) != self.manifest.n_rows:
            raise ValueError(f"values 长度 {len(values)} != n_rows {self.manifest.n_rows}")
        return values[self.index.sample_row_ids].copy()

    def delete_factor(self, factor_id: str) -> None:
        entry = self.catalog.get(factor_id)
        if entry is None:
            raise KeyError(f"因子不存在: {factor_id}")

        col_idx = entry.col_idx
        self.catalog.remove(factor_id)

        meta = self._load_sample_summary_meta()
        col_map: dict[str, int] = {str(k): int(v) for k, v in meta.get("factor_id_to_col", {}).items()}
        col_map.pop(factor_id, None)
        meta["factor_id_to_col"] = col_map
        meta["n_factors"] = len(col_map)
        if "next_col_idx" not in meta:
            meta["next_col_idx"] = max(col_map.values(), default=-1) + 1
        self._save_sample_summary_meta(meta)

        summary = _open_sample_summary_memmap(
            self.paths.resolve_sample_summary_memmap(),
            self.manifest.max_factors,
            self.index.n_sample_rows,
            mode="r+",
        )
        summary[col_idx, :] = np.nan
        summary.flush()

        full_path = self.paths.factor_values_path(factor_id)
        if full_path.is_file():
            full_path.unlink()

        from alphaagent.factor.zoo.similarity import SimilarityMatrix

        sim = SimilarityMatrix(self.paths, self.manifest.max_factors)
        sim.remove_factor(col_idx, n_active=self.catalog.n_factors)

    def delete_factors(self, factor_ids: list[str]) -> int:
        deleted = 0
        for factor_id in factor_ids:
            try:
                self.delete_factor(factor_id)
                deleted += 1
            except KeyError:
                continue
        return deleted
