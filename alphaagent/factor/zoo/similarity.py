"""因子两两截面 Pearson 相似度（逐日横截面相关均值）。"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from alphaagent.factor.zoo.index import RowIndex
from alphaagent.factor.zoo.types import FactorLibraryPaths
from alphaagent.factor.zoo.zoo import FactorZoo

SIMILARITY_KIND = "cross_sectional_pearson_mean"
SIMILARITY_BASIS_SAMPLED = "sample_row_ids"

#: `max_abs_corr` 的第三态理由（缺陷 OR，docs §70.282）。`None` + 下列之一 ⇒ **没测到**；
#: `0.0` 只表示「测过，最大 |corr| 就是 0」。修前三种情况全写成 `0.0`，而下游两道
#: 相关性门槛都是「`>= 阈值` 才拒」⇒ 「一个邻居都没比过」被读成「完全不冗余」并放行。
#: 消费方一律靠 `measured`/`unmeasured_reason` 判定，不许把 `None` 折回 0（纪律 342/368）。
SIM_UNMEASURED_NO_NEIGHBOR = "no_neighbor_factor"
SIM_UNMEASURED_NO_SAMPLE_SUMMARY = "no_sample_summary"
SIM_UNMEASURED_NO_FINITE_CORR = "no_finite_corr"
SIM_UNMEASURED_REASONS = (
    SIM_UNMEASURED_NO_NEIGHBOR,
    SIM_UNMEASURED_NO_SAMPLE_SUMMARY,
    SIM_UNMEASURED_NO_FINITE_CORR,
)


def similarity_unmeasured(
    *,
    reason: str,
    n_candidates: int = 0,
    n_sample_rows: int | None = None,
) -> dict[str, Any]:
    """「没测到」的规范形状：`max_abs_corr=None` + 理由 + 分母（缺陷 OR）。

    键形状与正常返回逐键一致（`kind`/`basis`/`max_abs_corr`/`top_neighbors`），另带
    `n_compared=0` / `n_candidates` / `unmeasured_reason`，故读侧不必分辨报告来源；
    ``n_candidates`` 是**尝试比较的邻居数**，``n_compared`` 是**真拿到有限相关的邻居数**
    ——两者不相等即说明有人被 `min_pairs` 或常数序列挡掉（纪律 379）。
    """
    out: dict[str, Any] = {
        "kind": SIMILARITY_KIND,
        "basis": SIMILARITY_BASIS_SAMPLED,
        "max_abs_corr": None,
        "top_neighbors": [],
        "n_compared": 0,
        "n_candidates": int(max(int(n_candidates), 0)),
        "unmeasured_reason": str(reason),
    }
    if n_sample_rows is not None:
        out["n_sample_rows"] = int(n_sample_rows)
    return out


def _sampled_pearson_vs_rows(
    x: np.ndarray,
    Y: np.ndarray,
    *,
    min_pairs: int = 10,
) -> np.ndarray:
    """NaN 感知的向量化 Pearson：x(S,) 与 Y(F,S) 每行的相关系数，返回 (F,)。

    在 zoo.index.sample_row_ids 抽样行上计算；等价于对每个因子在相同行子集上
    做 Pearson，避免逐因子重建千万行 MultiIndex 的全量循环。
    """
    x64 = np.asarray(x, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    mask = np.isfinite(x64)[None, :] & np.isfinite(Y64)
    n = mask.sum(axis=1)
    out = np.full(Y64.shape[0], np.nan, dtype=np.float64)
    valid = n >= max(int(min_pairs), 2)
    if not valid.any():
        return out
    xm = np.where(mask, x64[None, :], 0.0)
    ym = np.where(mask, Y64, 0.0)
    sx = xm.sum(axis=1)
    sy = ym.sum(axis=1)
    sxx = np.einsum("ij,ij->i", xm, xm)
    syy = np.einsum("ij,ij->i", ym, ym)
    sxy = np.einsum("ij,ij->i", xm, ym)
    nv = n.astype(np.float64)
    cov = sxy - sx * sy / nv
    vx = sxx - sx * sx / nv
    vy = syy - sy * sy / nv
    denom = np.sqrt(vx * vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denom > 0, cov / denom, np.nan)
    out[valid] = corr[valid]
    return out


def _sample_date_mask(zoo: FactorZoo, date_max: str) -> np.ndarray | None:
    """抽样行中 ``datetime <= date_max`` 的列掩码（用于剔除盲测段）。

    返回 ``None`` 表示无法确定（调用方保持原行为，不静默改变口径）。
    ``row_id`` 为连续位置索引（构建约定；实测 14,328,299 行上等于 ``arange``
    且单调），故可直接按位置取值；非连续时回退到 ``searchsorted`` 对齐。
    """
    try:
        rows = zoo.index.rows
        ids = zoo.index.sample_row_ids
        rid = rows["row_id"].to_numpy()
        dates_raw = rows["datetime"].to_numpy()
        if len(rid) and int(rid[0]) == 0 and int(rid[-1]) == len(rid) - 1:
            dates = dates_raw[ids]
        else:
            dates = dates_raw[np.searchsorted(rid, ids)]
        return np.asarray(pd.DatetimeIndex(dates) <= pd.Timestamp(date_max))
    except Exception:  # noqa: BLE001 — 掩码不可得 = 调用方保持原口径
        return None


def _pearson_ic(a: np.ndarray, b: np.ndarray, *, min_pairs: int = 2) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < min_pairs:
        return float("nan")
    xs = x[mask] - x[mask].mean()
    ys = y[mask] - y[mask].mean()
    denom = float(np.sqrt((xs * xs).sum() * (ys * ys).sum()))
    if denom <= 0.0:
        return float("nan")
    return float((xs * ys).sum() / denom)


def panel_index_from_rows(rows: pd.DataFrame) -> pd.MultiIndex:
    dt = pd.to_datetime(rows["datetime"], errors="coerce")
    inst = rows["instrument"].astype(str)
    return pd.MultiIndex.from_arrays([dt, inst], names=["datetime", "instrument"])


def cross_sectional_pearson_series(
    a: np.ndarray,
    b: np.ndarray,
    row_index: RowIndex,
    *,
    min_pairs: int = 10,
) -> pd.Series:
    """逐日横截面 Pearson 相关，返回逐日序列。"""
    if len(a) != len(b):
        raise ValueError(f"因子长度不一致: {len(a)} vs {len(b)}")
    index = panel_index_from_rows(row_index.rows)
    fa = pd.Series(np.asarray(a, dtype=np.float32), index=index)
    fb = pd.Series(np.asarray(b, dtype=np.float32), index=index)

    rows: list[float] = []
    idx: list[object] = []
    for ts, f_sub in fa.groupby(level="datetime", sort=False):
        b_sub = fb.xs(ts, level="datetime")
        ic = _pearson_ic(
            f_sub.to_numpy(dtype=np.float64, copy=False),
            b_sub.to_numpy(dtype=np.float64, copy=False),
            min_pairs=min_pairs,
        )
        rows.append(ic)
        idx.append(ts)
    return pd.Series(rows, index=pd.Index(idx, name="datetime"), dtype=float)


def cross_sectional_pearson_mean(
    a: np.ndarray,
    b: np.ndarray,
    row_index: RowIndex,
    *,
    min_pairs: int = 10,
) -> float:
    """逐日横截面 Pearson 相关的均值（截面相似度）。"""
    daily = cross_sectional_pearson_series(a, b, row_index, min_pairs=min_pairs)
    finite = daily[np.isfinite(daily.to_numpy(dtype=float, copy=False))]
    if len(finite) == 0:
        return float("nan")
    return float(finite.mean())


class SimilarityMatrix:
    def __init__(self, paths: FactorLibraryPaths, max_factors: int) -> None:
        self.paths = paths
        self.max_factors = max_factors
        self.matrix_path = paths.similarity_dir / "pearson.f32.memmap"
        self.meta_path = paths.similarity_dir / "pearson.meta.json"

    def _ensure(self, n_factors: int) -> np.memmap:
        self.matrix_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.matrix_path.is_file():
            arr = np.memmap(
                self.matrix_path,
                dtype=np.float32,
                mode="w+",
                shape=(self.max_factors, self.max_factors),
            )
            arr[:] = np.nan
            if n_factors > 0:
                np.fill_diagonal(arr[:n_factors, :n_factors], 1.0)
            arr.flush()
            self._write_meta(n_factors)
            return arr
        return np.memmap(
            self.matrix_path,
            dtype=np.float32,
            mode="r+",
            shape=(self.max_factors, self.max_factors),
        )

    def _write_meta(self, n_factors: int) -> None:
        meta = {
            "n_factors": n_factors,
            "max_factors": self.max_factors,
            "kind": SIMILARITY_KIND,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_meta(self) -> dict:
        if not self.meta_path.is_file():
            return {"n_factors": 0, "max_factors": self.max_factors, "kind": SIMILARITY_KIND}
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        meta.setdefault("kind", SIMILARITY_KIND)
        return meta

    def get_matrix(self, n_factors: int) -> np.ndarray:
        if not self.matrix_path.is_file():
            return np.zeros((0, 0), dtype=np.float32)
        mmap = np.memmap(
            self.matrix_path,
            dtype=np.float32,
            mode="r",
            shape=(self.max_factors, self.max_factors),
        )
        return np.array(mmap[:n_factors, :n_factors], copy=True)

    def max_cross_sectional_correlation(
        self,
        zoo: FactorZoo,
        candidate_values: np.ndarray,
        *,
        exclude_factor_id: str | None = None,
        min_pairs: int = 10,
    ) -> float:
        """候选因子与库内因子的最大截面 |corr|；**没测到返回 `None`**（缺陷 OR，§70.282）。

        修前这里是 `float(report["max_abs_corr"])`——报告里「一个邻居都没比过」被写成
        `0.0`，于是「无可比对象」在这一层彻底变成「完全不冗余」；同时 `float(None)`
        会直接抛 `TypeError`。现在闸门在产出方：报告说没测到就原样返回 `None`，
        由调用方决定跳过还是拒绝（纪律 342/368）。
        """
        report = self.cross_sectional_neighbor_report(
            zoo,
            candidate_values,
            exclude_factor_id=exclude_factor_id,
            min_pairs=min_pairs,
            top_k=0,
        )
        value = report.get("max_abs_corr")
        return float(value) if value is not None else None

    def cross_sectional_neighbor_report(
        self,
        zoo: FactorZoo,
        candidate_values: np.ndarray | None,
        *,
        exclude_factor_id: str | None = None,
        min_pairs: int = 10,
        top_k: int = 3,
        candidate_sample: np.ndarray | None = None,
        date_max: str | None = None,
    ) -> dict[str, Any]:
        """候选因子与库内因子的相似度报告（抽样行快速口径）。

        在 ``zoo.index.sample_row_ids``（默认 20 万行、按日分层）上计算候选与
        每个库内因子的 Pearson 相关，一次读入全部因子抽样摘要后向量化求解。
        与旧的"逐因子全量行 × 逐日 MultiIndex groupby"实现相比语义近似但快
        数个量级；``basis`` 字段标注口径供审计。

        ``candidate_values`` 须为 canonical 行序全量值；或直接传对齐到抽样行的
        ``candidate_sample``（会话域复用时避免构造 canonical 全量数组）。

        ``date_max``：**盲测隔离**。抽样行覆盖全部历史（实测 2009-01-05 ~
        2026-08-24，其中 14.3% 落在 2025 起的盲测段），而本函数的相似度是
        stage_one 的准入判决依据，故挖掘链路须传 ``val_end`` 剔除盲测段；
        ``None`` 保持全历史口径（仅供离线审计脚本使用）。

        第三态（缺陷 OR，docs §70.282）：**三条坍缩路径不再写 `max_abs_corr=0.0`**，
        统一走 :func:`similarity_unmeasured`（`None` + `unmeasured_reason` + 两个分母）。
        修前 `0.0` 同时表示「测过、最大 |corr| 就是 0」与「一个邻居都没比过」，而下游
        两道相关性门槛都是「`>= 阈值` 才拒」⇒ **未测量被读成完全不冗余并放行**
        （真实候选库 152 条里 15 条 = 9.9% 走的是这条路径）。
        """
        order = [fid for fid in zoo.catalog.list_factor_ids() if fid != exclude_factor_id]
        if not order:
            return similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR)

        summaries, all_order = zoo.read_sample_summaries()
        pos = {fid: i for i, fid in enumerate(all_order)}
        used_order = [fid for fid in order if fid in pos]
        if not used_order:
            return similarity_unmeasured(
                reason=SIM_UNMEASURED_NO_SAMPLE_SUMMARY, n_candidates=len(order)
            )
        rows_idx = [pos[fid] for fid in used_order]

        if candidate_sample is not None:
            cand_sample = np.asarray(candidate_sample, dtype=np.float32)
        else:
            if candidate_values is None:
                raise ValueError("candidate_values 与 candidate_sample 至少提供一个")
            cand_sample = zoo.extract_sample_from_values(candidate_values)

        Y = summaries[rows_idx]
        if date_max is not None:
            keep = _sample_date_mask(zoo, date_max)
            if keep is not None and not bool(keep.all()):
                cand_sample = cand_sample[keep]
                Y = Y[:, keep]

        corr_arr = _sampled_pearson_vs_rows(
            cand_sample, Y, min_pairs=min_pairs
        )

        corrs: list[tuple[str, float]] = [
            (fid, float(c)) for fid, c in zip(used_order, corr_arr) if np.isfinite(c)
        ]
        corrs.sort(key=lambda p: abs(p[1]), reverse=True)
        top_slice = corrs[:top_k] if top_k > 0 else []
        n_sample_rows = int(len(cand_sample))
        if not corrs:
            # 邻居名单非空、但一列有限相关都没算出来（`min_pairs` 挡掉或常数序列）：
            # 这是第三态，不是「最大相关 0」。
            return similarity_unmeasured(
                reason=SIM_UNMEASURED_NO_FINITE_CORR,
                n_candidates=len(used_order),
                n_sample_rows=n_sample_rows,
            )

        return {
            "kind": SIMILARITY_KIND,
            "basis": SIMILARITY_BASIS_SAMPLED,
            "n_sample_rows": n_sample_rows,
            "max_abs_corr": max(abs(c) for _, c in corrs),
            "top_neighbors": self._enrich_neighbors(zoo, top_slice),
            "n_compared": len(corrs),
            "n_candidates": len(used_order),
            "unmeasured_reason": None,
        }

    @staticmethod
    def _max_abs_corr_from_neighbors(neighbors: list[dict[str, Any]]) -> float | None:
        """邻居列表里最大的 |corr|；**一个都没有 ⇒ `None`**（缺陷 OR）。

        修前 `max(vals, default=0.0)`：没有邻居 = 「相似度 0」。
        """
        vals = [abs(float(nb["cs_corr"])) for nb in neighbors if nb.get("cs_corr") is not None]
        return max(vals) if vals else None

    @staticmethod
    def _enrich_neighbors(zoo: FactorZoo, pairs: list[tuple[str, float]]) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for fid, c in pairs:
            meta = zoo.catalog.get(fid)
            enriched.append(
                {
                    "factor_id": fid,
                    "name": meta.name if meta is not None else fid,
                    "cs_corr": c,
                    "expr": meta.expr if meta is not None else None,
                }
            )
        return enriched

    def append_factor_correlations(
        self,
        zoo: FactorZoo,
        *,
        factor_id: str,
        col_idx: int,
        values: np.ndarray,
        min_pairs: int = 10,
        top_k: int = 3,
    ) -> dict:
        meta = zoo._load_sample_summary_meta()
        col_map: dict[str, int] = {
            str(k): int(v) for k, v in meta.get("factor_id_to_col", {}).items()
        }
        mat = self._ensure(max(col_idx + 1, int(meta.get("next_col_idx", col_idx + 1))))

        existing_order = [fid for fid in zoo.catalog.list_factor_ids() if str(fid) != str(factor_id)]
        summaries, all_order = zoo.read_sample_summaries()
        pos = {fid: i for i, fid in enumerate(all_order)}
        used_order = [fid for fid in existing_order if fid in pos]
        corrs: list[tuple[str, float]] = []
        if used_order:
            rows_idx = [pos[fid] for fid in used_order]
            cand_sample = zoo.extract_sample_from_values(values)
            corr_arr = _sampled_pearson_vs_rows(
                cand_sample, summaries[rows_idx], min_pairs=min_pairs
            )
            for fid, c in zip(used_order, corr_arr):
                j = col_map.get(fid)
                if j is not None and np.isfinite(c):
                    mat[col_idx, j] = float(c)
                    mat[j, col_idx] = float(c)
                if np.isfinite(c):
                    corrs.append((fid, float(c)))
        mat[col_idx, col_idx] = 1.0
        mat.flush()

        n_active = zoo.n_factors
        self._write_meta(n_active)

        corrs.sort(key=lambda x: abs(x[1]), reverse=True)
        top_neighbors = self._enrich_neighbors(zoo, corrs[:top_k])
        max_abs = self._max_abs_corr_from_neighbors(top_neighbors)
        return {
            "col_idx": col_idx,
            "n_factors": n_active,
            "kind": SIMILARITY_KIND,
            "basis": SIMILARITY_BASIS_SAMPLED,
            # 这里只按 top_k 个邻居取最大（历史口径），`n_compared` 是真算出来的对数
            # （缺陷 OR：修前 0 个邻居也返回 0.0，读起来与「完全不冗余」一样）。
            "max_abs_corr": max_abs,
            "top_neighbors": top_neighbors,
            "n_compared": len(corrs),
            "n_candidates": len(used_order),
            "unmeasured_reason": None if max_abs is not None else SIM_UNMEASURED_NO_FINITE_CORR,
        }

    def remove_factor(self, col_idx: int, *, n_active: int) -> None:
        if not self.matrix_path.is_file():
            return
        mat = np.memmap(
            self.matrix_path,
            dtype=np.float32,
            mode="r+",
            shape=(self.max_factors, self.max_factors),
        )
        mat[col_idx, :] = np.nan
        mat[:, col_idx] = np.nan
        mat.flush()
        self._write_meta(max(n_active, 0))
