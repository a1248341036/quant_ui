"""因子物化、评估与入库编排。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphaagent.data.panel import ensure_sorted, load_panel, slice_panel
from alphaagent.dsl import eval_factor
from alphaagent.dsl.eval import collect_aux_intervals_from_expr
from alphaagent.factor.align import align_series_to_panel, canonical_align
from alphaagent.factor.metrics import coverage as metric_coverage
from alphaagent.factor.metrics import (
    annualized_long_group_excess_return,
    evaluate_on_panel,
    factor_skew_kurtosis,
    winsorized_ic,
)
from alphaagent.factor.metrics.st_mask import mask_values as mask_st_values
from alphaagent.factor.types import DEFAULT_INGEST_POLICY, IngestPolicy, IngestResult, MaterializeResult
from alphaagent.factor.zoo import FactorStatus, FactorZoo, SimilarityMatrix
from alphaagent.factor.zoo.similarity import (
    SIM_UNMEASURED_NO_NEIGHBOR,
    similarity_unmeasured,
)


def clip_values(
    values: np.ndarray,
    *,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按分位数 clip，返回 clip 后向量与 extra 元数据。"""
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if finite.sum() <= 1:
        return arr.copy(), {
            "clip_p01": None,
            "clip_p99": None,
            "clip_lower_pct": lower_pct,
            "clip_upper_pct": upper_pct,
        }
    raw = arr[finite]
    p01, p99 = np.nanpercentile(raw, [lower_pct, upper_pct])
    out = arr.copy()
    out[finite] = np.clip(raw, p01, p99).astype(np.float32, copy=False)
    return out, {
        "clip_p01": float(p01) if np.isfinite(p01) else None,
        "clip_p99": float(p99) if np.isfinite(p99) else None,
        "clip_lower_pct": lower_pct,
        "clip_upper_pct": upper_pct,
    }



def materialize_factor(expr: str, panel: pd.DataFrame, *, cache=None) -> MaterializeResult:
    """DSL 求值并对齐 panel 行序。"""
    panel = ensure_sorted(panel)

    def _eval():
        return eval_factor(expr, panel)

    if cache is not None:
        out = cache.evaluate(expr, panel, _eval)
    else:
        out = _eval()
    if not isinstance(out, pd.Series):
        raise TypeError(f"因子输出须为 Series，得到 {type(out)!r}")
    values = align_series_to_panel(out, panel)
    tags = collect_aux_intervals_from_expr(expr)
    return MaterializeResult(values=values, expr=expr.strip(), aux_tags=tags)


def align_values_to_rows(values_by_key: pd.Series, rows: pd.DataFrame) -> np.ndarray:
    """按 (datetime, instrument) 把会话域因子值重排到目标行序（缺失 → NaN）。

    用于 submit 的会话域复用：挖掘 panel 与因子库 canonical 行集不必相同，
    相似度抽样与入库前对齐都通过本函数完成键映射。
    """
    src_dt = pd.to_datetime(values_by_key.index.get_level_values("datetime"))
    src_inst = values_by_key.index.get_level_values("instrument").astype(str)
    src = pd.Series(
        np.asarray(values_by_key, dtype=np.float32),
        index=pd.MultiIndex.from_arrays([src_dt, src_inst], names=["datetime", "instrument"]),
    )
    tgt_dt = pd.to_datetime(rows["datetime"], errors="coerce")
    tgt_inst = rows["instrument"].astype(str)
    target = pd.MultiIndex.from_arrays([tgt_dt, tgt_inst], names=["datetime", "instrument"])
    aligned = src.reindex(target)
    return aligned.to_numpy(dtype=np.float32)


def materialize_to_canonical(
    expr: str,
    panel: pd.DataFrame,
    zoo: FactorZoo,
) -> MaterializeResult:
    """求值并对齐到因子库 canonical row_id。"""
    panel = ensure_sorted(panel)
    out = eval_factor(expr, panel)
    if not isinstance(out, pd.Series):
        raise TypeError(f"因子输出须为 Series，得到 {type(out)!r}")
    aligned = canonical_align(
        out,
        row_index=zoo.index,
        n_rows=zoo.manifest.n_rows,
    )
    tags = collect_aux_intervals_from_expr(expr)
    return MaterializeResult(values=aligned, expr=expr.strip(), aux_tags=tags)


def materialize_slice_to_canonical(
    expr: str,
    panel: pd.DataFrame,
    zoo: FactorZoo,
    *,
    start: str,
    end: str,
) -> MaterializeResult:
    """在 panel 日期子集上求值，并对齐到完整 canonical index（窗口外为 NaN）。"""
    panel = ensure_sorted(panel)
    panel_slice = slice_panel(panel, start=start, end=end)
    if panel_slice.empty:
        raise ValueError(f"panel 切片为空: start={start!r} end={end!r}")
    out = eval_factor(expr, panel_slice)
    if not isinstance(out, pd.Series):
        raise TypeError(f"因子输出须为 Series，得到 {type(out)!r}")
    aligned = canonical_align(
        out,
        row_index=zoo.index,
        n_rows=zoo.manifest.n_rows,
    )
    tags = collect_aux_intervals_from_expr(expr)
    return MaterializeResult(values=aligned, expr=expr.strip(), aux_tags=tags)


def mask_values_before_start(values: np.ndarray, zoo: FactorZoo, start: str) -> np.ndarray:
    """将 datetime < start 的行置为 NaN，从 start（含）起保留入库值。"""
    out = np.array(values, dtype=np.float32, copy=True)
    rows = zoo.index.rows
    dt = pd.to_datetime(rows["datetime"], errors="coerce")
    cutoff = pd.Timestamp(start)
    out[dt < cutoff] = np.nan
    return out


def compute_ingest_metrics(
    stored_values: np.ndarray,
    panel: pd.DataFrame,
    policy: IngestPolicy,
    *,
    direction: int | None = None,
    direction_source: str | None = None,
) -> dict[str, Any]:
    """按 policy 在 eval 区间计算入库指标；coverage 为 eval 区间口径。

    ``direction`` / ``direction_source``（缺陷 KT，docs §70.191）：毛值十分组多头
    超额 ``long_group_annual_excess_return`` 需要「建仓方向」，而本函数的 eval 区间
    就是 ``train_start ~ val_end``（见 `IngestPolicy.eval_start/eval_end`）——用这个
    区间自己的 IC 挑方向等于**用被报告的窗口挑自己的方向**（与缺陷 KR/KS 同族）。
    默认行为**不变**（``direction=None`` ⇒ 窗口自身 IC 定号，来源标
    ``in_sample_ic``；IC 不可用时沿用历史的 -1 并标 ``ic_unavailable``），只把
    「这个方向是怎么定的」与定号用的 IC 一起返回，并允许调用方显式传入（有训练段
    的链路应当传，例如 ``sign(metrics_train["ic"])``，来源标 ``override``）。
    """
    panel_sorted = ensure_sorted(panel)
    eval_values, eval_panel = _slice_values_with_panel(
        stored_values,
        panel_sorted,
        start=policy.eval_start,
        end=policy.eval_end,
    )
    # ST 剔除（与评估引擎同一份掩码）：因子值在 ST 行置 NaN → 所有有限值掩码口径
    # 自动排除这些样本。submit 的 train/val/盲测三段与全窗指标都经本函数，故三段一致。
    eval_values = mask_st_values(eval_values, eval_panel)
    # label 名义持有期（label_20d → 20）：ICIR 按持有期重采样去重叠、超额年化
    # 按持有期缩放，避免长持有期因子指标虚高。label_1d 时 hold=1 退化为原行为。
    label_digits = "".join(ch for ch in str(policy.label_col) if ch.isdigit())
    holding_days = max(1, int(label_digits) if label_digits else 1)
    metrics = evaluate_on_panel(
        eval_values, eval_panel, label_col=policy.label_col, holding_days=holding_days
    )
    # winsorized 只为算 winsorized_ic 一个数（decay 诊断）：单遍直算，跳过
    # rank_ic/自相关/decile/mls_fmb 等重件（原整套 evaluate_on_panel 重跑）。
    winsorized_ic_value = winsorized_ic(
        eval_values, eval_panel, label_col=policy.label_col, holding_days=holding_days
    )
    raw_abs_ic = abs(float(metrics["ic"]))
    winsorized_abs_ic = abs(float(winsorized_ic_value))
    metrics["winsorized_ic"] = winsorized_ic_value
    metrics["winsorized_abs_ic_decay"] = (
        max(0.0, (raw_abs_ic - winsorized_abs_ic) / raw_abs_ic)
        if np.isfinite(raw_abs_ic) and raw_abs_ic > 0.0 and np.isfinite(winsorized_abs_ic)
        else float("nan")
    )
    factor_series = pd.Series(eval_values, index=eval_panel.index, dtype=np.float32)
    # ── 建仓方向的来源（缺陷 KT，docs §70.191）───────────────────────────────
    # 默认行为不变：用被评估窗口自己的 IC 定号（来源 in_sample_ic）。新增两件事：
    # ①调用方可显式传 direction（有训练段的链路应当传 train 符号，来源 override）；
    # ②方向本身、定号用的 IC、以及来源三件随读数返回，落库后能分辨「这个毛值十分组
    #   超额是不是事后选过方向的」——此前 861 条记录里这个方向一律不可识别。
    _eval_ic = float(metrics["ic"]) if np.isfinite(float(metrics["ic"])) else float("nan")
    if direction is None:
        if np.isfinite(_eval_ic):
            _dir = 1 if _eval_ic >= 0.0 else -1
            _dir_src = "in_sample_ic"
            _dir_ic: float | None = _eval_ic
        else:
            # IC 不可用时的历史行为是 -1（`nan >= 0.0` 为假）；**保持不变**，
            # 只把这种情况标出来——否则「方向 -1」会被读成「窗口 IC 为负」。
            _dir, _dir_src, _dir_ic = -1, "ic_unavailable", None
    else:
        _dir = 1 if int(direction) >= 0 else -1
        _dir_src = (direction_source or "override").strip() or "override"
        # 显式覆盖时「挑方向用的统计量」在调用方那一侧（例如 train 段 IC），本函数
        # 看不到 ⇒ 不拿窗口自己的 IC 冒充（纪律 89：同名量必须同源）。
        _dir_ic = None
    metrics["long_group_annual_excess_return"] = annualized_long_group_excess_return(
        factor_series,
        eval_panel[policy.label_col],
        direction=_dir,
        holding_days=holding_days,
    )
    metrics["long_group_annual_excess_direction"] = int(_dir)
    metrics["long_group_annual_excess_direction_source"] = _dir_src
    metrics["long_group_annual_excess_direction_ic"] = (
        float(_dir_ic) if _dir_ic is not None else float("nan")
    )
    skew, kurt = factor_skew_kurtosis(eval_values)
    metrics["skew"] = skew
    metrics["kurt"] = kurt
    metrics["eval_start"] = policy.eval_start
    metrics["eval_end"] = policy.eval_end
    # finite_ratio 描述**落库因子值**的覆盖率（不含 ST 剔除口径）；门槛用的
    # factor_coverage（evaluate_on_panel 产出）已是剔除 ST 后的口径。
    metrics["finite_ratio"] = metric_coverage(stored_values)
    return metrics


def prepare_stored_values(
    expr: str,
    panel: pd.DataFrame,
    zoo: FactorZoo,
    policy: IngestPolicy,
) -> tuple[np.ndarray, str, list[str], dict[str, Any]]:
    """物化 → 可选 clip → mask → 返回 (stored_values, expr, aux_tags, clip_extra)。"""
    mat = materialize_to_canonical(expr, panel, zoo)
    if policy.clip_pct is not None:
        stored_values, clip_extra = clip_values(
            mat.values, lower_pct=policy.clip_pct[0], upper_pct=policy.clip_pct[1]
        )
    else:
        stored_values = mat.values
        clip_extra = {"clip_lower_pct": None, "clip_upper_pct": None}
    stored_values = mask_values_before_start(stored_values, zoo, policy.mask_before_start)
    return stored_values, mat.expr, mat.aux_tags, clip_extra


def _slice_values_with_panel(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    start: str | None = None,
    end: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """按日期切片 panel，并取对应位置的因子值。"""
    panel = ensure_sorted(panel)
    sub = slice_panel(panel, start=start, end=end)
    if sub.empty:
        raise ValueError(f"panel 切片为空: start={start!r} end={end!r}")
    pos = panel.index.isin(sub.index)
    return values[pos], sub


def ingest_factor(
    zoo: FactorZoo,
    *,
    factor_id: str,
    name: str,
    expr: str,
    panel: pd.DataFrame | None = None,
    policy: IngestPolicy | None = None,
    stored_values: np.ndarray | None = None,
    metrics_override: dict[str, Any] | None = None,
    label_col: str = DEFAULT_INGEST_POLICY.label_col,
    clip_pct: tuple[float, float] | None = None,
    mask_before_start: str | None = None,
    eval_start: str | None = None,
    eval_end: str | None = None,
    max_cs_corr: float = DEFAULT_INGEST_POLICY.max_cs_corr,
    similar_top_k: int = DEFAULT_INGEST_POLICY.similar_top_k,
    similar_min_pairs: int = 10,
    overwrite: bool = False,
    dry_run: bool = False,
    update_similarity: bool = True,
    compute_similarity: bool = True,
) -> IngestResult:
    """单因子：物化 → [可选 clip] → mask → eval 指标 → 查重 → 入库。

    ``compute_similarity=False`` 跳过与因子库的相似度对比（仅允许配合
    ``dry_run=True`` 使用）：调用方可在统计门槛前置检查通过后再单独计算，
    避免 IC 不达标的候选白算最贵的相似度循环。

    两种调用形态：
    - 常规：传 ``panel``，内部物化并计算指标；
    - 会话域复用：传 canonical 长度的 ``stored_values`` + ``metrics_override``
      （panel 可为 None），跳过重复物化与指标计算。
    """
    if not compute_similarity and not dry_run:
        raise ValueError("compute_similarity=False 仅支持 dry_run=True")
    if stored_values is not None and panel is None and metrics_override is None:
        raise ValueError("stored_values 不带 panel 时必须提供 metrics_override")
    if policy is not None:
        pol = policy
    else:
        train = mask_before_start or eval_start or DEFAULT_INGEST_POLICY.train_start
        pol = IngestPolicy(
            train_start=train,
            val_end=eval_end or DEFAULT_INGEST_POLICY.val_end,
            label_col=label_col,
            max_cs_corr=max_cs_corr,
            similar_top_k=similar_top_k,
            clip_pct=clip_pct,
        )

    if stored_values is None:
        stored_values, mat_expr, aux_tags, clip_extra = prepare_stored_values(expr, panel, zoo, pol)
    else:
        stored_values = np.asarray(stored_values, dtype=np.float32)
        mat_expr = expr
        aux_tags = collect_aux_intervals_from_expr(expr)
        clip_extra = {"clip_lower_pct": None, "clip_upper_pct": None}
    if metrics_override is not None:
        metrics = dict(metrics_override)
    else:
        metrics = compute_ingest_metrics(stored_values, panel, pol)
    extra: dict[str, Any] = {
        **clip_extra,
        "aux_tags": aux_tags,
        "metrics": metrics,
    }

    sim: SimilarityMatrix | None = None
    sim_info: dict[str, Any] | None = None
    existing = zoo.catalog.get(factor_id)

    if existing is None:
        # `max_corr=None` ⇒ **没测到**（缺陷 OR，docs §70.282）：修前初值 0.0 + 无条件
        # `>=` 比较，让「库是空的 / 关掉了相似度计算」都以「完全不冗余」入库。
        max_corr: float | None = None
        neighbor_report: dict[str, Any] | None = None
        if compute_similarity and zoo.n_factors > 0:
            sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
            neighbor_report = sim.cross_sectional_neighbor_report(
                zoo, stored_values, top_k=pol.similar_top_k, min_pairs=similar_min_pairs,
                date_max=pol.val_end,
            )
            _v = neighbor_report.get("max_abs_corr")
            max_corr = float(_v) if _v is not None else None
        if max_corr is not None and max_corr >= pol.max_cs_corr:
            return IngestResult(
                factor_id=factor_id,
                col_idx=None,
                stored=False,
                skipped_reason=f"cs_corr={max_corr:.4f} >= {pol.max_cs_corr}",
                # `or` 回落会把空报告换成伪造的 0.0（纪律 377）⇒ 显式判 None。
                similarity=neighbor_report
                if neighbor_report is not None
                else similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR),
                extra=extra,
            )
        if dry_run:
            return IngestResult(
                factor_id=factor_id,
                col_idx=None,
                stored=False,
                skipped_reason="dry_run",
                metrics=metrics,
                similarity=neighbor_report
                if neighbor_report is not None
                else similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR),
                extra=extra,
            )
        col_idx = zoo.append_factor(
            factor_id=factor_id,
            name=name,
            expr=mat_expr,
            values=stored_values,
            status=FactorStatus.full,
            extra=extra,
        )
        if update_similarity:
            sim = sim or SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
            sim_info = sim.append_factor_correlations(
                zoo,
                factor_id=factor_id,
                col_idx=col_idx,
                values=stored_values,
                top_k=pol.similar_top_k,
            )
        return IngestResult(
            factor_id=factor_id,
            col_idx=col_idx,
            stored=True,
            skipped_reason=None,
            metrics=metrics,
            similarity=sim_info,
            extra=extra,
        )

    if not overwrite:
        return IngestResult(
            factor_id=factor_id,
            col_idx=existing.col_idx,
            stored=False,
            skipped_reason="already_exists",
            metrics=metrics,
            similarity=None,
            extra=extra,
        )

    if dry_run:
        return IngestResult(
            factor_id=factor_id,
            col_idx=existing.col_idx,
            stored=False,
            skipped_reason="dry_run",
            metrics=metrics,
            similarity=None,
            extra=extra,
        )

    col_idx = zoo.overwrite_factor(
        factor_id=factor_id,
        name=name,
        expr=mat_expr,
        values=stored_values,
        status=FactorStatus.full,
        extra=extra,
    )
    if update_similarity:
        sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
        sim_info = sim.append_factor_correlations(
            zoo,
            factor_id=factor_id,
            col_idx=col_idx,
            values=stored_values,
            top_k=pol.similar_top_k,
        )
    return IngestResult(
        factor_id=factor_id,
        col_idx=col_idx,
        stored=True,
        skipped_reason=None,
        metrics=metrics,
        similarity=sim_info,
        extra=extra,
    )


