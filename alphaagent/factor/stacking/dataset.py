"""Stacking 数据集构建：因子枚举 → 物化 → 截面预处理 → 前向收益标签。

行粒度：全部矩阵按 panel 行序（datetime, instrument）对齐，训练样本即
panel 行。标签 = T+1 收盘进、T+1+hold 收盘出的 N 日收益（与
``alphaagent/data/panel.py`` 的 N 日标签口径一致）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from numba import njit

from alphaagent.factor.zoo.catalog import FactorCatalog
from core.factor_categories import candidate_dir, production_dir

# `MIN_ABS_Z` 是「这条读数与 0 可不可区分」的判据线，全仓一份。decay_table 的分母
# 检验用的是同一个问题（见 `_decay_usability`），所以直接引用它而不是再写一个 2.0
# （纪律 309：同一语义写两份，改一份等于没改）。resolution.py 不 import 本模块，
# 这条依赖是单向的。
from .resolution import MIN_ABS_Z


@dataclass(frozen=True)
class FactorEntry:
    """一个入库因子的最小描述（跨库去重后）。"""

    factor_id: str
    name: str
    expr: str
    library: str  # 如 production_technical / candidate_fundamental
    created_at: str | None = None  # 入库时间
    eval_end: str | None = None  # 挖掘循环实际评估右端（时间隔离的真实边界）
    facets: tuple[str, ...] = ()  # 数据面标签（registry facets / catalog extra / 表达式识别）
    label_col: str | None = None  # 入库时验证用标签列（面组 horizon 派生依据）


def _registry_eval_end(item: dict) -> str | None:
    """从 registry 条目取挖掘循环实际评估右端（metrics.eval_end /
    ingest_config.ingest_end），即时间隔离的真实边界——入库时间晚于它，
    但评估反馈只消费到 eval_end。"""
    for path in (("metrics", "eval_end"), ("ingest_config", "ingest_end")):
        node: dict = item
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if node:
            return str(node)
    return None


def _to_utc_naive(ts) -> pd.Timestamp | None:
    """created_at 可能是 tz-aware 或 date；统一转成 tz-naive Timestamp。"""
    try:
        ts = pd.Timestamp(ts)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _coerce_naive(ts) -> pd.Timestamp:
    """强制 tz-naive Timestamp（panel datetime 层为 naive，比较前必须归一）。"""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


def _expr_facets(expr: str) -> tuple[str, ...]:
    """表达式 → 数据面集合（延迟导入 expressions，避免给 stacking 加载链路增重）。"""
    from alphaagent.factor.mining.memory.expressions import expr_facets

    return tuple(sorted(expr_facets(expr)))


@dataclass
class StackingDataset:
    panel: pd.DataFrame
    feature_matrix: np.ndarray  # [n_rows, K] float32，已截面 rank+zscore+中性化
    feature_names: list[str]
    entries: list[FactorEntry]  # 与 feature_names 一一对应（冗余剔除后）
    label: np.ndarray  # [n_rows] 前向收益
    mining_end: pd.Timestamp  # 时间隔离边界：仅此日期之后的行可进入训练/OOS
    label_days: int
    sample_step_days: int = 0  # 调仓节拍对齐采样：每 N 交易日取一个截面日做训练样本（0=日频全量）
    sampled_day_mask: np.ndarray | None = None  # 全量行长的 bool 采样掩膜（sample_step_days>1 时为每 step 日一截面；None=全量日频）
    dropped: list[dict] = field(default_factory=list)  # 被剔除因子及原因
    # 训练目标（由 label 经逐日截面变换得到，仅喂给 model.fit）；label 永远是原始真实前向收益，
    # 供 OOS Spearman IC / 十档收益 / 回测使用。None 表示旧口径直接使用 label。
    train_target: np.ndarray | None = None
    target_transform: str = "raw"


def collect_factor_entries(
    modes: Sequence[str] = ("technical", "fundamental"),
    *,
    include_candidate: bool = True,
    include_production: bool = True,
    include_dropped: bool = False,
    include_ml_increment: bool = False,
) -> list[FactorEntry]:
    """枚举因子库（candidate/production × modes）的全部因子。

    2026-09-03 统一大库：两 mode 指向同一物理目录（candidate_main/production_main），
    此处按解析后路径去重，避免重复枚举；modes 参数保留兼容旧调用方。
    双数据源合并：catalog（meta/factors.parquet）+ candidate registry
    （mining_candidate_registry.json，挖掘中尚未写 catalog 的候选也在内）。
    同一表达式只保留首个（production 优先于 candidate，modes 顺序优先）。

    soft-drop（2026-09-09）：条目带 ``dropped_from_ml`` 标记时默认跳过——该因子
    经样本外衰减审计后不再进入组合训练（数据与历史保留，仅训练集合剔除）；
    ``include_dropped=True`` 可恢复收录。
    """
    entries: list[FactorEntry] = []
    seen_exprs: set[str] = set()

    def _dropped(payload: dict) -> bool:
        return (not include_dropped) and bool(payload.get("dropped_from_ml"))

    def _add(entry: FactorEntry) -> None:
        expr = entry.expr.strip()
        if not expr or expr in seen_exprs:
            return
        seen_exprs.add(expr)
        entries.append(entry)

    seen_roots: set[Path] = set()
    for mode in modes:
        libs: list[tuple[str, Path]] = []
        if include_production:
            libs.append((f"production_{mode}", production_dir(mode)))
        if include_candidate:
            libs.append((f"candidate_{mode}", candidate_dir(mode)))
        for lib_name, root in libs:
            if root in seen_roots:
                continue
            seen_roots.add(root)
            catalog = FactorCatalog(root / "meta" / "factors.parquet")
            for fid in catalog.list_factor_ids():
                meta = catalog.get(fid)
                if meta is None:
                    continue
                created = getattr(meta, "created_at", None)
                extra = getattr(meta, "extra", None) or {}
                if _dropped(extra):
                    continue
                facets = tuple(str(f) for f in (extra.get("facets") or ()))
                if not facets:
                    facets = _expr_facets(meta.expr)
                _add(FactorEntry(
                    factor_id=meta.factor_id, name=meta.name, expr=meta.expr.strip(),
                    library=lib_name,
                    created_at=str(created) if created is not None else None,
                    facets=facets,
                    label_col=(str(extra["label_col"]) if extra.get("label_col") else None),
                ))
            if include_candidate and lib_name.startswith("candidate_"):
                registry_path = root / "mining_candidate_registry.json"
                if registry_path.exists():
                    import json

                    try:
                        registry = json.loads(registry_path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        continue
                    items = registry.values() if isinstance(registry, dict) else registry
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        if _dropped(item):
                            continue
                        name = str(item.get("name") or "")
                        expr = str(item.get("expr") or "")
                        if not name or not expr:
                            continue
                        metrics = item.get("metrics") or {}
                        ingest_cfg = item.get("ingest_config") or {}
                        label_col = metrics.get("label_col") or ingest_cfg.get("label_col")
                        _add(FactorEntry(
                            factor_id=name, name=name, expr=expr.strip(), library=lib_name,
                            created_at=str(item.get("ingested_at")) if item.get("ingested_at") else None,
                            eval_end=_registry_eval_end(item),
                            facets=tuple(str(f) for f in (item.get("facets") or ())),
                            label_col=(str(label_col) if label_col else None),
                        ))
    # ML 增量库（2026-10-20）：`factorzoo/ml_increment_main/`，由 ML permutation
    # importance 筛选入库（`scripts/ml_driven_screen.py` → `promote_ml_increment.py`）。
    # 这些因子的入库标准是"对 lgbm OOS IC 的边际贡献"，**不走** stage_one/盲测交付链
    # ——它们就是喂 ML 的料。与 candidate 库重复的表达式会被上面的 seen_exprs 去重。
    if include_ml_increment:
        inc_registry = production_dir("technical").parent / "ml_increment_main" / "mining_ml_increment_registry.json"
        if inc_registry.is_file():
            import json as _json

            try:
                inc_reg = _json.loads(inc_registry.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                inc_reg = {}
            items = inc_reg.values() if isinstance(inc_reg, dict) else inc_reg
            for item in items:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "")
                expr = str(item.get("expr") or "")
                if not name or not expr:
                    continue
                metrics = item.get("metrics") or {}
                label_col = metrics.get("label_col")
                _add(FactorEntry(
                    factor_id=name, name=name, expr=expr.strip(),
                    library="ml_increment",
                    created_at=str(item.get("ingested_at")) if item.get("ingested_at") else None,
                    facets=tuple(str(f) for f in (item.get("facets") or ())),
                    label_col=(str(label_col) if label_col else None),
                ))
    return entries


def materialize_entries(
    panel: pd.DataFrame,
    entries: Sequence[FactorEntry],
    *,
    cache=None,
    min_finite_ratio: float = 0.05,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[tuple[FactorEntry, np.ndarray]], list[dict]]:
    """逐因子 DSL 求值并对齐 panel 行序；覆盖率过低的因子剔除。"""
    from alphaagent.factor.ingest import materialize_factor

    n = len(panel)
    kept: list[tuple[FactorEntry, np.ndarray]] = []
    dropped: list[dict] = []
    for i, entry in enumerate(entries, 1):
        if progress:
            progress(f"[{i}/{len(entries)}] materialize {entry.name} ({entry.library})")
        try:
            result = materialize_factor(entry.expr, panel, cache=cache)
            values = np.asarray(result.values, dtype=np.float32)
        except Exception as exc:  # 单因子失败不拖垮整个数据集
            dropped.append({"name": entry.name, "library": entry.library, "reason": f"eval_error: {exc}"})
            continue
        ratio = float(np.isfinite(values).mean()) if n else 0.0
        if ratio < min_finite_ratio:
            dropped.append({"name": entry.name, "library": entry.library, "reason": f"coverage={ratio:.3f}"})
            continue

        # 离散度与分箱塌缩防御（2026-09-15，decile_collapse_spec §6.4）：
        # 截面抽样检查唯一有效值数，常数簇占比过大（唯一值过少）的二值化伪信号剔除
        finite_vals = values[np.isfinite(values)]
        if len(finite_vals) >= 200:
            sample = finite_vals[::max(1, len(finite_vals) // 2000)]
            if len(sample) >= 50 and len(np.unique(sample)) < 20:
                dropped.append({
                    "name": entry.name,
                    "library": entry.library,
                    "reason": f"low_discreteness: unique~{len(np.unique(sample))}<20 (常数簇过密分箱塌缩)",
                })
                continue

        kept.append((entry, values))
    return kept, dropped


def transform_factor_values(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    size_neutral: bool = True,
) -> np.ndarray:
    """原始因子值 → 逐日截面 rank → zscore。

    先做市值中性化（逐日对 log(float_cap) 回归取残差，panel 缺 float_cap 时
    跳过），再做行业内 rank pct（panel 缺 industry_sw_l1 时退化为全市场 rank），
    最后逐日 zscore。输出 float32、NaN 保持 NaN。

    快路径：面板按日连续时走 njit 内核（rank pct + Kahan mean + Welford std，
    与 pandas 版逐位一致）；否则回退 pandas 实现。
    """
    if size_neutral and "float_cap" in panel.columns:
        from alphaagent.factor.metrics import cross_sectional_size_neutralize_values

        values = cross_sectional_size_neutralize_values(values, panel)

    v64 = np.asarray(values, dtype=np.float64)
    dts = panel.index.get_level_values("datetime")
    # 行业组编码（-1 = 无行业/NaN，与 groupby dropna=True 一致）
    if "industry_sw_l1" in panel.columns:
        ind_raw = pd.Series(panel["industry_sw_l1"].to_numpy()).to_numpy()
        ind_code, _ = pd.factorize(ind_raw, sort=False)
        ind_code = ind_code.astype(np.int64)
        n_inds = int(ind_code.max()) + 1 if len(ind_code) and ind_code.max() >= 0 else 1
    else:
        ind_code = np.zeros(len(v64), dtype=np.int64)
        n_inds = 1

    # 快路径：面板按日连续（bounds 单调）
    try:
        day_codes, b_start, b_end = _day_codes_and_bounds(dts)
    except Exception:
        day_codes, b_start, b_end = None, None, None
    # 快路径前提：面板按日连续排序（day_codes 非递减）且 bounds 单调，才可用行切片
    if (
        b_start is not None
        and len(b_start)
        and np.all(np.diff(b_start) >= 0)
        and np.all(np.diff(b_end) >= 0)
        and np.all(np.diff(day_codes) >= 0)
    ):
        ok = np.isfinite(v64)
        out = np.empty(len(v64), dtype=np.float64)
        _transform_rank_z_nb(
            v64, ok, ind_code, n_inds,
            b_start.astype(np.int64), b_end.astype(np.int64), out,
        )
        out32 = out.astype(np.float32)
        out32[~np.isfinite(out32)] = np.nan
        return out32

    # 回退：原 pandas 实现
    df = pd.DataFrame({"v": v64, "datetime": dts})
    if "industry_sw_l1" in panel.columns:
        df["ind"] = pd.Series(panel["industry_sw_l1"].to_numpy(), index=panel.index).to_numpy()
        rank_keys = ["datetime", "ind"]
    else:
        rank_keys = ["datetime"]
    ranked = df.groupby(rank_keys, sort=False, dropna=True)["v"].rank(pct=True)
    df["r"] = ranked
    g = df.groupby("datetime", sort=False)["r"]
    mean = g.transform("mean")
    std = g.transform("std")
    z = (df["r"] - mean) / std.where(std > 1e-12)
    out = z.to_numpy(dtype=np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def forward_return_label(panel: pd.DataFrame, hold_days: int) -> np.ndarray:
    """N 日前向收益：T+1 收盘进场、T+1+N 收盘出场（无前视，尾部为 NaN）。"""
    close = pd.Series(
        panel["adj_close"].to_numpy(dtype=np.float64), index=panel.index
    )
    entry = close.groupby(level="instrument", sort=False).shift(-1)
    exit_ = close.groupby(level="instrument", sort=False).shift(-(hold_days + 1))
    label = (exit_ / entry - 1.0).to_numpy(dtype=np.float32)
    return label


TARGET_TRANSFORMS = (
    "raw",
    "cs_excess_winsor",
    "ind_excess_winsor",
    "cs_rank",
    "cs_rank_gauss",
)
"""训练目标变换白名单（2026-12-18）。raw=旧口径原始裸收益；其余均为逐日截面独立变换，
只改变喂给 model.fit 的目标，不改变 StackingDataset.label（评估仍用原始真实收益）。"""


def _transform_day_codes(panel: pd.DataFrame, n_rows: int) -> np.ndarray:
    """把 panel 的 datetime 编成逐日整数码（与 panel 行序一一对应）。"""
    if "datetime" in panel.columns:
        raw_dates = panel["datetime"]
    else:
        try:
            raw_dates = panel.index.get_level_values("datetime")
        except KeyError as exc:
            raise ValueError("panel 缺少 datetime（列或索引层）") from exc
    if len(raw_dates) != n_rows:
        raise ValueError(f"panel 行数({len(raw_dates)})与 raw_label 长度({n_rows})不一致")
    dates = pd.to_datetime(pd.Series(np.asarray(raw_dates)))
    codes, _ = pd.factorize(dates, sort=False)
    return np.asarray(codes, dtype=np.int64)


def _winsor_zscore_days(
    values: np.ndarray, valid: np.ndarray, codes: np.ndarray, q_lo: float, q_hi: float
) -> np.ndarray:
    """逐日：对有效值做 [q_lo, q_hi] 缩尾，再减当日均值除当日标准差（std<=1e-12 置 NaN）。"""
    vals = pd.Series(np.where(valid, values, np.nan))
    day = pd.Series(codes)
    grouped = vals.groupby(day, sort=False)
    lo = day.map(grouped.quantile(q_lo)).to_numpy(dtype=np.float64)
    hi = day.map(grouped.quantile(q_hi)).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        clipped = np.clip(vals.to_numpy(dtype=np.float64), lo, hi)
    clipped = np.where(valid, clipped, np.nan)
    cs = pd.Series(clipped)
    g = cs.groupby(day, sort=False)
    mean = day.map(g.mean()).to_numpy(dtype=np.float64)
    std = day.map(g.std(ddof=0)).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (clipped - mean) / std
    return np.where(valid & np.isfinite(std) & (std > 1e-12), z, np.nan)


def _industry_residuals(
    arr: np.ndarray, valid: np.ndarray, codes: np.ndarray, panel: pd.DataFrame
) -> np.ndarray:
    """逐日行业内去均值；行业缺失或组内有效数 < 5 时回退全市场当日均值。"""
    vals = pd.Series(np.where(valid, arr, np.nan))
    day = pd.Series(codes)
    day_mean = vals.groupby(day, sort=False).transform("mean").to_numpy(dtype=np.float64)
    if "industry_sw_l1" not in panel.columns:
        base = day_mean
    else:
        raw_ind = panel["industry_sw_l1"].reset_index(drop=True)
        missing = raw_ind.isna().to_numpy() | (
            raw_ind.astype(str).str.strip().to_numpy() == ""
        )
        ind = raw_ind.astype(object).where(~missing, "__MISSING__").astype(str)
        grouped = vals.groupby([day, ind], sort=False)
        cnt = grouped.transform("count").to_numpy(dtype=np.float64)
        grp_mean = grouped.transform("mean").to_numpy(dtype=np.float64)
        use_grp = valid & (~missing) & (cnt >= 5)
        base = np.where(use_grp, grp_mean, day_mean)
    return np.where(valid, arr - base, np.nan)


def transform_train_target(
    raw_label: np.ndarray,
    panel: pd.DataFrame,
    mode: str = "raw",
    winsor_q: tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """按 ``mode`` 逐日截面变换训练目标；只用于 model.fit，不改变评估标签。

    非 raw 模式下所有统计量严格按 datetime 分组独立计算（不跨日、不看未来），
    raw_label 中的非有限值输出保持 NaN。
    """
    if mode not in TARGET_TRANSFORMS:
        raise ValueError(f"unknown target_transform: {mode}（可选 {TARGET_TRANSFORMS}）")
    if mode == "raw":
        return np.asarray(raw_label, dtype=np.float32)
    arr = np.asarray(raw_label, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("raw_label 必须是一维数组")
    codes = _transform_day_codes(panel, len(arr))
    valid = np.isfinite(arr) & (codes >= 0)
    if mode in ("cs_excess_winsor", "ind_excess_winsor"):
        q_lo, q_hi = float(winsor_q[0]), float(winsor_q[1])
        if not (0.0 <= q_lo < q_hi <= 1.0):
            raise ValueError(f"winsor_q 必须满足 0 <= lower < upper <= 1，收到 {winsor_q}")
    if mode == "cs_excess_winsor":
        out = _winsor_zscore_days(arr, valid, codes, q_lo, q_hi)
    elif mode == "ind_excess_winsor":
        resid = _industry_residuals(arr, valid, codes, panel)
        out = _winsor_zscore_days(resid, valid, codes, q_lo, q_hi)
    else:
        vals = pd.Series(np.where(valid, arr, np.nan))
        grouped = vals.groupby(pd.Series(codes), sort=False)
        if mode == "cs_rank":
            pct = grouped.rank(method="average", pct=True).to_numpy(dtype=np.float64)
            out = np.where(valid, pct - 0.5, np.nan)
        else:  # cs_rank_gauss
            from scipy.stats import norm

            rank = grouped.rank(method="average").to_numpy(dtype=np.float64)
            n = grouped.transform("count").to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                u = (rank - 0.5) / n
            u = np.clip(u, 1e-4, 1.0 - 1e-4)
            out = np.where(valid & (n >= 2), norm.ppf(u), np.nan)
    out = np.asarray(out, dtype=np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def _sampled_day_mask(panel: pd.DataFrame, step: int) -> np.ndarray:
    """调仓节拍对齐采样掩码：每 step 个交易日取一个截面日的全部行。

    step <= 1 时全 True（日频全量，旧行为）。采样日 == 全量日频 ``[::step]``
    （day 0, step, 2*step, ...），同一截面日全部股票同时进样本。面板按
    (datetime, instrument) 行序；返回值与 panel 行等长。
    """
    step = int(step)
    if step <= 1:
        return np.ones(len(panel), dtype=bool)
    dts = panel.index.get_level_values("datetime")
    day_codes, _ = pd.factorize(dts, sort=True)
    return (day_codes % step) == 0


def _ffill_along_time(values: np.ndarray, panel: pd.DataFrame) -> np.ndarray:
    """按股票沿时间前向填充（面板行序 = datetime, instrument）。

    慢频因子（基本面 60 交易日才更新一次 + 发布期 NaN 缺口）在相邻截面日
    保持同一值、缺口日取'截面日前最近值'的语义由本函数实现；前导缺失不回填
    （无前视）。支持 1D 或 2D（列数=因子数）输入，输出 float32、与输入同序。
    """
    # ffill 只搬运既有值、不做浮点运算：保留 float32 可直接把该步峰值内存减半
    # （8M×76 矩阵：4.8GB → 2.4GB）；非 float32 输入仍走 float64 保精度。
    in_arr = np.asarray(values)
    work_dtype = np.float32 if in_arr.dtype == np.float32 else np.float64
    arr = np.asarray(in_arr, dtype=work_dtype)
    inst = panel.index.get_level_values("instrument")
    if arr.ndim == 1:
        ff = pd.Series(arr).groupby(inst, sort=False).ffill().to_numpy(dtype=np.float32)
    else:
        df = pd.DataFrame(arr, index=panel.index)
        ff = df.groupby(level="instrument", sort=False).ffill().to_numpy(dtype=np.float32)
    return ff


def _welford_std(values: np.ndarray, ddof: int = 1) -> float:
    """逐元素 Welford 在线方差根——复刻 pandas groupby.std 内部算法。

    实测与 ``groupby("d")[...].std()`` 逐位一致（pandas 用 C 层 Welford 更新，
    numpy 的两遍 std 在 1e-12 量级有尾差；此实现按同一更新顺序求和）。
    """
    n = 0
    mean = 0.0
    m2 = 0.0
    for v in values:
        n += 1
        delta = v - mean
        mean += delta / n
        m2 += delta * (v - mean)
    if n <= ddof:
        return float("nan")
    return float(np.sqrt(m2 / (n - ddof)))


@njit(cache=True)
def _rank_avg_nb(x: np.ndarray) -> np.ndarray:
    """平均秩（method='average'）——与 pandas rank / scipy rankdata 逐位一致。

    x 不含 NaN；tie 组内顺序不影响平均秩（argsort 不要求稳定）。
    """
    n = x.size
    order = np.argsort(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


@njit(cache=True)
def _welford_std_nb(vals: np.ndarray) -> float:
    """Welford 在线 std——与 ``_welford_std`` 完全同更新顺序（逐位一致）。"""
    n = 0
    mean = 0.0
    m2 = 0.0
    for i in range(vals.size):
        v = vals[i]
        n += 1
        delta = v - mean
        mean += delta / n
        m2 += delta * (v - mean)
    if n <= 1:
        return float("nan")
    return float(np.sqrt(m2 / (n - 1)))


# ------------------------------------------------------------ 截面宽度口径（缺陷 NU）
#: 逐日截面相关的**最小可测宽度**：``n = 2`` 时 Spearman 秩相关恒为 ±1（两个点只有
#: 一个相对顺序、符号由那一对决定），是母体的确定性函数而不是测量值；``n < 2`` 时
#: ``std(ddof=1)`` 为 NaN。低于此宽度的那一天**不开 IC**（§70.260）。
MIN_CROSS_SECTION = 3

#: 逐日截面相关的**可读宽度**：低于此值的日 IC 噪声远大于信号（零假设下 ``n = 3``
#: 有 1/3 概率取到 ``|IC| = 1.0``）。这些天**不丢**，但必须随读数报出来
#: （``ic_significance`` 的 ``n_below_readable`` / ``readable_ratio``）。
READABLE_CROSS_SECTION = 10

#: 衰减读数（``decay_table``）的最小可读天数：默认 mining 窗 12 个月 ≈ 244 个交易日，
#: 这个线是它的 8%。低于它的窗里「日均 IC」只是十几天（甚至个位数）的均值，而保留比
#: ``ic_oos / ic_mining`` 的两端都落在自身标准误的量级上——一个 3 天的均值去当一个
#: 244 天窗口的分母，读出来的「衰减 10 倍」没有任何含义（§70.261 / 缺陷 NV）。
#: **只用来标记 ``decay_usable``，不删行、不改比值**——比值本身仍照原样给出。
MIN_DECAY_DAYS = 20


@njit(cache=True)
def _spearman_daily_nb(
    p: np.ndarray,
    y: np.ndarray,
    b_start: np.ndarray,
    b_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整段逐日 Spearman IC：rank + Welford std + Pearson（纯机器码）。

    与 ``daily_spearman_ic_pd`` 逐位一致（rank 同 average、协方差公式同
    ddof=1、inf 过滤同 replace+dropna）。返回 (ic_values, day_indices, widths)：
    ``widths[i]`` 是第 ``day_idx[i]`` 天**实际参与相关**的票数（有限 p 且有限 y）。

    截面宽度是读数的一部分（缺陷 NU，§70.260）：``n = 2`` 时 Spearman 恒为 ±1，
    这样的「IC」是母体的确定性函数、不是测量值，按 ``MIN_CROSS_SECTION`` 丢弃。
    """
    n_days = b_start.size
    ics = np.empty(n_days, dtype=np.float64)
    day_idx = np.empty(n_days, dtype=np.int64)
    widths = np.empty(n_days, dtype=np.int64)
    n_out = 0
    for di in range(n_days):
        st = b_start[di]
        en = b_end[di]
        # 有效交集计数 + 收集（等价 df.dropna 后的行集合）
        nk = 0
        for r in range(st, en):
            if np.isfinite(p[r]) and np.isfinite(y[r]):
                nk += 1
        if nk < MIN_CROSS_SECTION:
            # n<2 时 pandas 版 std(ddof=1)/cov 为 NaN/inf；n=2 时秩相关恒 ±1（零信息量）
            continue
        pv = np.empty(nk, dtype=np.float64)
        yv = np.empty(nk, dtype=np.float64)
        k = 0
        for r in range(st, en):
            if np.isfinite(p[r]) and np.isfinite(y[r]):
                pv[k] = p[r]
                yv[k] = y[r]
                k += 1
        pr = _rank_avg_nb(pv)
        yr = _rank_avg_nb(yv)
        e_pr = np.mean(pr)
        e_yr = np.mean(yr)
        e_xy = np.mean(pr * yr)
        sd_pr = _welford_std_nb(pr)
        sd_yr = _welford_std_nb(yr)
        # guard：退化分母防御（与 pandas 版 replace(inf/nan)+dropna 语义一致）。
        # 常数截面（该日有效样本 rank 全同 → std=0）或非有限均值（浮点尾差）时，
        # cov/(sd_pr·sd_yr) 会 0/0、x/0 或产生 inf——njit 下即除零崩溃；此处该日
        # IC 直接按缺失跳过，绝不把 NaN/inf/0 分母送进相除。
        denom = sd_pr * sd_yr
        if not (np.isfinite(denom) and np.isfinite(e_pr) and np.isfinite(e_yr)
                and np.isfinite(e_xy)) or abs(denom) <= 1e-12:
            continue
        # 样本协方差 = (E[xy] - Ex·Ey) · n/(n-1)，与 std 的 ddof=1 一致
        cov = (e_xy - e_pr * e_yr) * nk / (nk - 1)
        ic = cov / denom
        if np.isfinite(ic):
            ics[n_out] = ic
            day_idx[n_out] = di
            widths[n_out] = nk
            n_out += 1
    return ics[:n_out], day_idx[:n_out], widths[:n_out]


@njit(cache=True)
def _rank_pct_nb(
    x: np.ndarray,
    ok: np.ndarray,
    n_groups: int,
    group_id: np.ndarray,
) -> np.ndarray:
    """组内平均秩百分比——复刻 ``groupby(keys).rank(pct=True)``。

    同组内：average rank / 组内有效数（NaN 不参与、保持 NaN）。
    与 pandas 逐位一致：tie 用平均秩、pct 分母为组内有效计数。
    """
    n = x.size
    ranks = np.full(n, np.nan, dtype=np.float64)
    for g in range(n_groups):
        cnt = 0
        for i in range(n):
            if ok[i] and group_id[i] == g:
                cnt += 1
        if cnt == 0:
            continue
        vals = np.empty(cnt, dtype=np.float64)
        pos = np.empty(cnt, dtype=np.int64)
        k = 0
        for i in range(n):
            if ok[i] and group_id[i] == g:
                vals[k] = x[i]
                pos[k] = i
                k += 1
        order = np.argsort(vals)
        r = np.empty(cnt, dtype=np.float64)
        ii = 0
        while ii < cnt:
            jj = ii
            while jj + 1 < cnt and vals[order[jj + 1]] == vals[order[ii]]:
                jj += 1
            avg = 0.5 * (ii + jj) + 1.0
            for kk in range(ii, jj + 1):
                r[order[kk]] = avg
            ii = jj + 1
        denom = float(cnt)
        for kk in range(cnt):
            ranks[pos[kk]] = r[kk] / denom
    return ranks


@njit(cache=True)
def _kahan_mean_nb(vals: np.ndarray) -> float:
    """Kahan 补偿求和均值——复刻 pandas 2.x C 层 groupby.mean 内部算法。

    实测：pandas groupby.mean 用 Kahan 补偿求和（与朴素顺序求和/fsum 均不同，
    仅 Kahan 逐位一致）；transform('mean') 走同一 C 路径。
    """
    s = 0.0
    c = 0.0
    for i in range(vals.size):
        y = vals[i] - c
        t = s + y
        c = (t - s) - y
        s = t
    return s / vals.size


@njit(cache=True)
def _transform_rank_z_nb(
    v: np.ndarray,
    ok: np.ndarray,
    ind_code: np.ndarray,
    n_inds: int,
    b_start: np.ndarray,
    b_end: np.ndarray,
    out: np.ndarray,
) -> np.ndarray:
    """逐日 行业内 rank pct → Kahan mean + Welford std → zscore（纯机器码）。

    与 ``transform_factor_values`` 的 pandas 实现逐位一致：
    rank(pct=True) 同 average+有效数分母、mean 同 Kahan、std 同 Welford、
    ``std > 1e-12`` 保护逐日生效。``ind_code`` 需 0..n_inds-1（-1 视为无效组，
    与 pandas dropna=True 剔除 key=NaN 行一致）。
    """
    n_days = b_start.size
    for di in range(n_days):
        st = b_start[di]
        en = b_end[di]
        r = _rank_pct_nb(v[st:en], ok[st:en], n_inds, ind_code[st:en])
        good = np.isfinite(r)
        nk = 0
        for i in range(r.size):
            if good[i]:
                nk += 1
        if nk == 0:
            for i in range(st, en):
                out[i] = np.nan
            continue
        rv = np.empty(nk, dtype=np.float64)
        k = 0
        for i in range(r.size):
            if good[i]:
                rv[k] = r[i]
                k += 1
        mean_v = _kahan_mean_nb(rv)
        std_v = _welford_std_nb(rv)
        if std_v > 1e-12:
            for i in range(r.size):
                out[st + i] = (r[i] - mean_v) / std_v if good[i] else np.nan
        else:
            for i in range(st, en):
                out[i] = np.nan
    return out


def _day_codes_and_bounds(dates) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """日期数组 → (day_codes, bounds_start, bounds_end)。

    要求 dates 已按日连续排序（panel 行序）；bounds 为每天的 [st, en) 行号切片。
    """
    dts = pd.Series(dates).to_numpy()
    day_codes, _ = pd.factorize(pd.Index(dts), sort=True)
    n_days = int(day_codes.max()) + 1 if len(day_codes) else 0
    bounds = np.searchsorted(day_codes, np.arange(n_days), side="left")
    bounds_end = np.searchsorted(day_codes, np.arange(n_days), side="right")
    return day_codes, bounds, bounds_end


def _daily_ic_with_width_pd(
    pred: np.ndarray,
    label: np.ndarray,
    dates: pd.DatetimeIndex | pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """pandas 版逐日 IC + 当日实际参与票数（位级基准，缺陷 NU / §70.260）。"""
    df = pd.DataFrame(
        {
            "p": pred.astype(np.float64),
            "y": label.astype(np.float64),
            "d": pd.Series(dates).to_numpy() if not isinstance(dates, pd.Series) else dates.to_numpy(),
        }
    ).dropna()
    if df.empty:
        return pd.Series(dtype=np.float64), pd.Series(dtype="int64")
    df["pr"] = df.groupby("d")["p"].rank()
    df["yr"] = df.groupby("d")["y"].rank()
    d = df["d"]
    n = df.groupby("d")["pr"].count().astype(np.float64)
    e_pr = df.groupby("d")["pr"].mean()
    e_yr = df.groupby("d")["yr"].mean()
    e_xy = (df["pr"] * df["yr"]).groupby(d).mean()
    sd_pr = df.groupby("d")["pr"].std()
    sd_yr = df.groupby("d")["yr"].std()
    # 样本协方差 = (E[xy] - Ex·Ey) · n/(n-1)，与 std 的 ddof=1 一致
    cov = (e_xy - e_pr * e_yr) * n / (n - 1)
    ic = cov / (sd_pr * sd_yr)
    ic = ic.replace([np.inf, -np.inf], np.nan)
    # 宽度守卫（与 njit 版同口径）：n=2 的秩相关恒 ±1，不进母体
    ic = ic.where(n >= MIN_CROSS_SECTION).dropna()
    width = n.reindex(ic.index).astype("int64")
    return ic, width


def _daily_ic_with_width(
    pred: np.ndarray,
    label: np.ndarray,
    dates,
    *,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """(逐日 IC, 当日参与票数)——快路径优先、条件不满足时回退 pandas 版。

    两条路径的宽度口径相同：**有限 p 且有限 y 的行数**（``daily_spearman_ic_pd``
    另外要求日期非空）。宽度低于 ``MIN_CROSS_SECTION`` 的天两条路径都不出 IC。
    """
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    darr = pd.Series(dates).to_numpy() if not isinstance(dates, pd.Series) else dates.to_numpy()
    day_codes = None
    if bounds is not None:
        b_start, b_end = bounds
    else:
        day_codes, b_start, b_end = _day_codes_and_bounds(darr)
    if len(b_start) == 0:
        return pd.Series(dtype=np.float64), pd.Series(dtype="int64")
    # 校验边界单调性（面板按日连续才可切片；乱序面板 searchsorted 边界会失真）
    if not (np.all(np.diff(b_start) >= 0) and np.all(np.diff(b_end) >= 0)):
        return _daily_ic_with_width_pd(p, y, pd.Series(darr))
    if bounds is None and not np.all(np.diff(day_codes) >= 0):
        return _daily_ic_with_width_pd(p, y, pd.Series(darr))
    ic_vals, day_idx, widths = _spearman_daily_nb(
        p, y, b_start.astype(np.int64), b_end.astype(np.int64)
    )
    ic_days = darr[b_start[day_idx]] if len(day_idx) else np.empty(0, dtype=object)
    idx = pd.Index(ic_days)
    return (
        pd.Series(ic_vals, index=idx),
        pd.Series(widths, index=idx, dtype="int64"),
    )


def daily_spearman_ic_np(
    pred: np.ndarray,
    label: np.ndarray,
    dates,
    *,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.Series:
    """逐日截面 Spearman IC——njit 快速路径（结果与 pandas 版逐位一致）。

    ``bounds``：(bounds_start, bounds_end) 预计算的日行切片边界；None 时自算。
    面板行序要求按日连续（已被 materialize/build 保证；乱序时调用方应回退，
    见 compute_quality_scores 的 day_codes 守卫）；不满足时回退
    ``daily_spearman_ic_pd``。

    宽度低于 ``MIN_CROSS_SECTION``（=3）的天不出 IC；要读宽度用
    ``daily_spearman_ic_with_width``。
    """
    return _daily_ic_with_width(pred, label, dates, bounds=bounds)[0]


def daily_spearman_ic_with_width(
    pred: np.ndarray,
    label: np.ndarray,
    dates,
    *,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """逐日截面 IC **与当日截面宽度**（缺陷 NU，§70.260）。

    返回 ``(ic, width)``：index 同日，``width`` 是该日实际参与相关的票数。存在这条
    出口的理由是「宽度是读数的一部分」——只有 IC 序列时，``n = 3`` 的一天与
    ``n = 5000`` 的一天在 ``mean/std·√n`` 里权重完全相同。
    """
    return _daily_ic_with_width(pred, label, dates, bounds=bounds)


def daily_spearman_ic_pd(
    pred: np.ndarray,
    label: np.ndarray,
    dates: pd.DatetimeIndex | pd.Series,
) -> pd.Series:
    """逐日截面 Spearman IC（pandas 版，位级基准）。"""
    return _daily_ic_with_width_pd(pred, label, dates)[0]


def daily_spearman_ic(
    pred: np.ndarray,
    label: np.ndarray,
    dates: pd.DatetimeIndex | pd.Series,
) -> pd.Series:
    """逐日截面 Spearman IC（rank 化后逐日 Pearson，全向量化）。

    默认走 numpy 快路径（位级一致）；面板行序非按日连续时自动回退 pandas 版。
    """
    return daily_spearman_ic_np(pred, label, dates)


def _width_stats(ic: pd.Series, widths: pd.Series | None) -> dict:
    """逐日 IC 的截面宽度读数（缺陷 NU，§70.260）。只报不丢，`None` = 没测到。"""
    base = {
        "width_measured": False, "width_min": None, "width_median": None,
        "n_below_readable": None, "readable_ratio": None,
        "readable_cross_section": READABLE_CROSS_SECTION,
    }
    if widths is None:
        return base
    days = pd.Series(ic, dtype="float64").dropna().index
    w = pd.Series(widths, dtype="float64").reindex(days).dropna()
    if not len(w):
        return base
    n_below = int((w < READABLE_CROSS_SECTION).sum())
    return {
        "width_measured": True,
        "width_min": int(w.min()),
        "width_median": float(w.median()),
        "n_below_readable": n_below,
        "readable_ratio": float(1.0 - n_below / len(w)),
        "readable_cross_section": READABLE_CROSS_SECTION,
    }


def ic_significance(
    ic: pd.Series, *, horizon_days: int = 1, widths: pd.Series | None = None
) -> dict:
    """日频截面 IC 序列的显著性读数（§70.244 / 缺陷 NH，唯一实现）。

    **为什么不能只用 `mean/std/√n_days`**：`label_days` 日前向标签让相邻交易日的 IC
    共享同一段未来收益（h=5 时实测 lag1 自相关 **+0.827**、lag2 +0.590、lag3 +0.303），
    日频 IC 序列因此强正自相关；把每个交易日当一个独立观测（iid 标准误）等于把有效
    样本数算成 `n_days`，z 被系统性放大——同一批分数实测 **h=5：8.77 → 4.85**、
    **h=10：7.59 → 3.01**，而 h=1 只有 1.23 倍（自相关几乎全来自标签重叠）。

    口径：
    - ``z``：Bartlett / Newey-West 标准误（``lags = horizon_days - 1``，下界 1），
      **判读用这个**；
    - ``z_iid``：旧写法 `mean/std·√n_days`，只留作与 §70.239 及历史 run 对账；
    - ``n_eff_overlap``：``n_days / horizon_days``，是**重叠上界**、不是加权后的样本量，
      与 `overlap_sample_weights` 的 `n_eff_kish` 不同名不可混读（§70.240）。

    ``widths``（缺陷 NU，§70.260）：逐日截面宽度（index 同 ``ic``）。给进来就把宽度
    读数一起下发——**只报不丢**：``n_below_readable`` 是宽度 < ``READABLE_CROSS_SECTION``
    的天数，``readable_ratio`` 是可读天占比；``None`` 时这几个键为 ``None``（= 没测到，
    与「测过且为 0」区分）。**z 不受影响**：宽度低于 ``MIN_CROSS_SECTION`` 的天在
    ``daily_spearman_ic*`` 里已经不出 IC，这里再丢样本等于换母体。
    """
    x = pd.Series(ic, dtype="float64").dropna().to_numpy()
    n = int(x.size)
    empty = {
        "ic_mean": None, "ic_std": None, "ic_ir": None, "n_days": n,
        "n_eff_overlap": None, "z": None, "z_iid": None, "z_lags": None,
        "z_method": None, "autocorr_lag1": None, "variance_inflation": None,
        "width_measured": False, "width_min": None, "width_median": None,
        "n_below_readable": None, "readable_ratio": None,
        "readable_cross_section": READABLE_CROSS_SECTION,
    }
    if n < 2:
        return {**empty, **_width_stats(ic, widths)}
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    lags = max(1, int(horizon_days) - 1)
    if not np.isfinite(sd) or sd <= 1e-12:
        return {**empty, **_width_stats(ic, widths), "ic_mean": mean}
    dev = x - mean
    # ddof=1：与历史 `mean/std·√n` 的 z_iid 逐位对齐（对账要求），HAC 侧同比例缩放
    var_iid = float(dev @ dev) / (n - 1)
    var_hac = var_iid
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - lag / (lags + 1.0)
        var_hac += 2.0 * w * float(dev[lag:] @ dev[:-lag]) / (n - 1)
    var_hac = max(var_hac, 0.0)
    se_iid = float(np.sqrt(var_iid / n))
    se_hac = float(np.sqrt(var_hac / n))
    ac1 = None
    if n >= 3:
        ac1 = float(np.corrcoef(dev[1:], dev[:-1])[0, 1])
        ac1 = None if not np.isfinite(ac1) else ac1
    return {
        "ic_mean": mean,
        "ic_std": sd,
        "ic_ir": mean / sd,
        "n_days": n,
        "n_eff_overlap": n / max(1, int(horizon_days)),
        "z": (mean / se_hac) if se_hac > 0 else None,
        "z_iid": (mean / se_iid) if se_iid > 0 else None,
        "z_lags": lags,
        "z_method": f"hac_bartlett(lags={lags})",
        "autocorr_lag1": ac1,
        "variance_inflation": (se_hac / se_iid) ** 2 if se_iid > 0 else None,
        **_width_stats(ic, widths),
    }


def _entry_group(entry: FactorEntry) -> str:
    """因子主组（延迟导入，避免 dataset ↔ groups 循环依赖）。"""
    from .groups import derive_group

    facets = tuple(getattr(entry, "facets", ()) or ())
    if not facets:
        from alphaagent.factor.mining.memory.expressions import expr_facets

        facets = expr_facets(getattr(entry, "expr", ""))
    return derive_group(facets)


def _apply_st_mask(
    feature_matrix: np.ndarray, label: np.ndarray, panel: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """把 ST 行的特征与 label 置 NaN（训练样本与 OOS IC 都剔掉 ST）。

    与因子评估层同一份真源：``alphaagent.factor.metrics.st_mask.st_row_mask``
    → CNE curated ``stock_st``。掩码不可用（数据集缺失 / ``ALPHA_ST_MASK=0`` /
    非股票）时原样返回，fail-open，绝不中断训练。
    """
    try:
        from alphaagent.factor.metrics.st_mask import st_row_mask

        st_rows = st_row_mask(panel, asset_type="stock")
    except Exception:  # noqa: BLE001
        return feature_matrix, label
    if st_rows is None:
        return feature_matrix, label
    st_rows = np.asarray(st_rows, dtype=bool)
    if st_rows.shape[0] != len(panel) or not st_rows.any():
        return feature_matrix, label
    if feature_matrix.size:
        feature_matrix = feature_matrix.copy()
        feature_matrix[st_rows, :] = np.nan
    label = np.asarray(label, dtype=np.float64).copy()
    label[st_rows] = np.nan
    return feature_matrix, label


def build_dataset_from_values(
    panel: pd.DataFrame,
    factor_values: Sequence[tuple[FactorEntry, np.ndarray]],
    *,
    label_days: int,
    mining_end: pd.Timestamp,
    size_neutral: bool = True,
    max_corr: float = 0.6,
    sample_step_days: int = 0,
    ics_for_quality: dict[str, float] | None = None,
    target_transform: str = "raw",
) -> StackingDataset:
    """从已物化的因子值数组组装数据集（含冗余过滤；供脚本与测试共用）。

    ``ics_for_quality``：{因子名: |mining 窗口日均 IC|}。冗余过滤为贪心：
    质量分高者先保留，后续因子与任一已保留因子 |corr| > max_corr 则剔除。
    相关性只在**同组**（数据源组，``_entry_group``）内比较——跨组高相关因子
    双双保留：跨面低相关/异源信息正是组合分散化的来源，跨组互剔会让数量占优
    的价量因子系统性挤掉慢周期因子。

    ``sample_step_days``：调仓节拍对齐采样（每 N 交易日取一个截面日做样本）。
    启用后，因子值先按股票沿时间 ffill（慢频因子在相邻截面日保持同一值、
    缺口日取截面日前最近值），再按采样日切片——label 同样在全量前向收益上
    切片，保持无前视尾部 NaN 语义。0/1 = 日频全量（旧行为）。

    **冗余过滤只看 mining 窗口**：`max_corr` 的贪心剔除属于**特征选择**，
    只能用 `datetime <= mining_end` 的截面算相关性。原先直接把整份 panel
    传进 `_sampled_corr`（含 val / OOS / 盲测段），等于让"哪些因子进模型"
    这件事偷看了样本外——样本外高相关的两个因子会被剔掉一个，从而虚高
    样本内外的可比性。`mining_end` 之后的行一个都不参与相关计算。
    """
    if target_transform not in TARGET_TRANSFORMS:
        raise ValueError(f"unknown target_transform: {target_transform}（可选 {TARGET_TRANSFORMS}）")
    quality = ics_for_quality or {}

    # 特征选择的时间边界（一次性算好，循环里只做数组切片）：
    # 按日过滤后日块仍连续，`_sampled_corr` 的按日切片语义不变。
    train_mask = _mining_window_mask(panel, mining_end)
    mask_is_all = bool(train_mask.all())
    panel_train = panel if mask_is_all else panel[train_mask]

    def _minsub(arr: np.ndarray) -> np.ndarray:
        return arr if mask_is_all else arr[train_mask]

    # 质量分降序贪心保留；最终按原始传入顺序输出，保证结果可复现
    names_in_order = [e.name for e, _ in factor_values]
    order = sorted(
        range(len(factor_values)),
        key=lambda i: quality.get(factor_values[i][0].name, 0.0),
        reverse=True,
    )
    kept: list[tuple[FactorEntry, np.ndarray, np.ndarray]] = []  # (entry, raw, transformed)
    kept_by_group: dict[str, list[tuple[FactorEntry, np.ndarray, np.ndarray]]] = {}
    dropped: list[dict] = []
    for i in order:
        entry, raw = factor_values[i]
        transformed = transform_factor_values(raw, panel, size_neutral=size_neutral)
        group = _entry_group(entry)
        redundant_with: str | None = None
        for kept_entry, _, kept_arr in kept_by_group.get(group, []):
            corr = _sampled_corr(_minsub(transformed), _minsub(kept_arr), panel_train)
            if corr is not None and abs(corr) > max_corr:
                redundant_with = kept_entry.name
                break
        if redundant_with is not None:
            dropped.append({"name": entry.name, "library": entry.library,
                            "reason": f"redundant_with={redundant_with}"})
            continue
        kept.append((entry, raw, transformed))
        kept_by_group.setdefault(group, []).append(kept[-1])
    kept.sort(key=lambda t: names_in_order.index(t[0].name))

    feature_matrix = (
        np.column_stack([t for _, _, t in kept]).astype(np.float32) if kept else np.empty((len(panel), 0), dtype=np.float32)
    )
    label = forward_return_label(panel, label_days)
    sampled_day_mask: np.ndarray | None = None
    if sample_step_days > 1:
        # 调仓节拍对齐采样：保持全量行结构（feature/label/panel 均不切片，
        # 下游日频契约——OOS 评估、gate 回测、scores/pred 写出——不变），
        # 采样只通过 sampled_day_mask 过滤"哪些行可作训练样本"：
        # 每 step 个交易日取一个截面日的全部行，训练样本不再 5 日重叠；
        # 慢频因子先按股票 ffill（缺口取'截面日前最近值'），采样日的
        # 特征值即截面日前最近可得值。OOS/评估仍为全量日频，与日频
        # baseline 完全同口径可比。
        sampled_day_mask = _sampled_day_mask(panel, sample_step_days)
        feature_matrix = _ffill_along_time(feature_matrix, panel)
    # ST 剔除（2026-11-26）：与因子评估层同源（``st_mask.mask_values`` 在评估时把
    # ST 行的因子值置 NaN）。组合层此前**没有接这条链路**——挖掘端 IC 是干净的非 ST
    # 口径，但模型在含 ST 的样本上学 5 日收益，学到的排序能力基本是 ST 溢价
    # （实测 Top10 全 ST、剔除 ST 后样本外超额从 +14.7% 掉到 +3.8%）。
    # 这里对特征与 label 同时置 NaN：训练样本与 OOS IC 都回到非 ST 口径。
    # mask 必须放在 ffill 之后，否则被 ffill 填回。
    feature_matrix, label = _apply_st_mask(feature_matrix, label, panel)
    # 顺序红线：ST 掩码必须先作用到 label，再做目标变换——否则 ST 行的极端收益会污染
    # 非 ST 截面的均值/分位/秩。label 本身保持原始真实收益，只有 train_target 被变换。
    # raw 保持 train_target=None（消费侧回退 label 原 dtype），默认路径与历史逐位可比。
    train_target = (
        None if target_transform == "raw"
        else transform_train_target(label, panel, mode=target_transform)
    )
    return StackingDataset(
        panel=panel,
        feature_matrix=feature_matrix,
        feature_names=[e.name for e, _, _ in kept],
        entries=[e for e, _, _ in kept],
        label=label,
        mining_end=_coerce_naive(mining_end),
        label_days=label_days,
        sample_step_days=sample_step_days,
        sampled_day_mask=sampled_day_mask,
        dropped=dropped,
        train_target=train_target,
        target_transform=target_transform,
    )


def _day_row_slices(panel: pd.DataFrame) -> np.ndarray | None:
    """预计算每天的 [st, en) 行号边界（面板按 datetime 全局排序时可用）。

    返回 int64 数组 [day0_st, day0_en, day1_st, day1_en, ...]；若面板不是
    按 datetime 连续分块（有乱序或日期交错），返回 None 让调用方回退。
    """
    dts = panel.index.get_level_values("datetime")
    try:
        day_codes, _ = pd.factorize(dts, sort=True)
        n_days = day_codes.max() + 1 if len(day_codes) else 0
        if n_days == 0:
            return None
        # 面板行按 datetime 严格排序 ⇔ day_codes 单调不减
        if np.any(np.diff(day_codes) < 0):
            return None
        pos = np.searchsorted(day_codes, np.arange(n_days), side="left")
        nxt = np.searchsorted(day_codes, np.arange(n_days), side="right")
        bounds = np.empty(2 * n_days, dtype=np.int64)
        bounds[0::2] = pos
        bounds[1::2] = nxt
        return bounds
    except Exception:
        return None


def _day_pairs_from_bounds(
    a: np.ndarray, b: np.ndarray, bounds: np.ndarray, stride: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """按日抽样拼接两因子序列（行切片版；与 _sampled_corr 原掩码路径同取数规则）。"""
    pairs_a, pairs_b = [], []
    n_days = len(bounds) // 2
    for day in range(0, n_days, stride):
        st, en = int(bounds[2 * day]), int(bounds[2 * day + 1])
        xa, xb = a[st:en], b[st:en]
        ok = np.isfinite(xa) & np.isfinite(xb)
        if int(ok.sum()) < 5:
            continue
        pairs_a.append(xa[ok])
        pairs_b.append(xb[ok])
    return pairs_a, pairs_b


def _mining_window_mask(panel: pd.DataFrame, mining_end: pd.Timestamp) -> np.ndarray:
    """`datetime <= mining_end` 的行掩码（特征选择的时间边界）。

    冗余过滤是特征选择，不能用 mining 之后的截面——否则 val/OOS/盲测段
    的相关性会决定「哪些因子进模型」，即前视。按**日**过滤，留下的日块
    仍连续，`_sampled_corr` 的按日切片语义不变。
    """
    dts = panel.index.get_level_values("datetime")
    return np.asarray(dts <= _coerce_naive(mining_end), dtype=bool)


def _sampled_corr(a: np.ndarray, b: np.ndarray, panel: pd.DataFrame, stride: int = 5) -> float | None:
    """按日抽样的截面 Pearson 均值（两因子间；全 NaN 或样本不足返回 None）。"""
    dts = panel.index.get_level_values("datetime")
    pairs_a, pairs_b = [], []
    bounds = _day_row_slices(panel)
    if bounds is not None:
        pairs_a, pairs_b = _day_pairs_from_bounds(a, b, bounds, stride)
    else:
        unique_days = dts.unique()
        for day in unique_days[::stride]:
            mask = dts == day
            xa, xb = a[mask], b[mask]
            ok = np.isfinite(xa) & np.isfinite(xb)
            if ok.sum() < 5:
                continue
            pairs_a.append(xa[ok])
            pairs_b.append(xb[ok])
    if len(pairs_a) < 3:
        return None
    a_all = np.concatenate(pairs_a)
    b_all = np.concatenate(pairs_b)
    if a_all.std() < 1e-12 or b_all.std() < 1e-12:
        return None
    return float(np.corrcoef(a_all, b_all)[0, 1])


def compute_quality_scores(
    panel: pd.DataFrame,
    materialized: Sequence[tuple[FactorEntry, np.ndarray]],
    *,
    mining_end: pd.Timestamp,
    default_label_days: int,
    decay_months: int = 12,
) -> tuple[dict[str, float], dict[str, pd.Series]]:
    """mining 窗口质量分：每个因子按**自己 label_col 的 horizon** 计 IC。

    此前全部因子统一用 default_label_days 的前向收益算质量分，慢周期因子
    （如 label_20d 验证的基本面因子）在短标签下被噪声稀释、系统性低估，
    贪心冗余过滤时优先被剔。现在各因子对齐自己的入库 horizon 公平竞争；
    **训练标签不受影响**（build_stacking_dataset 仍统一 default_label_days）。
    label_col 缺失/无法解析的因子回退 default_label_days。
    """
    from .groups import parse_label_days

    mining_start = _coerce_naive(mining_end) - pd.DateOffset(months=decay_months)
    dts = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
    mask = (dts <= _coerce_naive(mining_end)) & (dts >= mining_start)
    labels: dict[int, np.ndarray] = {}
    # 窗口切片与日边界对所有因子相同——预计算一次（numpy 快路径复用）
    dts_masked = dts[mask]
    day_codes, bounds_start, bounds_end = _day_codes_and_bounds(dts_masked)
    # 面板须按日非递减连续才可用行切片边界；乱序时传 None 让 np 路径回退 pandas
    bounds: tuple[np.ndarray, np.ndarray] | None = (
        (bounds_start, bounds_end)
        if len(bounds_start) and np.all(np.diff(day_codes) >= 0)
        else None
    )
    quality: dict[str, float] = {}
    ics: dict[str, pd.Series] = {}
    for entry, raw in materialized:
        if mask.sum() < 20:
            quality[entry.name] = 0.0
            continue
        days = parse_label_days(entry.label_col) or default_label_days
        if days not in labels:
            labels[days] = forward_return_label(panel, days)
        lbl = labels[days]
        ic = daily_spearman_ic_np(
            raw[mask], lbl[mask], dts_masked, bounds=bounds
        )
        ics[entry.name] = ic
        quality[entry.name] = float(ic.abs().mean()) if len(ic) else 0.0
    return quality, ics


def build_stacking_dataset(
    panel: pd.DataFrame,
    entries: Sequence[FactorEntry],
    *,
    label_days: int,
    mining_end: pd.Timestamp,
    size_neutral: bool = True,
    max_corr: float = 0.6,
    sample_step_days: int = 0,
    cache=None,
    decay_months: int = 12,
    min_finite_ratio: float = 0.05,
    progress: Callable[[str], None] | None = None,
    target_transform: str = "raw",
) -> StackingDataset:
    """完整流水线：物化 → 冗余过滤（以 mining 窗口 IC 为质量分）→ 组装。

    质量分按各因子自己的 label horizon 计（见 compute_quality_scores）；
    训练标签统一 label_days（对齐目标调仓频率）。
    ``sample_step_days``：调仓节拍对齐采样（见 build_dataset_from_values），
    0 = 日频全量（默认，旧行为）。用 label_days 对齐时建议同步传
    sample_step_days=label_days，让训练样本粒度与调仓节拍一致（慢频因子
    不必在每个交易日重复、截面信息不稀释），同时压缩训练规模 label_days 倍。
    """
    if target_transform not in TARGET_TRANSFORMS:
        raise ValueError(f"unknown target_transform: {target_transform}（可选 {TARGET_TRANSFORMS}）")
    materialized, dropped_eval = materialize_entries(
        panel, entries, cache=cache, min_finite_ratio=min_finite_ratio, progress=progress
    )
    dropped: list[dict] = list(dropped_eval)

    quality, _ = compute_quality_scores(
        panel,
        materialized,
        mining_end=mining_end,
        default_label_days=label_days,
        decay_months=decay_months,
    )

    dataset = build_dataset_from_values(
        panel,
        materialized,
        label_days=label_days,
        mining_end=mining_end,
        size_neutral=size_neutral,
        max_corr=max_corr,
        sample_step_days=sample_step_days,
        ics_for_quality=quality,
        target_transform=target_transform,
    )
    dataset.dropped = dropped + dataset.dropped
    return dataset


def _decay_usability(
    ratio: float | None, sig_mining: dict, sig_oos: dict
) -> tuple[bool | None, str | None]:
    """保留比能不能读（三态，§70.261 / 缺陷 NV）。

    - ``None``：比值**没算出来**（某一窗没有 IC，或分母恰为零）——不是「衰减到零」；
    - ``False``：算出来了，但两端至少有一端撑不起这个比值（原因写在 ``note``）；
    - ``True``：可读。

    两种降级原因都**不改比值**：``decay_ratio`` 照原样给出，这里只回答「能不能读」。
    """
    if ratio is None:
        if sig_mining.get("ic_mean") is None:
            return None, "no_mining_ic"
        if sig_oos.get("ic_mean") is None:
            return None, "no_oos_ic"
        return None, "zero_mining_ic"
    reasons: list[str] = []
    for tag, sig in (("mining", sig_mining), ("oos", sig_oos)):
        n = int(sig.get("n_days") or 0)
        if n < MIN_DECAY_DAYS:
            reasons.append(f"thin_{tag}_days={n}")
    t_mining = sig_mining.get("z")
    if t_mining is None:
        reasons.append("mining_t=None")
    elif abs(float(t_mining)) < MIN_ABS_Z:
        # 分母与 0 不可区分 ⇒ 比值等于把分母的噪声放大 1/|ic_mining| 倍
        reasons.append(f"mining_t={float(t_mining):+.2f}")
    if reasons:
        return False, "、".join(reasons)
    return True, None


def decay_table(
    factor_values: Iterable[tuple[FactorEntry, np.ndarray]],
    panel: pd.DataFrame,
    label: np.ndarray,
    *,
    mining_end: pd.Timestamp,
    decay_months: int = 12,
    horizon_days: int = 1,
) -> list[dict]:
    """幸存者偏差量化：每因子 mining 窗口日均 IC vs OOS（mining_end 后）日均 IC。

    三列老读数（``ic_mining`` / ``ic_oos`` / ``decay_ratio``）与旧口径**逐位相同**：
    同一条 ``daily_spearman_ic_with_width`` 的第 0 个返回值、同一个 ``>= 20`` 行数门槛、
    同一个 ``abs(ic_mining) > 1e-12`` 分母守卫。新增的是「这个比值能不能读」（§70.261）：

    - ``n_mining_days`` / ``n_oos_days``：两个窗口**实际产出 IC 的天数**（宽度低于
      ``MIN_CROSS_SECTION`` 的天已被剔除，不计入）；
    - ``mining_t`` / ``oos_t``：``ic_significance`` 的 HAC z；``horizon_days`` 必须由
      调用方按该因子所用标签的节拍给（重叠标签不打通，均值噪声会被当成独立观测，
      §70.244）；
    - ``width_mining_median`` / ``width_oos_median``：截面宽度中位数（§70.260，只报不丢）；
    - ``decay_usable`` / ``decay_note``：三态。**降级只标记，不删行**。

    为什么这层不能省：语料 3435 行实测保留比中位 0.942、p95 1.584，但 ``|比值| > 10``
    有 42 行、``> 50`` 有 11 行、最大 **109.83**——那些行的 ``|ic_mining|`` 落在 1e-3
    量级（110/3435 行的 ``|ic_mining| < 0.01``），旧读法里它们与「真的衰减到 1/10」
    长得一模一样，而旧口径连天数都没报。
    """
    dts = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
    mining_start = _coerce_naive(mining_end) - pd.DateOffset(months=decay_months)
    mining_end = _coerce_naive(mining_end)
    empty_ic = pd.Series(dtype=np.float64)
    empty_w = pd.Series(dtype="int64")
    rows: list[dict] = []
    for entry, raw in factor_values:
        m_mask = (dts <= mining_end) & (dts >= mining_start)
        o_mask = dts > mining_end
        if m_mask.sum() >= 20:
            ic_m, w_m = daily_spearman_ic_with_width(raw[m_mask], label[m_mask], dts[m_mask])
        else:
            ic_m, w_m = empty_ic, empty_w
        if o_mask.sum() >= 20:
            ic_o, w_o = daily_spearman_ic_with_width(raw[o_mask], label[o_mask], dts[o_mask])
        else:
            ic_o, w_o = empty_ic, empty_w
        ic_m_mean = float(ic_m.mean()) if len(ic_m) else None
        ic_o_mean = float(ic_o.mean()) if len(ic_o) else None
        decay = (ic_o_mean / ic_m_mean) if (ic_m_mean and ic_o_mean is not None and abs(ic_m_mean) > 1e-12) else None
        sig_m = ic_significance(ic_m, horizon_days=horizon_days, widths=w_m)
        sig_o = ic_significance(ic_o, horizon_days=horizon_days, widths=w_o)
        usable, note = _decay_usability(decay, sig_m, sig_o)
        rows.append(
            {
                "name": entry.name,
                "library": entry.library,
                "ic_mining": ic_m_mean,
                "ic_oos": ic_o_mean,
                "decay_ratio": decay,
                "n_mining_days": int(sig_m.get("n_days") or 0),
                "n_oos_days": int(sig_o.get("n_days") or 0),
                "mining_t": sig_m.get("z"),
                "oos_t": sig_o.get("z"),
                "width_mining_median": sig_m.get("width_median"),
                "width_oos_median": sig_o.get("width_median"),
                "decay_usable": usable,
                "decay_note": note,
            }
        )
    return rows


def decay_retention_summary(rows: Iterable[dict]) -> dict:
    """把逐行保留比压成一条汇总读数（三态 + 母体，纪律 317/318）。

    两个均值**同时给、都不单出**：

    - ``retention_all_mean``：旧口径，全部有限比值等权平均（跨版本可比，留着对账）；
    - ``retention_usable_mean``：只平均 ``decay_usable is True`` 的行。

    为什么必须分两格：真实语料里单行 ``|ratio| = 109.83``（分母 ``ic_mining = 6.6e-4``）
    能占掉整条均值的 **56.8%**（``ml_update_blind_20261108_171954``：全量均值 2.5449，
    剔掉那一行是 1.1145）；另一条 ``b2h_holder_avg_value_ind`` 的 ``ic_mining = −8e-4``
    （分母是负的小数，比值 59.12 连符号含义都没有）。旧读法把这两条与
    「真的衰减到 1.1」放进同一个平均里。

    ``n_not_measured`` 是**没有可读性读数**的行——2026-12-12 之前落盘的 run 全都
    落在这里。它们既不算「不可读」也不算「可读」，**不参与任何一个均值**。

    ``display_caliber``（缺陷 OD，§70.269）：**展示层该印哪一格**的唯一答案。
    修前读侧（`static/src/components/alphaagent/MlOpsPanel.vue`）自己写
    `decay_retention * 100`，即无条件印全量均值 ⇒ 95 份存量 report 里 **38 份印出
    >100%**（最高 254%），而「可读 0/76」这个分母一次都没上过页面。三态：

    - ``"usable"``：有可读行 ⇒ 印 ``retention_usable_mean``（带 ``n_usable/n_total``）；
    - ``"legacy_all_mean"``：可读行为 0 但有有限比值 ⇒ 只能印全量均值，
      **必须带「旧口径」标记**（它不是「保留了 N% 的 IC」）；
    - ``"none"``：一行都算不出 ⇒ 印「未测」。
    """
    all_ratios: list[float] = []
    usable_ratios: list[float] = []
    n_unreadable = 0
    n_not_measured = 0
    for row in rows or ():
        ratio = row.get("decay_ratio")
        finite = isinstance(ratio, (int, float)) and np.isfinite(float(ratio))
        if finite:
            all_ratios.append(float(ratio))
        flag = row.get("decay_usable")
        if flag is True:
            if finite:
                usable_ratios.append(float(ratio))
        elif flag is False:
            n_unreadable += 1
        else:
            n_not_measured += 1
    return {
        "retention_all_mean": (
            float(np.mean(all_ratios)) if all_ratios else None
        ),
        "retention_usable_mean": (
            float(np.mean(usable_ratios)) if usable_ratios else None
        ),
        "n_total": len(all_ratios),
        "n_usable": len(usable_ratios),
        "n_unreadable": n_unreadable,
        "n_not_measured": n_not_measured,
        # 展示层只许按这一格选值（缺陷 OD）：三态而非「要么有数要么没有」。
        "display_caliber": (
            "usable"
            if usable_ratios
            else ("legacy_all_mean" if all_ratios else "none")
        ),
    }
