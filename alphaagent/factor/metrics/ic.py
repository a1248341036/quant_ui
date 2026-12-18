"""metrics 子模块：截面 IC / ICIR / 评估入口。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alphaagent.data.panel import ensure_sorted
from alphaagent.factor.metrics._label_cache import label_f64

from alphaagent.factor import metrics_fast as _mf
from alphaagent.factor.types import DEFAULT_LABEL_COL

from ._core import COLLAPSE_RATIO_UNAVAILABLE, coverage, pearson_ic, spearman_ic
from .decile import decile_mean_label, _compute_daily_decile_mean_labels
from .mls import newey_west_mean_tstat


def cross_sectional_ic(
    factor: pd.Series,
    label: pd.Series,
    *,
    time_level: str = "datetime",
    min_pairs: int = 10,
    _day_slices=None,
) -> pd.Series:
    """按 datetime 截面 Pearson IC，返回逐日 IC 序列。"""
    if not isinstance(factor.index, pd.MultiIndex):
        raise ValueError("cross_sectional_ic 需要 MultiIndex 面板 (datetime, instrument)")
    if time_level not in factor.index.names:
        raise ValueError(f"索引缺少 level={time_level!r}")

    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    l_arr = label_f64(label)
    slices = _day_slices(factor.index, time_level)
    if slices is not None:
        bounds, day_vals = slices
        if _mf.HAS_NUMBA:
            rows = _mf.pearson_ic_days(f_arr, l_arr, bounds, min_pairs)
        else:
            rows = [
                pearson_ic(f_arr[st:en], l_arr[st:en], min_pairs=min_pairs)
                for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist())
            ]
        return pd.Series(rows, index=pd.Index(day_vals, name=time_level), dtype=float)

    rows: list[float] = []
    idx: list[object] = []
    grouped = factor.groupby(level=time_level, sort=False)
    for ts, f_sub in grouped:
        y_sub = label.xs(ts, level=time_level)
        ic = pearson_ic(
            f_sub.to_numpy(dtype=np.float64, copy=False),
            y_sub.to_numpy(dtype=np.float64, copy=False),
            min_pairs=min_pairs,
        )
        rows.append(ic)
        idx.append(ts)
    return pd.Series(rows, index=pd.Index(idx, name=time_level), dtype=float)


def cross_sectional_rank_ic(
    factor: pd.Series,
    label: pd.Series,
    *,
    time_level: str = "datetime",
    min_pairs: int = 10,
    _day_slices=None,
) -> pd.Series:
    """按 datetime 截面 Spearman Rank IC，返回逐日 RANKIC 序列。"""
    if not isinstance(factor.index, pd.MultiIndex):
        raise ValueError("cross_sectional_rank_ic 需要 MultiIndex 面板 (datetime, instrument)")
    if time_level not in factor.index.names:
        raise ValueError(f"索引缺少 level={time_level!r}")

    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    l_arr = label_f64(label)
    slices = _day_slices(factor.index, time_level)
    if slices is not None:
        bounds, day_vals = slices
        if _mf.HAS_NUMBA:
            rows = _mf.rank_ic_days(f_arr, l_arr, bounds, min_pairs)
        else:
            rows = [
                spearman_ic(f_arr[st:en], l_arr[st:en], min_pairs=min_pairs)
                for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist())
            ]
        return pd.Series(rows, index=pd.Index(day_vals, name=time_level), dtype=float)

    rows: list[float] = []
    idx: list[object] = []
    grouped = factor.groupby(level=time_level, sort=False)
    for ts, f_sub in grouped:
        y_sub = label.xs(ts, level=time_level)
        ic = spearman_ic(
            f_sub.to_numpy(dtype=np.float64, copy=False),
            y_sub.to_numpy(dtype=np.float64, copy=False),
            min_pairs=min_pairs,
        )
        rows.append(ic)
        idx.append(ts)
    return pd.Series(rows, index=pd.Index(idx, name=time_level), dtype=float)


def cross_sectional_winsor_label_ic(
    factor: pd.Series,
    label: pd.Series,
    *,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    time_level: str = "datetime",
    min_pairs: int = 10,
    _day_slices=None,
) -> pd.Series:
    """逐日对 label 做 [lower_q, upper_q] 分位缩尾后再算截面 Pearson IC。

    只缩尾标签侧（因子原样），用于解决单只妖股/极端收益拉翻原始 Pearson IC 的问题；
    每日独立统计，不跨日、不看未来。返回逐日 IC 序列（索引同 time_level）。
    """
    if not isinstance(factor.index, pd.MultiIndex):
        raise ValueError("cross_sectional_winsor_label_ic 需要 MultiIndex 面板 (datetime, instrument)")
    if time_level not in factor.index.names:
        raise ValueError(f"索引缺少 level={time_level!r}")
    lo_q, hi_q = float(lower_q), float(upper_q)
    if not (0.0 <= lo_q < hi_q <= 1.0):
        raise ValueError(f"缩尾分位须满足 0 <= lower_q < upper_q <= 1，收到 ({lower_q}, {upper_q})")
    l_arr = np.array(label_f64(label), dtype=np.float64, copy=True)
    if len(l_arr) != len(factor):
        raise ValueError(f"label 长度({len(l_arr)}) != factor 长度({len(factor)})")
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    slices = _day_slices(factor.index, time_level) if _day_slices is not None else None
    if slices is not None:
        bounds, day_vals = slices
        for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            block = l_arr[int(st):int(en)]
            finite = np.isfinite(block)
            if int(finite.sum()) >= 2:
                lo, hi = np.quantile(block[finite], [lo_q, hi_q])
                block[finite] = np.clip(block[finite], lo, hi)
        if _mf.HAS_NUMBA:
            rows = _mf.pearson_ic_days(f_arr, l_arr, bounds, min_pairs)
        else:
            rows = [
                pearson_ic(f_arr[st:en], l_arr[st:en], min_pairs=min_pairs)
                for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist())
            ]
        return pd.Series(rows, index=pd.Index(day_vals, name=time_level), dtype=float)
    else:
        pos = pd.Series(np.arange(len(l_arr)), index=factor.index).groupby(
            level=time_level, sort=False
        ).indices
        rows = []
        idx_keys = []
        for ts, positions in pos.items():
            block = l_arr[positions]  # 花式索引返回副本，必须写回
            finite = np.isfinite(block)
            if int(finite.sum()) >= 2:
                lo, hi = np.quantile(block[finite], [lo_q, hi_q])
                block[finite] = np.clip(block[finite], lo, hi)
                l_arr[positions] = block
            rows.append(pearson_ic(f_arr[positions], l_arr[positions], min_pairs=min_pairs))
            idx_keys.append(ts)
        return pd.Series(rows, index=pd.Index(idx_keys, name=time_level), dtype=float)


def cross_sectional_lag1_pearson_autocorr_series(
    factor: pd.Series,
    *,
    time_level: str = "datetime",
    instrument_level: str = "instrument",
    min_pairs: int = 30,
    _day_slices=None,
) -> pd.Series:
    """逐日横截面 lag-1 Pearson 自相关：corr_CS(f_t, f_{t-1})。"""
    if not isinstance(factor.index, pd.MultiIndex):
        raise ValueError("cross_sectional_lag1_pearson_autocorr_series 需要 MultiIndex 面板")
    if time_level not in factor.index.names or instrument_level not in factor.index.names:
        raise ValueError(f"索引缺少 level={time_level!r} 或 {instrument_level!r}")

    lag1 = factor.groupby(level=instrument_level, sort=False).shift(1)
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    g_arr = lag1.to_numpy(dtype=np.float64, copy=False)
    slices = _day_slices(factor.index, time_level)
    if slices is not None:
        bounds, day_vals = slices
        if _mf.HAS_NUMBA:
            rows = _mf.pearson_ic_days(f_arr, g_arr, bounds, min_pairs)
        else:
            rows = [
                pearson_ic(f_arr[st:en], g_arr[st:en], min_pairs=min_pairs)
                for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist())
            ]
        return pd.Series(rows, index=pd.Index(day_vals, name=time_level), dtype=float)

    rows: list[float] = []
    idx: list[object] = []
    for ts, cur in factor.groupby(level=time_level, sort=False):
        prev = lag1.xs(ts, level=time_level)
        corr = pearson_ic(
            cur.to_numpy(dtype=np.float64, copy=False),
            prev.to_numpy(dtype=np.float64, copy=False),
            min_pairs=min_pairs,
        )
        rows.append(corr)
        idx.append(ts)
    return pd.Series(rows, index=pd.Index(idx, name=time_level), dtype=float)


def cross_sectional_lag1_pearson_autocorr(
    factor: pd.Series,
    *,
    min_pairs: int = 30,
    _day_slices=None,
) -> float:
    """逐日横截面 lag-1 Pearson 自相关的均值。"""
    daily = cross_sectional_lag1_pearson_autocorr_series(factor, min_pairs=min_pairs, _day_slices=_day_slices)
    finite = daily[np.isfinite(daily.to_numpy(dtype=float, copy=False))]
    return float(finite.mean()) if len(finite) else float("nan")


def cs_ic_summary(
    daily_ic: pd.Series,
    daily_rank_ic: pd.Series | None = None,
    *,
    holding_days: int = 1,
) -> dict[str, Any]:
    """由 IC / RANKIC 汇总 IC、ICIR、RANKIC（含三口径并列与口径标注）.

    持有期 >1（如 label_20d → 20）时逐日 IC 来自重叠收益，std 被低估导致
    ICIR 虚高。此处按持有期节奏重采样去重叠（每 hold 个交易日取一点），与
    quantile_portfolio 的采样口径一致；label_1d 时 hold=1 无任何变化。

    **口径归属：本函数是研究口径（label 尺度）**——交付口径的年化/夏普/回撤由
    engine_gate 按调仓频率独立真实回测得出，两套数字不可互相换算。label 与
    freq 刻意解耦，详见 core/research_modes.py 顶部"label 口径 vs 调仓频率"。
    """
    hold = max(1, int(holding_days))
    rank_full = daily_rank_ic
    ic_full = daily_ic
    if hold > 1 and len(daily_ic) > hold:
        daily_ic = daily_ic.iloc[::hold]
        if daily_rank_ic is not None:
            daily_rank_ic = daily_rank_ic.iloc[::hold]
    ic_vals = daily_ic[np.isfinite(daily_ic.to_numpy(dtype=float, copy=False))]
    n_days = int(len(ic_vals))
    caliber = "deoverlap_by_holding_days" if hold > 1 else "daily"
    if n_days == 0:
        return {
            "ic": float("nan"),
            "icir": float("nan"),
            "rank_ic": float("nan"),
            "n_days": 0,
            "icir_overlap": float("nan"),
            "ic_t_nw": float("nan"),
            "ic_n_eff": float("nan"),
            "icir_caliber": caliber,
            "rank_icir": float("nan"),
            "rank_ic_std": float("nan"),
            "rank_ic_t_nw": float("nan"),
        }

    ic_mean = float(ic_vals.mean())
    ic_std = float(ic_vals.std(ddof=1)) if n_days > 1 else float("nan")
    icir = ic_mean / ic_std if ic_std and np.isfinite(ic_std) and ic_std > 0 else float("nan")

    # B-02（2026-10-26）三口径并列：主口径 ``icir`` 已按持有期节奏去重叠；
    # 补名义重叠 ICIR（``icir_overlap``，诊断用——20d 重叠自相关下 std 低估、
    # ICIR 虚高 38x，见 docs/specs/alphaagent_known_bugs_spec.md B-02）与
    # Newey-West t / 有效样本数（对原始重叠序列，Bartlett 核 lags=hold-1，
    # 检验功效充分——去重叠采样只留 1/hold 样本，t≈2.9 功效不足的反例）。
    icir_overlap = float("nan")
    ic_t_nw = float("nan")
    ic_n_eff = float("nan")
    if hold == 1:
        if np.isfinite(icir):
            icir_overlap = float(icir)
    else:
        full_vals = ic_full[np.isfinite(ic_full.to_numpy(dtype=float, copy=False))]
        if len(full_vals) > 2:
            sd_full = float(full_vals.std(ddof=1))
            if sd_full > 1e-12:
                icir_overlap = float(full_vals.mean() / sd_full)
            nw = newey_west_mean_tstat(full_vals, lags=max(1, hold - 1))
            se_nw = float(nw.get("se_nw", float("nan")))
            t_nw = float(nw.get("t_nw", float("nan")))
            if np.isfinite(t_nw):
                ic_t_nw = t_nw
            if (
                np.isfinite(se_nw)
                and se_nw > 0
                and np.isfinite(sd_full)
                and sd_full > 0
            ):
                se_nominal = sd_full / np.sqrt(len(full_vals))
                ic_n_eff = float((se_nominal / se_nw) ** 2)

    rank_ic_mean = float("nan")
    rank_ic_std = float("nan")
    rank_icir = float("nan")
    if daily_rank_ic is not None:
        rv = daily_rank_ic[np.isfinite(daily_rank_ic.to_numpy(dtype=float, copy=False))]
        rank_ic_mean = float(rv.mean()) if len(rv) else float("nan")
        if len(rv) >= 2:
            rank_ic_std = float(rv.std(ddof=1))
            if np.isfinite(rank_ic_std) and rank_ic_std > 1e-12:
                rank_icir = rank_ic_mean / rank_ic_std
    rank_ic_t_nw = float("nan")
    if rank_full is not None:
        full_rv = rank_full[np.isfinite(rank_full.to_numpy(dtype=float, copy=False))]
        if len(full_rv) > 2:
            nw_r = newey_west_mean_tstat(full_rv, lags=max(1, hold - 1))
            t_r = float(nw_r.get("t_nw", float("nan")))
            if np.isfinite(t_r):
                rank_ic_t_nw = t_r

    return {
        "ic": ic_mean,
        "icir": icir,
        "rank_ic": rank_ic_mean,
        "n_days": n_days,
        "icir_overlap": icir_overlap,
        "ic_t_nw": ic_t_nw,
        "ic_n_eff": ic_n_eff,
        "icir_caliber": caliber,
        "rank_icir": rank_icir,
        "rank_ic_std": rank_ic_std,
        "rank_ic_t_nw": rank_ic_t_nw,
    }


def evaluate_cs_on_panel(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    label_col: str = DEFAULT_LABEL_COL,
    min_pairs: int = 5,
    holding_days: int = 1,
    _day_slices=None,
    _fast_equal_freq_codes=None,
) -> dict[str, Any]:
    """在 panel 上计算截面 IC / ICIR / RANKIC 与 coverage。"""
    panel = ensure_sorted(panel)
    if label_col not in panel.columns:
        raise ValueError(f"panel 缺少标签列: {label_col}")
    if len(values) != len(panel):
        raise ValueError(f"values 长度 {len(values)} != panel 行数 {len(panel)}")

    factor_series = pd.Series(values, index=panel.index, dtype=np.float32)
    label_series = panel[label_col]
    daily_ic = cross_sectional_ic(factor_series, label_series, min_pairs=min_pairs, _day_slices=_day_slices)
    daily_rank_ic = cross_sectional_rank_ic(factor_series, label_series, min_pairs=min_pairs, _day_slices=_day_slices)
    cs = cs_ic_summary(daily_ic, daily_rank_ic, holding_days=holding_days)
    daily_winsor_ic = cross_sectional_winsor_label_ic(
        factor_series, label_series, min_pairs=min_pairs, _day_slices=_day_slices
    )
    cs_winsor = cs_ic_summary(daily_winsor_ic, holding_days=holding_days)
    cs_autocorr_min_pairs = min(30, max(int(panel.index.get_level_values("instrument").nunique()) - 1, min_pairs))
    mls_min_stocks = min(30, max(min_pairs * 6, 10))
    fac = factor_series.to_numpy(dtype=float, copy=False)
    lab = label_series.to_numpy(dtype=float, copy=False)

    from .mls import mls_fmb_summary
    return {
        "coverage": coverage(values),
        "ic": cs["ic"],
        "icir": cs["icir"],
        "rank_ic": cs["rank_ic"],
        "rank_icir": cs["rank_icir"],
        "rank_ic_t_nw": cs["rank_ic_t_nw"],
        "winsor_label_ic": cs_winsor["ic"],
        "winsor_label_icir": cs_winsor["icir"],
        "n_days": cs["n_days"],
        "icir_overlap": cs["icir_overlap"],
        "ic_t_nw": cs["ic_t_nw"],
        "ic_n_eff": cs["ic_n_eff"],
        "icir_caliber": cs["icir_caliber"],
        "cs_pearson_autocorr": cross_sectional_lag1_pearson_autocorr(
            factor_series,
            min_pairs=cs_autocorr_min_pairs,
            _day_slices=_day_slices,
        ),
        "decile_mean_label": decile_mean_label(fac, lab, n_deciles=10),
        "mls_fmb": mls_fmb_summary(
            factor_series,
            label_series,
            min_stocks=mls_min_stocks,
            _day_slices=_day_slices,
            _fast_equal_freq_codes=_fast_equal_freq_codes,
        ),
        "label_col": label_col,
    }


def evaluate_on_panel(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    label_col: str = DEFAULT_LABEL_COL,
    min_ic_pairs: int = 5,
    holding_days: int = 1,
    _day_slices=None,
    _fast_equal_freq_codes=None,
) -> dict[str, Any]:
    """在 panel 上计算 coverage 与截面 IC / ICIR / RANKIC。"""
    return evaluate_cs_on_panel(
        values,
        panel,
        label_col=label_col,
        min_pairs=min_ic_pairs,
        holding_days=holding_days,
        _day_slices=_day_slices,
        _fast_equal_freq_codes=_fast_equal_freq_codes,
    )


def cross_sectional_winsorize_values(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> np.ndarray:
    """对每个交易日的有效因子值按分位数截尾，保留原 panel 行序。"""
    if len(values) != len(panel):
        raise ValueError(f"values 长度 {len(values)} != panel 行数 {len(panel)}")
    if not isinstance(panel.index, pd.MultiIndex) or "datetime" not in panel.index.names:
        raise ValueError("cross_sectional_winsorize_values 需要含 datetime 的 MultiIndex panel")

    out = np.asarray(values, dtype=np.float32).copy()
    dates = panel.index.get_level_values("datetime")
    for _, positions in pd.Series(np.arange(len(out)), index=dates).groupby(level=0, sort=False):
        idx = positions.to_numpy(dtype=np.int64, copy=False)
        current = out[idx]
        finite = np.isfinite(current)
        if int(finite.sum()) < 2:
            continue
        lower, upper = np.nanpercentile(current[finite], [lower_pct, upper_pct])
        current[finite] = np.clip(current[finite], lower, upper)
        out[idx] = current
    return out


def winsorized_ic(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    label_col: str = DEFAULT_LABEL_COL,
    min_ic_pairs: int = 5,
    holding_days: int = 1,
    _day_slices=None,
) -> float:
    """去极值后的截面 IC——``evaluate_on_panel(winsorized)["ic"]`` 的单遍等价物。

    仅算 daily IC → ``cs_ic_summary`` 按持有期去重叠均值，跳过 rank_ic / 截面
    自相关 / decile / mls_fmb 等重件。ingest 指标只为 ``winsorized_abs_ic_decay``
    诊断需要这一个数，整套 ``evaluate_on_panel`` 重跑纯属浪费（实测单次 submit
    省 ~5s 与一次全窗口长数组驻留）。``min_ic_pairs`` 默认与
    ``evaluate_on_panel.min_ic_pairs`` 同源，调参须同步。

    **前置条件**：``panel`` 必须已按索引排序，且 ``values`` 与该行序对齐。
    与 ``evaluate_cs_on_panel`` 不同，本函数**不重排** panel——那会让未排序的
    ``values`` 与排序后的索引错位。索引非单调整时 ``_day_slices`` 会退化为
    「按首次出现日序」，``cs_ic_summary`` 的 ``iloc[::hold]`` 随之取到不同日点，
    结果不再等价于 ``evaluate_on_panel(winsorized)["ic"]``（实测 holding_days=20
    时两者符号相反：0.0835 vs -0.0867），故此处显式拒绝而非静默分叉（OCR review M-3）。
    """
    if not panel.index.is_monotonic_increasing:
        raise ValueError(
            "winsorized_ic 要求 panel 已按索引排序（values 与 panel.index 同序）："
            "否则按持有期重采样的日点会漂移，与 evaluate_on_panel(winsorized)['ic'] 不再等价"
        )
    winsorized = cross_sectional_winsorize_values(values, panel)
    factor_series = pd.Series(winsorized, index=panel.index, dtype=np.float32)
    daily_ic = cross_sectional_ic(
        factor_series, panel[label_col], min_pairs=min_ic_pairs, _day_slices=_day_slices
    )
    return float(cs_ic_summary(daily_ic, holding_days=holding_days)["ic"])


def cross_sectional_size_neutralize_values(
    values: np.ndarray,
    panel: pd.DataFrame,
    *,
    market_cap_field: str = "float_cap",
    log_scale: bool = True,
    min_valid: int = 3,
    _day_slices=None,
) -> np.ndarray:
    """对每个交易日按市值字段回归取残差（市值中性化），保留原 panel 行序。

    与 size_residualize transform 同口径（逐日对 log(float_cap) 做截面线性回归
    取残差），供 size_neutral_decay 诊断 metric 复用，避免 plugin/ingest 双写。
    """
    if len(values) != len(panel):
        raise ValueError(f"values 长度 {len(values)} != panel 行数 {len(panel)}")
    if not isinstance(panel.index, pd.MultiIndex) or "datetime" not in panel.index.names:
        raise ValueError("cross_sectional_size_neutralize_values 需要含 datetime 的 MultiIndex panel")
    if market_cap_field not in panel.columns:
        raise ValueError(f"panel 缺少市值字段: {market_cap_field}")

    out = np.asarray(values, dtype=np.float64).copy()
    size = panel[market_cap_field].to_numpy(dtype=np.float64, copy=False)
    if log_scale:
        size = np.where(size > 0, np.log(size), np.nan)
    slices = _day_slices(panel.index) if _day_slices else None
    if slices is not None and _mf.HAS_NUMBA:
        bounds, _ = slices
        _mf.size_resid_days(out, size, bounds, min_valid)
        return out.astype(np.float32, copy=False)
    if slices is not None:
        bounds, _ = slices
        day_indices = (
            np.arange(st, en) for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist())
        )
    else:
        dates = panel.index.get_level_values("datetime")
        day_indices = (
            positions.to_numpy(dtype=np.int64, copy=False)
            for _, positions in pd.Series(np.arange(len(out)), index=dates).groupby(level=0, sort=False)
        )
    for idx in day_indices:
        y, x = out[idx], size[idx]
        valid = np.isfinite(y) & np.isfinite(x)
        if int(valid.sum()) < min_valid:
            continue
        x_valid, y_valid = x[valid], y[valid]
        variance = float(np.var(x_valid))
        if not np.isfinite(variance) or variance <= 1e-15:
            continue
        beta = float(np.cov(x_valid, y_valid, ddof=0)[0, 1] / variance)
        alpha = float(np.mean(y_valid) - beta * np.mean(x_valid))
        y[valid] = y_valid - (alpha + beta * x_valid)
        out[idx] = y
    return out.astype(np.float32, copy=False)


def annualized_long_group_excess_return(
    factor: pd.Series,
    label: pd.Series,
    *,
    direction: int,
    n_deciles: int = 10,
    min_stocks: int = 30,
    annualization_factor: float = 252.0,
    holding_days: int = 1,
) -> float:
    """方向自适应的多头组相对当日全市场等权收益的复利年化超额。

    ``holding_days`` 对齐 label 名义持有期（label_20d → 20）：label>1 时
    相邻日超额重叠，按持有期节奏重采样复利，且年化因子同步缩小为
    ``annualization_factor / hold``（与 quantile_portfolio 口径一致），
    避免 20 日收益被逐日重叠计入并虚高年化 ~3.6 倍。label_1d 时 hold=1
    完全退化为原行为。

    分箱塌缩的天（实际组数 < ``n_deciles``）不参与累计，与
    ``quantile_portfolio`` 同一判据、同一常量；塌缩天数占比超过
    ``COLLAPSE_RATIO_UNAVAILABLE`` 时返回 ``nan``。此前无塌缩检测，
    ``duplicates="drop"`` 静默减箱 + ``rank(method="first")`` 兜底会把常数簇
    伪造成十分位，产出虚假数字（缺陷 DG）。
    """
    hold = max(1, int(holding_days))
    eff_annual = annualization_factor / hold
    excesses: list[float] = []
    processed_days = 0
    collapse_days = 0
    for i, (_, f_sub) in enumerate(factor.groupby(level="datetime", sort=False)):
        # 持有期 >1 时按节奏采样，去掉重叠收益
        if hold > 1 and i % hold != 0:
            continue
        y_sub = label.xs(f_sub.index.get_level_values("datetime")[0], level="datetime")
        xf = f_sub.to_numpy(dtype=np.float64, copy=False)
        yl = y_sub.to_numpy(dtype=np.float64, copy=False)
        mask = np.isfinite(xf) & np.isfinite(yl)
        if int(mask.sum()) < max(min_stocks, n_deciles):
            continue
        processed_days += 1
        xf = xf[mask]
        returns = yl[mask]
        try:
            bins = pd.qcut(pd.Series(xf), n_deciles, labels=False, duplicates="drop")
        except ValueError:
            # 整天同值：qcut 建不出任何区间。**不要回落到 rank(method="first")** ——
            # 那会按索引顺序打破并列，把常数簇伪造成十分位。实测
            # clv_rev_gated_chip_wma3 因此报出 59.3% 的多头组年化超额，而同一因子的
            # quantile_portfolio 是 collapse_ratio=0.9858 / available=0
            # （2026-12-05，缺陷 DG）。常数簇上「最高十分位」不存在，只能计入塌缩。
            collapse_days += 1
            continue
        valid_bins = np.asarray(bins, dtype=float)
        if not np.isfinite(valid_bins).any():
            collapse_days += 1
            continue
        if int(np.nanmax(valid_bins)) + 1 < n_deciles:
            # duplicates="drop" 后实际组数不足 n_deciles：该天十分位边界已失真，
            # 与 quantile_portfolio（portfolio.py 同一判据、同一常量）一致跳过并计数。
            collapse_days += 1
            continue
        chosen = np.nanmax(valid_bins) if direction >= 0 else np.nanmin(valid_bins)
        long_returns = returns[valid_bins == chosen]
        if len(long_returns) == 0:
            continue
        excesses.append(float(np.mean(long_returns) - np.mean(returns)))
    if not excesses:
        return float("nan")
    if processed_days > 0 and collapse_days / processed_days > COLLAPSE_RATIO_UNAVAILABLE:
        return float("nan")
    arr = np.asarray(excesses, dtype=np.float64)
    if np.any(arr <= -1.0):
        return float("nan")
    return float(np.prod(1.0 + arr) ** (eff_annual / len(arr)) - 1.0)


def monthly_detail_rows(
    daily_ic: pd.Series,
    daily_rank_ic: pd.Series,
) -> list[dict[str, Any]]:
    """逐日 IC/RankIC → 按月聚合明细（mean_ic / mean_rank_ic / n_days）。"""
    by_month_rows: list[dict[str, Any]] = []
    if daily_ic.empty:
        return by_month_rows
    s = daily_ic.copy()
    s.index = pd.to_datetime(s.index, errors="coerce")
    r = daily_rank_ic.copy()
    r.index = pd.to_datetime(r.index, errors="coerce")
    for month, grp in s.groupby(s.index.to_period("M"), sort=True):
        r_grp = r.loc[grp.index]
        by_month_rows.append({
            "month": str(month),
            "mean_ic": float(grp.mean(skipna=True)),
            "mean_rank_ic": float(r_grp.mean(skipna=True)),
            "n_days": int(grp.notna().sum()),
        })
    return by_month_rows


def by_symbol_ts_ic(
    factor: pd.Series,
    label: pd.Series,
    *,
    min_pairs: int = 5,
) -> list[dict[str, Any]]:
    """逐标的时序 IC 明细（instrument → ts_ic）。"""
    rows: list[dict[str, Any]] = []
    for inst, f_sub in factor.groupby(level="instrument", sort=False):
        y_sub = label.xs(inst, level="instrument")
        ts_ic = pearson_ic(
            f_sub.to_numpy(dtype=np.float64, copy=False),
            y_sub.to_numpy(dtype=np.float64, copy=False),
            min_pairs=min_pairs,
        )
        rows.append({"instrument": str(inst), "ts_ic": ts_ic})
    return rows


def monthly_ic_robustness(daily_ic: pd.Series) -> dict[str, Any]:
    """由逐日截面 IC 聚合月度稳健性（股票口径）。"""
    if daily_ic.empty:
        return {}
    s = daily_ic.copy()
    s.index = pd.to_datetime(s.index, errors="coerce")
    s = s[np.isfinite(s.to_numpy(dtype=float, copy=False))]
    if s.empty:
        return {}

    monthly_means: list[float] = []
    months: list[str] = []
    for month, grp in s.groupby(s.index.to_period("M"), sort=True):
        vals = grp.to_numpy(dtype=float, copy=False)
        m = float(np.mean(vals)) if len(vals) else float("nan")
        months.append(str(month))
        monthly_means.append(m)

    n_months = len(monthly_means)
    finite_means = [x for x in monthly_means if np.isfinite(x)]
    mean_monthly = float(np.mean(finite_means)) if finite_means else float("nan")
    share_ic_pos = (
        float(sum(m > 0 for m in finite_means) / len(finite_means)) if finite_means else float("nan")
    )

    return {
        "n_months": n_months,
        "mean_monthly_ic": mean_monthly,
        "share_months_ic_positive": share_ic_pos,
        "note": "股票口径：逐日横截面 IC 按自然月取均值；share_months_ic_positive=月均 IC>0 的月份占比。",
    }


def factor_skew_kurtosis(values: np.ndarray) -> tuple[float, float]:
    """因子有限值偏度与超额峰度。"""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan")
    s = pd.Series(x)
    return float(s.skew()), float(s.kurtosis())
