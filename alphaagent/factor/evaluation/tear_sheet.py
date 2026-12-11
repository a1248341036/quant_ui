# -*- coding: utf-8 -*-
"""单因子 tear sheet：把「一个因子的截面分位收益」渲染成可 JSON 化的只读报告。

为什么需要它
    本项目此前的单因子评估只有标量（IC / ICIR / 覆盖率 / 超额年化），读不出三件事：
    ①这个因子的收益是不是**单调**分布在各分位上；②尾部（top−bottom）到底有多宽；
    ③分位组合的成分是否稳定（换手代理）。alphalens 的 tear sheet 给的正是这几张表，
    这里按本仓库的口径复刻成纯函数：**不读文件、不写文件、不加载面板、不 import 引擎**，
    输出一个 ``dict``，脚本/前端各自决定怎么呈现。

返回结构（键齐全，值要么是数值要么是 ``None``）
    ``quantile_returns``   分位 × {``mean`` / ``t_hac`` / ``n_dates`` / ``n_rows`` / ``z_iid``}
    ``monotonicity``       分位序号与分位均值的 Spearman（放在顶层，不塞进分位表里当一档）
    ``spread``             ``top_minus_bottom`` / ``top_minus_middle`` 的每期序列 + HAC 读数
    ``ic``                 逐日截面 Spearman IC 序列的摘要（``ic_mean`` / ``ic_ir`` / ``z`` …）
    ``turnover``           分位成分重叠代理 + 因子截面排名 lag-1 秩相关
    ``exposure``           行业占比（前 3）+ 对数市值均值/中位；缺列 ⇒ ``None``
    ``meta``               参数、行数、被跳过的期数、口径说明

这个读数能回答什么
    · 因子值越大的一档，前向收益是否系统性地更高（``monotonicity``）；
    · 多空两端差多少、这个差在重叠标签下还剩多少分辨率（``t_hac``）；
    · 排序在多长的持有窗口里还有信息（``ic``）；
    · 分位组合的成分是否每期大换血（``turnover``）；
    · 这个因子是不是在赌某个行业 / 市值（``exposure``）。

这个读数**不能**回答什么
    · **不能当显著性的最终裁决**：``t_hac`` 只是「这条序列的分辨率」指标，
      |t_hac| < 2 只说明这块数据判不动，不说明因子无效；|t_hac| ≥ 2 也不构成
      「可以上实盘」的判决（本仓库的裁决渠道是组合层净值，见 AGENTS.md）。
    · 不能替代回测：这里全部是**截面前向收益**，不含涨跌停/停牌/整手/费用/容量；
    · 不能回答「为什么」：没有中性化、没有风格剥离，行业/市值暴露只做**描述**，
      不在这里做任何回归或残差化（要做请另走风险模型）；
    · 不能跨口径比较：``fwd_ret`` 由调用方算，不同 ``label_days`` / 不同池子的
      两张表不可同表读。

纪律（与仓库 §70.220 / §70.242 同族）
    **缺失 ≠ 零**：某期名数不足、某分位为空、某列不存在，一律「跳过 + 计入
    ``dropped_*`` / ``None``」，绝不 ``fillna(0)``、绝不 ``or 0``。
    比率没测到就是 ``None``，读侧渲染成「—」，不许印成 0。

口径来源（不重造轮子）
    · 分位：``pd.qcut(..., duplicates="drop")``；
    · HAC / IC 显著性：``alphaagent.factor.stacking.dataset.ic_significance``（全仓唯一实现）；
    · 逐日截面 IC：``alphaagent.factor.stacking.dataset.daily_spearman_ic``（同上）。
    本模块**不写第二份** ``mean/std·√n``。
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from alphaagent.factor.stacking.dataset import daily_spearman_ic, ic_significance

__all__ = ["factor_tear_sheet"]

# 可选暴露列（缺列 ⇒ exposure 为 None，不用 0 顶替）
INDUSTRY_COL = "industry_sw_l1"
CAP_COLS = ("tot_cap", "float_cap")

_HORIZON_NOTE = (
    "fwd_ret 由调用方按 label_days 对齐，本函数不再 shift；因此相邻交易日共享同一段"
    "未来收益窗口（重叠标签）⇒ 序列强正自相关，t_hac 走 Bartlett-HAC(lags=label_days-1)，"
    "n_eff_overlap=n_days/label_days 只是重叠上界读数、不是加权后的样本量。"
)
_T_HAC_NOTE = (
    "键名 t_hac 的值取自 ic_significance(...)['z']（Bartlett-HAC），不是 mean/std·√n；"
    "z_iid 只为与历史写法对账，判读用 t_hac。z 是分辨率指标，不作显著性最终裁决。"
)
_TURNOVER_NOTE = (
    "这是**成分重叠代理**，不是成交额换手：membership_overlap 只数相邻两期同一分位的"
    "股票名集合交集占上一期的比例，不含权重漂移、不含建仓成本、不含整手取整。"
)
_QUANTILE_NOTE = "分位序号 0 = 因子值最小的一档，序号越大因子值越大（labels=False，升序）。"


# --------------------------------------------------------------------------- #
# 小工具：把任何东西变成 JSON 可序列化的数值 / None（numpy 标量一律不收）
# --------------------------------------------------------------------------- #
def _f(x: Any) -> float | None:
    """转成 ``float``；缺失 / 非数值 / inf / nan 一律 ``None``（不写 0）。"""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _i(x: Any) -> int:
    """转成 ``int``；缺失给 0 是安全的（这些位置只在「确实数了」时调用）。"""
    return int(x)


def _date_str(x: Any) -> str:
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(x).strftime("%Y-%m-%d")
    return str(x)


def _hac_block(
    series: pd.Series, *, label_days: int, with_series: bool = False
) -> dict[str, Any]:
    """一条「每期读数」序列的 HAC 摘要（唯一实现：委托 ``ic_significance``）。"""
    sig = ic_significance(series, horizon_days=int(label_days))
    s = pd.Series(series, dtype="float64").dropna()
    block: dict[str, Any] = {
        # t_hac 取 ic_significance 的 z（Bartlett-HAC），键名与仓库口径对齐
        "mean": _f(s.mean()) if len(s) else None,
        "t_hac": _f(sig.get("z")),
        "z_iid": _f(sig.get("z_iid")),
        "z_lags": _f(sig.get("z_lags")),
        "n_dates": _i(sig.get("n_days") or 0),
        "n_eff_overlap": _f(sig.get("n_eff_overlap")),
        "horizon_days": int(label_days),
    }
    if not len(s):
        # 一期内读数都没有：整块回 None（不是 0）
        block["mean"] = None
        block["t_hac"] = None
        block["z_iid"] = None
        block["z_lags"] = None
        block["n_eff_overlap"] = None
    if with_series:
        block["series"] = [
            {"date": _date_str(d), "value": _f(v)} for d, v in s.items()
        ]
    return block


def _rank_corr(a: pd.Series, b: pd.Series) -> float | None:
    """两条截面序列（同一批标的）的 Spearman；样本 < 2 或退化 ⇒ ``None``。"""
    if len(a) < 2 or len(b) < 2:
        return None
    x = pd.Series(a, dtype="float64").rank()
    y = pd.Series(b, dtype="float64").rank()
    x.index = range(len(x))
    y.index = range(len(y))
    c = x.corr(y)
    return _f(c)


# --------------------------------------------------------------------------- #
# 主函数
# --------------------------------------------------------------------------- #
def factor_tear_sheet(
    df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    code_col: str = "ts_code",
    factor_col: str = "factor",
    ret_col: str = "fwd_ret",
    quantiles: int = 5,
    label_days: int = 5,
    min_names: int = 20,
) -> dict[str, Any]:
    """单因子 tear sheet（只读、纯函数、可 ``json.dumps``）。

    Parameters
    ----------
    df
        长表：至少含 ``date_col`` / ``code_col`` / ``factor_col`` / ``ret_col`` 四列；
        可选 ``industry_sw_l1`` 与 ``tot_cap``（或 ``float_cap``）以产出暴露画像。
    ret_col
        **已经算好的前向收益列**（调用方负责按 ``label_days`` 对齐）。本函数不自己
        ``shift``，避免与既有标签口径分叉。
    quantiles
        每期截面分位档数（``pd.qcut(..., duplicates="drop")``；因子取值并列过多时
        实际档数会少于它，这是预期行为、不抛异常）。
    label_days
        前向收益的持有天数。**只用于**给 HAC 指定 ``lags=label_days-1`` 与
        ``n_eff_overlap``；函数不重算收益。
    min_names
        某一期「因子与收益都非空」的标的数低于此值时，整期跳过并计入
        ``meta.dropped_periods`` / ``meta.dropped_rows``（不参与任何均值，不用 0 顶替）。

    Returns
    -------
    dict
        见模块 docstring；所有值可被 ``json.dumps`` 直接序列化（无 numpy 标量）。

    Notes
    -----
    · ``t_hac`` 的值来自 ``ic_significance(...)["z"]``（Bartlett-HAC），**不是**
      ``mean/std·√n``；``z_iid`` 只为对账保留。z 只是分辨率指标，不作最终裁决。
    · ``turnover`` 是**成分重叠**代理，不是成交额换手。
    · 暴露只做描述，不做中性化。
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df 必须是 pandas.DataFrame")
    if int(quantiles) < 2:
        raise ValueError("quantiles 至少为 2")
    if int(min_names) < 2:
        raise ValueError("min_names 至少为 2")
    if int(label_days) < 1:
        raise ValueError("label_days 至少为 1")
    missing = [c for c in (date_col, code_col, factor_col, ret_col) if c not in df.columns]
    if missing:
        raise ValueError(f"输入缺列: {missing}")

    n_rows = int(len(df))

    # 暴露列的存在性：缺列 ⇒ exposure 整体 None（给半张画像会被误读成完整）
    has_industry = INDUSTRY_COL in df.columns
    cap_cols_present = [c for c in CAP_COLS if c in df.columns]
    cap_col = cap_cols_present[0] if cap_cols_present else None
    exposure_missing: list[str] = []
    if not has_industry:
        exposure_missing.append(INDUSTRY_COL)
    if cap_col is None:
        exposure_missing.extend(list(CAP_COLS))
    exposure_requested = has_industry and cap_col is not None

    use_cols = [date_col, code_col, factor_col, ret_col]
    for c in (INDUSTRY_COL, *CAP_COLS):
        if c in df.columns and c not in use_cols:
            use_cols.append(c)

    work = df.loc[:, use_cols].copy()
    work[factor_col] = pd.to_numeric(work[factor_col], errors="coerce")
    work[ret_col] = pd.to_numeric(work[ret_col], errors="coerce")
    work = work.loc[pd.notna(work[date_col])]
    work = work.sort_values([date_col, code_col], kind="mergesort")

    valid = work[factor_col].notna() & work[ret_col].notna()
    # 只保留同时有因子与收益的行（其余在 meta 里按「不可用」记账，不当 0）
    work = work.loc[valid]

    period_returns: dict[Any, pd.Series] = {}
    period_members: dict[Any, dict[int, set[str]]] = {}
    period_factor: dict[Any, pd.Series] = {}
    dropped_periods = 0
    dropped_rows = 0
    rows_used = 0

    ic_fac: list[np.ndarray] = []
    ic_ret: list[np.ndarray] = []
    ic_date: list[np.ndarray] = []
    # 暴露累积：分位序号 -> 行业计数 / 对数市值列表
    ind_counts: dict[int, dict[str, int]] = {}
    cap_values: dict[int, list[float]] = {}
    exposure_rows = 0

    for d, sub in work.groupby(date_col, sort=True):
        n_ok = int(len(sub))
        if n_ok < int(min_names):
            dropped_periods += 1
            dropped_rows += n_ok
            continue
        q = pd.qcut(sub[factor_col], q=int(quantiles), labels=False, duplicates="drop")
        q = q.astype("float64")
        keep = q.notna().to_numpy()
        if not keep.any():
            dropped_periods += 1
            dropped_rows += n_ok
            continue
        codes = q.to_numpy()[keep].astype("int64")
        per = sub.loc[keep].copy()
        per["_q"] = codes
        if per["_q"].nunique() < 2:
            # 因子在这一期几乎全并列 ⇒ 分位无意义，整期跳过
            dropped_periods += 1
            dropped_rows += n_ok
            continue

        rows_used += int(len(per))
        grets = per.groupby("_q")[ret_col].mean()
        period_returns[d] = grets

        members: dict[int, set[str]] = {}
        for qc, g in per.groupby("_q"):
            members[int(qc)] = set(g[code_col].astype(str).tolist())
        period_members[d] = members

        fser = per.set_index(code_col)[factor_col]
        fser = fser[~fser.index.duplicated(keep="last")]
        period_factor[d] = fser

        ic_fac.append(per[factor_col].to_numpy(dtype="float64"))
        ic_ret.append(per[ret_col].to_numpy(dtype="float64"))
        ic_date.append(np.repeat(np.datetime64(pd.Timestamp(d)), len(per)))

        if exposure_requested:
            for qc, g in per.groupby("_q"):
                key = int(qc)
                cnt = ind_counts.setdefault(key, {})
                if has_industry:
                    for name, c in g[INDUSTRY_COL].astype(str).value_counts().items():
                        cnt[str(name)] = cnt.get(str(name), 0) + int(c)
                vals = cap_values.setdefault(key, [])
                raw = pd.to_numeric(g[cap_col], errors="coerce").to_numpy(dtype="float64")
                raw = raw[np.isfinite(raw) & (raw > 0)]
                if raw.size:
                    vals.extend(np.log(raw).tolist())
                exposure_rows += int(len(g))

    n_dates = len(period_returns)

    # ---------------- 1. 分位收益表 ----------------
    if period_returns:
        frame = pd.DataFrame(period_returns).T  # index=date, columns=分位序号
        frame = frame.reindex(sorted(frame.columns), axis=1)
    else:
        frame = pd.DataFrame()

    quantile_returns: dict[str, dict[str, Any]] = {}
    q_index: list[int] = []
    q_means: list[float | None] = []
    for col in frame.columns:
        series = frame[col].dropna()
        block = _hac_block(series, label_days=int(label_days))
        block["n_rows"] = _i(series.notna().sum())
        quantile_returns[str(int(col))] = block
        q_index.append(int(col))
        q_means.append(block["mean"])

    monotonicity: float | None = None
    if len(q_index) >= 2:
        means_arr = np.array([np.nan if m is None else m for m in q_means], dtype="float64")
        ok = np.isfinite(means_arr)
        if ok.sum() >= 2:
            a = pd.Series(np.array(q_index, dtype="float64")[ok]).rank()
            b = pd.Series(means_arr[ok]).rank()
            a.index = range(len(a))
            b.index = range(len(b))
            c = a.corr(b)
            if np.isfinite(c):
                monotonicity = _f(c)

    # ---------------- 2. spread：top−bottom / top−middle ----------------
    top_minus_bottom = pd.Series(dtype="float64")
    top_minus_middle = pd.Series(dtype="float64")
    if not frame.empty:
        tmb: dict[Any, float] = {}
        tmm: dict[Any, float] = {}
        for d in frame.index:
            row = frame.loc[d].dropna()
            if len(row) < 2:
                continue
            lo_code = int(row.index.min())
            hi_code = int(row.index.max())
            tmb[d] = float(row.loc[hi_code] - row.loc[lo_code])
            mid_code = int((lo_code + hi_code) // 2)
            if mid_code in row.index and hi_code != mid_code:
                tmm[d] = float(row.loc[hi_code] - row.loc[mid_code])
        top_minus_bottom = pd.Series(tmb, dtype="float64").sort_index()
        top_minus_middle = pd.Series(tmm, dtype="float64").sort_index()

    spread = {
        "top_minus_bottom": _hac_block(
            top_minus_bottom, label_days=int(label_days), with_series=True
        ),
        "top_minus_middle": _hac_block(
            top_minus_middle, label_days=int(label_days), with_series=True
        ),
        "definition": "top/bottom/middle = 该期实际存在的最高/最低/中间分位序号（缺失档不补 0）",
    }

    # ---------------- 3. IC ----------------
    ic_block: dict[str, Any]
    if ic_fac:
        fac_arr = np.concatenate(ic_fac)
        ret_arr = np.concatenate(ic_ret)
        date_arr = np.concatenate(ic_date)
        ic_series = daily_spearman_ic(fac_arr, ret_arr, pd.Series(date_arr))
        sig = ic_significance(ic_series, horizon_days=int(label_days))
        ic_series_clean = pd.Series(ic_series, dtype="float64").dropna()
        ic_block = {
            "ic_mean": _f(sig.get("ic_mean")),
            "ic_std": _f(sig.get("ic_std")),
            "ic_ir": _f(sig.get("ic_ir")),
            "z": _f(sig.get("z")),
            "z_iid": _f(sig.get("z_iid")),
            "n_days": _i(sig.get("n_days") or 0),
            "n_eff_overlap": _f(sig.get("n_eff_overlap")),
            "z_lags": _f(sig.get("z_lags")),
            "z_method": sig.get("z_method"),
            "autocorr_lag1": _f(sig.get("autocorr_lag1")),
            "variance_inflation": _f(sig.get("variance_inflation")),
            "horizon_days": int(label_days),
            "ic_pos_ratio": _f((ic_series_clean > 0).mean())
            if len(ic_series_clean)
            else None,
            "series": [
                {"date": _date_str(d), "value": _f(v)}
                for d, v in ic_series_clean.items()
            ],
        }
    else:
        ic_block = {
            "ic_mean": None,
            "ic_std": None,
            "ic_ir": None,
            "z": None,
            "z_iid": None,
            "n_days": 0,
            "n_eff_overlap": None,
            "z_lags": None,
            "z_method": None,
            "autocorr_lag1": None,
            "variance_inflation": None,
            "horizon_days": int(label_days),
            "ic_pos_ratio": None,
            "series": [],
        }

    # ---------------- 4. turnover（成分重叠代理） ----------------
    overlaps: list[float] = []
    rank_corrs: list[float] = []
    included_dates = sorted(period_returns.keys())
    for prev, cur in zip(included_dates[:-1], included_dates[1:]):
        pm, cm = period_members[prev], period_members[cur]
        for qc, a in pm.items():
            b = cm.get(qc)
            if not a or not b:
                continue
            overlaps.append(len(a & b) / float(len(a)))
        fa, fb = period_factor[prev], period_factor[cur]
        common = fa.index.intersection(fb.index)
        if len(common) >= 3:
            c = _rank_corr(fa.loc[common], fb.loc[common])
            if c is not None:
                rank_corrs.append(c)

    turnover = {
        "membership_overlap_mean": _f(np.mean(overlaps)) if overlaps else None,
        "membership_overlap_n": _i(len(overlaps)),
        "rank_autocorr_lag1_mean": _f(np.mean(rank_corrs)) if rank_corrs else None,
        "rank_autocorr_n": _i(len(rank_corrs)),
        "definition_note": _TURNOVER_NOTE,
    }

    # ---------------- 5. exposure ----------------
    exposure: dict[str, Any] | None
    if exposure_requested and n_dates:
        by_q: dict[str, dict[str, Any]] = {}
        for key in sorted(ind_counts.keys() | cap_values.keys()):
            cnt = ind_counts.get(key, {})
            total = int(sum(cnt.values()))
            top3 = []
            if total:
                for name, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:3]:
                    top3.append({"industry": name, "share": _f(c / float(total))})
            caps = np.array(cap_values.get(key, []), dtype="float64")
            caps = caps[np.isfinite(caps)]
            by_q[str(int(key))] = {
                "industry_top3": top3,
                "industry_share_n": total if total else None,
                "log_cap_mean": _f(caps.mean()) if caps.size else None,
                "log_cap_median": _f(np.median(caps)) if caps.size else None,
                "log_cap_n": _i(caps.size),
            }
        exposure = {
            "by_quantile": by_q,
            "industry_column": INDUSTRY_COL,
            "cap_column": cap_col,
            "exposure_missing": list(exposure_missing),
            "rows_used": _i(exposure_rows),
            "note": "只做描述性画像：不做中性化、不做回归、不拆风格与行业贡献。",
        }
    else:
        exposure = None

    # ---------------- 6. meta ----------------
    meta = {
        "quantiles": int(quantiles),
        "label_days": int(label_days),
        "min_names": int(min_names),
        "n_dates": _i(n_dates),
        "n_rows": _i(n_rows),
        "rows_used": _i(rows_used),
        "dropped_periods": _i(dropped_periods),
        "dropped_rows": _i(dropped_rows),
        "n_quantile_bins": _i(len(frame.columns)),
        "horizon_note": _HORIZON_NOTE,
        "t_hac_note": _T_HAC_NOTE,
        "quantile_note": _QUANTILE_NOTE,
        "turnover_note": _TURNOVER_NOTE,
        "exposure_missing": list(exposure_missing),
    }

    return {
        "quantile_returns": quantile_returns,
        "monotonicity": monotonicity,
        "spread": spread,
        "ic": ic_block,
        "turnover": turnover,
        "exposure": exposure,
        "exposure_missing": list(exposure_missing),
        "meta": meta,
    }
