from __future__ import annotations

"""Brinson 归因：把组合相对基准的超额收益分解为行业配置与个股选择。

输入来自事件引擎回测的每日权重历史（weight_history），
基准取股票池每日有效股票等权。按自然月做一期归因：

  配置效应 = (组合行业权重 - 基准行业权重) × 基准行业收益
  选择效应 = 基准行业权重 × (组合行业收益 - 基准行业收益)
  交互效应 = (组合行业权重 - 基准行业权重) × (组合行业收益 - 基准行业收益)

输出逐月逐行业明细 + 全期行业汇总。

口径约定（缺陷 EP，2026-12-06）：
  * 收益必须是**总回报**口径。面板 close 是未复权原始价，除权除息/送转在 ex-date
    的跳空会被算成真实亏损，于是「个股选择效应」在送转密的票上系统性偏负、
    「行业配置效应」被那几天的假跌幅放大。正解与引擎同一套（§70.52 / 缺陷 EC）：
    板块内区间总回报 = (1 + close 收益率) × r − 1，其中 r = adjfactor[t1] / adjfactor[t0]
    是该月度区间的企业行为倍数（现金分红全额再投资 + 送转扩股合一）。
    **不是** ret·r（缺陷 EM：r 是比值、ret 是收益率，量纲不同，10 转 10 会算成 −100%）。
  * 权重与日期都是**位置**语义（weight_history[i] 对应 dates[i]），价格矩阵是**标签**
    语义。旧实现先 `dates[dates.isin(cal)]` 剔日期、再拿剔完后的位置去索引
    weight_history，同时又用 cal 的位置去取 close_mat[t0]/[t1] —— 任何被剔掉的
    日期都会让权重与价格整体错位，且不报错。现在统一走「label → 位置」映射。
"""

import sys

import numpy as np
import pandas as pd

from .industry import lookup_industry

def _month_edges(dates: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, list[int]]]:
    """按自然月分组：返回 (month_start, 月内索引列表)。"""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, d in enumerate(dates):
        groups.setdefault((d.year, d.month), []).append(i)
    return [(dates[idxs[0]], idxs) for idxs in groups.values()]


def brinson_attribution(
    panel: pd.DataFrame,
    codes: list[str],
    weight_history: list[dict[str, float]],
    dates: pd.DatetimeIndex,
    industry_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按月 Brinson 归因。

    weight_history 与 dates 对齐，每个元素是 {code: 市值权重}。
    industry_map: {code: 行业}。
    返回 (detail, summary)：
    - detail：逐月逐行业明细（month/industry/权重/收益/三效应）
    - summary：全期按行业汇总（效应加总 + 平均权重）
    """
    dates = pd.DatetimeIndex(dates)
    if len(weight_history) != len(dates):
        raise ValueError("weight_history 长度必须与 dates 一致")
    if len(dates) == 0:
        return pd.DataFrame(), pd.DataFrame()
    sub = panel[panel["code"].isin(codes)].copy()
    cal = pd.DatetimeIndex(sorted(sub["date"].unique()))
    close = (sub.pivot_table(index="date", columns="code", values="close",
                             aggfunc="last", observed=True)
             .reindex(cal).sort_index())

    # ── 除权除息倍数矩阵（缺陷 EP 正解，与引擎 §70.52 同一套换算）──
    # adjfactor 是后复权因子（adj_close = close × adjfactor），所以两个日期之间的
    # 比值就是该区间的「企业行为总回报倍数」。停牌会让某些交易日缺行：先 ffill
    # 再取端点比值，跨停牌的累积倍数不会丢。
    adjf = None
    if "adjfactor" in sub.columns:
        _adjf = (sub.pivot_table(index="date", columns="code", values="adjfactor",
                                 aggfunc="last", observed=True)
                 .reindex(index=cal, columns=close.columns))
        if bool(_adjf.notna().any().any()):
            adjf = _adjf
        else:
            print("警告: 归因面板 adjfactor 列全为 NaN，月度收益退回未复权口径"
                  "（除权月会被低估，缺陷 EP）", file=sys.stderr)
    else:
        print("警告: 归因面板无 adjfactor，月度收益按面板价直接计算"
              "（raw 口径下除权月的假跳空会污染配置/选择效应，缺陷 EP；"
              "qfq 口径面板价格已含企业行为，无需该换算）", file=sys.stderr)

    # ── 标签对齐（缺陷 EP）──
    # dates / weight_history 是位置语义，close / adjf 是日期标签语义。旧实现先
    # `dates[dates.isin(cal)]` 再按新位置索引 weight_history，被剔掉的日期会让权重
    # 整体错位；close_mat[t0] 又用 cal 的位置去取，长度不等时同样错位且不报错。
    # 现在 dates 原样保留，价格/因子直接 reindex 到 dates：缺失日整行为 NaN，
    # 该月按「无有效票」跳过，不会静默串行。
    close = close.reindex(dates)
    close_mat = close.to_numpy(dtype=float)
    cols = close.columns.tolist()
    col_idx = {c: i for i, c in enumerate(cols)}
    adjf_mat = None
    if adjf is not None:
        adjf_mat = adjf.reindex(index=dates, columns=cols).ffill().to_numpy(dtype=float)

    # 行业键空间容忍全码/6 位（缺陷 FE）：归因拿到的权重历史代码是 `000001.SZ`，
    # 而 `backend.services.get_industry_map()` 的键是 6 位 ⇒ 直接 dict.get 会
    # 把整张归因表并成一行「其他」。
    _ind_of = {c: (lookup_industry(industry_map, c) or "其他") for c in cols}
    industries = sorted(set(_ind_of.values()))
    detail_rows: list[dict] = []
    # 该行是否至少有一只票有有效价（数据缺失日整行 NaN）：区间的两端只取有价的日子，
    # 否则「月初头两天全池无数据」会把整月吞掉。
    row_has_px = np.isfinite(close_mat) & (close_mat > 0)
    row_any = row_has_px.any(axis=1) if close_mat.size else np.zeros(len(dates), dtype=bool)

    for month_start, idxs in _month_edges(dates):
        idxs_ok = [i for i in idxs if row_any[i]]
        if len(idxs_ok) < 2:
            continue
        t0 = idxs_ok[0]
        t1 = idxs_ok[-1]
        w_p = weight_history[t0]
        if not w_p:
            continue  # 月初空仓，跳过该月
        px0 = close_mat[t0]
        px1 = close_mat[t1]
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = px1 / px0 - 1.0
        valid = np.isfinite(rets) & (px0 > 0)
        if adjf_mat is not None and t1 != t0:
            # 总回报：区间收益 × 区间企业行为倍数，写成 (1+ret)·r − 1（缺陷 EM/EP）
            with np.errstate(divide="ignore", invalid="ignore"):
                cmult = adjf_mat[t1] / adjf_mat[t0]
            cmult = np.where(np.isfinite(cmult) & (cmult > 0.0), cmult, 1.0)
            rets = (1.0 + np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)) * cmult - 1.0
        # 基准：池内有效股票等权
        bench_weights = np.zeros(len(cols))
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        bench_weights[valid] = 1.0 / n_valid

        for ind in industries:
            members = [col_idx[c] for c in cols if _ind_of[c] == ind]
            if not members:
                continue
            # 组合行业权重 / 收益
            cw = sum(w_p.get(cols[k], 0.0) for k in members)
            cw_num = sum(w_p.get(cols[k], 0.0) * (rets[k] if valid[k] else 0.0)
                         for k in members)
            combo_ret = (cw_num / cw) if cw > 0 else 0.0
            # 基准行业权重 / 收益（池内等权）
            bw = float(bench_weights[members].sum())
            bench_ret = float(np.nanmean(np.where(valid[members],
                                                  rets[members], np.nan)))
            if not np.isfinite(bench_ret):
                bench_ret = 0.0
            alloc = (cw - bw) * bench_ret
            select = bw * (combo_ret - bench_ret)
            inter = (cw - bw) * (combo_ret - bench_ret)
            detail_rows.append({
                "month": month_start.strftime("%Y-%m"),
                "industry": ind,
                "combo_weight": cw,
                "bench_weight": bw,
                "combo_ret": combo_ret,
                "bench_ret": bench_ret,
                "allocation": alloc,
                "selection": select,
                "interaction": inter,
                "total": alloc + select + inter,
            })

    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = detail.groupby("industry", as_index=False).agg(
        allocation=("allocation", "sum"),
        selection=("selection", "sum"),
        interaction=("interaction", "sum"),
        total=("total", "sum"),
        avg_combo_weight=("combo_weight", "mean"),
        avg_bench_weight=("bench_weight", "mean"),
    ).sort_values("total", ascending=False).reset_index(drop=True)
    summary["total_pct"] = summary["total"] * 100
    return detail, summary
