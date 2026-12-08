"""metrics 子模块：分位组合评估与选股重合率。"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from alphaagent.factor.metrics._factor_cache import factor_f64
from alphaagent.factor.metrics._label_cache import label_f64

from ._core import COLLAPSE_RATIO_UNAVAILABLE, spearman_ic


def _rebalance_dates(ts_list: list, rebalance: str) -> set:
    """按调仓周期标记调仓日：daily=每日；weekly=每周最后交易日；monthly=每月最后交易日。"""
    if rebalance == "daily":
        return set(ts_list)
    idx = pd.DatetimeIndex(ts_list)
    s = pd.Series(idx, index=idx)
    if rebalance == "weekly":
        groups = [s.groupby([idx.year, idx.isocalendar().week.astype(int)]).max()]
    elif rebalance == "monthly":
        groups = [s.groupby([idx.year, idx.month]).max()]
    else:
        raise ValueError(f"unknown rebalance freq: {rebalance!r}")
    out: set = set()
    for g in groups:
        out.update(g.tolist())
    return out


def topn_selection_overlap(
    factor: pd.Series,
    *,
    time_level: str = "datetime",
    top_n: int | None = None,
    selection_pct: float | None = None,
    rebalance: str = "daily",
) -> float:
    """TopN 选股名单的相邻调仓重合率（纯排名统计，不涉及价格/收益）。

    支持两种选股模式：
    - 固定 N：传 top_n=30 每日选 30 只
    - 动态百分比：传 selection_pct=0.02 每日选前 2%（适配停牌/涨跌停导致的候选池缩放）
    两者都传时以 selection_pct 为准。
    """
    rb_dates = _rebalance_dates(list(factor.groupby(level=time_level, sort=False).groups.keys()), rebalance)
    prev: set[str] | None = None
    overlap_sum = 0.0
    count = 0
    for ts, f_sub in factor.groupby(level=time_level, sort=False):
        if ts not in rb_dates:
            continue
        xf = f_sub.to_numpy(dtype=np.float64, copy=False)
        inst = np.asarray(f_sub.index.get_level_values("instrument"))
        valid = np.isfinite(xf)
        n_valid = int(valid.sum())
        if selection_pct is not None:
            n_pick = max(1, int(np.ceil(n_valid * float(selection_pct))))
        else:
            n_pick = int(top_n or 30)
        if n_valid < max(n_pick, 10):
            continue
        order = np.argsort(-xf[valid], kind="stable")[:n_pick]
        current = set(inst[valid][order].tolist())
        if prev is not None:
            overlap_sum += len(current & prev) / max(len(current), 1)
            count += 1
        prev = current
    return round(overlap_sum / count, 6) if count else float("nan")


def quantile_portfolio_metrics(
    factor: pd.Series,
    label: pd.Series,
    *,
    time_level: str = "datetime",
    n_groups: int = 10,
    min_stocks: int = 30,
    cost_bps: float = 15.0,
    annualization_factor: float = 252.0,
    direction: int | None = None,
    holding_days: int = 1,
    depth_ks: Sequence[int] | None = None,
    eligibility=None,
    depth_only: bool = False,
    buffer_ratio: float = 0.0,
    no_trade_band: float = 0.0,
    _day_slices=None,
    _fast_equal_freq_codes=None,
) -> dict[str, Any]:
    """分位组合评估（纯多头，A 股口径，方向自适应 + 换手计成本）。

    与旧实现的差异：
    - 方向自适应：未显式传 ``direction`` 时按全样本截面 Rank IC 符号选多头侧
      （RankIC>=0 买最高组 Q_N；<0 买最低组 Q1）。``top_group_*`` 键恒指
      多头组合——负 IC 因子不再被系统性判负。
    - 成本按换手计：每日成本 = cost_bps × 单边换手比例（首日建仓计单边全额，
      之后双边），不再每天固定扣全额双边费用。cost_bps=0 时为纯毛值口径。
    - ``monotonicity`` 为方向调整后的单调性（多头侧沿因子方向收益递增为正）；
      未调向的原始高减低单调性见 ``raw_monotonicity``。

    参数 ``direction``：+1 买最高组，-1 买最低组；None 表示自动按 Rank IC 判定。

    方向来源（缺陷 KS，§70.190）：``direction=None`` 用的是**本次评估窗口自己的**全样本
    RankIC 符号 ⇒ 属 in-sample 选择（抽两边更好的那边），与 KR 修掉的 engine gate 旧行为
    同型。读数不变，但**来源随读数返回**：``direction_source`` ∈
    {``in_sample_ic``, ``override``}、``direction_ric``（定方向的那个 RankIC 均值，
    ``override`` 时为 None）、``direction_ric_days``（参与定方向的截面天数）。
    这三个键在**所有返回分支**（可用/塌缩/无数据/depth_only）上都带；需要诚实样本外方向
    的调用方应显式传 ``direction``（例如用 train 段的 RankIC 符号）。

    L1 深度曲线（2026-09 新增，均为追加键，不影响任何既有键的数值）：
    - ``depth_ks``：每期等权持仓只数序列（如 (5, 10, 20, 50, 100)）。传 None
      （默认）不产出深度键，行为与历史完全一致。
    - ``eligibility``：与 factor 行对齐的 bool 数组，True = 该 (date, code) 可入选。
      传入会收窄**全部**计算的候选池（含既有键）——主口径要保持不变时，调用方
      应另起一次 ``depth_only=True`` 的调用只取 ``depth_curve``（见 evaluation
      plugins 的可成交域透镜），不要把掩码传进主调用。
    - ``depth_only``：只算深度曲线（跳过分箱/组均值/单调性），配合
      ``eligibility`` 做可成交域透镜的低成本路径；返回 dict 不含 top_group_*。
    - 输出键 ``depth_curve``：每深度一行 {k, n_periods, avg_names,
      gross_excess_ann, net_excess_ann, sharpe_net, mdd_net,
      avg_rebalance_turnover, cost_annual_pp}，末行 ``k=Q{n_groups}`` 为十分位
      参考行（直接取主口径序列，保证与 top_group_* 逐位一致）。

    P1 换手降低（2026-09 新增，均为追加键，默认 0.0 向后兼容）：
    - ``buffer_ratio``：buffer zone 比例（M = round(N × buffer_ratio)）。调仓日
      老持仓落在 top-(N+M)（最高组 + 次高组）内则保留，空缺从最高组按得分补足。
      默认 0.0 = 严格按 top 组选，行为与历史一致。spec §4.1 默认 0.5。
    - ``no_trade_band``：no-trade band 阈值。调仓日成员变化比例 ≤ band 时不调
      （换手=0，沿用老持仓收益），视为价格漂移范围内的微调。默认 0.0 = 总是调。
      spec §4.2 默认 0.15。
    - 输出键 ``avg_rebalance_side_turnover_raw``（无 buffer/band 原始换手）、
      ``avg_rebalance_side_turnover_buffered_banded``（buffer+band 后换手）、
      ``turnover_reduction_pp``（换手降低百分点）。``avg_daily_side_turnover``
      与 ``avg_rebalance_side_turnover`` 保持原口径——**换手门判据用前者（日频）**，
      后者是每次调仓口径，只作诊断（缺陷 GT，2026-12-09）。

    返回键（供 profile rules 引用）:
      - top_group_annualized_return / top_group_annualized_excess_return
      - top_group_gross_excess_return（未扣成本的费前超额）
      - top_group_sharpe / top_group_excess_sharpe
      - top_group_max_drawdown / monotonicity / raw_monotonicity
      - direction / long_side / avg_daily_side_turnover / group_means
    """
    if not isinstance(factor.index, pd.MultiIndex):
        raise ValueError("quantile_portfolio_metrics 需要 MultiIndex 面板 (datetime, instrument)")
    if time_level not in factor.index.names:
        raise ValueError(f"索引缺少 level={time_level!r}")

    # ── 方向与「方向的来源」（缺陷 KS，§70.190）──
    # 未显式传 direction 时，用**本次评估窗口自己的**全样本截面 RankIC 符号挑多头侧：
    # 这是 in-sample 方向选择（抽「两边里更好的那一边」），与 KR 修掉的 engine gate
    # 旧行为同型。这里不改读数（改了会让存量读数全部失效），只做两件事：
    #   ① 允许显式覆盖（调用方有 train 窗口/有先验方向时必须传）；
    #   ② 把**来源**随读数返回，别让「Q10 多头」与「Q1 空头」在落库后长得一模一样。
    # 键必须在**所有返回分支**上都带（同 DF 的教训：只在成功分支给 ⇒ 门槛侧永远读 None）。
    if direction is None:
        from .ic import cross_sectional_rank_ic
        daily_ric = cross_sectional_rank_ic(factor, label, time_level=time_level, _day_slices=_day_slices)
        ric_vals = daily_ric[np.isfinite(daily_ric.to_numpy(dtype=float, copy=False))]
        direction = 1 if len(ric_vals) == 0 or float(ric_vals.mean()) >= 0 else -1
        _direction_source = "in_sample_ic"
        # 用于定方向的读数值本身也要出去（否则「为什么翻向」无从复核）；无样本时给 None
        _direction_ric = float(ric_vals.mean()) if len(ric_vals) else None
        _direction_ric_days = int(len(ric_vals))
    else:
        _direction_source = "override"
        _direction_ric = None
        _direction_ric_days = 0
    direction = 1 if int(direction) >= 0 else -1
    _direction_keys = {
        "direction_source": _direction_source,
        "direction_ric": _direction_ric,
        "direction_ric_days": _direction_ric_days,
    }

    # ── L1 深度曲线 / 可成交域参数 ──
    _depth_ks: tuple[int, ...] = ()
    if depth_ks:
        _depth_ks = tuple(sorted({int(k) for k in depth_ks if int(k) > 0}))
    elig_all: np.ndarray | None = None
    if eligibility is not None:
        elig_all = np.asarray(eligibility, dtype=bool)
        if elig_all.shape[0] != len(factor):
            raise ValueError(
                f"eligibility 长度 {elig_all.shape[0]} 与 factor 长度 {len(factor)} 不一致"
            )

    net: list[float] = []
    excess: list[float] = []
    gross_excess: list[float] = []
    high_minus_low: list[float] = []
    grp_sum: dict[int, float] = {}
    grp_cnt: dict[int, int] = {}
    n_days = 0

    f_arr_all = factor_f64(factor)
    l_arr_all = label_f64(label)
    inst_all = np.asarray(factor.index.get_level_values("instrument"))
    # 调用方传了预计算切片函数就用它（包装层 __init__.py:250 自动注入模块级
    # _day_slices，identity-cached on id(index)）；否则 slices=None 走 fallback
    # groupby 路径。f_arr_all/l_arr_all 已是 float64 视图，两条路径都直接复用。
    slices = _day_slices(factor.index, time_level) if _day_slices else None

    def _quantile_portfolio_day(xf, yl, inst, el):
        mask = np.isfinite(xf) & np.isfinite(yl)
        if el is not None:
            mask &= el
        if int(mask.sum()) < max(min_stocks, n_groups):
            return None
        fac, ret, names = xf[mask], yl[mask], inst[mask]
        bins = _fast_equal_freq_codes(fac, n_groups) if _fast_equal_freq_codes else None
        if bins is None:
            try:
                bins = pd.qcut(fac, n_groups, labels=False, duplicates="drop")
            except ValueError:
                bins = pd.qcut(pd.Series(fac).rank(method="first"), n_groups, labels=False, duplicates="drop")
        b = np.asarray(bins, dtype=float)
        # 实际分出的组数：qcut(duplicates='drop') 在离散值扎堆时丢弃重复边界，
        # 组数会少于请求的 n_groups——低离散度因子的十分位组合指标会失真
        # （实测 VPIN 类因子每天截面仅 10~45 个唯一值，10 组被塌缩成 2~5 组，
        #   annualized_return 虚高到 20 倍、max_drawdown/超额相互矛盾）。
        k = int(np.nanmax(b)) + 1 if np.isfinite(b).any() else 0
        return fac, ret, names, b, k

    if slices is not None:
        bounds, day_vals = slices
        day_iter = list(zip(day_vals.tolist(), bounds[:-1].tolist(), bounds[1:].tolist()))
    else:
        day_iter = None
    if day_iter is not None:
        grouped_days = (
            (ts, f_arr_all[st:en], l_arr_all[st:en], inst_all[st:en],
             None if elig_all is None else elig_all[st:en])
            for ts, st, en in day_iter
        )
    else:
        elig_series = (
            pd.Series(elig_all, index=factor.index) if elig_all is not None else None
        )
        grouped_days = (
            (ts,
             f_sub.to_numpy(dtype=np.float64, copy=False),
             label.xs(ts, level=time_level).to_numpy(dtype=np.float64, copy=False),
             np.asarray(f_sub.index.get_level_values("instrument")),
             None if elig_series is None
             else elig_series.xs(ts, level=time_level).to_numpy(dtype=bool))
            for ts, f_sub in factor.groupby(level=time_level, sort=False)
        )

    # label 名义持有期 > 1 时，组合净值按持有期节奏调仓复利（如 label_20d →
    # 每 20 个交易日调仓一次）。否则 20 日收益被逐日重叠计入 20 次：年化/回撤/
    # 夏普全部失真（实测 fundamental 档年化虚高 ~20 倍、回撤虚高至 99%）。
    # 注意：avg_daily_side_turnover 保持日频口径不变（stage_one 换手门的输入，
    # 语义与历史一致）；多日 label 的真实调仓成本由 engine_gate 按档位频率裁决。
    hold = max(1, int(holding_days))
    nav_annualization = annualization_factor / hold
    day_index = -1
    nav_prev_members: set | None = None
    nav_prev_members_raw: set | None = None  # 严格 top 组跟踪（raw 口径）
    nav_turnover_sum = 0.0
    nav_turnover_sum_raw = 0.0  # 无 buffer/band 的原始 nav 换手（对比口径）
    nav_n_days = 0
    daily_prev_members: set | None = None
    daily_turnover_sum = 0.0
    collapse_days = 0
    processed_days = 0

    def _compound_ann(series: list[float]) -> float:
        arr = np.asarray(series, dtype=np.float64)
        if np.any(arr <= -1.0):
            return float("nan")
        # nav_annualization 已按持有期缩放（label_20d → 每期 20 个交易日）
        return float(np.prod(1.0 + arr) ** (nav_annualization / len(arr)) - 1.0)

    def _sharpe(series: list[float]) -> float:
        arr = np.asarray(series, dtype=np.float64)
        std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
        if std > 0 and np.isfinite(std):
            return float(arr.mean() / std * math.sqrt(nav_annualization))
        return float("nan")

    def _max_drawdown(series: list[float]) -> float:
        arr = np.asarray(series, dtype=np.float64)
        nav = np.cumprod(1.0 + arr)
        running_max = np.maximum.accumulate(nav)
        drawdowns = 1.0 - nav / running_max
        return float(drawdowns.max()) if len(drawdowns) else float("nan")

    # ── L1 深度曲线累计器：同池同成本，只改持仓深度 ──
    depth_net: dict[int, list] = {dk: [] for dk in _depth_ks}
    depth_exc: dict[int, list] = {dk: [] for dk in _depth_ks}
    depth_gross: dict[int, list] = {dk: [] for dk in _depth_ks}
    depth_turn: dict[int, float] = {dk: 0.0 for dk in _depth_ks}
    depth_names: dict[int, float] = {dk: 0.0 for dk in _depth_ks}
    depth_prev: dict[int, set | None] = {dk: None for dk in _depth_ks}

    def _depth_accumulate(fac, ret, names, universe_ret) -> None:
        order = np.argsort(fac if direction < 0 else -fac, kind="stable")
        n_pool = int(len(fac))
        for dk in _depth_ks:
            kk = dk if dk < n_pool else n_pool
            sel_idx = order[:kk]
            sel_names = names[sel_idx]
            d_ret = float(ret[sel_idx].mean())
            d_prev = depth_prev[dk]
            if d_prev is None:
                d_side = 1.0  # 建仓：单边买入
            else:
                d_side = 2.0 * len(set(sel_names.tolist()) - d_prev) / max(kk, 1)
            depth_prev[dk] = set(sel_names.tolist())
            depth_turn[dk] += d_side
            depth_names[dk] += kk
            d_cost = cost_bps / 10_000.0 * d_side
            depth_net[dk].append(d_ret - d_cost)
            depth_exc[dk].append((d_ret - universe_ret) - d_cost)
            depth_gross[dk].append(d_ret - universe_ret)

    def _build_depth_curve(include_ref: bool) -> list[dict] | None:
        if not _depth_ks:
            return None
        rows: list[dict] = []
        for dk in _depth_ks:
            dn, de, dg = depth_net[dk], depth_exc[dk], depth_gross[dk]
            if not dn:
                continue
            ge, ne = _compound_ann(dg), _compound_ann(de)
            rows.append({
                "k": int(dk),
                "n_periods": int(len(dn)),
                "avg_names": round(depth_names[dk] / max(len(dn), 1), 1),
                "gross_excess_ann": ge,
                "net_excess_ann": ne,
                "sharpe_net": _sharpe(de),
                "mdd_net": _max_drawdown(dn),
                "avg_rebalance_turnover": round(depth_turn[dk] / max(len(dn), 1), 4),
                "cost_annual_pp": (
                    round((ge - ne) * 100.0, 4)
                    if np.isfinite(ge) and np.isfinite(ne) else None
                ),
            })
        if include_ref and net:
            ge, ne = _compound_ann(gross_excess), _compound_ann(excess)
            rows.append({
                "k": f"Q{n_groups}",
                "n_periods": int(nav_n_days),
                "avg_names": None,
                "gross_excess_ann": ge,
                "net_excess_ann": ne,
                "sharpe_net": _sharpe(excess),
                "mdd_net": _max_drawdown(net),
                "avg_rebalance_turnover": round(nav_turnover_sum / max(nav_n_days, 1), 4),
                "cost_annual_pp": (
                    round((ge - ne) * 100.0, 4)
                    if np.isfinite(ge) and np.isfinite(ne) else None
                ),
            })
        return rows or None

    for ts, xf, yl, inst, el in grouped_days:
        day_index += 1
        if depth_only:
            # 只算深度曲线：跳过分箱/组均值/单调性，rebalance 日做一次 argsort
            mask = np.isfinite(xf) & np.isfinite(yl)
            if el is not None:
                mask &= el
            if int(mask.sum()) < max(min_stocks, n_groups):
                continue
            fac, ret, names = xf[mask], yl[mask], inst[mask]
            universe_ret = float(ret.mean())
            processed_days += 1
            n_days += 1
            if day_index % hold != 0:
                continue
            _depth_accumulate(fac, ret, names, universe_ret)
            nav_n_days += 1
            continue
        prepared = _quantile_portfolio_day(xf, yl, inst, el)
        if prepared is None:
            continue
        fac, ret, names, b, k = prepared
        processed_days += 1
        if not np.isfinite(b).any() or k <= 0:
            # qcut 全 NaN（整天同值，drop 后无区间）→ 同属离散度不足
            collapse_days += 1
            continue
        # 分箱塌缩（实际组数 < 请求组数）的天：十分位边界已失真，跳过该天——
        # 不进净值/换手/组均值累计，并计数（结尾判定整体是否可用）。
        if k < n_groups:
            collapse_days += 1
            continue
        long_bin = k - 1 if direction >= 0 else 0
        short_bin = 0 if direction >= 0 else k - 1
        long_mask_arr = b == long_bin
        if not long_mask_arr.any():
            continue

        members = set(names[long_mask_arr].tolist())

        # ── P1-1 Buffer Zone：老持仓在 top-(N+M) 内则保留，空缺从 top-N 补足 ──
        # N = len(top 组)，M = round(N * buffer_ratio)。buffer 扩展到次高组
        # （long_bin ± 1），老持仓落在次高组也保留，空缺从最高组按得分补。
        # buffer_ratio=0 时 members_buffered == members（向后兼容）。
        members_buffered = members
        if buffer_ratio > 0.0 and nav_prev_members is not None and k >= 2:
            n_top = len(members)
            m_buf = int(round(n_top * float(buffer_ratio)))
            if m_buf > 0:
                # 扩展候选：最高组 + 次高组（buffer 区）
                buf_bin = long_bin - 1 if direction >= 0 else long_bin + 1
                if 0 <= buf_bin < k:
                    buf_mask = b == buf_bin
                    if buf_mask.any():
                        buf_names = set(names[buf_mask].tolist())
                        # 老持仓 ∩ (top + buffer) 保留
                        kept = nav_prev_members & (members | buf_names)
                        # 空缺从 top-N（最高组）补足，按原 members 顺序
                        deficit = n_top - len(kept)
                        if deficit > 0:
                            refill = list(members - kept)[:deficit]
                            kept = kept | set(refill)
                        members_buffered = kept if len(kept) > 0 else members

        def _bin_mean(idx: int) -> float:
            sel = b == idx
            return float(ret[sel].mean()) if sel.any() else float("nan")

        # long_ret 用 buffer 后的实际持仓成员计算（buffer 保留的票可能不在最高组）
        long_ret = float(ret[np.isin(names, list(members_buffered))].mean()) if members_buffered else float("nan")
        universe_ret = float(ret.mean())
        high_ret, low_ret = _bin_mean(k - 1), _bin_mean(0)
        if np.isfinite(high_ret) and np.isfinite(low_ret):
            high_minus_low.append(high_ret - low_ret)

        # 组合净值：仅在调仓日（每 hold 个交易日）复利一次
        # 日度换手（信息性，口径与历史一致：stage_one 换手门继续按日换手解读）
        if daily_prev_members is None:
            daily_side = 1.0
        else:
            daily_side = 2.0 * len(members - daily_prev_members) / max(len(members), 1)
        daily_turnover_sum += daily_side
        daily_prev_members = members

        if day_index % hold != 0:
            for g in range(k):
                sel = b == g
                if sel.any():
                    key = g + 1
                    grp_sum[key] = grp_sum.get(key, 0.0) + float(ret[sel].sum())
                    grp_cnt[key] = grp_cnt.get(key, 0) + int(sel.sum())
            n_days += 1
            continue

        # ── P1-2 No-Trade Band：成员变化比例 ≤ band 则不调（换手=0，沿用老持仓）──
        # no_trade_band=0 时总是调（向后兼容）。band 基于"成员变化比例"
        # （等权组合下 ≈ 权重偏离），变化 ≤ band 视为价格漂移范围内的微调，不交易。
        if nav_prev_members is None:
            nav_side = 1.0  # 建仓：单边买入
            nav_members_today = members_buffered
        else:
            changed_ratio = len(members_buffered - nav_prev_members) / max(len(members_buffered), 1)
            if no_trade_band > 0.0 and changed_ratio <= no_trade_band:
                # band 内不调：换手=0，净值用老持仓收益
                nav_side = 0.0
                nav_members_today = nav_prev_members
                # long_ret 重算为老持仓当日收益
                old_ret = ret[np.isin(names, list(nav_prev_members))]
                long_ret = float(old_ret.mean()) if len(old_ret) > 0 else long_ret
            else:
                nav_side = 2.0 * changed_ratio  # 双边
                nav_members_today = members_buffered
        # raw 口径：无 buffer/band 的原始换手（用严格 top 组 members）
        if nav_prev_members_raw is None:
            nav_side_raw = 1.0
        else:
            changed_raw = len(members - nav_prev_members_raw) / max(len(members), 1)
            nav_side_raw = 2.0 * changed_raw
        nav_turnover_sum_raw += nav_side_raw
        nav_prev_members_raw = members
        nav_turnover_sum += nav_side
        nav_prev_members = nav_members_today
        day_cost = cost_bps / 10_000.0 * nav_side

        net.append(long_ret - day_cost)
        excess.append((long_ret - universe_ret) - day_cost)
        gross_excess.append(long_ret - universe_ret)

        if _depth_ks:
            _depth_accumulate(fac, ret, names, universe_ret)

        for g in range(k):
            sel = b == g
            if sel.any():
                key = g + 1
                grp_sum[key] = grp_sum.get(key, 0.0) + float(ret[sel].sum())
                grp_cnt[key] = grp_cnt.get(key, 0) + int(sel.sum())
        n_days += 1
        nav_n_days += 1

    if depth_only:
        # depth_only 模式：只产出深度曲线（无 top_group_* 键）
        curve = _build_depth_curve(include_ref=False)
        if not curve:
            return {
                "n_groups": int(n_groups),
                "available": False,
                "error": "insufficient_data",
                "direction": direction,
                "depth_only": True,
                **_direction_keys,
            }
        return {
            "n_groups": int(n_groups),
            "available": True,
            "direction": direction,
            "long_side": f"Q{n_groups}" if direction >= 0 else "Q1",
            "cost_model": "per_rebalance_turnover",
            "cost_bps_per_side": float(cost_bps),
            "holding_days": hold,
            "n_periods": int(nav_n_days),
            "depth_only": True,
            "depth_curve": curve,
            **_direction_keys,
        }

    if n_days == 0:
        # 有处理过天数但全部塌缩 → 低离散度因子，分位组合不可用
        if processed_days > 0:
            return {
                "n_groups": int(n_groups),
                "available": False,
                "error": "insufficient_distinct_values",
                "collapse_ratio": round(collapse_days / processed_days, 4),
                "direction": direction,
                "long_side": f"Q{n_groups}" if direction >= 0 else "Q1",
                "message": (
                    f"因子截面离散度不足：{processed_days} 天中 {collapse_days} 天因分箱塌缩跳过"
                    f"（每天唯一值少于 {n_groups} 组，等频十分位退化），分位组合指标不可信。"
                    "请改用 IC/ICIR 口径评估，或先对因子做连续化变换（如截面 rank 后再平滑）。"
                ),
                **_direction_keys,
            }
        return {
            "n_groups": int(n_groups),
            "available": False,
            "error": "insufficient_data",
            "direction": direction,
            **_direction_keys,
        }

    # 分箱塌缩天数占比过高 → 整体不可用（多数天十分位已失真，top_group_* 会自相矛盾）
    # 阈值为 50%：过半交易日无法稳定分箱，说明因子离散度结构性地不足。
    if processed_days > 0 and collapse_days / processed_days > COLLAPSE_RATIO_UNAVAILABLE:
        return {
            "n_groups": int(n_groups),
            "available": False,
            "error": "insufficient_distinct_values",
            "collapse_ratio": round(collapse_days / processed_days, 4),
            "direction": direction,
            "long_side": f"Q{n_groups}" if direction >= 0 else "Q1",
            "message": (
                f"因子截面离散度不足：{collapse_days}/{processed_days} 天因分箱塌缩跳过"
                f"（每天唯一值少于 {n_groups} 组），等频十分位组合指标不可信。"
                "请改用 IC/ICIR 口径评估，或先对因子做连续化变换。"
            ),
            **_direction_keys,
        }

    grp_keys = sorted(grp_sum)
    group_means_vals = np.array([grp_sum[k2] / grp_cnt[k2] for k2 in grp_keys], dtype=np.float64)
    raw_monotonicity = float("nan")
    if len(group_means_vals) >= 3:
        ranks_g = np.arange(1, len(group_means_vals) + 1, dtype=np.float64)
        raw_monotonicity = float(spearman_ic(ranks_g, group_means_vals, min_pairs=3))

    return {
        "n_groups": int(n_groups),
        "available": True,
        "direction": direction,
        "long_side": f"Q{n_groups}" if direction >= 0 else "Q1",
        **_direction_keys,
        "cost_model": "per_rebalance_turnover",
        "cost_bps_per_side": float(cost_bps),
        "holding_days": hold,
        # 日频换手：口径与历史一致（stage_one 换手门的输入）
        "avg_daily_side_turnover": round(daily_turnover_sum / max(n_days, 1), 4),
        # 调仓日换手（每 hold 个交易日一次的真实调仓成本）——原口径（无 buffer/band）
        # 因子层门槛（stage_one/two）继续用此口径，buffer/band 只影响信息性字段 + 净值序列
        "avg_rebalance_side_turnover": round(nav_turnover_sum_raw / max(nav_n_days, 1), 4),
        # ── P1-1/P1-2 buffer zone + no-trade band 信息性字段 ──
        # buffer_ratio=0 且 no_trade_band=0 时，buffered/banded == raw == rebalance（向后兼容）
        "buffer_ratio": float(buffer_ratio),
        "no_trade_band": float(no_trade_band),
        "avg_rebalance_side_turnover_raw": round(nav_turnover_sum_raw / max(nav_n_days, 1), 4),
        "avg_rebalance_side_turnover_buffered_banded": round(nav_turnover_sum / max(nav_n_days, 1), 4),
        "turnover_reduction_pp": round(
            (nav_turnover_sum_raw - nav_turnover_sum) / max(nav_n_days, 1), 4
        ),
        "n_rebalances": int(nav_n_days),
        "n_days": int(n_days),
        # 分箱塌缩天数占比（0 = 每天都能切满 n_groups 组）。**所有分支都必须带这个键**：
        # 此前只在「已判不可用」的两个分支返回，成功分支不带 —— 于是 delivery_checker
        # 与 eval 预筛声明的 >0.30 门槛在 (0.30, 0.50] 区间永远拿到 None，
        # 实际生效阈值退化成 0.50（2026-12-05 定位，缺陷 DF）。带上真值后 30% 门槛
        # 才第一次真正可触发；现有 152 池里落在 (0.30, 0.50] 的因子为 0 个，无追溯影响。
        "collapse_ratio": (
            round(collapse_days / processed_days, 4) if processed_days > 0 else None
        ),
        "top_group_annualized_return": _compound_ann(net),
        "top_group_annualized_excess_return": _compound_ann(excess),
        "top_group_gross_excess_return": _compound_ann(gross_excess),
        "top_group_sharpe": _sharpe(net),
        "top_group_excess_sharpe": _sharpe(excess),
        "top_group_max_drawdown": _max_drawdown(net),
        "top_group_daily_mean": float(np.mean(net)) if net else float("nan"),
        "bottom_group_gross_annualized_return": (
            _compound_ann([-v for v in high_minus_low])
            if direction >= 0 else _compound_ann(list(high_minus_low))
        ),
        "group_means": {int(k2): float(grp_sum[k2] / grp_cnt[k2]) for k2 in grp_keys},
        "monotonicity": (
            float(direction * raw_monotonicity) if np.isfinite(raw_monotonicity) else float("nan")
        ),
        "raw_monotonicity": raw_monotonicity,
        "spread_daily_mean": float(np.mean(high_minus_low)) if high_minus_low else float("nan"),
        "spread_annualized": _compound_ann(high_minus_low) if high_minus_low else float("nan"),
        # ── L1 追加键：深度曲线（depth_ks=None 时为 None，既有键零变化）──
        "depth_curve": _build_depth_curve(include_ref=True),
        "depth_curve_note": (
            f"同标签同成本，仅持仓深度不同（k=每期等权持仓只数；Q{n_groups}=十分位参考行，"
            "与 top_group_* 同序列）。top-k 相对 Q10 崩掉 = alpha 集中在极端尾部/深度问题，"
            "即引擎 top_pct 小组合口径缺口的主要来源。"
        ) if _depth_ks else None,
    }
