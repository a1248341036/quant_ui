# -*- coding: utf-8 -*-
"""风格状态插件：恒载 canonical ``style_state``（市场级每日枚举）。

供给 Panel 的 ``style_state`` 列（``state_conditional_ic`` 的输入，spec
§3.4.1）。背景（2026-10-14 P1）：``rotation_policy.report_state_metrics``
挂载的状态条件 IC 因数据端从无任何插件产出 ``style_state`` 而整晚静默
返回 ``_missing_state``（零日志），风格轮动指标从未算过。

口径与 ``scripts/rotation_phase1_validation.py`` 的 canonical 基线同源
（``core/rotation/style_regime``）：

- size 维         ：``float_cap`` 截面 log 中位数的日变化率（市值中枢扩张/收缩）
- value_growth 维 ：风格日收益 ``value - growth``（价值-成长价差）

状态枚举 ``SMALL_VALUE / SMALL_GROWTH / LARGE_VALUE / LARGE_GROWTH / UNKNOWN``
（数值码 1/2/3/4，UNKNOWN→NaN）。无前视纪律由 style_regime 保证（T 日只用
``(T-window, T-1]`` 及以前数据）。

实现说明：本插件是辅助插件（priority=70），只按 ``start/end`` 从
``stock_daily_wide``（行情/市值/估值）与 ``express``（业绩快报 ``exp_roe``
作成长代理）重算市场级每日状态，并广播到每个标的。重算时把起点锚定到
``STYLE_STATE_ANCHOR``（与 canonical 基线 v10 面板/validation ``--start``
同源，2020-01-01 起），输出裁回 ``[start, end]``；expanding 分位是原点依赖
的，固定锚点才能保证跨 run 幂等、且短窗口 run 头部状态与全历史 canonical
口径一致（动态"start 回退 N 天"会随 run 起点漂移，已实测非单调，弃用）。
``style_state`` 不属任何数据面（``_column_facets`` 为空），由 cnequity 的
恒载列机制保证聚焦 run 也加载。
"""

from __future__ import annotations

import gc
import logging
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from alphaagent.data.adapters.cnequity import bse_excluded_prefixes
from alphaagent.data.adapters.registry import DataSourcePlugin
from core.performance import total_return_close
from core.risk_model import build_exposures, factor_returns
from core.rotation.compiler import compile_design
from core.rotation.style_regime import canonical_design, compute_states

logger = logging.getLogger(__name__)

# 风格暴露的滚动窗口（天）：与 rotation_phase1_validation --style-window 缺省一致。
STYLE_WINDOW_DAYS = 20
# 状态判定起点锚点：canonical 权威（rotation_phase1_validation 默认
# ``--start 2020-01-01``，v10 缓存面板 2020-01-02 起）从该起点做 expanding
# 分位。插件必须从同一锚点重算才能与权威口径一致——expanding 分位值依赖
# 原点，任何随 run 的 start 漂移的回退都会让同一交易日的状态跨 run 不一致
# （实测：回退 200/400/600 日历天与长窗一致率 15.5%/94.8%/74.1%，非单调）。
STYLE_STATE_ANCHOR = "2020-01-01"

# 状态枚举 → Panel 数值码（float 编码，对齐 industry_sw_l1 的离散码风格；
# UNKNOWN 不在表内 → map 后 NaN，评估端按 NaN 剔除暖机段，不参与状态条件 IC）。
_STATE_CODES: dict[str, float] = {
    "SMALL_VALUE": 1.0,
    "SMALL_GROWTH": 2.0,
    "LARGE_VALUE": 3.0,
    "LARGE_GROWTH": 4.0,
}

# 进程内缓存 1D 市场级状态序列（~1,600 行，<100KB），不常驻 7 年 (date, code) 网格。
# compute_states 为严格因果（shift(1) + expanding），cached_end >= target_end 时直接
# 切片复用，彻底避免分批构建每批重算 4~7 年宽表回归。
_STATE_CACHE: dict[
    tuple[str, str | None, str | None],
    tuple[str | None, pd.Series],
] = {}
_END_HINT: str | None = None
_STYLE_CHUNK_DAYS = 250
_STYLE_OVERLAP_DAYS = 30


def set_end_hint(end: str | None) -> None:
    """提示后续批处理的最大结束日，使首次计算即可覆盖整段并供全部批次复用。"""
    global _END_HINT
    _END_HINT = str(end) if end else None


def clear_state_cache() -> None:
    """清空进程内 style_state 缓存（测试或切换数据源时使用）。"""
    _STATE_CACHE.clear()


def _load_swd_polars(
    *,
    start: str | None,
    end: str | None,
    columns: list[str],
    cne_root: str | None = None,
    cne_config: str | None = None,
) -> pl.DataFrame:
    from . import stock_daily_wide as _swd_mod

    # 兼容单测 monkeypatch stock_daily_wide.load（生产路径走 Polars 直读裁剪列）
    if getattr(_swd_mod.load, "__module__", "") != _swd_mod.__name__:
        raw_pd = _swd_mod.load(
            "stock_daily_wide", start=start, end=end,
            cne_root=cne_root, cne_config=cne_config,
        )
        if raw_pd is None or raw_pd.empty:
            raise ValueError(f"style_state: stock_daily_wide 空 (start={start}, end={end})")
        df = pl.from_pandas(raw_pd)
    else:
        from cnequity.query.reader import load as cne_load

        from ._pitlib import load_cne_config

        cfg = load_cne_config(
            cne_root, cne_config,
            default_root=_swd_mod._CNE_ROOT,
            default_config=_swd_mod._CNE_CONFIG,
        )
        df = cne_load("stock_daily_wide", start=start, end=end, config=cfg)
        if df is None or df.is_empty():
            raise ValueError(f"style_state: stock_daily_wide 空 (start={start}, end={end})")
    keep = [c for c in columns if c in df.columns]
    out = df.select(keep)
    _bse = bse_excluded_prefixes()
    if _bse and "ts_code" in out.columns:
        out = out.filter(
            ~pl.any_horizontal([pl.col("ts_code").cast(pl.Utf8).str.starts_with(p) for p in _bse])
        )
    return out


def _compute_market_state_chunked(
    *,
    eff_start_str: str,
    end: str | None,
    cne_root: str | None = None,
    cne_config: str | None = None,
    style_window: int = STYLE_WINDOW_DAYS,
) -> pd.Series:
    """按交易日分块计算 canonical carrier（每块 250 日 + 30 日左重叠），再一次性 expanding 判状态。

    数学等价性：build_exposures / factor_returns 为纯逐日横截面操作，滚动暴露窗口
    为 style_window（默认 20）日，size_proxy 为 1 日 pct_change，因此分块保留足够左重叠后
    拼接 1D carrier 再 compute_states，与整段一次性计算严格一致，但峰值 RSS 从 8.6~17GB
    降至 ~1.2GB 且不随历史长度线性膨胀。
    """
    from .express import load as _exp_load

    req_cols = ["trade_date", "ts_code", "close", "amount", "turnover_rate", "circ_mv", "pb", "adjfactor"]
    # 先只读交易日历列确定分块边界，避免把 4~7 年全列宽表一次性常驻内存
    cal_pl = _load_swd_polars(
        start=eff_start_str, end=end, columns=["trade_date"],
        cne_root=cne_root, cne_config=cne_config,
    )
    has_adj = True
    all_dates = sorted(cal_pl["trade_date"].cast(pl.Date).unique().to_list())
    del cal_pl
    if not all_dates:
        raise ValueError(f"style_state: 无可用交易日 (start={eff_start_str}, end={end})")

    exp_pd = _exp_load("express", start=eff_start_str, end=end)
    if exp_pd is not None and not exp_pd.empty:
        exp_pl = pl.from_pandas(
            exp_pd[["trade_date", "ts_code", "exp_roe"]]
        ).with_columns(pl.col("trade_date").cast(pl.Date)).unique(
            subset=["trade_date", "ts_code"], keep="first"
        )
    else:
        exp_pl = None
    del exp_pd

    overlap = max(_STYLE_OVERLAP_DAYS, style_window + 5)
    carrier_parts: list[pd.DataFrame] = []
    warned_no_adj = False

    for i in range(0, len(all_dates), _STYLE_CHUNK_DAYS):
        keep_start = all_dates[i]
        keep_end = all_dates[min(i + _STYLE_CHUNK_DAYS - 1, len(all_dates) - 1)]
        load_start = all_dates[max(0, i - overlap)]

        sub_pl = _load_swd_polars(
            start=load_start.isoformat(), end=keep_end.isoformat(), columns=req_cols,
            cne_root=cne_root, cne_config=cne_config,
        )
        if not {"trade_date", "ts_code", "close"} <= set(sub_pl.columns):
            raise ValueError(
                "style_state: stock_daily_wide 缺列 "
                f"{sorted({'trade_date', 'ts_code', 'close'} - set(sub_pl.columns))}"
            )
        has_adj = "adjfactor" in sub_pl.columns
        if not has_adj and not warned_no_adj:
            logger.warning(
                "style_state adapter: stock_daily_wide 缺 adjfactor 列 → "
                "mom20/vol20/截面收益退回原始价口径，除权除息日的状态判定会被污染"
            )
            warned_no_adj = True
        sub_pl = sub_pl.with_columns(pl.col("trade_date").cast(pl.Date)).unique(
            subset=["trade_date", "ts_code"], keep="first"
        )
        if exp_pl is not None:
            exp_sub = exp_pl.filter(
                (pl.col("trade_date") >= load_start) & (pl.col("trade_date") <= keep_end)
            )
            sub_pl = sub_pl.join(exp_sub, on=["trade_date", "ts_code"], how="left")
            del exp_sub
        else:
            sub_pl = sub_pl.with_columns(pl.lit(None, dtype=pl.Float64).alias("exp_roe"))

        sub_pd = sub_pl.sort(["trade_date", "ts_code"]).to_pandas()
        del sub_pl
        sub_pd["trade_date"] = pd.to_datetime(sub_pd["trade_date"])

        def _pivot(col: str) -> pd.DataFrame:
            return sub_pd.pivot(index="trade_date", columns="ts_code", values=col).sort_index()

        close = _pivot("close").astype(np.float64)
        amount = _pivot("amount").reindex(index=close.index, columns=close.columns).astype(np.float64)
        turnover = _pivot("turnover_rate").reindex(index=close.index, columns=close.columns).astype(np.float64)
        float_cap = _pivot("circ_mv").reindex(index=close.index, columns=close.columns).astype(np.float64)
        pb = _pivot("pb").reindex(index=close.index, columns=close.columns).astype(np.float64)
        roe = _pivot("exp_roe").reindex(index=close.index, columns=close.columns).astype(np.float64)
        adjfactor = _pivot("adjfactor") if has_adj else None
        del sub_pd

        px = total_return_close(close, adjfactor)
        part_carrier = _style_carrier(
            px, amount, turnover, float_cap, pb, roe, style_window=style_window
        )
        del close, amount, turnover, float_cap, pb, roe, adjfactor, px
        part_carrier = part_carrier.loc[
            (part_carrier.index >= pd.Timestamp(keep_start))
            & (part_carrier.index <= pd.Timestamp(keep_end))
        ]
        carrier_parts.append(part_carrier)
        gc.collect()

    del exp_pl
    carrier = pd.concat(carrier_parts).sort_index()
    compiled = compile_design(canonical_design(), mode="technical")
    states = compute_states(compiled, carrier).states
    market_state = states.map(_STATE_CODES).astype(np.float64).rename("style_state")
    market_state.index = pd.DatetimeIndex(pd.to_datetime(market_state.index).normalize())
    return market_state


def precompute_states(
    *,
    start: str | None = None,
    end: str | None = None,
    cne_root: str | None = None,
    cne_config: str | None = None,
) -> pd.Series:
    """预计算并缓存市场级 style_state 1D 序列，返回该 Series。"""
    anchor_ts = pd.Timestamp(STYLE_STATE_ANCHOR)
    start_ts = pd.Timestamp(start) if start else None
    eff_start = (start_ts if start_ts is not None and start_ts < anchor_ts
                 else anchor_ts)
    eff_start_str = eff_start.strftime("%Y-%m-%d")
    cache_key = (eff_start_str, cne_root, cne_config)

    cached = _STATE_CACHE.get(cache_key)
    if cached is not None:
        cached_end, market_state = cached
        if cached_end is None or (end is not None and cached_end >= end):
            return market_state

    target_end = end
    if _END_HINT is not None and (target_end is None or _END_HINT > target_end):
        target_end = _END_HINT
    market_state = _compute_market_state_chunked(
        eff_start_str=eff_start_str,
        end=target_end,
        cne_root=cne_root,
        cne_config=cne_config,
    )
    _STATE_CACHE.clear()
    _STATE_CACHE[cache_key] = (target_end, market_state)
    return market_state

PLUGIN = DataSourcePlugin(
    name="style_state",
    dataset="style_state",  # 非单一 CNE 数据集，load 内自行拼装
    join_keys=("trade_date", "symbol"),
    datetime_key="trade_date",
    instrument_key="symbol",
    column_map={"style_state": "style_state"},
    priority=70,
)


def _align(wide: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """把宽表重排到参考宽表 (行=交易日, 列=标的) 的完整网格。"""
    return wide.reindex(index=ref.index, columns=ref.columns).astype(np.float64)


def _style_carrier(
    px: pd.DataFrame,
    amount: pd.DataFrame,
    turnover: pd.DataFrame,
    float_cap: pd.DataFrame,
    pb: pd.DataFrame,
    roe: pd.DataFrame,
    *,
    style_window: int = STYLE_WINDOW_DAYS,
) -> pd.DataFrame:
    """由**已对齐**的宽表算 canonical carrier（纯函数，``px`` 须已在目标计价坐标）。

    返回列 ``size_proxy`` / ``value_growth_spread``，索引 = 交易日。
    调用方负责把 ``px`` 换到总回报坐标（``total_return_close``）——本函数只管
    "给定价格矩阵算风格收益"，不猜坐标，便于单测直接对撞两种坐标下的 carrier。
    """
    minp = max(5, style_window // 2)
    am20 = amount.rolling(style_window, min_periods=minp).mean()
    turn20 = turnover.rolling(style_window, min_periods=minp).mean()
    mom20 = px / px.shift(style_window) - 1.0
    vol20 = px.pct_change(fill_method=None).rolling(style_window, min_periods=minp).std()

    X, names = build_exposures(
        px.to_numpy(dtype=float),  # close 位置只用于取 (T, K) 形状
        am20.to_numpy(dtype=float),
        turn20.to_numpy(dtype=float),
        mom20.to_numpy(dtype=float),
        vol20.to_numpy(dtype=float),
        pb=pb.to_numpy(dtype=float),
        growth=roe.to_numpy(dtype=float),  # exp_roe 作成长代理（同 validation）
        industry_map=None,
        codes=list(px.columns),
    )
    rets = px.pct_change(fill_method=None).to_numpy(dtype=float)
    beta, _ = factor_returns(rets, X)
    del X, rets, am20, turn20, mom20, vol20
    style_beta = pd.DataFrame(beta, index=px.index, columns=names)
    if not {"value", "growth"} <= set(style_beta.columns):
        raise ValueError(
            f"style_state: 风格因子收益缺 value/growth（实际: {sorted(style_beta.columns)}）"
        )

    # size 维：float_cap 截面 log 中位数日变化率（绝对口径不影响日变化率）
    logcap = np.log(np.maximum(float_cap.to_numpy(dtype=float), 1e-9))
    size_proxy = pd.Series(
        np.nanmedian(logcap, axis=1), index=px.index, name="size_proxy"
    ).pct_change()
    return pd.DataFrame(
        {"size_proxy": size_proxy,
         "value_growth_spread": style_beta["value"] - style_beta["growth"]},
        index=px.index,
    )


def _state_from_wide(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    turnover: pd.DataFrame,
    float_cap: pd.DataFrame,
    pb: pd.DataFrame,
    roe: pd.DataFrame,
    *,
    adjfactor: pd.DataFrame | None = None,
    style_window: int = STYLE_WINDOW_DAYS,
) -> pd.Series:
    """从对齐的宽表计算逐日 canonical ``style_state`` 数值码（纯函数）。

    与 validation 的 ``_style_beta_from_panel`` 同口径：先做滚动风格暴露 +
    逐日横截面回归得到 value/growth 因子收益，再按 canonical 设计算出状态；
    输出 Series 以交易日为索引，UNKNOWN→NaN。纯函数便于用合成数据做单测。

    ``adjfactor``（后复权因子宽表）非 None 时，**三处价格派生量全部换到总回报
    坐标**（``close × adjfactor``，缺陷 EX / §70.75）：``mom20``、``vol20`` 两个
    风格暴露，以及 ``rets``（逐日截面 OLS 的因变量）。原始价上的除权除息/送转
    ex-date 跳空会被读成真实收益 ⇒ 一次性 10 转 10 在回归里就是一个 −50% 的
    杠杆点，把当日的 value/growth 风格收益撬歪，而 ``style_state`` 是
    ``state_conditional_ic`` 的分组键。不传 = 旧口径（qfq 面板无需换算）。
    """
    if close.empty or close.shape[1] == 0:
        raise ValueError("style_state: 无可用行情数据")

    close = close.astype(np.float64)
    amount = _align(amount, close)
    turnover = _align(turnover, close)
    float_cap = _align(float_cap, close)
    pb = _align(pb, close)
    roe = _align(roe, close)

    # 价格派生量统一走总回报坐标（缺陷 EX）；adjfactor=None 时 px is close。
    px = total_return_close(close, adjfactor)
    carrier = _style_carrier(px, amount, turnover, float_cap, pb, roe,
                             style_window=style_window)
    compiled = compile_design(canonical_design(), mode="technical")
    states = compute_states(compiled, carrier).states
    return states.map(_STATE_CODES).astype(np.float64).rename("style_state")


def load(
    dataset: str,
    *,
    start: str | None = None,
    end: str | None = None,
    cne_root: str | None = None,
    cne_config: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """重算 canonical 市场级风格状态并广播到每个 (trade_date, symbol)。"""
    # 固定锚点：expanding 分位原点依赖，锚点随 run 的 start 漂移会导致同一
    # 交易日状态跨 run 不一致。统一锚定到 canonical 权威起点（2020-01-01，
    # 同 validation 默认 --start / v10 面板起）。用户 start 早于锚点时以
    # 用户为准（更早数据自己滚动/分位，不会比锚点更早缺历史）。
    anchor_ts = pd.Timestamp(STYLE_STATE_ANCHOR)
    start_ts = pd.Timestamp(start) if start else None
    eff_start = (start_ts if start_ts is not None and start_ts < anchor_ts
                 else anchor_ts)
    eff_start_str = eff_start.strftime("%Y-%m-%d")
    cache_key = (eff_start_str, cne_root, cne_config)
    cached = _STATE_CACHE.get(cache_key)
    if cached is not None and (cached[0] is None or (end is not None and cached[0] >= end)):
        market_state = cached[1]
        logger.info(
            "style_state adapter: 命中进程内 1D 状态缓存 "
            "(anchor=%s cached_end=%s req_end=%s)",
            eff_start_str, cached[0], end,
        )
    else:
        market_state = precompute_states(
            start=start, end=end, cne_root=cne_root, cne_config=cne_config
        )

    state = market_state
    if start_ts is not None:
        state = state[state.index >= start_ts]
    if end is not None:
        state = state[state.index <= pd.Timestamp(end)]

    if int(state.notna().sum()) == 0:
        logger.warning("style_state adapter: 状态序列全为 UNKNOWN/NaN（检查 exp_roe 供给）")

    # 只按请求窗口 [start, end] 加载两列键网格做广播，避免常驻 7 年网格
    grid_start = start if start else eff_start_str
    grid_pl = _load_swd_polars(
        start=grid_start, end=end, columns=["trade_date", "ts_code"],
        cne_root=cne_root, cne_config=cne_config,
    ).unique(subset=["trade_date", "ts_code"], keep="first").sort(["trade_date", "ts_code"])
    grid = grid_pl.to_pandas()
    del grid_pl
    grid["trade_date"] = pd.to_datetime(grid["trade_date"])
    if start_ts is not None:
        grid = grid[grid["trade_date"] >= start_ts]
    dates = pd.DatetimeIndex(grid["trade_date"].dt.normalize())
    grid["symbol"] = grid["ts_code"].astype(str)
    grid["style_state"] = dates.map(state).astype(np.float64)
    out = grid[["trade_date", "symbol", "style_state"]].reset_index(drop=True)
    logger.info(
        "style_state adapter: %d rows × %d cols, %d 个状态日 (anchor=%s start=%s end=%s)",
        *out.shape, int(state.notna().sum()), eff_start_str, start, end,
    )
    return out
