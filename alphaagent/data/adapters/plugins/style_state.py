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

import logging
from typing import Any

import numpy as np
import pandas as pd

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

# 进程内记忆最近一次 (anchor, end) 的“市场级状态重算 + 广播网格”（两列）：
# 不同数据的聚焦 run（start 各异，facet 签名各自 miss 缓存）会以同一 anchor
# 重算状态，只重做一次整段截面回归、按各自 [start, end] 广播。只保留最近一
# 窗口，内存有界（网格降到 category，避免整段 swd 常驻）。
_STATE_CACHE: dict[
    tuple[str, str | None, str | None, str | None],
    tuple[pd.Series, pd.DataFrame],
] = {}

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
    key = (eff_start_str, end, cne_root, cne_config)
    cached = _STATE_CACHE.get(key)
    if cached is not None:
        market_state, grid = cached
        logger.info(
            "style_state adapter: 命中进程内状态重算缓存 "
            "(anchor=%s end=%s cne_root=%s cne_config=%s)",
            eff_start_str, end, cne_root, cne_config,
        )
    else:
        from .express import load as _exp_load
        from .stock_daily_wide import load as _swd_load

        swd = _swd_load("stock_daily_wide", start=eff_start_str, end=end,
                        cne_root=cne_root, cne_config=cne_config)
        exp = _exp_load("express", start=eff_start_str, end=end)
        if swd is None or swd.empty:
            raise ValueError(
                f"style_state: stock_daily_wide 空 (start={eff_start_str}, end={end})"
            )
        if not {"trade_date", "ts_code", "close"} <= set(swd.columns):
            raise ValueError(
                "style_state: stock_daily_wide 缺列 "
                f"{sorted({'trade_date', 'ts_code', 'close'} - set(swd.columns))}"
            )

        # 与消费侧 panel 同 universe：按 QUANT_EXCLUDE_BSE 开关剔除北交所
        # （前缀集合与开关均为 cnequity 单一真源），否则风格因子收益相对
        # 权威 canonical（v10 面板剔除 BSE 后回归）漂移 → 状态序列不一致
        # （已实测含 BSE 全量 vs 权威按月一致率 35%~100% 波动）。
        _bse = bse_excluded_prefixes()
        if _bse:
            swd = swd[~swd["ts_code"].astype(str).str.startswith(_bse)]

        def _pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
            sub = df[["trade_date", "ts_code", col]].drop_duplicates(
                ["trade_date", "ts_code"], keep="first"
            )
            return sub.pivot(index="trade_date", columns="ts_code", values=col).sort_index()

        swd = swd.sort_values(["trade_date", "ts_code"], kind="mergesort")
        close = _pivot(swd, "close")
        amount = _pivot(swd, "amount")
        turnover = _pivot(swd, "turnover_rate")
        # 原始宽表 circ_mv 为万元口径；绝对值比例不影响 log 截面中位数的日变化率
        float_cap = _pivot(swd, "circ_mv")
        pb = _pivot(swd, "pb")
        roe = _pivot(exp, "exp_roe")

        # 后复权因子：给价格派生量换总回报坐标用（缺陷 EX）。缺列时按缺值处理，
        # 由 _state_from_wide 打告警并退回原始价口径（纪律⑭ 退化必须可见）。
        if "adjfactor" in swd.columns:
            adjfactor = _pivot(swd, "adjfactor")
        else:
            adjfactor = None
            logger.warning(
                "style_state adapter: stock_daily_wide 缺 adjfactor 列 → "
                "mom20/vol20/截面收益退回原始价口径，除权除息日的状态判定会被污染"
            )

        market_state = _state_from_wide(
            close, amount, turnover, float_cap, pb, roe, adjfactor=adjfactor
        )
        # swd 是外部原始宽表，reader 不做 PK 去重：剔重后再做广播网格，
        # 否则重复 (trade_date, ts_code) 会把下游 panel 行数成倍放大。
        grid = swd[["trade_date", "ts_code"]].drop_duplicates(
            ["trade_date", "ts_code"], keep="first"
        ).astype({"ts_code": "category"}).copy()
        _STATE_CACHE.clear()
        _STATE_CACHE[key] = (market_state, grid)

    state = market_state
    if start_ts is not None:
        state = state[state.index >= start_ts]

    # 广播：市场级状态对当日所有标的取同值（含当日停牌/无收盘价的标的一并覆盖）。
    # 两侧统一归一化到 datetime64[ns]，避免 parquet 的 [s]/[ms] 精度差异导致
    # Index.map 键不匹配而静默全 NaN。
    if int(state.notna().sum()) == 0:
        logger.warning("style_state adapter: 状态序列全为 UNKNOWN/NaN（检查 exp_roe 供给）")
    grid = grid[grid["trade_date"] >= eff_start].copy()
    state.index = pd.DatetimeIndex(pd.to_datetime(state.index).normalize())
    dates = pd.DatetimeIndex(pd.to_datetime(grid["trade_date"]).dt.normalize())
    grid["symbol"] = grid["ts_code"].astype(str)
    grid["style_state"] = dates.map(state).astype(np.float64)
    if start:
        grid = grid[grid["trade_date"] >= pd.Timestamp(start)]
    out = grid[["trade_date", "symbol", "style_state"]]
    logger.info(
        "style_state adapter: %d rows × %d cols, %d 个状态日 (anchor=%s start=%s end=%s)",
        *out.shape, int(state.notna().sum()), eff_start_str, start, end,
    )
    return out
