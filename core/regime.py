"""确定性市场制度（Regime）检测。

用规则化指标替代 AlphaCrafter Screener 的 LLM regime 诊断，
保证同样输入永远产出同样输出，适合实盘部署。

三类制度：
  - TREND_UP   (1)  趋势上行：ADX 强 + 指数在均线上方
  - TREND_DOWN (-1)  趋势下行：ADX 强 + 指数在均线下方
  - RANGE      (0)   震荡：ADX 弱

指标组合：
  - ADX（趋向指标）：>25 认为有趋势
  - 指数收盘 vs MA60：判断趋势方向
  - 波动率分位数：辅助判断（高波环境下趋势可靠性降低）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 制度枚举
TREND_UP = 1
RANGE = 0
TREND_DOWN = -1

# `None` 是第三态：**没测到**（ADX/MA 暖机中，或指标在这一点上无定义）。
# 它与 RANGE（"测过且判为震荡"）不是同一件事，见 §70.258 / 缺陷 NS。
REGIME_UNKNOWN_LABEL = "未测到"
REGIME_LABELS: dict[int | None, str] = {
    TREND_UP: "趋势上行",
    RANGE: "震荡",
    TREND_DOWN: "趋势下行",
    None: REGIME_UNKNOWN_LABEL,
}

# 默认参数
DEFAULT_ADX_PERIOD = 14
DEFAULT_ADX_THRESHOLD = 25.0
DEFAULT_MA_PERIOD = 60
DEFAULT_VOL_LOOKBACK = 60


def compute_adx_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = DEFAULT_ADX_PERIOD,
) -> pd.Series:
    """计算单序列的 ADX（Wilder 简化版）。

    Parameters
    ----------
    high, low, close : pd.Series
        指数/个股的高、低、收序列（同索引）。
    period : int
        ADX 计算周期，默认 14。
    """
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([
        (high - low).abs(),
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100.0 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100.0 * (minus_dm.rolling(period).mean() / atr)
    di_sum = plus_di + minus_di
    # 分母为 0（整段既无新高也无新低 ⇒ 无方向性移动）时 DX 取 **0**，这是 Wilder
    # 的约定：没有方向性移动 = 没有趋势，不是"这个点算不出来"。修前这里是裸除法
    # `100*|a−b|/(a+b)` ⇒ 0/0 → NaN，而 ADX 是 `dx.rolling(period).mean()`，
    # **一个 NaN 会毒化其后 period 行**：回退口径（high/low 由 close 滚动 max/min
    # 近似）实测 84 个这样的行，把 362 行 ADX 变成 NaN（占全历史 20.9%），
    # 全被 `detect_regime_series` 记成"震荡"（§70.258 / 缺陷 NS）。
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 0)
    dx = dx.mask(di_sum == 0.0, 0.0)
    return dx.rolling(period).mean()


def detect_regime_series_masked(
    index_close: pd.Series,
    index_high: pd.Series | None = None,
    index_low: pd.Series | None = None,
    adx_period: int = DEFAULT_ADX_PERIOD,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    ma_period: int = DEFAULT_MA_PERIOD,
) -> tuple[pd.Series, pd.Series]:
    """检测每日 regime，**同时**返回"这一行到底测到没有"。

    修前（§70.258 / 缺陷 NS）ADX 或 MA 为 NaN 的行被硬写成 `RANGE`，于是
    「没测到」（暖机期 / 指标无定义）与「测过且判为震荡」同形：

    * 暖机长度只由上一级参数决定——`MA(60)` + `ADX(14)` ⇒ **前 59 行必然没测到**
      （实测第一个已测到行号 59）；
    * 生产口径（各股 high/low 截面均值）全历史没测到 **3.41%**，但 **125 天窗口
      是 47.20%**、**前 30 个交易日 100%**；回退口径（close 滚动 max/min）全历史
      没测到 **21.82%**，且"测到的 1354 行里真·震荡 0 行" ⇒ 那个 `range_pct`
      整列都是没测到的化身。

    Returns
    -------
    (regime, measured)
        `regime` 与 `index_close` 同长的整型 Series（1/0/-1，没测到的行**取值无意义**，
        必须靠 `measured` 过滤）；`measured` 是布尔 Series（True = 这一行 ADX 与 MA
        都有定义）。取 `regime` 而不取 mask 的调用方 = 回到旧口径。
    """
    if index_high is None:
        index_high = index_close.rolling(adx_period, min_periods=1).max()
    if index_low is None:
        index_low = index_close.rolling(adx_period, min_periods=1).min()

    adx = compute_adx_series(index_high, index_low, index_close, adx_period)
    ma = index_close.rolling(ma_period).mean()

    regime = pd.Series(RANGE, index=index_close.index, dtype=int)
    has_trend = adx >= adx_threshold
    above_ma = index_close > ma
    below_ma = index_close < ma

    regime[has_trend & above_ma] = TREND_UP
    regime[has_trend & below_ma] = TREND_DOWN
    # 没测到的行仍落在 RANGE 上（保持回归兼容），但由 mask 标注出来，
    # 汇总层必须按 mask 取分母（见 regime_summary）。
    measured = (~adx.isna()) & (~ma.isna())
    return regime, measured.astype(bool)


def detect_regime_series(
    index_close: pd.Series,
    index_high: pd.Series | None = None,
    index_low: pd.Series | None = None,
    adx_period: int = DEFAULT_ADX_PERIOD,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    ma_period: int = DEFAULT_MA_PERIOD,
) -> pd.Series:
    """检测指数每日的 regime，返回与 index_close 同长的整型 Series。

    Parameters
    ----------
    index_close : pd.Series
        指数收盘价序列。
    index_high, index_low : pd.Series, optional
        指数高/低价，用来算 ADX。为 None 时用 close 的滚动 high/low 近似。
    adx_threshold : float
        ADX > 此值认为有趋势，否则为震荡。默认 25.
    ma_period : int
        均线周期，默认 60 交易日。

    Returns
    -------
    pd.Series
        每日 regime：1=趋势上行, 0=震荡, -1=趋势下行。

    Notes
    -----
    这是 `detect_regime_series_masked(...)[0]` 的旧签名包装：**没测到的行也落在
    0（震荡）上**。要用其中之一判定"当前是什么市"，必须走 masked 版拿 mask，
    否则暖机期会被当成"震荡市"（§70.258）。
    """
    return detect_regime_series_masked(
        index_close, index_high, index_low,
        adx_period=adx_period, adx_threshold=adx_threshold, ma_period=ma_period,
    )[0]


def regime_summary(regime: pd.Series, measured: pd.Series | None = None) -> dict:
    """统计 regime 序列的分布概况，供前端/LLM 展示。

    Parameters
    ----------
    regime : pd.Series
        regime 整数序列。
    measured : pd.Series, optional
        布尔 mask（`detect_regime_series_masked` 的第二个返回值）。**给了它，分母就是
        已测到的行数**，并随结果下发 `n_measured` / `n_unmeasured` / `unmeasured_pct`；
    不给则退回旧口径（全部行都进分母，`basis="all_rows_legacy"`）——那是历史行为，
    会让暖机期以"震荡"身份进入 `range_pct`（§70.258 / 缺陷 NS）。

    Returns
    -------
    dict
        `trend_up_pct` / `range_pct` / `trend_down_pct` 三项**只在有已测到行时**才是
        浮点数，否则为 `None`（没测到 ≠ 占比 0）；`current_regime` 为 `None` 表示
        最后一行没测到（此时 `current_label` 是「未测到」，**不许**当震荡用）。
    """
    if measured is None:
        mask = pd.Series(True, index=regime.index, dtype=bool)
        basis = "all_rows_legacy"
    else:
        mask = measured.reindex(regime.index)
        mask = mask.where(mask.notna(), False).astype(bool)
        basis = "measured_rows"

    n_measured = int(mask.sum())
    n_unmeasured = int(len(regime) - n_measured)
    vals = regime[mask]

    def _pct(k: int) -> float | None:
        if n_measured <= 0:
            return None
        return float(int((vals == k).sum()) / n_measured)

    if len(regime) == 0:
        current: int | None = None
    elif bool(mask.iloc[-1]):
        current = int(regime.iloc[-1])
    else:
        current = None

    return {
        "trend_up_pct": _pct(TREND_UP),
        "range_pct": _pct(RANGE),
        "trend_down_pct": _pct(TREND_DOWN),
        "current_regime": current,
        "current_label": REGIME_LABELS.get(current, "未知"),
        "current_measured": current is not None,
        "n_measured": n_measured,
        "n_unmeasured": n_unmeasured,
        "unmeasured_pct": (float(n_unmeasured) / len(regime)) if len(regime) else None,
        "basis": basis,
    }
