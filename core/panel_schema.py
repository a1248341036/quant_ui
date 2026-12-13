"""面板数据契约：列 / 单位 / 索引定义、校验与跨格式转换（单一事实来源）。

项目里存在两套 panel 形态：

1. AlphaAgent panel（CNE 数据源直出）
   - 索引：MultiIndex(datetime, instrument)
   - amount：元（stock_daily_wide 插件已在 load() 出口把 Tushare 千元归一化为元）
   - turnover_rate：tushare 口径，百分数（0.4289 = 0.4289%）
   列集见 alphaagent/core/types.py 的 OUTPUT_COLUMNS。

2. 回测引擎面板（core.engine.run_backtest 的输入）
   - 扁平长表，列含 date/code
   - amount：元
   - turnover：小数比例（0.0043）
   - 必需列：date, code, open, close, turnover, amount, turn20, am20
   - 可选列：high, low, volume

单位换算魔法数字此前散落在 core/data.py（_finalize_stock_df 的 turnover/100）
与 alphaagent/factor/mining/engine_gate.py（amount×1000）；本模块统一收口，
引擎面板的所有生产方都从这里取常量 / 做转换 / 做校验。

加新数据源时先在这里声明单位与列契约，不要在转换代码里再写一遍换算。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ── 单位换算常量（唯一事实来源）───────────────────────────────────────
# AMOUNT_CNE_TO_ENGINE 保留 1000.0：core/tushare_client.py 等直接拉 Tushare
# 原始宽表（amount 千元）的独立链路用它换算为元。
# AlphaAgent panel 的 amount 已是元——stock_daily_wide 插件
# （alphaagent/data/adapters/plugins/stock_daily_wide.py）在 load() 出口把
# Tushare 千元/手/万元归一化为元/股/元，故 alpha_panel_to_engine_frame 的
# stock 路径 ×1 不换算（见该函数内 amount_mult 逻辑）。
AMOUNT_CNE_TO_ENGINE = 1000.0      # Tushare 原始 amount 千元 → 元（独立拉取链路用）
AMOUNT_TEN_THOUSAND_TO_ENGINE = 10000.0  # 腾讯行情 amount 万元 → 引擎元
AMOUNT_ETF_TO_ENGINE = 1.0         # ETF panel amount 已是元（腾讯 qfq 口径）→ 引擎元 ×1（文档性常量，转换函数已统一 ×1）
TURNOVER_PERCENT_TO_RATIO = 100.0  # turnover_rate 百分数 → 小数比例

# ── am20 / turn20 的滚动口径（缺陷 JT）──────────────────────────────────
# 窗口恒为 20；**最短观测数是本函数的独立口径 5**，与 Tushare 主链路
# （core/data/panel.py::_finalize_stock_df、core/fetcher/kline.py）的 15 不同，
# 且两边都是刻意的：
#   - 主链路从库里拉全历史，序列起点是真上市起点，15 只是「上市不足 15 天」；
#   - 本函数拿到的是**回测窗口切片**，序列起点 = 窗口第一天，用 15 会把每个
#     回测窗口的前 14 个交易日整段变成 NaN（amount_q 流动性门与 am20 因子在
#     那 14 天将无票可选）。取 5 是「窗口切片下仍可用」与「不足 20 日就拿均值
#     当 am20 会偏噪」之间的折中。
# 因此**不要把两处数字统一**，也不要在调用方硬编码 20/5：口径只有这一个来源
# （alphaagent/factor/metrics/tradable.py::_am20_yuan_wide 与
#  scripts/probe_gate_matrix.py 都按本口径复刻，改这里必须同改那两处）。
ROLLING_WINDOW = 20
ROLLING_MIN_PERIODS = 5


@dataclass(frozen=True)
class PanelSpec:
    """一种 panel 形态的列 / 单位契约。"""

    name: str
    required_columns: tuple[str, ...]
    optional_columns: tuple[str, ...] = ()
    index: tuple[str, ...] = ()
    units: dict[str, str] = field(default_factory=dict)


ENGINE_PANEL_SPEC = PanelSpec(
    name="engine",
    required_columns=("date", "code", "open", "close", "turnover", "amount",
                      "turn20", "am20"),
    optional_columns=("high", "low", "volume", "is_st", "adjfactor", "industry"),
    index=("date", "code"),
    units={"open": "元", "close": "元", "high": "元", "low": "元",
           "amount": "元", "am20": "元",
           "turnover": "比例", "turn20": "比例", "volume": "手"},
)

ALPHA_CNE_PANEL_SPEC = PanelSpec(
    name="alpha_cne",
    required_columns=("open", "high", "low", "close", "amount",
                      "turnover_rate", "volume"),
    index=("datetime", "instrument"),
    units={"open": "元", "close": "元", "high": "元", "low": "元",
           "amount": "元", "turnover_rate": "%"},
)


def validate_engine_panel(panel: pd.DataFrame) -> None:
    """结构校验引擎面板；不满足契约直接抛 ValueError。"""
    if panel is None:
        raise ValueError("engine_panel_is_none")
    missing = [c for c in ENGINE_PANEL_SPEC.required_columns
               if c not in panel.columns]
    if missing:
        raise ValueError(f"engine_panel_missing_columns:{missing}")
    if "date" in panel.columns:
        dates = pd.to_datetime(panel["date"], errors="coerce")
        if dates.isna().any():
            raise ValueError("engine_panel_invalid_date")


def validate_alpha_panel(panel: pd.DataFrame) -> None:
    """结构校验 AlphaAgent panel；不满足契约直接抛 ValueError。"""
    if panel is None:
        raise ValueError("alpha_panel_is_none")
    if not isinstance(panel.index, pd.MultiIndex):
        raise ValueError("alpha_panel_requires_multiindex")
    if list(panel.index.names) != ["datetime", "instrument"]:
        raise ValueError(
            f"alpha_panel_index_names:{list(panel.index.names)}"
        )
    missing = [c for c in ALPHA_CNE_PANEL_SPEC.required_columns
               if c not in panel.columns]
    if missing:
        raise ValueError(f"alpha_panel_missing_columns:{missing}")


def alpha_panel_to_engine_frame(
    panel: pd.DataFrame,
    *,
    asset_type: str = "stock",
) -> pd.DataFrame:
    """AlphaAgent panel → core.engine.run_backtest 长表（纯内存）。

    口径：
    - stock：amount 已是元（stock_daily_wide 插件出口归一化），×1 不换算。
      引擎参与率预算按元计算。
    - etf：amount 已是元（腾讯 qfq 口径，见 etf_panel.parquet），×1 不换算；
      切勿按旧 stock 千元口径乘 1000，否则 1.2 亿元会被误放大 1000 倍。
    - turnover_rate：百分数 → 比例（/100），与 core/data.py 引擎面板口径一致。
    - am20/turn20 按 code 滚动 ROLLING_WINDOW 日均值现算，最短观测
      ROLLING_MIN_PERIODS。**这不是 _finalize_stock_df 的口径**（那边是 15）：
      本函数拿到的是回测窗口切片，序列起点即窗口首日，用 15 会让每个窗口的
      前 14 个交易日整段无 am20（缺陷 JT，理由见常量区注释）。
    - asset_type 当前不改变换算（stock/etf/fund 的 amount 都已归一化为元），
      参数只为调用方自述口径与未来差异化保留。

    该函数是 engine_gate / topn_portfolio 等“因子挖掘域回测”的唯一转换入口；
    不要在别处再写一遍单位换算。
    """
    validate_alpha_panel(panel)
    df = panel.reset_index().rename(
        columns={"datetime": "date", "instrument": "code"}
    ).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("alpha_panel_invalid_datetime")
    # 行序决定滚动结果（缺陷 JT）：groupby("code").rolling 只在「同一 code 的
    # 行按日期升序」时才等于按日期滚动。上游没有任何一处保证这件事
    # （stock_daily_wide 插件出口不排序、调用方也不排序），而日期主序的 panel
    # 天然满足它 ⇒ 只在序列不是日期升序时才排序，日常路径零成本。
    # 静默不排序会让 am20/turn20 的值随传入行序漂移（实测同一份 2 票 × 30 日
    # 面板打乱行序后 45/60 格数值变化、最大相对差 2.8%），且与 tradable.py 的
    # 宽表实现（unstack 后按日期滚动，与行序无关）对不上。
    if not df["date"].is_monotonic_increasing:
        print(
            f"警告: alpha panel 的行序不是日期升序（首个乱序位 near "
            f"{df['date'].iloc[0]}），本次按 (code, date) 重排后再算 "
            "am20/turn20；上游应保证 MultiIndex(datetime, instrument) 的顺序"
            "（缺陷 JT）。",
            file=sys.stderr,
        )
        df = df.sort_values(["code", "date"], kind="stable")

    # stock/etf panel amount 均为元（插件出口归一化），×1 不换算。
    # 注意：不要用 AMOUNT_CNE_TO_ENGINE（1000.0）——那是给直接拉 Tushare
    # 原始千元口径的独立链路（core/tushare_client.py）用的，panel 已归一化。
    amount_mult = 1.0
    amount = pd.to_numeric(df["amount"], errors="coerce") * amount_mult
    if "turnover_rate" in df.columns:
        turnover = (pd.to_numeric(df["turnover_rate"], errors="coerce")
                    / TURNOVER_PERCENT_TO_RATIO)
    else:
        turnover = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame({
        "date": df["date"],
        "code": df["code"],
        "open": pd.to_numeric(df["open"], errors="coerce").to_numpy(),
        "high": (pd.to_numeric(df["high"], errors="coerce").to_numpy()
                 if "high" in df.columns else np.nan),
        "low": (pd.to_numeric(df["low"], errors="coerce").to_numpy()
                if "low" in df.columns else np.nan),
        "close": pd.to_numeric(df["close"], errors="coerce").to_numpy(),
        "turnover": turnover.to_numpy(),
        "amount": amount.to_numpy(),
    })
    grouped = out.groupby("code", sort=False)
    out["am20"] = grouped["amount"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).mean())
    out["turn20"] = grouped["turnover"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).mean())
    # 可选执行口径列：is_st 供引擎按 5% 判 ST 涨跌停（缺陷 ED：面板口径
    # 覆盖率满，而 CNE trading_status 会整体取不到 ⇒ 静默退化为 10% 判限）；
    # adjfactor 供涨跌停/除权判定使用（缺陷 EC/EE 的修复入口）。缺失即不写入，
    # 由引擎按「无标记」降级，不要在这里补默认值。
    for opt in ("is_st", "adjfactor"):
        if opt in df.columns:
            out[opt] = pd.to_numeric(df[opt], errors="coerce").to_numpy()
    # 行业列（缺陷 FE）：CNE 面板的 `industry_sw_l1` 覆盖率实测 100%（31 个申万
    # 一级行业），是 `industry_cap` / `industry_neutral` / `risk_neutral` 的**唯一
    # 可信素材**；修前转换层不带走它，调用方只能拿 `backend.services` 那个 6 位、
    # 只覆盖科技 TMT 池 185 只的字典 ⇒ 命中率 0.0%，每个票都落进 `"?"` 一个桶，
    # `industry_cap=2` 退化成「全组合最多 2 只」。列名在引擎侧统一成 `industry`。
    for opt in ("industry_sw_l1", "industry_l1", "industry"):
        if opt in df.columns:
            out["industry"] = df[opt].astype("object").to_numpy()
            break
    return out
