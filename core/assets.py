"""资产类型与执行规则。

本模块只定义资产适配边界，不负责撮合。真正的订单执行仍由
``core.engine`` / ``core.event_engine`` 完成，避免第一阶段重写交易逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from . import trading_config

AssetType = Literal["stock", "etf", "fund_nav"]


@dataclass(frozen=True)
class AssetExecutionProfile:
    asset_type: AssetType
    name: str
    lot_size: int
    buy_cost: float
    sell_cost: float
    limit_flags: bool
    uses_intraday_execution: bool
    notes: str = ""
    spread_bps: float = 0.0
    min_commission: float = 0.0


STOCK_PROFILE = AssetExecutionProfile(
    "stock", "A股股票", trading_config.LOT_SIZE,
    trading_config.BUY_COST, trading_config.SELL_COST, True, True,
    "T+1、整手、涨跌停和停牌规则由交易执行层处理；散户口径佣金万2.5/万12.5（统一配置 core/trading_config.py）。",
    min_commission=trading_config.MIN_COMMISSION,
)
ETF_PROFILE = AssetExecutionProfile(
    "etf", "场内ETF", trading_config.LOT_SIZE,
    trading_config.ETF_BUY_COST, trading_config.ETF_SELL_COST, False, True,
    "日线使用前复权OHLCV；分红已反映在前复权价格，暂不重复现金分红。",
    spread_bps=trading_config.ETF_SPREAD_BPS,
    min_commission=trading_config.ETF_MIN_COMMISSION,
)
FUND_NAV_PROFILE = AssetExecutionProfile(
    "fund_nav", "场外基金", 1,
    trading_config.FUND_BUY_COST, trading_config.FUND_SELL_COST, False, False,
    "当前是NAV确认近似模型；申购截止时间、确认日和现金到账需后续扩展。",
)

PROFILES: dict[str, AssetExecutionProfile] = {
    "stock": STOCK_PROFILE, "股票": STOCK_PROFILE,
    "etf": ETF_PROFILE, "ETF": ETF_PROFILE,
    "fund": FUND_NAV_PROFILE, "fund_nav": FUND_NAV_PROFILE,
    "场外基金": FUND_NAV_PROFILE,
}


def get_execution_profile(asset_type: str | None) -> AssetExecutionProfile:
    """按资产类型取得规则；未指定时保持历史股票默认行为。"""
    if not asset_type:
        return STOCK_PROFILE
    try:
        return PROFILES[asset_type]
    except KeyError as exc:
        raise ValueError(f"未知资产类型: {asset_type}") from exc


def panel_kind(profile: AssetExecutionProfile) -> str:
    return "nav" if profile.asset_type == "fund_nav" else "ohlcv"


def validate_ohlcv_panel(data: pd.DataFrame, profile: AssetExecutionProfile) -> dict:
    """校验行情资产面板，返回可记录到数据状态/回测归档的报告。"""
    required = {"date", "code", "open", "close", "turnover", "amount",
                "turn20", "am20", "volume"}
    missing = sorted(required - set(data.columns)) if data is not None else sorted(required)
    if missing:
        raise ValueError(f"{profile.name}面板缺少字段: {missing}")
    if data.empty:
        return {"asset_type": profile.asset_type, "rows": 0, "codes": 0,
                "start": None, "end": None, "invalid_price_rows": 0}
    dates = pd.to_datetime(data["date"], errors="coerce")
    invalid_price = ((pd.to_numeric(data["open"], errors="coerce") <= 0)
                     | (pd.to_numeric(data["close"], errors="coerce") <= 0))
    return {
        "asset_type": profile.asset_type,
        "rows": int(len(data)),
        "codes": int(data["code"].nunique()),
        "start": dates.min().date().isoformat() if dates.notna().any() else None,
        "end": dates.max().date().isoformat() if dates.notna().any() else None,
        "invalid_price_rows": int(invalid_price.fillna(True).sum()),
    }


class AssetAdapter:
    """把资产原始数据转换为统一回测输入。

    统一输入仍是 ``date/code/open/close/turnover/amount/turn20/am20``。
    适配器只负责数据口径，不负责选股、组合或订单撮合。
    """

    profile: AssetExecutionProfile

    def build_panel(self, data: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class OHLCVAdapter(AssetAdapter):
    def __init__(self, profile: AssetExecutionProfile):
        self.profile = profile

    def build_panel(self, data: pd.DataFrame) -> pd.DataFrame:
        if data is None or data.empty:
            return data.copy() if data is not None else pd.DataFrame()
        required = {"date", "code", "open", "close"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{self.profile.name}面板缺少字段: {sorted(missing)}")
        return data.copy()


# ---- 场外基金净值除权（分红 / 份额折算）修复参数 ----
# 单位净值 = 份额净值，**不含**现金分红：除权当天净值直接跳空，而回测引擎把
# ``shares × nav`` 当市值 ⇒ 分红被记成真实亏损、永不回补（缺陷 ES，与股票腿
# 的 EC 同源：那条腿的除权/送转在引擎里按股数缩放，这条腿连 adjfactor 都没有）。
#
# 判定用「相对自身近期波动的 z 分数 + 单日跌幅下限」双条件：
#   · 分红/折算是**单只基金孤立**的净值跳空（实测多集中在年末分红季，2026-11-03
#     单日 18 只同跳）；
#   · 真实暴跌会同时抬高该基金近期波动率 ⇒ z 反而变小（2015-07、2020-02、
#     2024-08 那类全面下跌实测 z<5），8σ 门槛不误伤。
# 调小 Z 会开始把真实暴跌当分红（**掩掉风险**，比现在的偏差更危险）；调大会漏掉
# 小额分红。10% 的单日跌幅下限保证只在「权益类基金一天不可能跌这么多」的区间
# 动手。改这两个数 = 改口径，必须重跑基金回测。
FUND_PAYOUT_Z = 8.0
FUND_PAYOUT_MIN_DROP = 0.10
FUND_PAYOUT_VOL_WINDOW = 60
FUND_PAYOUT_VOL_MIN_PERIODS = 20


def repair_fund_nav_payouts(
    mat: pd.DataFrame, label: str = "fund"
) -> tuple[pd.DataFrame, int, float]:
    """把场外基金单位净值的分红/份额折算跳空改写成「净值不变」。

    ``mat``: index=交易日, columns=基金代码, values=单位净值（已 ffill）。
    返回 ``(修复后矩阵, 修复次数, 最大单日跳空)``。

    修复语义：除权日之后整段净值按累积比例**前复权**（除权当天与前一天连续），
    等价于「分红按除权前净值再投资」，即总回报序列。

    为什么这里不用股票腿那套「只动股数不动成交」（EC）：基金腿 ``lot_size=1``、
    ``limit_flags=False``、无参与率约束，价格整体缩放不打乱任何成交路径；而基金
    份额是整数份，改股数反而会在每次除权处引入取整误差。

    局限：**小额分红识别不出来**（z 与 10% 下限都够不着），因此修完仍然是
    绝对收益的**下界**；彻底解决要在 CNE 里落 `累计净值` 或基金 `adjfactor`。
    """
    if mat.empty or mat.shape[1] == 0:
        return mat, 0, 0.0
    rets = mat.pct_change()
    vol = rets.rolling(
        FUND_PAYOUT_VOL_WINDOW, min_periods=FUND_PAYOUT_VOL_MIN_PERIODS
    ).std().shift(1)
    hit = (rets <= -FUND_PAYOUT_MIN_DROP) & (rets <= -FUND_PAYOUT_Z * vol)
    hits = hit.to_numpy()
    if not hits.any():
        return mat, 0, 0.0
    raw = mat.to_numpy(dtype="float64", copy=True)
    prev = np.vstack([np.full((1, raw.shape[1]), np.nan), raw[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hits, prev / raw, 1.0)
    # 除权日之后整段序列按累积倍数前复权，否则「只回填当天」会在次日
    # 造出一个反向跳空（−26% 那种），比原缺陷更糟。
    adj = raw * np.cumprod(ratio, axis=0)
    fixed = pd.DataFrame(adj, index=mat.index, columns=mat.columns)
    n = int(hits.sum())
    worst = float(rets.where(hit).min().min())
    print(
        f"[{label}] 场外基金净值跳空 {n} 次（最大单日 {worst:.1%}），"
        f"按分红/份额折算前复权对齐（单位净值不含分红，缺陷 ES / §70.70）；"
        f"小额分红不可识别 -> 基金回测绝对收益仍是下界",
        flush=True,
    )
    return fixed, n, worst


class FundNavAdapter(AssetAdapter):
    """场外基金 NAV → 统一面板的兼容适配器。

    交易时点和费用仍由后续 NAV execution adapter 完善；这里保留当前
    可复现的近似模型，避免改变既有回测结果。

    **价格口径**：面板里的 ``close`` 是**修过分红/折算跳空的单位净值**
    （见 :func:`repair_fund_nav_payouts`），不是原始单位净值，也不是官方
    复权净值。小额分红仍不可识别，绝对收益只到下界。
    """

    profile = FUND_NAV_PROFILE

    def build_panel(self, data: pd.DataFrame) -> pd.DataFrame:
        if data is None or data.empty:
            return pd.DataFrame(columns=["date", "open", "close", "turnover",
                                         "amount", "code", "turn20", "am20",
                                         "volume"])
        required = {"date", "code", "nav"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"场外基金NAV缺少字段: {sorted(missing)}")
        df = data[["date", "code", "nav"]].dropna().copy()
        df["date"] = pd.to_datetime(df["date"])
        cal = pd.DatetimeIndex(sorted(df["date"].unique()))
        mat = df.pivot_table(index="date", columns="code", values="nav",
                             aggfunc="last", observed=True).reindex(cal).ffill()
        mat.index.name = "date"
        mat, _, _ = repair_fund_nav_payouts(mat)
        long = mat.stack(future_stack=True).rename("nav").reset_index()
        long = long.dropna(subset=["nav"]).sort_values(["code", "date"])
        panel = long.rename(columns={"nav": "close"}).copy()
        panel["open"] = panel["close"]
        panel["turnover"] = 1.0
        panel["amount"] = 1.0
        panel["volume"] = 1.0
        panel["turn20"] = 1.0
        panel["am20"] = 1.0
        panel["code"] = panel["code"].astype("category")
        return panel


STOCK_ADAPTER = OHLCVAdapter(STOCK_PROFILE)
ETF_ADAPTER = OHLCVAdapter(ETF_PROFILE)
FUND_NAV_ADAPTER = FundNavAdapter()
