from __future__ import annotations

import pandas as pd

from . import trading_config
from .assets import FUND_NAV_ADAPTER, FUND_NAV_PROFILE
from .engine import run_backtest
from .execution import detect_fund_share_class

# 场外基金腿**结构性不吃**的股票腿口径（接口里没有形参是故意的，不是漏项）。
# 这张表是「基金腿缺哪些旋钮」这件事的唯一真源：路由层的可见告警
# （`backend.routers.backtest._fund_leg_unsupported`）拿它排除，凡不在这张表里、
# 又不进 `run_fund_backtest` 形参的引擎参数，一律当作**漏项**报出来（缺陷 GF）。
#   · `statutory_stamp_duty` / `statutory_fee_split`：印花税只作用于股票，
#     场外基金走申购费 + 赎回费阶梯（`FundNavExecutionAdapter`）。
#   · `bench_basis_cash`：o2o / c2c 是「价格表有没有开盘价」的口径问题，
#     基金面板 `open == close == 净值`（`core.assets.FundNavAdapter`），两者等价。
#   · `adjust_corporate_actions`：股票腿靠 `adjfactor` 缩放股数（缺陷 EC）；
#     基金腿没有 adjfactor，分红由 `repair_fund_nav_payouts` 在价格矩阵内
#     前复权（缺陷 ES），不需要开关。
#   · `exclude_st`：ST 是股票的除牌风险标记（缺陷 GG）。场外基金面板由
#     `build_fund_panel` 从净值序列合成，**没有 `is_st` 列**，把开关传下去只会让
#     `prepare._st_mask_from_panel` 走「掩码不可用」告警分支（缺陷 EQ 的退化判据），
#     而基金本来就没有 ST 概念 ⇒ 登记为结构性不适用，而不是当漏项报（缺陷 GU）：
#     修前它既不在本表、也不进 `run_fund_backtest` 形参，于是基金 universe 上
#     `exclude_st=False` 会打出通用文案「基金腿入口未接这个旋钮」——把「不适用」
#     报成「漏项」（纪律 63/79），并让 GF 的完整性守卫（
#     `test_every_unextendable_knob_has_a_reason`）变红。
FUND_STOCK_ONLY_CALIBERS: frozenset[str] = frozenset({
    "statutory_stamp_duty", "statutory_fee_split", "bench_basis_cash",
    "adjust_corporate_actions", "exclude_st",
})


def build_fund_panel(nav: pd.DataFrame) -> pd.DataFrame:
    """把场外基金净值序列转成回测引擎可用的最小 panel。

    场外基金没有盘中价/成交量，用单位净值同时充当 open/close，
    turnover/amount 置 1，让引擎的流动性过滤全部通过（基金申购无
    成交额约束）。

    T+1 确认近似：signal 日 close = NAV(t)，exec 日 open = NAV(t)，
    引擎按 exec 日 open 成交，即按 T+1 净值确认份额（signal 日是 T，
    exec 日是 T+1）。

    场外基金（尤其 QDII/海外指数）公布净值日历不一致：A 股基金周末无
    净值、海外基金周末仍更新。这里先按全市场交易日历逐代码 ffill，
    保证任一代码在 union 日历上都有可估值净值，避免引擎把缺净值日
    的持仓按 0 估值导致净值曲线跳变。

    价格口径：面板 ``close``/``open`` 是**已按分红/份额折算前复权对齐的
    单位净值**（``core.assets.repair_fund_nav_payouts``，缺陷 ES / §70.70），
    不是原始单位净值——原始单位净值不含分红，直接当价格会把除权跳空记成
    真实亏损。小额分红仍不可识别 ⇒ 基金腿的绝对收益只到下界。
    """
    return FUND_NAV_ADAPTER.build_panel(nav)


def run_fund_backtest(
    nav: pd.DataFrame,
    codes: list[str],
    factor: str,
    ascending: bool,
    start: str,
    end: str,
    capital: float,
    top_n: int,
    freq: str = "monthly",
    buy_cost: float = trading_config.FUND_BUY_COST,
    sell_cost: float = trading_config.FUND_SELL_COST,
    amount_q: float = trading_config.AMOUNT_Q,
    affordable: bool = True,
    lot_size: int = 1,
    warmup_days: int | None = trading_config.WARMUP_DAYS,
    cash_mode: bool = True,
    limit_flags: bool = False,
    slippage_bps: float = 0.0,
    max_participation: float = 0.0,
    max_weight: float | None = None,
    analyze: bool = False,
    factor_weights: dict[str, float] | None = None,
    factor_directions: dict[str, bool] | None = None,
    fund_names: dict[str, str] | None = None,
    position_scale: float = 1.0,
    no_trade_band: float = 0.0,
    buffer_ratio: float = 0.0,
    max_swaps: int = 0,
    reject_fallback: bool = False,
    sell_down_to_target: bool = False,
    weight_band: float = 0.15,
    spread_bps: float = 0.0,
    min_commission: float = 0.0,
    impact_coef: float = 0.0,
    impact_vol: float = 0.02,
    selection_mode: str = "top_n",
    selection_pct: float = 0.10,
    min_positions: int = 1,
    max_positions: int | None = None,
    weight_mode: str = "equal",
    vol_target_annual: float | None = None,
    vol_target_lo: float = 0.3,
    vol_target_hi: float = 1.5,
    vol_target_window: int = 60,
) -> dict:
    """场外基金回测。

    fund_names: {code: 基金简称}，用于识别 A/C 类决定申购费率。
    传入时构建 share_classes 传给执行适配器；不传时全部按 A 类处理。

    ``position_scale`` / ``no_trade_band`` / ``buffer_ratio`` / ``max_swaps`` /
    ``reject_fallback`` / ``sell_down_to_target`` / ``weight_band`` 是股票腿已实证过的
    调仓旋钮，
    此前**没有**在场外基金入口暴露（缺陷 ET 的同族问题：执行器支持、入口不透传），
    导致基金腿无法做降仓位/免调带实验。``position_scale < 1`` 时引擎会自动
    打开 ``sell_down_to_target``（AGENTS.md 红线 1），这里不重复判断。

    ``spread_bps`` / ``min_commission`` / ``impact_coef`` / ``impact_vol`` 是**执行成本**
    四参数。场外基金按净值申赎，价差/最低佣金/平方根冲击都**不参与定价**（成交价就是
    当日净值，成本只走申购费与赎回费阶梯）。但它们必须能传进来 —— 缺陷 ET 给
    ``FundNavExecutionAdapter`` 加的那句「已忽略」可见告警，修前因为入口没有形参、
    调用方按旧签名不敢传而**永远不可达**（缺陷 GF / §70.108）：参数被静默丢弃，
    用户以为成本已计入。现在接进来，非 0 时由适配器打可见告警。
    """
    panel = build_fund_panel(nav)

    # 按基金代码构建 A/C 类映射。engine 内部 pivot 后列顺序可能变化，
    # 因此不能用传入 codes 的整数位置传递份额类别。
    share_classes = None
    if fund_names:
        share_classes = {
            str(code): detect_fund_share_class(fund_names.get(code, ""))
            for code in codes
        }

    return run_backtest(
        panel=panel,
        codes=codes,
        factor=factor,
        ascending=ascending,
        start=start,
        end=end,
        capital=capital,
        top_n=top_n,
        freq=freq,
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        amount_q=amount_q,
        affordable=affordable,
        lot_size=lot_size,
        warmup_days=warmup_days,
        cash_mode=cash_mode,
        limit_flags=limit_flags,
        slippage_bps=slippage_bps,
        max_participation=max_participation,
        max_weight=max_weight,
        analyze=analyze,
        factor_weights=factor_weights,
        factor_directions=factor_directions,
        execution_profile=FUND_NAV_PROFILE,
        share_classes=share_classes,
        position_scale=position_scale,
        no_trade_band=no_trade_band,
        buffer_ratio=buffer_ratio,
        max_swaps=max_swaps,
        reject_fallback=reject_fallback,
        sell_down_to_target=sell_down_to_target,
        weight_band=weight_band,
        # 执行成本四参数（缺陷 GF / §70.108）：场外基金按净值申赎，这四项不参与定价，
        # 但必须传下去——`FundNavExecutionAdapter` 在非 0 时会打可见告警，
        # 修前入口没有形参 ⇒ 那句告警永远不可达、参数被静默丢弃。
        spread_bps=spread_bps,
        min_commission=min_commission,
        impact_coef=impact_coef,
        impact_vol=impact_vol,
        # 选股数量 / 权重 / 波动率目标（缺陷 FY / §70.101）：这三组旋钮此前在**所有**入口
        # 都没有参数位置，基金腿同理。`statutory_*` / `adjust_corporate_actions` /
        # `bench_basis_cash` 不在此列——它们是股票腿专用口径（印花税只作用于股票，
        # 场外基金走申赎费阶梯，且 `FUND_NAV_PROFILE` 无涨跌停、无 adjfactor 记账），
        # 传进来只会是「接了不用」的假入口。
        selection_mode=selection_mode,
        selection_pct=selection_pct,
        min_positions=min_positions,
        max_positions=max_positions,
        weight_mode=weight_mode,
        vol_target_annual=vol_target_annual,
        vol_target_lo=vol_target_lo,
        vol_target_hi=vol_target_hi,
        vol_target_window=vol_target_window,
    )
