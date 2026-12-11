"""BacktestConfig 数据类与 run_backtest / run_backtest_config 门面。"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import fields as _dataclass_fields

import pandas as pd

from .. import trading_config
from ..assets import AssetExecutionProfile, STOCK_PROFILE


@dataclass(frozen=True)
class BacktestConfig:
    """一次回测运行的完整配置（与 run_backtest 的形参一一对应）。

    拆分后的引擎以 BacktestConfig 作为唯一输入载体；run_backtest 作为
    兼容门面保持原有 50 个形参签名不变，内部构造本配置后交给
    run_backtest_config 执行四阶段管线。
    """

    panel: pd.DataFrame
    codes: list[str]
    factor: str
    ascending: bool
    start: str
    end: str
    capital: float
    top_n: int
    freq: str = "monthly"
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST
    # am20 成交额分位过滤。唯一真源 = trading_config.AMOUNT_Q。
    # 2026-12-04 收口（docs/alphaagent_effect_diagnosis_20261203.md §20.6）：
    # 此前这里是裸字面量 0.3，与配置中心的 0.2、ML 链路要求的 0.0 三方漂移。
    # 改口径实测（同一批候选、同一窗口，仅 amount_q 不同）：
    #   0.3 → 超额年化中位 -15.33%（R11，54 个）
    #   0.2 → -8.73%/36%（R15，151 个）
    #   0.0 → +1.59%/53.6%（R15，151 个）
    # 收口后引擎默认 = 配置中心 = 0.2（比旧值 0.3 松一档、超额 +6.6pp）；
    # ML 门禁仍必须显式传 --gate-amount-q 0（低流动性溢价属该链路专属口径，
    # 不作全局默认——它吃 am20 最低档，容量受限）。
    amount_q: float = trading_config.AMOUNT_Q
    affordable: bool = True
    lot_size: int = 100
    warmup_days: int | None = None
    cash_mode: bool = True
    limit_flags: bool = True
    # 选股池剔除 ST（缺陷 GG，§70.109）。默认 False = 历史口径（ST 可买）。
    # 为什么必须是一个显式旋钮：生产推分链路 `scripts/predict_ml_composite.py`
    # 默认把 ST 的 (date, code) 分数置 NaN（`_apply_st_mask`），**实盘名单永远
    # 买不到 ST**；而引擎此前只用 `is_st` 判涨跌停幅度（5%），从不参与选股
    # ⇒ 回测页 / ML 门禁可以、而且确实在买 ST。四窗同分数 A/B（只改这一个
    # 旋钮）：超额 4/4 下降 −29.19/−12.22/−18.13/−13.86 pp，最长 3.07 年窗
    # HAC t=−2.49 ⇒ **门禁那张表里约一半的超额来自实盘买不到的名字**。
    exclude_st: bool = False
    # 选股池价格上界（缺陷 HS，§70.143）。默认 0.0 = 不约束（历史口径）。
    # 生产推分只留当日 close ≤ `trading_config.GATE_PRICE_CEILING` 的票
    # （`predict_ml_composite._apply_low_price_floor`），引擎/门禁此前完全没有这一层
    # ⇒ 门禁读数的「主语」不是实盘能买的那个池：raw top10 中 97.8% 的行被该掩码剔掉，
    # 530 个共同交易日 top10 名单重合度中位 0.000。三窗 A/B 超额差 −38.04/−5.59/−5.87 pp。
    # 与 `exclude_st` 同一形态、同一落点（`factor_matrix` 装配后置 NaN）。
    price_ceiling: float = 0.0
    slippage_bps: float = trading_config.SLIPPAGE_BPS
    max_participation: float = trading_config.MAX_PARTICIPATION
    max_weight: float | None = None
    industry_map: dict[str, str] | None = None
    industry_cap: int | None = None
    factor_builder: Callable | None = None
    external_scores: pd.DataFrame | None = None
    factor_weights: dict[str, float] | None = None
    factor_directions: dict[str, bool] | None = None
    analyze: bool = False
    long_short: bool = False
    short_n: int | None = None
    short_cost_rate: float = 0.0
    industry_neutral: bool = False
    use_financial: bool = False
    risk_neutral: bool = False
    adx_filter: float | None = None
    chandelier_mult: float = 0.0
    chandelier_period: int = 22
    regime_adx: float | None = None
    regime_scale: float = 0.5
    selection_mode: str = "top_n"
    selection_pct: float = 0.10
    min_positions: int = 1
    max_positions: int | None = None
    min_score: float | None = None
    # 建仓权重模式："equal"=等权（默认，向后兼容）；"score"=按当日信号秩加权。
    # score 模式下权重 ∝ 入选股票在当日信号里的升序位次（1..N），最高分拿最多，
    # 归一化到目标仓位；总仓位与等权一致，只改变票内分配。
    weight_mode: str = "equal"
    # position_scale：策略仓位上限（占账户总资产比例），剩余留现金（按 0 收益计）。
    # 1.0 = 满仓（默认，向后兼容，历史回测逐位可比）。
    # 这是唯一被实证有效的回撤控制手段：2026-11-29 实测 5 类内部择时门
    # （指数均线/市场宽度/风格动量/模型健康/成交额收缩）、4 种加权方式（逆波动/
    # 最小方差/低波子集）、分批建仓与行业集中度上限，全部劣于"同幅度直接降
    # 仓位"——后者是唯一让夏普单调上升（6 年 1.17→1.24、OOS 1.63→1.76）、
    # 回撤线性下降的机制。见 docs/drawdown_gate_research_20261129.md。
    position_scale: float = 1.0
    # ── P1 换手降低（2026-09 新增，默认 0.0 向后兼容）──
    # buffer_ratio：buffer zone 比例（M = round(long_n × buffer_ratio)）。
    # 调仓日老持仓落在 top-(N+M) 内则保留，空缺从 top-N 补足。默认 0.0 = 严格 top-N。
    # no_trade_band：no-trade band 阈值。调仓日「权重偏离」≈ 成员变化比例
    #   `len(新成员−老成员)/len(新成员)`，≤ band 则整天不调（沿用老持仓、换手记 0）。
    # 默认 0.0 = 总是调。
    # **生效粒度是 1/top_n**（成员数只能是整数）：top_n=10 时 changed ∈ {0,0.1,0.2,…}
    #   ⇒ band ∈ (0, 0.1] 只在「0 换人」时生效（等价于从不跳过）、band ∈ (0.1, 0.2]
    #   等价于「换 1 只仍调、换 2 只才跳」。2026-12-06 实测 band=0.15 与 band=0.10
    #   **逐位相同**（换手 43.46 / 费用 8.49%/年 / 超额 −10.29%），band=0.02~0.08
    #   与 band=0 逐位相同 ⇒ 写非 1/top_n 整倍数的值等于写它所在区间的下界。
    buffer_ratio: float = 0.0
    no_trade_band: float = 0.0
    # max_swaps：硬换手上限——每次调仓最多换入 max_swaps 只新标的，其余名额强制
    # 用老持仓补足（按当期排名择优）。0 = 不限（严格 top-N，默认）。
    # 与 buffer_ratio / no_trade_band 的本质区别：那两个是「按排名放行」，而本信号
    # 的老持仓次月平均掉到第 476 名，根本进不了缓冲带（实测笔数只降 6%）；max_swaps
    # 是硬约束，不看排名，因此是唯一能真正把换手压到指定档位的手段。
    # 代价：被迫持有明显变差的标的，用换手换收益。见 docs/cost_reduction_search 系列。
    max_swaps: int = 0
    # reject_fallback：拒单顺延补位开关。True 时某只标的因「买不起一手」
    # （预算/现金不足）被拒，改为按候选全序顺延尝试下一只，直到买满目标只数。
    # 默认 False —— 保持与历史回测逐位可比（开启会改变成交结构与换手）。
    reject_fallback: bool = False
    execution_profile: AssetExecutionProfile | None = None
    share_classes: dict[str, str] | None = None
    spread_bps: float | None = None
    min_commission: float | None = None
    impact_coef: float = 0.0
    impact_vol: float = 0.02
    # Screener（regime 感知因子选择）
    use_screener: bool = False
    screener_lookback: int = 10
    screener_min_ic: float = 0.02
    screener_max_corr: float = 0.7
    screener_factors: list[str] | None = None
    # ── 波动率目标制仓位（vol targeting，2026-10 新增，默认 None=关）──
    # vol_target_annual：目标年化波动率（0.20 = 20%）。None=功能关，权重出口
    #   不乘 vol scale，行为与旧版完全一致。σ_p 用持仓等权组合日收益的滚动
    #   已实现波动估计（core.portfolio.portfolio_vol，窗口 vol_target_window）。
    # vol_target_lo/hi：缩放系数上下限。σ_p 高时 scale=target/σ_p<1 降仓；
    #   σ_p 低时加仓封顶 hi（默认 1.5，避免低波环境过度加杠杆）。与
    #   regime_scale 叠加时两个系数相乘后整体 clip 到 [lo, hi]。
    # vol_target_window：σ_p 估计窗口（交易日）。窗口不足时 scale 安全退化为 1。
    vol_target_annual: float | None = None
    vol_target_lo: float = 0.3
    vol_target_hi: float = 1.5
    vol_target_window: int = 60
    # ── 执行层双向调仓（sell-down-to-target，2026-10 新增，默认关）──
    # sell_down_to_target：名单内持仓目标权重缩小时部分减仓到目标。
    #   False（默认）= 关：卖出只发生在标的退出目标名单时，名单内持仓不
    #   减仓——权重缩放层（vol targeting/regime）调低目标后仓位降不下来，
    #   风险承诺被结构性封顶。True = 开：对 targets[k]>0 的持仓，当前权重
    #   高于目标权重且超出 weight_band 时按整手向下卖出差额（status=
    #   "rebalanced"）；同时买入段对已持仓改为按“目标市值−当前市值”增量
    #   补足，避免卖出释放的现金当天被整额买回同一持仓。（仅 cash_mode=True
    #   的现金撮合路径生效；long_short 多空与旧权重连续模型不受影响。）
    # weight_band：权重容差带（占组合市值的小数，注意**不是**目标权重的倍数）。
    #   判据是 `shares·open − pv·pct > pv·band` 才减（core/execution.py），
    #   ⇒ 单票触发减仓的阈值 = 目标权重 + band，折成相对倍数 = 1 + band·top_n
    #   （top_n=10 / band=0.15 ⇒ 2.5 倍目标；top_n=20 ⇒ 4 倍）。
    # 调小 → 更贴近目标、换手/费用上升；调大 → 更省换手、偏离持续更久。
    # 2026-12-06 实测（val 123 天、top_n=10、daily、含费用）：实际单票权重
    #   最大/目标 = 1.02×（p95 1.10×）、HHI 0.0891、等权 10 名满仓 ⇒
    #   本参数在现役口径下**从未被触及**，减仓段开关与否逐位相同。
    sell_down_to_target: bool = False
    weight_band: float = 0.15
    # ── 除权除息记账（缺陷 EC 正解，2026-12-06 新增；默认 True，见下方定调行）──
    # adjust_corporate_actions：True 时在除权日按 adjfactor 比值缩放持有股数，
    #   等价于「现金分红全额再投资 + 送转按比例扩股」，净值口径从此是**总回报**。
    #   旧口径把 ex-date 跳空当成真实亏损且永不回补：全样本 28441 个调整事件
    #   （占 (票,日) 0.644%），等权全池年化被低估 +2.92%/年（HAC t=+5.15），
    #   top10 两窗低估 +2.29pp / +9.01pp（§70.43）。
    #   为什么缩放股数而不是换成 adj_close：引擎的现金/整手模型全程用原始价
    #   成交与估值，换成复权价会让「买入价」与「持仓估值」不同口径（整手取整
    #   在复权空间失真）。缩放股数保持「原始价 × 股数」这一条记账链不变，
    #   只把企业行为注入股数，价值路径即等于总回报路径。
    #   面板缺 adjfactor 时自动降级为旧口径并打印一次可见警告（纪律⑭）。
    #   2026-12-06 定调：**默认 True**（正确记账才是默认，旧口径要显式关）。
    #   四窗 A/B（§70.52）：绝对年化 +1.02 / +2.82 / +8.98 / +6.02 pp，
    #   组合层超额 +0.75 / +3.39 / +6.13 / +5.76 pp，**4/4 窗同向为正**，
    #   最长 3.1 年窗日差 HAC t=+2.17（绝对）/ +2.59（超额）⇒ 走纪律⑨
    #   「三个以上窗口同向」+ 纪律⑪（记账错误的机制确定，不靠 t 检验）。
    adjust_corporate_actions: bool = True
    # ── 基准估值边界（缺陷 EJ 正解，2026-12-06 新增，默认 "close"）──
    # 现金/整手路径的净值是**收盘对收盘**（`nav[t] = (cash + Σ shares·close[t]) / capital`），
    # 而基准一直取 `o2o = open_ff.pct_change()`（**开盘对开盘**）。两者跨的区间不同：
    #   o2o(t) = 日内(t−1) + 隔夜(t)，c2c(t) = 隔夜(t) + 日内(t)
    # 只共用隔夜腿，日内腿错开一天 ⇒ 超额 = c2c 组合 − o2o 基准里混进一段纯调度噪声。
    # 实测（主力模型、2023-05~2026-06、748 天）：`corr(bench, 自算 o2o 池)=+1.000`、
    # `corr(nav, 自算 c2c 池)=+0.851`、而同标签 `corr(nav, bench)` 只有 **+0.208**；
    # 超额 σ 被撑到 **37.47%**，换成 c2c 基准立刻降到 **16.51%**（2.27 倍），
    # 同一分子的 z 从 **+0.95 → +2.07**。⇒ 全项目「超额 / 超额夏普 / z」都被这段
    # 噪声压掉一半分辨力（§70.61，纪律㉞「分子分母必须同一条序列」的直接命中）。
    # 只作用于现金路径；权重连续路径的净值本来就是按 o2o 复利（`raw = Σ rr·hold`），
    # 那里 o2o 基准是同口径的，不能一起改。
    # 回退：显式传 bench_basis_cash="open"（旧口径，仅供复现历史读数）。
    bench_basis_cash: str = "close"
    # ── 印花税按法定分段（缺陷 EY 正解，2026-12-06 新增，默认 True）──
    # statutory_stamp_duty：True 时卖出费率按 `trading_config.STAMP_DUTY_SCHEDULE`
    #   逐日解析（卖出佣金万2.5 + 当日法定印花税），而不是用一个常数全价。
    #   旧口径 `SELL_COST=0.00125` 是「佣金万2.5 + 印花税万10」，那是 **2023-08-28 之前**
    #   的法定费率；2023-08-28 起印花税由千分之一减半至万分之五 ⇒ 法定全价 0.00075。
    #   本仓库所有可信窗口都从 2023-05 起，其中 2023-05-01~2023-08-25 仍是万10，
    #   因此必须**逐日**解析，不能整体改成 0.00075（那会高估这 80 天）。
    #   四窗 A/B（§70.76）：年化 +2.80~+5.96pp、年费率降 1.68~3.13pp，
    #   **4/4 窗同向为正、4/4 窗差值序列 HAC |t|≥2**（+3.46~+6.94）
    #   ⇒ 记账口径错误，机制确定（纪律⑪），不是挑参数。
    #   只作用于股票腿；ETF（免征印花税）与场外基金（申赎费阶梯）不受影响。
    #   回退：显式传 statutory_stamp_duty=False，或显式钉一个 sell_cost 值。
    statutory_stamp_duty: bool = True
    # ── 法定费用分解（缺陷 EZ 正解，2026-12-06 新增，默认 True）──
    # statutory_fee_split：True 时把单边费用拆成**三个独立法定项**再相加 ——
    #   佣金 `max(金额×佣金率, min_commission)` + 印花税 `金额×当日税率`（仅卖出）
    #   + 过户费 `金额×TRANSFER_FEE`（双向）。
    #   旧实现 `_fee(金额, 全价费率) = max(金额×全价费率, min_commission)` 把三项
    #   合成一个费率再套最低额，而**印花税与过户费都没有最低额** ⇒ 小额卖出单被少收，
    #   净值被系统性高估（四窗实测 0.39~1.40pp/年）。过户费此前完全不在模型里。
    #   只作用于股票腿（ETF 免印花税、无过户费；场外基金走申赎费阶梯）；
    #   且必须与 statutory_stamp_duty=True 同时成立（分解要用逐日印花税分量）。
    #   回退：显式传 statutory_fee_split=False 即回到 2026-12-06 的合并口径。
    statutory_fee_split: bool = True


def non_finite_params(cfg: BacktestConfig) -> list[str]:
    """列出配置里的非有限数值形参（`NaN` / `inf`），空列表表示全部有限。

    缺陷 NO（§70.254）：这些形参此前**没有任何入口守卫**，而两类后果都不好读：
    - 直接崩：`capital=nan` / `slippage_bps=nan` / `buy_cost=nan` 走到整手取整时抛
      `ValueError: cannot convert float NaN to integer`；`amount_q=nan` 抛
      `ValueError: Quantiles must be in the range [0, 1]`。崩了至少看得见，但报错信息
      只说「无法转整数」，指不回是谁传了 NaN。
    - 静默失效（更危险）：`price_ceiling=nan` / `max_participation=nan` /
      `position_scale=nan` / `no_trade_band=nan` / `selection_pct=nan` 全部**跑通且净值
      与不设约束时逐位相同** —— 因为 `x > nan` / `x < nan` 恒 `False`，阈值判断直接
      失效，风险旋钮变成空转，读数上看不出任何异常（同族：缺陷 NM 的下单表 NaN 价格、
      纪律 305「`abs(x) < t` 之前先答 x 有没有值」）。

    判据按**值**判而不是按注解判（`isinstance(val, float) and not math.isfinite(val)`）：
    注解解析要处理 `float | None` 与字符串化注解，容易漏；按值判对 `bool`/`int`/`str`
    天然免疫，也不会跟新加的形参脱节。
    """
    out: list[str] = []
    for f in _dataclass_fields(cfg):
        val = getattr(cfg, f.name, None)
        if isinstance(val, float) and not math.isfinite(val):
            out.append(f"{f.name}={val!r}")
    return out


def require_finite_params(cfg: BacktestConfig) -> None:
    """入口守卫：任一数值形参非有限即抛，报错要指得出是哪几个参数。"""
    bad = non_finite_params(cfg)
    if bad:
        raise ValueError(
            "回测参数必须是有限数（NaN/inf 会让阈值判断静默失效，或让整手取整崩溃）："
            + ", ".join(bad)
        )


def run_backtest_config(cfg: BacktestConfig) -> dict:
    """按 BacktestConfig 执行完整回测管线（阶段 1-4）。"""
    require_finite_params(cfg)
    from .prepare import _prepare_backtest
    from .factor_matrix import _build_factor_matrix
    from .simulate import _simulate
    from .result import _finalize_result

    prep = _prepare_backtest(cfg)
    fctx = _build_factor_matrix(cfg, prep)
    sim = _simulate(cfg, prep, fctx)
    return _finalize_result(cfg, prep, fctx, sim)


def run_backtest(
    panel: pd.DataFrame,
    codes: list[str],
    factor: str,
    ascending: bool,
    start: str,
    end: str,
    capital: float,
    top_n: int,
    freq: str = "monthly",
    buy_cost: float = trading_config.BUY_COST,
    sell_cost: float = trading_config.SELL_COST,
    amount_q: float = trading_config.AMOUNT_Q,
    affordable: bool = True,
    lot_size: int = 100,
    warmup_days: int | None = None,
    cash_mode: bool = True,
    limit_flags: bool = True,
    exclude_st: bool = False,
    price_ceiling: float = 0.0,
    slippage_bps: float = trading_config.SLIPPAGE_BPS,
    max_participation: float = trading_config.MAX_PARTICIPATION,
    max_weight: float | None = None,
    industry_map: dict[str, str] | None = None,
    industry_cap: int | None = None,
    factor_builder: Callable | None = None,
    external_scores: pd.DataFrame | None = None,
    factor_weights: dict[str, float] | None = None,
    factor_directions: dict[str, bool] | None = None,
    analyze: bool = False,
    long_short: bool = False,
    short_n: int | None = None,
    short_cost_rate: float = 0.0,
    industry_neutral: bool = False,
    use_financial: bool = False,
    risk_neutral: bool = False,
    adx_filter: float | None = None,
    chandelier_mult: float = 0.0,
    chandelier_period: int = 22,
    regime_adx: float | None = None,
    regime_scale: float = 0.5,
    selection_mode: str = "top_n",
    selection_pct: float = 0.10,
    min_positions: int = 1,
    max_positions: int | None = None,
    min_score: float | None = None,
    weight_mode: str = "equal",
    position_scale: float = 1.0,
    execution_profile: AssetExecutionProfile | None = None,
    share_classes: dict[str, str] | None = None,
    spread_bps: float | None = None,
    min_commission: float | None = None,
    impact_coef: float = 0.0,
    impact_vol: float = 0.02,
    use_screener: bool = False,
    screener_lookback: int = 10,
    screener_min_ic: float = 0.02,
    screener_max_corr: float = 0.7,
    screener_factors: list[str] | None = None,
    buffer_ratio: float = 0.0,
    no_trade_band: float = 0.0,
    max_swaps: int = 0,
    reject_fallback: bool = False,
    vol_target_annual: float | None = None,
    vol_target_lo: float = 0.3,
    vol_target_hi: float = 1.5,
    vol_target_window: int = 60,
    sell_down_to_target: bool = False,
    weight_band: float = 0.15,
    adjust_corporate_actions: bool = True,
    bench_basis_cash: str = "close",
    statutory_stamp_duty: bool = True,
    statutory_fee_split: bool = True,
) -> dict:
    """事件驱动回测：T+1、一手 100 股、费用、可承载性过滤。

    策略只需提供「每个信号日的因子得分」，引擎负责月度/周度调仓、
    停牌继承、买卖成本与净值计算。

    warmup_days: 因子预热天数。短窗口回测时（如只看近半年），动量/波动类
    因子在窗口起点没有足够历史，会用 start 前 warmup_days 个自然日的数据
    计算因子，但净值仍从 start 开始输出。None 表示不预热（窗口即计算区间）。

    industry_map/industry_cap: 行业分散约束。industry_map 为 {code: 行业}，
    调仓时每个行业最多选 industry_cap 只，选不满 top_n 时按实际数量等权。

    industry_neutral: 行业中性化。选股前把因子得分按行业内截面去均值，
    消除行业/风格暴露，再按中性化后的得分排序。

    use_financial: 使用财务因子（PG fina_indicator/income），因子名在
    FINANCIAL_FACTORS 中或组合权重含财务因子时自动开启。

    risk_neutral: 完整风险中性化（风格+行业）。选股前把因子得分对
    风格/行业暴露回归取残差；同时返回 risk_attribution（期末持仓风险分解）。
    需提供 industry_map。

    long_short: 多空对冲模式。多头买 top_n 只（等权 +1），空头卖最弱
    short_n 只（等权 -1），净敞口为 0（名义多头 = 名义空头 = 1 倍资金）。
    short_cost_rate: 空头年化融券费率（占空头名义的比例/年），默认 0。

    factor_builder: 可选的自定义因子构建函数，签名与 build_factor_frames 一致
    (close, am20, turn20) -> {因子名: 得分矩阵}。默认使用本模块内置实现。

    analyze: 额外计算因子质量（20 日未来收益的 Spearman IC + 5 分组收益），
    返回 factor_quality（含 ic_series / group_table）。默认 False 保持轻量。

    cash_mode: 现金/整手执行模型（与模拟盘同口径，默认 True）。按实际资金、
    100 股整手、先卖后买、费用从现金扣、涨停拒买/跌停拒卖、拒单不补仓，
    每日收盘按 close 估值；False 时保留旧的权重连续模型。

    limit_flags: 是否启用涨跌停过滤（涨停不可买入、跌停不可卖出）。
    exclude_st: 是否把 ST 从**可选股票池**里剔除（分数置 NaN）。默认 False 保持
    历史口径；生产名单（`scripts/predict_ml_composite.py`）恒为 True，页面/
    门禁要复现实盘可买集合时必须传 True（缺陷 GG，§70.109）。
    price_ceiling: 选股池价格上界（元）。>0 时当日 close 高于该值的票分数置 NaN。
    默认 0.0 保持历史口径；生产推分只留 close ≤ 10 元，页面/门禁要复现实盘池时必须
    传 `trading_config.GATE_PRICE_CEILING`（缺陷 HS，§70.143）。
    slippage_bps: 固定滑点（基点），买入价=开盘×(1+bps/1e4)，卖出反向。
    max_participation: 流动性约束，单笔买入金额 <= 20日均成交额 × 该比例。
    max_weight: 单票权重上限（占组合市值比例），None 表示不限制。

    adjust_corporate_actions: 除权除息记账。**默认 True（总回报口径，缺陷 EC 正解）**：
    除权日按面板 adjfactor 比值缩放持有股数。显式传 False 恢复旧口径（未复权，
    除权跳空被当成真实亏损，绝对年化被系统性低估 ~+2.9pp/年）。
    注：本 docstring 曾写「默认 False=旧口径」而字段默认早已改成 True——
    声明默认与实参默认不一致时，声明默认往往是死的（纪律 153），此处按代码改正。
    """

    cfg = BacktestConfig(
        panel=panel, codes=codes, factor=factor, ascending=ascending,
        start=start, end=end, capital=capital, top_n=top_n,
        freq=freq, buy_cost=buy_cost, sell_cost=sell_cost,
        amount_q=amount_q, affordable=affordable, lot_size=lot_size,
        warmup_days=warmup_days, cash_mode=cash_mode, limit_flags=limit_flags,
        exclude_st=bool(exclude_st),
        price_ceiling=float(price_ceiling if price_ceiling is not None else 0.0),
        slippage_bps=slippage_bps, max_participation=max_participation,
        max_weight=max_weight, industry_map=industry_map,
        industry_cap=industry_cap, factor_builder=factor_builder,
        external_scores=external_scores, factor_weights=factor_weights,
        factor_directions=factor_directions, analyze=analyze,
        long_short=long_short, short_n=short_n,
        short_cost_rate=short_cost_rate, industry_neutral=industry_neutral,
        use_financial=use_financial, risk_neutral=risk_neutral,
        adx_filter=adx_filter, chandelier_mult=chandelier_mult,
        chandelier_period=chandelier_period, regime_adx=regime_adx,
        regime_scale=regime_scale, selection_mode=selection_mode,
        selection_pct=selection_pct, min_positions=min_positions,
        max_positions=max_positions, min_score=min_score,
        weight_mode=weight_mode,
        position_scale=position_scale,
        execution_profile=execution_profile, share_classes=share_classes,
        spread_bps=spread_bps, min_commission=min_commission,
        impact_coef=impact_coef, impact_vol=impact_vol,
        use_screener=use_screener,
        screener_lookback=screener_lookback,
        screener_min_ic=screener_min_ic,
        screener_max_corr=screener_max_corr,
        screener_factors=screener_factors,
        buffer_ratio=buffer_ratio,
        no_trade_band=no_trade_band,
        max_swaps=int(max_swaps or 0),
        reject_fallback=bool(reject_fallback),
        vol_target_annual=vol_target_annual,
        vol_target_lo=vol_target_lo,
        vol_target_hi=vol_target_hi,
        vol_target_window=vol_target_window,
        sell_down_to_target=sell_down_to_target,
        weight_band=weight_band,
        adjust_corporate_actions=bool(adjust_corporate_actions),
        bench_basis_cash=str(bench_basis_cash or "close"),
        statutory_stamp_duty=bool(statutory_stamp_duty),
        statutory_fee_split=bool(statutory_fee_split),
    )
    return run_backtest_config(cfg)
