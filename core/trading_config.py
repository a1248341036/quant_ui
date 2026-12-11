"""统一交易参数配置 —— 全平台唯一默认值来源。

所有回测、模拟盘、因子门禁、前端默认值均从这里取。
以后改参数只需改这一个文件。

散户口径（10万级资金）：
  - 佣金：买卖各万2.5 (0.00025)，单笔最低 5 元（**只对佣金项兜底**）
  - 印花税：卖出单边，2023-08-28 起万5（此前万10），**无最低额**
  - 过户费：双向 0.001%（`TRANSFER_FEE`）
  - 滑点：3bps
  - 参与率：10%（小资金无流动性压力）
  - 选股：top 0.4% ≈ 20只
  - 流动性下限：500万（20日均成交额）
  - 资金：10万
"""
from __future__ import annotations

# ── 核心交易参数 ──
CAPITAL: float = 100_000.0          # 初始资金（10万）
BUY_COST: float = 0.00025          # 买入佣金（万2.5）
SELL_COMMISSION: float = 0.00025   # 卖出佣金（万2.5，仅佣金，不含印花税）
# 印花税：**卖出单边征收**，税率由法定调整过一次（2023-08-28 由千分之一减半至万分之五）。
# 详情见下方 STAMP_DUTY_SCHEDULE 与 sell_cost_series()。
STAMP_DUTY_SCHEDULE: tuple[tuple[str, float], ...] = (
    ("2008-09-19", 0.0010),        # 单边征收，卖出千分之一（万10）
    ("2023-08-28", 0.0005),        # 减半征收，卖出万分之五（万5）
)
# 旧口径常量：万12.5 = 佣金万2.5 + 印花税万10（**2023-08-28 之前**的法定全价）。
# 保留它做两件事：①向后兼容既有调用方/前端默认值；②作「调用方没改费率」的哨兵
# ——`sell_cost_series()` 见到它就按日期解析法定税率，被显式改成别的值则原样使用。
# **不要再把它当成「当前卖出总费率」**：2023-08-28 起的法定全价是 0.00075
# （佣金万2.5 + 印花税万5），见 docs/alphaagent_effect_diagnosis_20261203.md §70.76。
SELL_COST: float = SELL_COMMISSION + STAMP_DUTY_SCHEDULE[0][1]   # = 0.00125
# 过户费：**双向**按成交金额收取，沪深 2022-04-29 起统一为 0.001%（十万分之一）。
# 它与佣金/印花税是**三个独立法定项**，此前完全没有进费用模型（缺陷 EZ，§70.77）：
# 按 62.8 倍/年单边换手，漏计约 0.13pp/年；引擎默认口径下四窗 0.07~0.13pp/年。
TRANSFER_FEE: float = 0.00001
SLIPPAGE_BPS: float = 0.0          # 固定滑点（基点）：散户小资金低频日频，滑点不计（与米筐镜像口径一致）
MAX_PARTICIPATION: float = 0.10    # 单笔买入 <= 20日均成交额 × 此比例
LOT_SIZE: int = 100                # 整手股数
# ── am20 成交额分位过滤：唯一真源（2026-12-04 收口）─────────────────────────
# 含义：每个调仓日按当日 am20（20 日均成交额）做截面分位，剔掉最低的
#       AMOUNT_Q 比例，再在剩余域内选股。0.0 = 不分位剔除。
#       **没有绝对金额兜底**（缺陷 FH，docs §70.86 订正）：早先这里写「只由
#       MIN_AM20_YUAN（绝对金额下限）兜底」，但那个常量全仓零消费者，主引擎
#       `core/engine/simulate.py:195` 只做分位、不做绝对下限；真存在的绝对下限
#       只有门禁链路的 `GATE_MIN_AM20_YUAN`。
# 生效范围（同样写在 §70.86）：**只有主引擎实现**（`core/engine/simulate.py` 两个支路
#       各一处 `nanquantile(am20, amount_q)`）。事件引擎（聚宽/模拟盘事件腿/扫描）
#       只把这个值存进 `Context.amount_q`，没有任何消费点，传非 0 值会打一次性
#       可见告警——聚宽语义里选股由用户代码决定，本就没有分位过滤这个概念。
# 收口前四个值在漂：core/engine/config.py 的 run_backtest 签名默认 0.3、
#       本文件 0.2、core/paper/rebalance.py 裸字面量 0.2、ML 链路要求 0.0。
#       同一批候选仅改这一个参数，超额年化中位差 9.77pp
#       （docs/alphaagent_effect_diagnosis_20261203.md §20.6）。
# 为什么取 0.2 而不是 0.0：0.0 吃的是 am20 最低档的低流动性溢价，容量受限
#       （10 万级可执行，100 万起步吃力），不能作全局默认。ML 门禁属特例，
#       必须显式传 --gate-amount-q 0（AGENTS.md 已定调）。
# 调大（如 0.3）：剔得更多、候选域变浅，负流动性因子被误杀（实测超额 -15.33%）。
# 调小（如 0.0）：超额升到 +1.59%，代价是容量收缩。
# 改本值 = 改全局回测口径，必须同步更新单测与 docs。
AMOUNT_Q: float = 0.2
# ── 生产（ML 组合）口径：am20 分位下限（缺陷 HI，docs §70.134）─────────────
# AGENTS.md 定调「**ML 门禁必须带 `--gate-amount-q 0`**」：ML 组合的 alpha 尾部全在
# am20 最低那一档（top10 的 am20 中位 0.12~0.45 亿，全市场 20% 分位阈值约 0.5 亿），
# 用全局默认 AMOUNT_Q=0.2 会把整条 alpha 尾部剔掉（同窗口、top10 日频、10 万：
# 超额夏普 `0.2 → ≈0`、`0.05 → 1.24`、`0.0 → 1.88`）。但那是**命令行**上的约定，
# 代码里 `train_ml_composite --gate-amount-q` 的默认值是 **None**（= 不改引擎默认），
# 而模拟盘 `DEFAULT_RISK["amount_q"]` 取自 `AMOUNT_Q` ⇒ 「按 AGENTS 的命令训练的
# 那份分数」与「模拟盘/回测页重放它的口径」是两个候选域，且此前没有任何地方能看见。
# 本常量是**生产/门禁口径的唯一真源**（不要再在别处写字面量 0.0，纪律 116）：
#   · `core.paper.NEW_ACCOUNT_RISK_CALIBER` **不**采用它——新账户的默认参照仍是
#     「回测页默认」，把生产特例写进通用默认会静默改掉非 ML 账户的读数；
#   · 但 `storage.risk_caliber()` 会把「账户生效 amount_q vs 本常量」的差异
#     （`prod_differences`）随读数返回，模拟盘回放时也打印可见告警（纪律 79）。
# 改本值 = 改生产口径，必须同步 docs §70.134 与
# `tests/test_paper_amount_q_caliber.py`、`tests/test_paper_caliber.py`。
PROD_AMOUNT_Q: float = 0.0
WARMUP_DAYS: int = 400            # 因子预热天数
CASH_MODE: bool = True             # 现金/整手执行模型
LIMIT_FLAGS: bool = True            # 涨跌停过滤

# ── 选股参数 ──
SELECTION_MODE: str = "top_pct"    # 动态百分比选股
SELECTION_PCT: float = 0.004       # top 0.4% ≈ 20只（回测对比页口径）
TOP_N: int = 20                    # 固定模式下选 20 只
FREQ: str = "weekly"               # 默认调仓频率

# ── 流动性硬过滤 ──
# **目前没有引擎消费它**（缺陷 FH，docs §70.86）：`AMOUNT_Q` 的注释曾把它写成
# 「分位过滤之外的绝对兜底」，但全仓除 `defaults()` 之外零引用 ⇒ 改它不影响任何读数。
# 事件引擎的候选域就是传入的 codes；主引擎只做分位。真实现的绝对下限只有门禁链路
# `GATE_MIN_AM20_YUAN`。这里保留常量只为 `defaults()` 的键集合稳定与口径可查，
# **不要**把它接进面板白名单（`core/trading_config_store.EDITABLE_KEYS`）当旋钮——
# 要么先实现引擎侧过滤，要么让它老实待着当文档。
MIN_AM20_YUAN: float = 5_000_000.0  # 20日均成交额下限（500万）

# ── 回测对比参数（多策略对比页面）──
COMPARE_CAPITAL: float = 100_000.0  # 对比页资金
COMPARE_TOP_N: int = 3              # 对比页每策略选 3 只

# ── 页面 / API 回测的调仓规则（唯一真源；缺陷 FB，docs §70.79）──
# 背景：`core/engine/config.py` 里 `buffer_ratio` / `no_trade_band` 的 dataclass 默认
# 是 **0.0 / 0.0**（历史向后兼容口径，脚本与探针/回归靠它逐位复现），而
# `EngineGateCriteria`（交付门禁）与 docs 里全部头条 A/B 表用的是 **0.5 / 0.25**
# （`probe_ec_engine.BASE` 同值）。此前 `backend/routers/backtest.py` 的
# `BacktestRequest` **两个字段都没有**，页面上跑的一直是 `0.0 / 0.0`
# ⇒ **页面看到的净值与交付口径/文档基线不是同一套交易规则**：
#   · `buffer_ratio=0.0` ⇒ 严格 top-N，老持仓只要掉出前 N 就换掉；
#   · `no_trade_band=0.0` ⇒ 名次一有变化就整天重排。
# 两者一起把换手顶到上限，成本吃掉超额（§70.32/§70.46：最长窗 band 0.15→0.25 是
# 超额 +8.53%→+14.43%、年成本 7.24%→6.78%，12/12 个 band>0.15 的格子都优于 0.15）。
# ⇒ 页面默认改用量产口径；要回到「每次全换」的原始口径，显式传 0.0 即可（判据未删）。
BACKTEST_BUFFER_RATIO: float = 0.50   # buffer zone 比例（老持仓落在 top-(N+M) 内则保留）
BACKTEST_NO_TRADE_BAND: float = 0.25  # 免调带阈值（|新−老|/top_n ≤ band 则整天不调）
BACKTEST_SELL_DOWN_TO_TARGET: bool = False  # 目标权重是「目标市值」语义 ⇒ 默认不需要减仓
# ── 分数停更守卫（缺陷 QA，2026-12-16）──
# 背景：调仓日候选为空时，引擎卖出段的判据是 `if targets.get(k, 0.0) > 0: continue`
# （`core/execution.py`）⇒ **它把「没有目标」读成「目标组合是空仓」，把持仓全卖掉**。
# 而候选为空的常见成因之一是**外部 ML 分数停更**（`data/stock/pred_demo.parquet`
# 没有被重新推送），不是策略判断「现在该空仓」。2026-12 模拟盘 7/9 两个账户就是
# 这样被清成 0 持仓：分数停在 11-27、12-01 调仓日的信号日 11-28 整行无分数 ⇒
# 全仓卖出、此后再无买入，净值连续 10 天逐位相同，日志里只有 info 级「成交 0 笔」。
# 判据与动作分开：**判据**是「信号日整行没有任何分数」（不是「个别票缺分」）；
# **动作**是保持原持仓不动——那份老名单由最后一份有效分数给出，比空仓更接近
# 用户的真实意图。阈值只决定**告警级别**、不决定动作：偶发一天缺分与真停更
# 都要保持持仓，区别只在要不要吵醒人。
# 调大 ⇒ 更晚才升级成 error；调小 ⇒ 数据延迟一天就报错。
# 默认 10 个交易日 ≈「两周内必须有人重新推分」。
STALE_SIGNAL_MAX_GAP_DAYS: int = 10
# 停更时是否保持原持仓。True（默认）= 保持持仓 + 可见告警；False = 回到旧口径
# （没有目标即清仓，仅供复现 2026-12 之前的历史读数）。
STALE_SIGNAL_HOLD: bool = True
# 回测页 / 门禁的选股池是否剔除 ST（缺陷 GG，§70.109）。
# 取值依据只有一条：**生产推分链路 `scripts/predict_ml_composite.py` 默认剔 ST**
# （`_apply_st_mask` 把 ST 的 (date, code) 分数置 NaN，`--keep-st` 才关掉），
# 实盘名单永远买不到 ST。页面/门禁要复现实盘可买集合，就必须同口径。
# 引擎 `BacktestConfig.exclude_st` 默认仍是 False（历史逐位可比），
# 二者不同源是**故意的**：改页面口径不等于改引擎基线。
BACKTEST_EXCLUDE_ST: bool = True
# 回测页/门禁的选股池是否剔除科创板+创业板（`services.build_codes` 的第二个实参）。
# 它决定的是**股票池本身**，不是选股规则：同一个因子在「主板池」与「全 A 池」上
# 是两份完全不同的读数（HD/§70.131：门禁前 10 名里 40~60% 非主板）。
# 2026-12-13 之前这个值在 4 个请求模型里各写一遍 `True`，而「最新名单」
# （`/signals`、`/signals/orders`）干脆把它**写成字面量实参**、请求里没有字段
# ⇒ 回测页取消勾选后名单仍按主板池出票（缺陷 JC，§70.163）。
# 这里是唯一真源；请求模型的默认值必须引用它，不要再写字面量。
BACKTEST_EXCLUDE_KECHUANG: bool = True
# 除权除息记账与基准估值边界（缺陷 GJ，§70.113）：这两项此前**只在引擎 dataclass
# 里**有默认（`adjust_corporate_actions=True` / `bench_basis_cash="close"`），
# `core/paper/` 一个字都没提 ⇒ 模拟盘靠「恰好等于引擎默认」与页面保持一致。
# 那是运气不是口径：谁动一次 dataclass 默认，模拟盘就静默漂移（缺陷 GI 的形态）。
# 这里给出配置中心常量，模拟盘与页面都从这里取，且可被账户 `risk_config` 显式覆盖。
BACKTEST_ADJUST_CORPORATE_ACTIONS: bool = True
BACKTEST_BENCH_BASIS_CASH: str = "close"  # "close"=收盘对收盘（与净值同边界）/"open"=旧口径
# 交付门禁的**可买板块集合**（缺陷 HD，§70.131）。取值来自 `core.boards.BOARD_SETS`：
#   "main"          沪深主板（600/601/603/605/000/001/002/003）
#   "main_chinext"  加创业板 300/301/302
#   "all"           全板池（= 2026-12-09 之前的门禁实际口径）
# 默认 `main` 的取值依据同样是「口径必须同源」，与 `BACKTEST_EXCLUDE_ST` 成对：
#   ① 每周名单 `backend/stacking_ops_service.py` 用 `_is_mainboard` **只出主板**
#      （页面上直接写着「无创业板/科创板权限，本表仅含沪深主板」）；
#   ② 实盘推分 `scripts/push_pred_scores.py --board main` 默认 **只推主板**；
#   ③ 回测页 `BacktestRequest.exclude_kechuang=True` 默认 **只买主板**。
# 而门禁此前 `codes = [str(c) for c in wide.columns]`（全板池）⇒ 门禁读数的主语不是
# 实盘能买的那个组合。同分数四窗实测：门禁前 10 名里 **40~60% 非主板**
# （创业板 26.5~41.0%、科创板 13.4~25.1%），超额差 4/4 窗同号为 4.17~5.53pp（HAC t<1）。
GATE_BOARD: str = "main"
# 低价池上界（缺陷 HS，§70.143）：实盘推分只留 **当日 close ≤ 10 元** 的票
# （`scripts/predict_ml_composite.py::_apply_low_price_floor`，`--low-price-floor`
# 默认 10.0），而门禁/回测页此前**没有任何价格约束**（`core/` 全目录
# `min_price|price_floor|低价` 命中 0）⇒ 门禁报的超额描述的是一个实盘买不到的组合。
# 量级不是「边缘差异」：raw 分数 top10 里 **97.8% 的行**被这条掩码剔掉，
# 530 个共同交易日里 top10 与 pred 名单的重合度**中位 0.000、0/530 天完全一致**
# （池子：pred 1680 只 / close 分位 [1.17, 6.06, 9.05, 10.00]，raw 5543 只 / 中位 14.42 元）。
# 三窗 A/B（同分数、同面板、只多这条掩码，`probe_lowprice_pool.py`）：
# 超额差 A(全市场)−B(低价池) = **−38.04 / −5.59 / −5.87 pp**（3/3 同号为负，
# 即低价池更高；差值 HAC |t| 0.33~0.93 判不动 ⇒ 只说明「不是同一个组合」，
# 不构成「低价池更好」的裁决）。与 2026-11-26 的 2×2 归因同向（+2.1pp / +1.0pp）。
# 取值 10.0 来自推分链路的默认值，这里是它的**唯一真源**（纪律 142）；
# `0`/`None` = 不过滤（复现 2026-12-12 之前的门禁读数）。
# 引擎 `BacktestConfig.price_ceiling` 默认仍是 0.0（双口径故意，同 FB/FC/GG）。
GATE_PRICE_CEILING: float = 10.0

# ── 运营总览「最新名单」的一手预算（元）────────────────────────────────────
# 含义：名单上「≤X 元/手」那一列拿什么预算去比。单位元，按整手（`LOT_SIZE` 股）计。
# 为什么是 700：这是散户 10 万口径里「一只票一手不超过总资金 0.7%」的经验线，
#   实际操作者是拿它做「10 只各一手能不能都买得起」的粗筛，不是资产配置比例。
# 调大 → 更多名字显示 ✓（判「买得起」变宽松）；调小 → 名单里更多 ✗。
# 影响范围：只有 `backend/stacking_ops_service._latest_watchlist` 的展示列，
#   **不进回测、不进选股、不进任何交付门槛**（不是 `GATE_PRICE_CEILING` 那种产品口径）。
# 读不出/非有限/≤0 时该列一律「未测」，不判「买不起」（缺陷 OL，docs §70.276）。
WATCHLIST_LOT_BUDGET_YUAN: float = 700.0

# ── 模拟盘「读数滞后」的判定线（交易日）────────────────────────────────────
# 含义：账户最近一条估值日落后「尺子的最近交易日」多少个交易日算滞后。
# 为什么要有一条线：模拟盘账户的 `status` 只有 `active/paused` 两态，回放失败时
#   状态**不会**变化（缺陷 OU）⇒ 「仍在运行」与「十天没动」在页面上同形；这条线
#   只用来把 `days_behind` 翻成 `stale=True/False`，读数本身始终下发。
# 为什么是 5：A 股连续休市最长约 9 个日历日（春节/国庆），换算成交易日不超过 5 个；
#   取 5 都能容忍一个长假，又能在「第二周还没落库」时报警。调大 → 更迟钝；调小 → 长假
#   期间误报。
# 影响范围：只有 `core.paper` 的读侧（`account_staleness` 及其两个消费点）与页面提示，
#   **不进回测、不进选股、不进任何交付门槛**，也不进 `defaults()`（那张表是引擎口径表）。
PAPER_STALE_TRADING_DAYS: int = 5

# ── 最低佣金（股票真源）──
# 缺陷 MU（§70.231）：模拟盘新建**股票**账户的最低佣金一直是 `DEFAULT_RISK` 的 0.0，而引擎侧
# `core/assets.STOCK_PROFILE.min_commission` 是 5.0 ⇒ `rebalance._run_one_factor` 把 risk 里的
# 0.0 **显式**传下去，`prepare` 的「None 才回落 profile」判定不触发 ⇒ 最低佣金被静默关掉。
# 这与 GI / HU / HV 是同一条病：「模拟盘 ≠ 回测」，只是这次漏的是成本项而不是选股项。
#
# 取值 5.0 = 券商单笔佣金下限。实测（data/db/quant.db，同本金 5 万）：
#   · 账户 7（min_commission=5.0）422 笔成交里 **232 笔（55.0%）**恰好踩在 5.00 元，中位费用 5.0000；
#   · 账户 8/9（=0.0）中位费用只有 **1.2291 / 3.2699** 元 —— 同一批单，成本差 4 倍。
# 调小：小单成本被低估（5 万 / top20 每名约 2500 元，万2.5 = 0.625 元 << 5 元）；
# 调大：10 万 / top5 每名 2 万时完全不触发，等于白设（盈亏平衡点是「每名 ≥ 2 万」）。
# 真源位置：本常量。`core/assets.STOCK_PROFILE` 与 `core/paper.storage.BACKTEST_REFERENCE_CALIBER`
# 都引用它（纪律 116：口径数字只活在配置中心，不许在各处重写 5.0）。
MIN_COMMISSION: float = 5.0        # A 股单笔最低佣金（元）

# ── ETF / 基金覆盖（当用户未显式指定时）──
ETF_BUY_COST: float = 0.0003       # ETF 买入费率（万3）
ETF_SELL_COST: float = 0.0003      # ETF 卖出费率（万3）
ETF_SPREAD_BPS: float = 2.0        # ETF 买卖价差
ETF_MIN_COMMISSION: float = 5.0    # ETF 最低佣金（元）
FUND_BUY_COST: float = 0.0015      # 场外基金申购费率
FUND_SELL_COST: float = 0.0050     # 场外基金赎回费率

# ── AlphaAgent 因子门禁专用 ──
# 散户 10 万实盘口径：top 0.1% ≈ 5 只（10万/5=2万/只，1 手可覆盖 200 元以下股票；
# 此前 0.4%≈20 只导致 10 万资金系统性买不起中高价股，拒单 190+ 笔、持仓仅 6.4 只）。
GATE_CAPITAL: float = 100_000.0     # 门禁回测资金
GATE_SELECTION_PCT: float = 0.001  # 门禁选股百分比（≈5只）
GATE_TOP_N: int = 5                 # 门禁固定选股数
GATE_SLIPPAGE_BPS: float = 0.0     # 门禁滑点（与全局滑点一致，散户口径不计）
GATE_MAX_PARTICIPATION: float = 0.10  # 门禁参与率
GATE_MIN_AM20_YUAN: float = 5_000_000.0  # 门禁流动性下限
# ⚠ 2026-12-05 起下面两个超额阈值**不再是生效默认值**（缺陷 DQ / docs §70.21）：
# 门禁的 `min_excess_annual` / `min_excess_sharpe` 默认已降级为「只记录不裁决」
# （EngineGateCriteria 默认 None）。理由是**量的精密度不够**，不是方向错：
# 裁决窗口 val 段 483 个交易日 ⇒ T = 1.98 年。
#   · 超额年化：SE ≈ 超额波动/√T；实测超额波动中位 40~55%/年 ⇒ SE ≈ 38pp，
#     阈值 3% 只有 **0.08 个标准误**；全池 151 个（生产口径）中位 −11.48%、
#     最大 +63.26%，整条分布躺在 ±1SE 内。
#   · 超额夏普：Lo(2002) SE = √((1+SR²/2)/T)；SR=0.5 时 SE = 0.754 ⇒
#     阈值 0.5 只有 **0.33 个标准误**，2SE「噪声底」= 1.508；SR=1.174 时 1.847。
#     而全池四个口径角实测最大值只有 1.358（研究）/ 1.174（生产）
#     ⇒ **没有任何一个因子触及自身噪声底**。
# 这两个常量保留为「要恢复硬门时的参照值」：显式传 `engine_gate.min_excess_annual=0.03`
# / `min_excess_sharpe=0.5` 才按它裁决（判据代码未删）。
# 变精密只有两条路：拉长裁决窗口（T 1.98→7.16 年把 2SE 从 1.51 降到 0.79）或
# 提高持仓名数（`top_n` 5→20，降厚尾；与「不要再试的加腿分散」不是同一件事）。
GATE_MIN_EXCESS_ANNUAL: float = 0.03     # 净值超额年化下限（+3%）【参照值，非生效默认】
GATE_MIN_EXCESS_SHARPE: float = 0.5     # 超额夏普下限【参照值，非生效默认】
GATE_MAX_DRAWDOWN: float = 0.30         # 最大回撤上限（2026-09-22 由 0.40 收紧：
                                         # 绝对净值回撤口径，40% 只拦崩坏级策略，
                                         # 30% 可拦 2024-02 微盘流动性危机型单月 -30% 暴露，
                                         # 仍给正常熊市段(15~25%)留余量）
# ⚠ 2026-12-05 起本常量**不再是生效默认值**（缺陷 DM / docs §70.14）：门禁的
# `max_drawdown` 默认已降级为「只记录不裁决」（EngineGateCriteria 默认 None）。
# 双窗全池同口径实测：val 上 |回撤| 的 p5 = 0.3138 > 0.30 ⇒ 这个阈值在 val 落在
# 分布左尾之外（只通过 5/151），在 OOS 上却约等于 p25（26/151）——同一个数字没有
# 跨窗稳定的分位含义；而被它单独挡下的因子两窗全部正超额（中位 +22.55%/+22.00%），
# 与放行组几乎同质。本常量保留为「要恢复硬门时的参照值」：显式传
# `engine_gate.max_drawdown=0.30` 才按它裁决。回撤的正确归属是下游仓位管理
# （core/paper/allocation.suggest_equity_weight 按目标回撤反推仓位）。
# 另注：下面「只移除 max_drawdown → 5 个，−3.64%/40%（变差）」是**旧口径 n=5
# 的读数**，已在 §70.13 四 / §70.14 用 n=151 双窗推翻，不要再用它论证保留该门。
GATE_MIN_DAILY_OVERLAP: float = 0.0     # 相邻调仓日 TopN 选股名单重叠率下限（非换手门槛）
# 2026-12-05 由 0.5 改为 0.0（禁用）：该指标在样本外**方向性错误**，是一个反向筛子。
# 同口径实测（aq0，IS=val 2023-01-01~2024-12-31，OOS=2025-01-01~2026-11-30，n=151）：
#   IS overlap 失败（0.5 门槛被拒）120 个 → OOS 超额中位 **+9.66%**，正收益 68%
#   IS overlap 通过（0.5 门槛放行） 31 个 → OOS 超额中位 **−4.26%**，正收益 42%
#   被拒组反而好 13.92pp ⇒ 门槛系统性挑出坏的、拒掉好的
# 单独移除对照（其余门槛不动，IS→OOS）：
#   只移除 hold_overlap  → IS 通过 5 个，OOS +16.56%/80%（现状 2 个 +6.46%/50%）
#   只移除 max_drawdown  → 5 个，−3.64%/40%（变差，说明该门槛方向对）
#     ↑ **旧口径 n=5 读数，已被 n=151 双窗推翻**（docs §70.13 四 / §70.14）：
#       全池上被它单独挡下的是两窗全正超额那批，见 GATE_MAX_DRAWDOWN 旁注。
#   只移除 excess_sharpe → 3 个，−3.64%/33%（变差，方向对）
# 门禁扫描（registry 口径 n=133）：无门槛 +7.95%/64% → 0.15 +6.96%/59%
#   → 0.25 −1.77%/48% → 0.35 −3.64%/45% → 0.5 **−3.95%/46%**，单调变差
# 根因：该比值随调仓频率天然不同（monthly 中位 0.084、weekly 0.343、daily 0.524），
# 0.5 等于按日/周频标准卡月频因子；且它在 IS 上仅弱正相关（monthly rho +0.2686,
# weekly rho +0.0849 p=0.558），到 OOS 直接反向 ⇒ 典型过拟合指标。
# 需要持仓稳定性约束时，应换用在 OOS 上真正同向的指标（如 k20/mean_rho），不要再动这条。
# 详见 docs/alphaagent_effect_diagnosis_20261203.md §27。
GATE_MIN_INVESTED_RATIO: float = 0.8    # 仓位利用率下限
GATE_FREQ: str = "weekly"               # 门禁默认调仓频率
# 硬换手上限：每次调仓最多换入 N 只**新**标的（老持仓在 buffer 带内可留）。
# 0 = 不设上限（历史默认，保持向后兼容）。语义见 core/selection.py:269-286 与
# core/engine/config.py:94-100：它数的是「换入只数」，不看名次、不改选股宽度。
# 为什么收口到配置中心（2026-12-06，docs §70.32 / 缺陷 DZ）：成本是当前唯一
# **符号已知**的损失项——默认口径实测单边换手 46 倍/年、费用 8.36%/年、
# 拖累超额 −3.44pp；同窗口网格里 max_swaps=1 把年化成本压到 0.81%（10 倍），
# 毛超额没有可测损失。但**改默认 = 改口径**，必须先跑正式 A/B（同命令同面板
# 同窗口只改这一个变量，看 excess_annual / excess_sharpe / 分辨率 z 三项），
# 所以此处默认仍是 0；把它接进 gate 只是让 A/B 能在正式链路上做。
GATE_MAX_SWAPS: int = 0                 # 每次调仓最多换入新标的数（0=不限）

# ── ML 组合引擎门禁（train_ml_composite）──
# 盲测隔离纪律（2026-09-12 修正）：盲测段（mining_end 之后）只做一次最终引擎裁决，
# 绝不作为参数调整依据。执行参数（选股宽度等）须在 2024 前 train/val 段正式选定并锁定。
# 在此之前默认保持全局组合口径 SELECTION_PCT=0.004（系统预设，非盲测冲线值）——
# 0.003 曾被误用为默认（来自盲测段冲线，违反隔离纪律），已撤销。
ML_GATE_SELECTION_PCT: float = 0.004   # ML 组合门禁选股宽度（先验组合口径，待 train/val 段正式选定）


def _as_iso_date(value) -> str:
    """把 date / datetime / pd.Timestamp / 字符串统一成 ``YYYY-MM-DD``。"""
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)[:10]


def stamp_duty_rate(date) -> float:
    """返回该交易日**卖出单边**的法定印花税率。

    分段常数：2023-08-28 之前 0.0010（万10），之后 0.0005（万5）。
    早于第一段起点（2008-09-19）返回 0.0 —— 本项目面板最早 2015 年，不会走到。
    """
    iso = _as_iso_date(date)
    rate = 0.0
    for start, value in STAMP_DUTY_SCHEDULE:
        if iso >= start:
            rate = value
    return rate


def sell_cost_at(date) -> float:
    """该交易日的卖出**全价费率** = 佣金（万2.5）+ 当日法定印花税。"""
    return SELL_COMMISSION + stamp_duty_rate(date)


def sell_cost_series(dates, base: float | None = None):
    """把卖出费率解析成与 ``dates`` 等长的逐日数组（或调用方显式指定的标量）。

    ``base`` 为调用方传入的 ``sell_cost``：
      * ``None`` 或等于旧口径常量 ``SELL_COST``（万12.5） ⇒ 视为「没改费率」，
        按 ``STAMP_DUTY_SCHEDULE`` 逐日解析法定全价；
      * 任何其它值 ⇒ 原样返回该标量（调用方显式钉死的费率，逐位等于旧行为）。

    逐日解析是必要的：四窗里 2023-05-01~2023-08-25 那段印花税仍是万10，
    一律按万5 处理会高估约 80 天的收益。
    """
    import numpy as np

    if base is not None and abs(float(base) - SELL_COST) > 1e-12:
        return float(base)
    return np.array([sell_cost_at(d) for d in dates], dtype=float)


def stamp_duty_series(dates, base: float | None = None):
    """卖出印花税的逐日数组（与 ``sell_cost_series`` 同一套哨兵语义）。

    缺陷 EZ（§70.77）：`_fee(amount, rate) = max(amount*rate, min_commission)` 把
    **佣金的最低额兜到了印花税上**，而法定印花税没有最低额 ⇒ 卖出小额单被少收。
    正解是把费用拆成三项：佣金 ``max(amount*佣金率, min_commission)`` +
    印花税 ``amount*当日税率`` + 过户费 ``amount*TRANSFER_FEE``。
    因此引擎需要的不只是「全价费率」，还要拿到**印花税分量本身**。
    """
    import numpy as np

    if base is not None and abs(float(base) - SELL_COST) > 1e-12:
        return 0.0
    return np.array([stamp_duty_rate(d) for d in dates], dtype=float)


def defaults() -> dict:
    """返回全量默认参数字典，供 API model 默认值、前端初始化等场景使用。"""
    return {
        "capital": CAPITAL,
        "buy_cost": BUY_COST,
        "sell_cost": SELL_COST,
        "slippage_bps": SLIPPAGE_BPS,
        "max_participation": MAX_PARTICIPATION,
        "lot_size": LOT_SIZE,
        "amount_q": AMOUNT_Q,
        "warmup_days": WARMUP_DAYS,
        "cash_mode": CASH_MODE,
        "limit_flags": LIMIT_FLAGS,
        "selection_mode": SELECTION_MODE,
        "selection_pct": SELECTION_PCT,
        "top_n": TOP_N,
        "freq": FREQ,
        "min_am20_yuan": MIN_AM20_YUAN,
        # ETF
        "etf_buy_cost": ETF_BUY_COST,
        "etf_sell_cost": ETF_SELL_COST,
        "etf_spread_bps": ETF_SPREAD_BPS,
        "etf_min_commission": ETF_MIN_COMMISSION,
        # 基金
        "fund_buy_cost": FUND_BUY_COST,
        "fund_sell_cost": FUND_SELL_COST,
        # 对比页
        "compare_capital": COMPARE_CAPITAL,
        "compare_top_n": COMPARE_TOP_N,
        # 门禁
        "gate_capital": GATE_CAPITAL,
        "gate_selection_pct": GATE_SELECTION_PCT,
        "gate_top_n": GATE_TOP_N,
        "gate_slippage_bps": GATE_SLIPPAGE_BPS,
        "gate_max_participation": GATE_MAX_PARTICIPATION,
        "gate_min_am20_yuan": GATE_MIN_AM20_YUAN,
        "gate_min_excess_annual": GATE_MIN_EXCESS_ANNUAL,
        "gate_min_excess_sharpe": GATE_MIN_EXCESS_SHARPE,
        "gate_max_drawdown": GATE_MAX_DRAWDOWN,
        "gate_min_daily_overlap": GATE_MIN_DAILY_OVERLAP,
        "gate_min_invested_ratio": GATE_MIN_INVESTED_RATIO,
        "gate_freq": GATE_FREQ,
        "gate_max_swaps": GATE_MAX_SWAPS,
        "gate_board": GATE_BOARD,
        "gate_price_ceiling": GATE_PRICE_CEILING,
    }


def gate_policy() -> dict:
    """返回 engine_gate 专用的 policy 字典。"""
    return {
        "enabled": True,
        "selection_mode": SELECTION_MODE,
        "selection_pct": GATE_SELECTION_PCT,
        "top_n": GATE_TOP_N,
        "capital": GATE_CAPITAL,
        "slippage_bps": GATE_SLIPPAGE_BPS,
        "max_participation": GATE_MAX_PARTICIPATION,
        "min_am20_yuan": GATE_MIN_AM20_YUAN,
        "min_excess_annual": GATE_MIN_EXCESS_ANNUAL,
        "min_excess_sharpe": GATE_MIN_EXCESS_SHARPE,
        "max_drawdown": GATE_MAX_DRAWDOWN,
        "min_daily_overlap": GATE_MIN_DAILY_OVERLAP,
        "min_invested_ratio": GATE_MIN_INVESTED_RATIO,
        "freq": GATE_FREQ,
        "max_swaps": GATE_MAX_SWAPS,
        "board": GATE_BOARD,
        "price_ceiling": GATE_PRICE_CEILING,
    }
