"""交付两阶段门槛的单一来源（single source of truth）。

候选池（candidate）与正式库（production）的统计/可交易性门槛在此集中定义，
数值与 ``research_spec.DEFAULT_RESEARCH_SPEC["delivery_policy"]`` 默认值严格一致。

下游消费方：
- ``submit.py`` 通过 ``FactorSubmitService.criteria`` 读取判定门槛；
- ``tools.py`` / ``prompts.py`` 通过 ``DeliveryCriteria.to_prompt_text()`` 动态渲染
  LLM 提示词，不再硬编码数值，保证提示词与真实门禁永不脱节；
- ``research_spec.py`` 的默认 delivery_policy 由 ``DeliveryCriteria.defaults()``
  生成，确保唯一真源（见 default_research_spec 中的用法）。

运行时以 research_spec 注入为准：``from_spec(delivery_policy)`` 对缺失键回落
到本模块默认值；未传 research_spec 的路径（如 run.py 遗留）回落同一默认值，
从而消除旧 submit.py 内散落硬编码（如候选 corr 0.6）造成的口径漂移。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from core import trading_config

IC_METRIC_CHOICES = ("pearson", "rank", "winsor_label")
"""统计门禁 IC/ICIR 主口径白名单（2026-12-18）：
pearson=原始 label 逐日 Pearson（历史默认）；rank=逐日 Spearman Rank IC + 去重叠 rank_icir；
winsor_label=逐日 label 1%/99% 缩尾后的 Pearson IC。调换口径=改门槛刻度，须同步重标定阈值。"""


@dataclass(frozen=True)
class CandidateCriteria:
    """候选池（海选）统计门槛：观察池口径（2026-09-23 第三版）【唯一真源】。

    进池线回到晋升线之下半档（0.020/0.28 vs 精筛 0.025/0.30）——池子承担
    "三段都有真信号的结构"存档 + ML 样本源，正式库质量由精筛线单独把守；
    三段绝对门按各段噪声量纲折算（train 0.02 家族：val 0.015、盲测 0.010），
    统一数字不等于统一严格度（日频 IC 量纲 0.015~0.03、盲测段仅 ~410 天）；
    换手可行性硬门槛（低于阈值的因子截面排名日度剧变，不可交付）；
    样本外保留比下限（方向反转直接拦截）；
    val 多头端年化超额须 ≥ 0（纯多头可交易性预检，与精筛同口径前移）。
    """

    min_abs_ic: float = 0.020  # 【唯一真源】
    min_icir: float = 0.28  # 【唯一真源】
    # 统计门禁采用的 IC/ICIR 主口径（仅候选阶段；默认 pearson 保持历史行为不变）：
    #   "pearson"      = 原始 label 逐日 Pearson IC（易受标签厚尾妖股扰动）
    #   "rank"         = 逐日 Spearman Rank IC + 去重叠 rank_icir（对齐排序目标，抗标签厚尾）
    #   "winsor_label" = 逐日对 label 做 1%/99% 截断后的 Pearson IC
    # 调换口径 = 改门槛刻度，必须同步重标定 min_abs_ic / min_icir / min_val_abs_ic。
    ic_metric: str = "pearson"
    # 稀疏事件面豁免（仅候选阶段，默认 None=不启用）：当 min_coverage<=0.25 且本项非空时，
    # 用「日均有效股票数 >= 本值」替代全市场覆盖率门槛（如事件档 50 只）；调大更严、调小更松。
    min_active_stocks_per_day: int | None = None
    min_coverage: float = 0.85  # 【唯一真源】
    max_abs_corr: float = 0.5  # 【唯一真源】
    min_cs_autocorr: float = 0.18  # 【唯一真源】
    min_val_ic_retention: float = 0.5  # 【唯一真源】
    min_val_abs_ic: float = 0.015  # 【唯一真源】（2026-09-23 从 0.012 上调，与精筛对齐）
    # val 段多头端年化超额下限（2026-09-23）：IC 为正 ≠ 多头组合赚钱，
    # 纯多头可交易口径必须单独为正，与精筛 min_val_long_excess 同口径前移。
    min_val_long_excess: float = 0.0  # 【唯一真源】
    # 组合可交易性预检（2026-08-29）：日单边换手 >50% 的候选在 stage_one 直接拒，
    # 不再等 stage_two/engine_gate 才拦截（历史数据：30 个候选 26 个日换手>50%，
    # 全部止步 stage_two/engine_gate，浪费大量评估算力）。
    max_avg_daily_side_turnover: float = 0.5  # 【唯一真源】
    # 按调仓频率分档的换手门槛（2026-09-20）
    # **这是"两把尺子"的缝合点**：筛查在 label 口径（主档 label_1d）下判分，交付在
    # freq 口径下用真实引擎回测（engine_gate 不读 label，见 core/research_modes.py
    # 顶部"label 口径 vs 调仓频率"）。按 freq 分档等价于把"日频信号抖动 × 低频调仓"
    # 折算成可交付成本，避免 1d 尺度把周/月频因子误杀。
    # 语义：avg_daily_side_turnover 是信号日频稳定性（与调仓频率无关），
    # 不同 freq 下"信号抖 + 低频调仓" → 实际调仓换手成本可控 → 门槛放宽。
    # 【口径（缺陷 GT，2026-12-09）】**本表全是日频刻度**——判据必须读
    # `avg_daily_side_turnover`（每日单边换手，`Σ调仓日换手 / 交易日数`），
    # 拿到 `avg_rebalance_side_turnover`（每次调仓单边换手）来比是**量纲混装**：
    # 后者 = 前者 × 持有天数，实测 144 条候选的比值中位 **2.82**、p75 4.15、最大 **14.01**
    # ⇒ 按 weekly 档 0.65 判，日频 0.0825（远低于门槛）的 `illiqgrp5_sm40`
    # 会被调仓口径的 0.6930 判成超标（同一批 144 条里两种口径给出 **74 条**相反的结论）。
    # 判据唯一出口：`daily_side_turnover()`（本模块），不要在各消费点各写一次取值。
    # 起点值基于 run 2 实证（turnover=0.15 的 weekly 因子 IC 差一点过线，
    # 说明 0.50 对 weekly 偏严），最终宽度以 walk-forward 净超额最优为准。
    # engine_gate 仍用真实调仓换手算净值兜底（门槛放宽只放行进 stage_two，
    # 不是放水）。
    turnover_thresholds_by_freq: dict[str, float] = field(default_factory=lambda: {
        "daily": 0.50,
        "weekly": 0.65,
        "monthly": 0.80,
    })
    # ── 单因子换手门总开关（2026-10-26 ML 终局定调）────────────────────────
    # 背景：候选池定位 = ML 样本源，实盘是 ML 后策略，单因子可交易性（换手）
    # 由组合层消化；2026-10-25 战役实证：技术面 alpha 已被 99 个基线因子表达完，
    # 近门者（ic/icir 双过）全部死在换手/正交墙——保留换手门只会继续 0 交付。
    # False = 换手类门全链路不拦截：stage_one 预检（max_avg_daily_side_turnover）、
    #   分档门（turnover_thresholds_by_freq）、turnover_gate_limit 派生门（评估服务
    #   短路 / MCP 预检）全部失效，turnover_gate_limit 返回 inf；
    # IC/ICIR/覆盖率/自相关等统计门照常。
    # True = 恢复旧单因子可交易性硬门（逃生门，无 ML 管线的独立用法）。
    # 影响模式：全部模式（交付链共用 DeliveryCriteria）。调 True/False = 改口径，
    # 必须同步单测与 docs 并在提交信息写明理由。
    enforce_turnover_gate: bool = False
    # ── 增量轨（2026-10-20 新增，双轨判定而非替换 raw 门）────────────────────
    # 背景：候选池的实际用途是 **ML 样本源**（见类 docstring），lgbm 要的是"组合解释
    # 不掉的新信息"，不是"单因子能独立交易"。实测候选池 47 个因子的组合增量比中位数
    # 只有 0.264（illiq/vwap 族几乎纯冗余，`illiqgrp5_sm40` raw IC 0.0516 / 残差
    # -0.0027），而现口径与增量口径的名单重合度仅 1/3。
    #
    # 判定语义：raw 门（ic / icir / coverage）**未通过**时，若同时满足下面三条，仍允许
    # 进候选池，并标记 `increment_track=True`。raw 门通过者不受影响（照旧放行）。
    #
    # ★ `min_raw_ic_floor` 不能省：increment 是比值，分母接近 0 时会爆表 ——
    #   实测 `x_vol_pe`（raw_ic +0.0000 / resid_ic +0.0014）算出 increment 53.26。
    #   没有这个地板，纯噪声因子会因为"残差占比高"而进池。
    min_raw_ic_floor: float = 0.020  # 【唯一真源】inc 轨的原始 IC 地板（防分母趋零）
    min_resid_ic: float = 0.010  # 【唯一真源】剥掉组合后的残差 IC 下限
    min_increment_ratio: float = 0.30  # 【唯一真源】|resid_ic|/|raw_ic| 下限
    enable_increment_track: bool = True  # 【唯一真源】总开关；False = 退回纯 raw 门


@dataclass(frozen=True)
class ProductionCriteria:
    """正式库精筛统计门槛：双窗口（train+val）口径，2026-08 重构【唯一真源】。

    统计族双窗口各自达标（混合窗口会稀释 val 衰减）；val 多头端毛值超额
    （方向自适应十分组，复利年化）为 2026-08 审计发现的 IC 盲区补丁：
    IC 为正不代表多头端赚钱——alpha 可能全在空头端/中段排名，纯多头
    可交易组合必须单独为正。

    已移除的摆设/失真门槛（研究结论 2026-08）：
    - min_fmb_t_stat / min_ls_t_stat：t ≈ ICIR×√N，700+ 天下永不拦截；
    - min_quantile_excess_return / min_quantile_sharpe / min_monotonicity /
      min_long_group_annual_excess_return：毛值十分组口径系统性高估可交易性
      （同因子净值 weekly 净超额仅 ~4%）→ 组合可行性全部交给 engine_gate
      净值裁决。
    """

    min_train_abs_ic: float = 0.025  # 【唯一真源】
    # 正式库阶段统计门禁主口径（含义/取值同 CandidateCriteria.ic_metric；默认 pearson 保旧行为）。
    ic_metric: str = "pearson"
    # 2026-12-05 体检（docs §28.3）：这条在最终池上**零贡献**。单变量看它是
    # "方向反"（过 132 个 OOS +7.59% vs 不过 19 个 +13.62%，差 6.03pp），但那 19 个
    # 低 ICIR 因子（|train_ic| 中位 0.0228，几乎全是 illiquidity 类）本来就被
    # min_train_abs_ic / min_mean_rho / min_k20 拦在门外 —— 固定其余 7 条后扫
    # |icir| 门槛：不设 / 0.30 / 0.35 都是 n=56 且 OOS +12.29%，放开后新增 0 个。
    # 保留它不产生错误（下游会再筛一遍），但它**不构成独立的 ICIR 约束**，
    # 别再用它论证"我们卡了稳定性"。要真正的稳定性约束看 mean_rho / decay。
    min_train_icir: float = 0.30  # 【唯一真源】
    min_val_abs_ic: float = 0.015
    # 2026-12-05 体检（docs §28.4）：这条**从未拒绝过任何因子** —— 实测 n=152 的
    # 分布 [min 0.5452 / p5 0.6646 / 中位 0.9425 / p95 1.1932 / max 1.6999]，
    # 门槛 0.50 比最小值还低 0.045，152/152 全过。收紧也没收益：0.70 → 55/+12.46%、
    # 0.85 → 41/+12.12%、0.90 → 36/+11.37%，只是减数量。
    # 保留原值（不动数值以免增加改动面），但配置注释里必须写明"实际未生效"。
    min_val_ic_retention: float = 0.50  # 2026-08-29 从 0.60 下调：最强因子 train 太好（IC 0.046）反被 0.56<0.60 惩罚
    min_val_long_excess: float = 0.0
    max_winsorized_abs_ic_decay: float = 0.10
    max_abs_corr: float = 0.4
    # ── 最小有效样本数（2026-12-05，docs §31）──────────────────────────────
    # 【默认 None = 不启用，且不建议启用 —— 这里记录的是踩过的坑】
    #
    # ⚠️ 语义陷阱：`metrics.n_days` **不是原始交易日数**，是
    # `cs_ic_summary`（`factor/metrics/ic.py:178-185`）按持有期**去重叠后**的
    # 有效样本数（`daily_ic.iloc[::hold]`）。`label_20d` → hold=20，730 个
    # 交易日只取到约 37 个点；`label_5d` → hold=5，取到约 146 个点。
    # 实测全池 152 个：min 58 / p5 60 / **中位 60** / max 1212，==240 的仅 28 个。
    #
    # 因此把它当"原始天数下限"用是错的：设 240 会拒掉 91/152（60% 的池子），
    # 而它们的时间跨度明明是完整的 3 年 train 段。第一版就是这么写的，
    # 看到 n_days 分布后推翻了（§31.2）。
    #
    # 【60 个有效样本够不够】t ≈ |ICIR| × √n。池里 ICIR 中位约 0.72，
    # t ≈ 0.72 × √60 = 5.6，远超 2；ICIR=0.30（门槛值）时 t ≈ 2.3，仍过。
    # 也就是说按持有期去重叠已经把重叠导致的标准误低估修正掉了，
    # 不需要再按原始天数加门槛。
    #
    # 【真正该管的是什么】原始时间跨度（评估窗口覆盖多少年）与
    # 去重叠有效样本是两件事。前者由 profile 的 train/val 段固定
    # （2020-2022 / 2023-2024），不随因子变化；后者已由 ICIR 检验吸收。
    # 所以**不需要**这个门槛。
    #
    # 保留字段（而不是删掉）是因为：显式开启 + 明确知道自己在数去重叠样本
    # 的场景（如强制要求 IC 序列有足够多的独立观测）可能用得上。
    # 开启时按"去重叠有效样本数"计，值是 int，边界 [20, 5000]。
    min_eval_days: int | None = None
    # ── 双尺子（2026-12-05，docs §22.4）─────────────────────────────────────
    # 为什么加：stage_two 此前只看 IC/ICIR，而 IC 是**当日截面秩相关**，看不见
    # 分组单调性与深度衰减。库里已有两把已验证的尺子，却从未进入裁决路径
    # （docs §20.7 断裂点 2）：
    #   · `mean_rho` = metrics.mls_fmb.mean_rho：每日十分组均值的 Spearman 秩相关
    #     的时序均值（Fama-MacBeth），衡量"分档是否真单调"；
    #   · `k20` = metrics.quantile_portfolio.tradable_depth_excess.k20：可交易域
    #     深度曲线第 20 档的全样本外超额，衡量"扣掉真实摩擦后还剩多少"。
    #
    # 取值依据（**不是拍脑袋**）：
    # 1. 200 次随机分半实验（scripts/ab_split_gate_test.py）：A 半只用 IS 信息选
    #    门槛、B 半用 OOS 验证，增益 +11.01pp、t=+34.27、99.5% 为正、P25 +8.24pp；
    # 2. 具名门槛在两半上的胜率：`rho>=0.30 & k20>=0` **99.0%**（vs 全池 +10.09pp）、
    #    `k20>=0.05` 98.5%（+7.54pp）、`rho>=0.20` 98.5%（+2.65pp）；
    # 3. 尺子分半后的 IS→OOS Spearman：k20 **+0.3742±0.0766**、mean_rho
    #    **+0.3322±0.0806**，都高于直接用 IS 超额的 +0.2251——即它们比"上期赚不赚钱"
    #    更能预测下期；
    # 4. 分桶证据（docs §19）：`rho<0.10 & k20<0` 的 6 个因子 OOS **−27.23%**、
    #    正收益占比 **0%**、DD **−64.19%**，是池子里唯一能被彻底分开的坏组。
    #
    # **为什么取 0.20 / 0.0 而不是 0.30 / 0.05**：0.30 组合虽然样本外更高，但只留下
    # 30/151（20%），在候选池本来就只有百余个量级时会把产能压得太狠；0.20/0.0 留下
    # 98 个（65%），OOS +10.07%/72% 正，是"拦住坏组、不误杀好组"的平衡点。
    #
    # **缺失时跳过，不拒绝**：`train_screen_lite` profile 只算 `cross_sectional_core`，
    # 这两键必然不存在（profile.py:64 的 train 段与 lite 段差异）。此时不产生
    # fail_reason，但跳过原因写入 `StageResult.extra["dual_ruler_skipped"]`，
    # 避免"静默放过"——报告侧可据此看出裁决是否真的跑过。
    # None = 该尺子不启用。
    min_mean_rho: float | None = 0.20
    min_k20: float | None = 0.0


@dataclass(frozen=True)
class EngineGateCriteria:
    """进正式库前的旧引擎完整约束回测门禁（净值裁决，非代理指标）。

    T+1/整手/涨跌停/停牌/费率/滑点/流动性全约束，纯内存、不落盘。
    口径要点（2026-08）：alpha 的意义在超额而非绝对收益——样本含熊市时
    绝对年化/绝对夏普门会把所有因子拒之门外，故只设净值超额门 + 超额夏普门；
    回撤与尾部稳定照旧。动态百分比选股自动适配停牌/涨跌停导致的候选池缩放。
    """

    enabled: bool = True
    selection_mode: str = trading_config.SELECTION_MODE
    selection_pct: float = trading_config.GATE_SELECTION_PCT
    top_n: int = trading_config.GATE_TOP_N
    freq: str = trading_config.GATE_FREQ
    allowed_freqs: tuple[str, ...] = ("daily", "weekly", "monthly")
    capital: float = trading_config.GATE_CAPITAL
    slippage_bps: float = trading_config.GATE_SLIPPAGE_BPS
    max_participation: float = trading_config.GATE_MAX_PARTICIPATION
    # ── 选股池剔除 ST（缺陷 GG，docs §70.109）─────────────────────────────────
    # True（默认）= **生产名单口径**。理由不是「ST 更差」，而是**口径必须同源**：
    #   ① 实盘推分链路 `scripts/predict_ml_composite.py` 默认把 ST 的 (date, code)
    #      分数置 NaN（`_apply_st_mask`，`--keep-st` 才关），实盘名单永远买不到 ST；
    #   ② 本链路喂给引擎的 `external_scores` 是模型**原始分**
    #      （`train_ml_composite` 的 `run_engine_gate(..., ruler_extra={"st_mask": False})`
    #      没有施加 ST 掩码）⇒ 门禁此前可以、而且确实在买 ST；
    #   ③ 同分数四窗 A/B（只改这一项）：组合超额 −29.19 / −12.22 / −18.13 / −13.86 pp，
    #      4/4 同号为负，最长 3.07 年窗 HAC t=−2.49 ⇒ 不剔 ST 的门禁读数里约一半超额
    #      来自实盘买不到的名字。**这是「读数的主语错了」，不是「参数调优」。**
    # False = 回到 2026-12-06 之前的门禁口径（仅供复现历史读数）。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    # ── 可买板块集合（缺陷 HD，docs §70.131）─────────────────────────────────
    # 取值是 `core.boards.BOARD_SETS` 的组合名：`"main"`（沪深主板）/
    # `"main_chinext"`（加创业板）/`"all"`（全板池）。
    # 为什么必须有这项：门禁此前 `codes = [str(c) for c in wide.columns]` —— **零过滤**，
    # 把分数里出现的**所有板块**喂给引擎；而实盘只有主板权限：
    #   ① 每周名单 `stacking_ops_service._is_mainboard` 只出主板；
    #   ② 推分 `push_pred_scores.py --board main` 只推主板；
    #   ③ 回测页 `exclude_kechuang=True` 只买主板。
    # 同分数四窗实测：门禁前 10 名里 **40~60% 非主板**（创业板 26.5~41.0%、
    # 科创板 13.4~25.1%），换成主板池后超额 4/4 窗同向变动 4.17~5.53pp
    # （HAC t +0.22~+0.72，量级判不动；判据是「读数的主语必须是实盘能买的组合」）。
    # `"all"` = 复现 2026-12-09 之前的门禁口径（仅供历史读数对账）。
    board: str = trading_config.GATE_BOARD
    # ── 选股池价格上界（缺陷 HS，docs §70.143）────────────────────────────────
    # 取 `trading_config.GATE_PRICE_CEILING`（当前 10.0 元）。为什么必须有这项：
    # 实盘推分 `predict_ml_composite._apply_low_price_floor` **默认把 close > 10 元的
    # (date, code) 分数置 NaN** ⇒ 实盘名单只含 ≤10 元的票；而门禁此前只有
    # `amount_q` / `board` / `exclude_st` 三层收窄，**没有任何价格约束**
    # （`core/` 全目录 `min_price|price_floor|低价` 命中 0）⇒ 门禁读数的「主语」
    # 不是实盘能买的那个组合。量级：raw 分数 top10 有 **97.8% 的行**被这条掩码剔掉，
    # 530 个共同交易日 top10 与 pred 名单重合度**中位 0.000**（0/530 天完全一致）。
    # 同分数三窗 A/B（只多这条掩码）：超额差 −38.04 / −5.59 / −5.87 pp（低价池更高，
    # 差值 HAC |t| 0.33~0.93 判不动 ⇒ 结论只是「不是同一个组合」，不构成优劣裁决）。
    # 0.0 = 回到 2026-12-12 之前的全市场口径（仅供复现历史读数）。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING
    min_am20_yuan: float = trading_config.GATE_MIN_AM20_YUAN
    # 流动性**分位**下限（2026-12-03 审计，docs 12.14/12.15）：剔掉当日在册股票中
    # am20 最低的 amount_q 比例。与 min_am20_yuan（**绝对金额**下限）互相独立——
    # 前者随在册股票数浮动、后者是固定元数，两者同时 >0 等于对低流动性惩罚两次。
    # **此前这个字段根本不存在**：policy 只允许 dataclass 已声明字段通过
    # （delivery_criteria._fill 按 fields() 白名单过滤），所以 research_spec 里
    # 就算写了 amount_q 也会被静默丢弃，engine_gate 一直回落 run_backtest 的
    # 签名默认，而配置中心、rebalance.py、ML 链路各写一个值 —— 当时是四个值。
    # 2026-12-04 已收口：run_backtest / walkforward / event_engine.runner /
    # rebalance / jq.entry / backend 共 10 处硬编码全部指向
    # trading_config.AMOUNT_Q（= 0.2），引擎默认不再独立存在。实测这一项造成
    # 的超额年化中位差为 9.77pp（docs §20.6）。
    # None = 沿用引擎默认（现在等于 trading_config.AMOUNT_Q = 0.2）；
    # 0.0 = 不按分位剔除，只由 min_am20_yuan 兜底（实测负流动性因子的最优档，
    # 见 docs 12.15；ML 门禁必须显式用这个值）。
    amount_q: float | None = None
    # ── 净超额年化门槛：**降级为记录量**（2026-12-05，docs §70.21，缺陷 DQ）
    # None = 不启用（默认）：超额照算、照落 `metrics`/`ruler`/`diagnostics`，
    # 但**不产生 `excess_annual` fail_reason**。显式写数字才恢复硬门
    # （老口径 0.03 = `trading_config.GATE_MIN_EXCESS_ANNUAL`，该常量保留为
    # 「要恢复时的参照值」，**不再是默认**）。
    #
    # 【为什么降级：这个量的估计噪声是阈值的 12 倍】
    # 裁决窗口是 val 段 483 个交易日 ⇒ T = 483/244 = **1.98 年**。该窗口下
    # 年化超额的抽样标准误 ≈ 超额波动/√T；本库实测超额波动中位 40~55%/年
    # ⇒ **SE ≈ 38pp**，而阈值是 3% ⇒ **阈值只有 0.08 个标准误**。
    # 全池 151 个（生产口径 aq0.2/st1）`excess_annual` 中位 −11.48%、最大 +63.26%，
    # 整条分布都躺在 ±1SE 里 ⇒ 「过 3%」与「不过 3%」的差别不含统计信息。
    # 注意这与 DM（回撤阈值 0.30 落在分布左尾之外）**不是同一类错**：
    # DM 是阈值位置错，这条是**量的精密度不够**，调阈值治不了——
    # 调到 +20% 等于全拒，调到 −20% 等于全收。
    #
    # 【怎么变精密】只有两条路，都不在本字段里：
    #   ① 拉长裁决窗口：T 1.98 → 7.16 年时 es=0.5 的 2SE 从 1.508 降到 0.793；
    #   ② 提高持仓名数（`top_n` 5 → 20）：不降 Lo-SE（那是 T 的函数），
    #      但把厚尾从「单票决定」拉回「组合决定」，让 iid 近似站得住、
    #      超额波动从 50% 降到 15~20%，SE 同步降 2~3 倍。
    #      ⚠ 这与 AGENTS.md「不要再试的方向」里的「提高分散度」不是同一件事：
    #      那 36 条否证的是**加腿/加策略**的同质化分散，这里是同一因子内部的宽度。
    # 判定逻辑仍在 `engine_gate._evaluate` 里，未删除。
    min_excess_annual: float | None = None
    # ── 超额夏普门槛：**降级为记录量**（同上，docs §70.21，缺陷 DQ）
    # None = 不启用（默认）。老口径 0.5 = `trading_config.GATE_MIN_EXCESS_SHARPE`。
    #
    # 【为什么降级】Lo(2002) SE ≈ √((1+SR²/2)/T)。T=1.98 年、SR=0.5 时
    # **SE = 0.754 ⇒ 阈值 0.5 只有 0.33 个标准误**；2SE「噪声底」= 1.508，
    # SR=1.174 时 1.847。而全池 151 个、四个口径角实测 `excess_sharpe`
    # **最大值只有 1.358（研究）/ 1.174（生产），没有任何一个触及自身噪声底**。
    # `engine_gate._build_ruler` 早就在算这个数（`excess_sharpe_noise_floor`）
    # 并注明「纯标记，不参与裁决」——本字段的降级就是把那句注释落到判定侧。
    min_excess_sharpe: float | None = None
    # ── 绝对回撤门槛：**降级为记录量**（2026-12-05 用户定调，docs §70.14，缺陷 DM）
    # None = 不启用（默认）：`max_drawdown` 照常由引擎算出并落进
    # `ruler`/`metrics`/`diagnostics`，但**不产生 `max_drawdown` fail_reason**。
    # 显式写数字才恢复硬门（老口径 0.30 = `trading_config.GATE_MAX_DRAWDOWN`，
    # 该常量保留为「要恢复时的参照值」，**不再是默认**）。
    #
    # 【为什么降级】双窗全池同口径实测（n=151/窗）——
    #   ① 阈值 0.30 没有跨窗稳定的分位含义：val 上 `abs(DD)` 的 p5 = 0.3138 > 0.30
    #      ⇒ 落在分布左尾之外，val 只通过 5/151（回撤先卡掉 96%）；OOS 上 0.30 ≈ p25
    #      （通过 26/151）。同一个数字在 val 是「前 4%」、在 OOS 是「前 25%」。
    #   ② 判别力为零：被它**单独**挡下的 val 35 个 / OOS 37 个**全部正超额**，
    #      中位 +22.55% / +22.00%，与放行组（+23.97% / +29.74%）几乎同质，
    #      月度超额胜率中位与放行组完全相同（0.609 / 0.591）。
    #   ③ 换相对量更糟：`abs(超额最大回撤)` 与超额年化 Spearman val −0.7264 /
    #      OOS −0.7121，比绝对回撤（−0.6700 / −0.5762）**更反向**；两量互相关
    #      val +0.8716 / OOS +0.7523 ⇒ 换标签不换内容。
    #   ④ 降级后跨窗**同时**通过的因子从 3 个变成 21 个，且 21/21 两窗同号为正
    #      （val 中位 +21.28% / OOS +29.98%）。这才是「效果太差」在单因子交付层
    #      的直接解释：不是没有合格因子，是闸门按一条不稳定的分位线把它们切掉了。
    # 回撤的正确归属是**下游仓位管理**（`core/paper/allocation.suggest_equity_weight`
    # 就是干这个的：按目标回撤反推仓位，实测回撤与仓位近似线性），不是选股层的准入判据。
    # 恢复方式：显式传 `max_drawdown=0.30`（或任意数字），判定逻辑仍在
    # `engine_gate._evaluate` 里，未删除。
    max_drawdown: float | None = None
    # ── 超额回撤门槛（2026-12-05，docs §70.12，缺陷 DM 的替换方案）────────────
    # None = **不启用**（默认）。默认值故意不是数字：阈值必须先测分布再定。
    #
    # 【为什么需要这一项】绝对回撤 `max_drawdown` 在本项目不是独立风险量：
    #   ① `metrics` 里 `max_drawdown` 与 `-年化收益/卡玛` 逐点恒等（§66，82/82 成立），
    #      它是收益的代数变换，不是风险的独立度量；
    #   ② 它与超额年化 Spearman **+0.5762（OOS）/ +0.6700（val）** ⇒ 调它的阈值
    #      本质是在调「允许多少收益」；
    #   ③ 门槛 0.30 落在支撑集里面：全池 OOS 回撤 p25/p50/p75 =
    #      −0.4380 / −0.3576 / −0.3006，只比 p75 略严（38/151 过线）；
    #   ④ 净挡 37/151，而**被它单独挡下的那批超额中位 +22.00%**，比放行的
    #      （+19.33%）还高 —— 它删的正好是最好的一批。
    # 真正对应「风险」的量是**跑输基准的失血幅度**：
    # `engine_gate.diagnostics.excess_profile["超额最大回撤"]`（不年化、跨窗口可比）。
    #
    # 【怎么定阈值】先在全池上量 `超额最大回撤` 的分布（产物已开始落盘，
    # `scripts/engine_gate_full_pool.py` 2026-12-05 起记录），按目标通过率取分位。
    # **不要凭直觉写数**——本项目已经踩过一次「0.30 在支撑集外」（DM）。
    #
    # 【⚠ 已实测：它不能当「风险闸」的替代】**全池 n=151 量完（docs §70.13）；
    # `|超额最大回撤|` 与超额年化的 Spearman 是 **−0.7121**，比绝对回撤的 −0.5762
    # **更反向**；两者之间 +0.7523（几乎同一件事，只是刻度不同）。所以「回撤 ≤ 阈值」
    # 在这批因子上就是「收益 ≥ 某值」，换成相对量只会筛得更狠。
    # 本字段的正确定位：**用户自带风险偏好时的可选项**，不是修回撤闸的方案。
    # 真处置已实施（2026-12-05）：`max_drawdown` 默认降级为记录量、风险交给下游
    # 仓位管理（见上文字段）；本字段继续默认 None，只在用户明确要一道相对回撤
    # 约束时才显式配置。
    #
    # 【与 enforce_nav_gates 的关系】同属收益类判据，开关一并受其控制：
    # False 时只记录 `thresholds` 里的值，不产生 fail_reasons。
    max_excess_drawdown: float | None = None
    min_daily_overlap: float = trading_config.GATE_MIN_DAILY_OVERLAP
    min_invested_ratio: float = trading_config.GATE_MIN_INVESTED_RATIO
    # 引擎执行换手硬门（2026-09-22）：diag 的 `avg_daily_side_turnover`
    # （回测 **每个交易日** 的单边执行换手）不得超过本值，超过 →
    # fail_reasons.append("high_turnover")。
    #
    # 【口径（缺陷 GR，2026-12-09）】修前判据读的是 `diag["avg_daily_turnover"]`，
    # 而那个键是 `trades["turnover"].mean()`，`trades` 的行**只出现在调仓日**
    # （core/engine/simulate.py:241 `if t in exec_set`）⇒ 它是「每次调仓」的单边
    # 换手，不是日均。实测同一份分数同一窗口（probe_gr_turnover.py）：
    #   daily  每次 0.1615 / 日均 0.1615（1.00×，**逐位相同** ⇒ 改动对默认是 no-op）
    #   weekly 每次 0.5336 / 日均 0.1110（4.81×）
    #   ⇒ 低频档上「0.53/次」会被当成「0.53/日」顶爆 0.5 的门（假阳性）。
    # 本字段的数值档位（daily 0.5 / weekly 0.65）与 stage_one 的
    # `max_avg_daily_side_turnover` 同为**日频**刻度，故判据统一按日频比。
    # None = 由 DeliveryCriteria 派生为 candidate 的分档换手门（turnover_gate_limit，
    # 同 engine_gate.freq），保证显式未配置时也有约束（旧 spec/tests 直传 policy
    # 缺键时 engine_gate.py 回落 defaults 分档值）。
    max_avg_daily_turnover: float | None = None
    # ── P1 换手降低（2026-09，spec §4.3）──
    # buffer_ratio=0.5 + no_trade_band 默认启用，让 engine_gate 用更接近
    # 实盘的换手口径裁决（buffer zone 保留老持仓 + band 拦截微调）。
    # 因子层门槛（stage_one/two）继续用原口径换手，两层分离。
    #
    # 【2026-12-06 改默认 0.15 → 0.25（docs §70.46）】
    # 语义（core/engine/simulate.py:199-208）：调仓日|新成员 − 老成员| / top_n ≤ band
    # 就**整天不调**、沿用老持仓、换手记 0。top_n=10 时 0.15 ⇒ 只在换名 ≤1 只时免调，
    # 0.25 ⇒ 换名 ≤2 只时免调（0.20~0.29 在 top_n=10 上行为完全相同，不是刀口）。
    #
    # 【为什么改】用主力模型 20260914_123346 在 4 个窗口（含 3.1 年最长窗）跑
    # band ∈ {0.15, 0.25, 0.30, 0.40}：**12/12 个「band>0.15」格子全部优于 0.15**，
    # 差值序列 HAC t = +0.15 ~ +1.75（都判不动），但最长窗读数同向且单调：
    #   band0.15 超额 +8.53% / 年成本 7.24%；0.25 +14.43% / 6.78%；
    #   0.30 +12.53% / 6.13%；0.40 +9.52% / 5.47%  ⇒ 峰值在 0.25，成本随 band 单调降。
    # 即「省下的费用不是拿 alpha 换的」：0.25 相对 0.15 是**成本降 + 毛超额不降**，
    # 0.40 开始才是「用 alpha 换成本」。机制：只换 1~2 只时的新名字往往是名次抖动的
    # 噪声，天天追它 = 付费增加噪声暴露。
    # 与 max_swaps 的区别：`max_swaps=1/2` 是「照调但只准换 N 只」（§70.39 实测
    # =1 等于冻结组合，两窗损失 15~26pp）；band 是「够不着阈值就整天不动」，
    # 两窗同向为正 —— 两者不是同一个旋钮，不要把本条的读数套到 max_swaps 上。
    #
    # 【改默认的依据】纪律⑨给的两条通路里走第二条：**四个不同窗口同向为正**
    # （T=0.51 / 1.98 / 1.91 / 3.07 年），不是 |z|≥2（超额跟踪误差 SE 有 15~61pp，
    # 这个量级在 3 年窗口上仍达不到）。效应量按「最保守的 2 年窗」记：
    # 超额 +2.11 ~ +14.32pp/年、年成本 −0.46 ~ −1.93pp/年。
    #
    # 【回退】显式传 no_trade_band=0.15 即可逐位回到旧口径（判据代码未删）。
    buffer_ratio: float = 0.5
    no_trade_band: float = 0.25
    # ── 收益回测门槛裁决开关（2026-12-05 翻回 True，推翻 2026-10-22 定调）──────
    # 【旧定调】False —— 理由是「因子库最终消费者是 ML 组合，回撤/净值评估上移到
    # ML score 层；单因子层只做 IC/ICIR/去冗余/盲测保留」。engine_gate 回测照跑、
    # metrics 全量输出，仅收益类判据（excess_annual / excess_sharpe / max_drawdown
    # 及旧键 annual_return / sharpe）不产生 fail_reasons、不阻断晋升。
    #
    # 【为什么翻回 True】这条定调的前提是「净值在 ML 层裁决」，但 ML 层同样没裁决：
    # 唯一一次 ML 实测超额 **−17.48%**，因 enforce_nav_gates=False 被判
    # `passed=True`（docs §20.5）。上下游都以为对方在管，实际没有任何一层对
    # 「最终交付物是否赚钱」负责 —— 这是 §20.7 五处断裂里最要命的一处，
    # 也是「效果太差」最直接的解释：亏损的因子被合法地放进了生产库。
    #
    # 【翻回后 IS→OOS 实测】（docs §24，n=151，门槛 excess_annual≥3% /
    # excess_sharpe≥0.5 / max_drawdown=0.30，IS=val 2023-2024）：
    #   · IS 通过 5 个 → OOS 超额中位 **+16.56%**、正收益 **80%**、OOS 回撤中位 −24.81%；
    #   · IS 未通过 146 个 → OOS **+7.59%**、正收益 62%；
    #   · 差额 **+8.97pp** —— 门槛在 IS→OOS 上是有效的，不是拟合噪声。
    #
    # 【为什么不一起放宽 max_drawdown】实测 0.30 与 0.45 的 OOS 质量几乎相同
    # （+16.56% vs +16.37%），但 0.45 放进来 31 个（噪声多 6 倍）。§19 的 16 个
    # 幸存者 OOS 回撤全部落在 [−21.75%, −29.97%]，**都在 0.30 以内**。
    # 0.30 不需要动，放宽反而变差。
    #
    # 【代价】存量链路会有大量因子变成 stage_two/engine_gate 失败。这是**预期行为**
    # ——它们本来就该失败。要恢复旧行为（无 ML 管线的独立用法）显式传 False。
    enforce_nav_gates: bool = True
    # 引擎执行换手硬门开关（2026-10-26 ML 终局定调）：False = 回测照跑、
    # avg_daily_turnover 仅记 thresholds 诊断，不产生 high_turnover fail_reasons；
    # True = 恢复 2026-09-22 硬门。与 candidate.enforce_turnover_gate 同理由同日，
    # 各管各层的换手门（本字段只管引擎回测层）。
    enforce_turnover_gate: bool = False
    # 裁决窗口最短天数（2026-12-05，docs §40）。None = 不进 spec，由
    # engine_gate._build_ruler 回落到 365 天。
    #
    # 【为什么需要】excess_annual 是**年化**指标，在 W 天窗口上按
    # 「累计超额 ^ (250/W)」放大：W=183 天 ×2.0、W=92 天 ×4.0。实测同一批
    # ML run（85 个 report.json）按窗口长度分四档，中位 excess_annual 是
    #   <4个月(中位92天,n=10)  −48.32%，8/10 为负
    #   4-7个月(183天,n=35)     −17.37%，25/35 为负
    #   7-11个月(224天,n=15)    +13.72%，5/15 为负
    #   >=11个月(592天,n=25)     +3.78%，10/25 为负
    # 前三档严格单调。最刺眼的一例：窗口 2024-07-01~2024-12-31 那 35 个 run
    # 的组合年化收益中位 **+42.07%**，超额却是 **−17.37%** —— 因为那段是全市场
    # 等权年化约 70% 的 924 行情，任何低 β 组合都会被判跑输。
    #
    # 【为什么只是标记不是硬门】窗口不足时判 pass/fail 都会误导；而设成硬门
    # 又会让所有 tuning run 全红（strict 模式 train_start=mining_end，18 个月
    # 训练吃完历史，第一折 OOS 只剩 6 个月，见 train_ml_composite.py:820）。
    # 因此本字段只驱动 ruler["short_window"]=True，不改 passed/fail_reasons
    # ——裁决权仍唯一属于 enforce_nav_gates，避免再造一层「以为对方在管」
    # （缺陷 AT 的教训：2026-10-22~12-05 收益门槛只诊断不裁决，8 个负超额
    # 组合合法进库）。
    min_window_days: int | None = None
    # ── 折数下限（2026-12-06，docs §50）──────────────────────────────────
    # None = 不检查（单因子链路没有 fold 概念，保持向后兼容）。
    #
    # 【为什么需要】从 88 个 stacking report 的 fold_metrics 抽出 325 条 fold
    # 级 OOS IC，按折数拆开后是断崖：
    #   folds=1   n=  8  IC 中位 -0.0310   1/8 为正
    #   folds=2   n= 86  IC 中位 +0.0683  84/86 为正
    #   folds=3   n= 30  IC 中位 +0.0066  17/30 为正
    #   folds=4   n=132  IC 中位 +0.0602 129/132 为正
    #   folds=8   n= 16  IC 中位 +0.0716  16/16 为正
    #   folds=11  n= 33  IC 中位 +0.0579  29/33 为正
    # 同一个指标，1 折上是负的，2 折以上是正的。`folds=1` 时 OOS 只有
    # 29~63 个交易日，IC 估计标准误约 1/sqrt(60) ≈ 0.13 —— 比 IC 本身大
    # 一个量级，**任何读数都不可靠**。
    #
    # 【为什么 1 折会出现】`--train-months 18` 吃掉 547 天，剩 184 天，因
    # min_oos_months=6 刚好过线就只出 1 折（缺陷 AY/BZ）。2026-10 那批
    # blind_* run 全是这样，测出净 alpha -48%，被读成「策略失效」。
    #
    # 【为什么设 2 不是 3】folds=3 的 IC 中位只有 +0.0066（17/30），但它的
    # 样本集中在 2026 年的短窗口，且票数不够分档。设 2 是「至少有跨期一致性
    # 可检验」的最低线，不给正常配置造成误杀。
    min_folds: int | None = None


@dataclass(frozen=True)
class BlindTestCriteria:
    """盲测终审门槛：test 段（留出测试段）硬指标门禁。

    盲测段（test_start ~ data_latest）从未参与 train/val/engine_gate，
    是最干净的样本外验证。盲测终审在 stage_one 之前执行——
    不通过直接拒绝，不进候选池，不消耗后续相似度/回测算力。

    门槛项（2026-08-29 确立，2026-09-11 增补绝对下限，2026-10-09 对齐 val 段）：
    - IC 保留比 = |test_ic|/|train_ic| ≥ min_ic_retention（默认 0.50）；
    - 方向一致性：test 段 IC 方向必须与 train 段一致（sign_consistent）；
    - 绝对下限：|test_ic| ≥ min_test_abs_ic（默认 0.015 = label_1d 的 val 绝对门）。
      **2026-10-09 定调：盲测绝对门与各档 val 段绝对门保持一致**（5d→0.0225、
      20d→0.0398，见 research_modes 各档 blind_test_overrides），盲测是唯一诚实
      样本外，与 val 同一把尺子。旧值 0.010（2026-09-11"防死门"）论证依赖
      test 段 ~410 个**独立**日样本 t≈2.5；实测候选族 IC 时间自相关 0.998+
      （近随机游走），新息样本远少于 410，且 20d 档盲测门 0.010 仅为该档候选线
      0.053 的 1/5（量纲失配）→ 升级为按档对齐。定位仍是"防死因子"粗门，不再
      往上叠更细的盲测判据（每多一条判据，幸存因子对盲测段的选择偏置多一分）。

    test 段当前约 20 个月（2025-01 ~ 数据最新日），样本充足可设硬门。
    """

    enabled: bool = True
    # 盲测阶段统计门禁主口径（含义/取值同 CandidateCriteria.ic_metric；默认 pearson 保旧行为）。
    ic_metric: str = "pearson"
    min_ic_retention: float = 0.50
    min_test_abs_ic: float = 0.015
    require_sign_consistency: bool = True


@dataclass(frozen=True)
class ScreenerCriteria:
    """Screener（regime 感知因子筛选）门槛。

    对应 AlphaCrafter 论文的 Screener 智能体：从因子库中按当前市场制度
    (regime) 选出适配因子子集 + 动态权重。在 quant_ui 中用确定性计算
    替代 LLM 判断（ADX+均线检 regime → Rank IC 评分 → 族偏好 boost →
    相关性去冗余 → 权重归一化）。

    挂载位置：stage_one 统计门槛通过后、入候选池前执行。开关关闭时
    跳过，不影响现有挖掘链路行为。

    与 core/screener.py 的 ScreenerConfig 参数对齐，但由 research_spec
    统一注入，保证前端门槛编辑器/提示词/判定口径同源。
    """

    enabled: bool = False             # 默认关闭，不改变现有行为
    lookback: int = 10               # Rank IC 回看天数
    min_ic: float = 0.02             # |IC| 低于此值的因子淘汰
    max_corr: float = 0.7            # 因子间 |corr| 高于此值视为冗余
    use_family_boost: bool = True    # 是否启用因子族 regime 偏好
    adx_threshold: float = 25.0     # ADX > 此值认为有趋势
    ma_period: int = 60             # 均线周期（交易日）
    min_cross_section: int = 30      # 有效股票不足此数则跳过该天 IC


@dataclass(frozen=True)
class ParamStabilityCriteria:
    """参数邻域稳定性门槛（stage_two 附加门禁，2026-08 新增）。

    真实 alpha 不应依赖某个神奇窗口（knife-edge）：对 DSL 中 TS_* 算子第二
    参数位的整数窗口做整体 ±offset 邻域扰动，在 train 窗口重评估全部变体，
    方向调整后（adj = metric * sign(train_ic)，负 IC 稳定因子不受惩罚）要求：
    - 邻域变体 adj_ic > 0 占比 >= min_positive_fraction（默认 0.67）；
    - 最差变体 adj_icir >= min_worst_icir（默认 0.0，即邻域不反向）。
    变体评估报错按非正计入（邻域边缘失效是真实风险）；全部报错或表达式
    无整数窗口参数时跳过门禁（记录 skipped_reason，不拦截）。
    """

    enabled: bool = True
    min_positive_fraction: float = 0.67
    min_worst_icir: float = 0.0
    window_offsets: tuple[int, ...] = (-1, 1, -2, 2)
    min_window: int = 2
    max_window_values: int = 2
    max_variants: int = 6


@dataclass(frozen=True)
class DeliveryCriteria:
    """交付门槛全集：盲测终审 + 候选池 + 正式库统计 + 参数稳定性 + engine_gate + Screener。"""

    blind_test: BlindTestCriteria = BlindTestCriteria()
    candidate: CandidateCriteria = CandidateCriteria()
    production: ProductionCriteria = ProductionCriteria()
    engine_gate: EngineGateCriteria = EngineGateCriteria()
    screener: ScreenerCriteria = ScreenerCriteria()
    param_stability: ParamStabilityCriteria = ParamStabilityCriteria()

    # ── 构造 ──

    @classmethod
    def defaults(cls) -> "DeliveryCriteria":
        # max_avg_daily_turnover 保持 None（"未显式配置"语义），不在构造路径派生：
        # 派生值物化进 DEFAULT spec 后，freq 被覆盖为 daily 时物化的 0.65 会
        # 赢过按档派生。消费点各自 fallback 到 turnover_gate_limit：
        # to_prompt_text（gate_max_to）/ run_engine_gate（缺键回落）/ 各调用方。
        return cls()

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | None) -> "DeliveryCriteria":
        """从 research_spec（或其 delivery_policy 子字典）构造门槛。

        - 传入完整 research_spec：取 ``spec["delivery_policy"]``；
        - 传入 delivery_policy 子字典：直接使用；
        - 缺失键回落 canonical 默认值；None/空 dict 得到默认门槛。
        """
        policy = spec or {}
        if "delivery_policy" in policy and isinstance(policy.get("delivery_policy"), dict):
            policy = policy["delivery_policy"]

        blind = policy.get("blind_test") or {}
        screener = policy.get("screener") or {}
        cand = policy.get("candidate") or {}
        prod = policy.get("production") or {}
        eg = prod.get("engine_gate") or {}
        if not isinstance(eg, dict):
            eg = {}
        ps = policy.get("param_stability") or {}

        def _fill(base: Any, src: dict[str, Any]) -> dict[str, Any]:
            merged: dict[str, Any] = {}
            for f in fields(base):
                key = f.name
                if key in src and src[key] is not None:
                    merged[key] = src[key]
                else:
                    merged[key] = getattr(base, key)
            return merged

        blind_obj = BlindTestCriteria(**_fill(BlindTestCriteria(), blind))
        screener_obj = ScreenerCriteria(**_fill(ScreenerCriteria(), screener))
        cand_obj = CandidateCriteria(**_fill(CandidateCriteria(), cand))
        prod_obj = ProductionCriteria(**_fill(ProductionCriteria(), prod))
        ps_raw = _fill(ParamStabilityCriteria(), ps)
        # window_offsets 内部统一为 tuple（frozen dataclass 默认），
        # 与 allowed_freqs 同样的 list/tuple 归一化处理。
        if isinstance(ps_raw.get("window_offsets"), (list, tuple)):
            ps_raw["window_offsets"] = tuple(int(x) for x in ps_raw["window_offsets"])
        ps_obj = ParamStabilityCriteria(**ps_raw)
        eg_raw = _fill(EngineGateCriteria(), eg)
        # allowed_freqs 内部统一为 tuple（frozen dataclass 默认），
        # 与 canonical 默认一致；对外序列化时再还原为 list。
        if isinstance(eg_raw.get("allowed_freqs"), (list, tuple)):
            eg_raw["allowed_freqs"] = tuple(eg_raw["allowed_freqs"])
        eg_obj = EngineGateCriteria(**eg_raw)
        return cls(
            blind_test=blind_obj, screener=screener_obj,
            candidate=cand_obj, production=prod_obj, engine_gate=eg_obj,
            param_stability=ps_obj,
        )

    # ── 序列化 ──

    def blind_test_dict(self) -> dict[str, Any]:
        return dict((f.name, getattr(self.blind_test, f.name)) for f in fields(self.blind_test))

    def candidate_dict(self) -> dict[str, Any]:
        return dict((f.name, getattr(self.candidate, f.name)) for f in fields(self.candidate))

    def production_dict(self) -> dict[str, Any]:
        return dict((f.name, getattr(self.production, f.name)) for f in fields(self.production))

    def engine_gate_dict(self) -> dict[str, Any]:
        d = dict((f.name, getattr(self.engine_gate, f.name)) for f in fields(self.engine_gate))
        # allowed_freqs 以 tuple 存储（frozen dataclass 默认），对外保持 list 与
        # research_spec 历史结构一致（JSON 序列化 / 调用方迭代均期望 list）。
        d["allowed_freqs"] = list(self.engine_gate.allowed_freqs)
        # None = 未显式配置，不进 spec（缺键才保留 freq 覆盖后的按档 fallback；
        # 物化 None/派生值都会破坏 freq 联动，见 defaults() 注释）。
        return {k: v for k, v in d.items() if v is not None}

    def screener_dict(self) -> dict[str, Any]:
        return dict((f.name, getattr(self.screener, f.name)) for f in fields(self.screener))

    def to_spec_dict(self) -> dict[str, Any]:
        return {
            "blind_test": self.blind_test_dict(),
            "screener": self.screener_dict(),
            "candidate": self.candidate_dict(),
            "production": {
                **self.production_dict(),
                "engine_gate": self.engine_gate_dict(),
            },
        }

    # ── 换手硬门（按调仓频率分档，唯一真源） ──

    @property
    def turnover_gate_limit(self) -> float:
        """按 ``engine_gate.freq`` 分档的换手硬门。

        与 ``delivery_checker`` 同口径（checker 按 submit 传入的
        ``rebalance_freq`` 取档，受 ``allowed_freqs`` 约束与 engine_gate.freq
        一致或更窄）。prompt 渲染与 diagnostics 运行时诊断必须用本值，
        否则固定 ``max_avg_daily_side_turnover`` 会让分档改动对模型不可见，
        模型按更严值自我审查（2026-09-22 run ac54807ac194 实测：weekly 档
        0.65 未进 prompt，模型按 0.5 算账放弃候选）。

        2026-10-26 ML 终局口径：``candidate.enforce_turnover_gate=False``（默认）
        时返回 ``float("inf")``——所有 ``> gate`` 比较自然放行（评估服务短路、
        MCP 预检、prompt 显示统一走本值），展示层用 ``format_turnover_gate``
        把 inf 渲染为「已禁用」。
        """
        if not self.candidate.enforce_turnover_gate:
            return float("inf")
        return (self.candidate.turnover_thresholds_by_freq or {}).get(
            self.engine_gate.freq, self.candidate.max_avg_daily_side_turnover
        )

    # ── 提示词渲染 ──

    def to_prompt_text(self) -> str:
        """渲染交付门槛的 Markdown 文本，供 LLM 系统提示词使用。

        数值全部来自本对象，杜绝提示词与真实门禁脱节。
        """
        b = self.blind_test
        sc = self.screener
        c = self.candidate
        p = self.production
        eg = self.engine_gate

        def _pct(v, digits=1) -> str:
            try:
                return f"{float(v) * 100:.{digits}f}%"
            except (TypeError, ValueError):
                return str(v)

        blind_test = (
            "盲测终审（test 段，stage_one 之前执行）："
            f"`abs(test IC) >= {b.min_test_abs_ic}`、"
            f"`test/train IC 保留比 >= {_pct(b.min_ic_retention)}` 且"
            f"{'方向必须一致' if b.require_sign_consistency else '方向不限制'}；"
            "不通过直接拒绝，不进候选池。"
        ) if b.enabled else ""
        screener_text = (
            f"Screener（regime 感知筛选，stage_one 通过后执行）："
            f"按 ADX({sc.adx_threshold})+MA({sc.ma_period}) 检测市场制度，"
            f"回看 {sc.lookback} 天 Rank IC 评分，|IC| >= {sc.min_ic} 入选，"
            f"因子间 |corr| > {sc.max_corr} 去冗余，"
            f"{'启用因子族 regime 偏好' if sc.use_family_boost else '不启用族偏好'}；"
            "不通过不进候选池。"
        ) if sc.enabled else ""
        stage_one = (
            "第一阶段（候选登记，预筛池口径）："
            f"`abs(IC) >= {c.min_abs_ic}`、`abs(ICIR) >= {c.min_icir}`、"
            f"`Coverage > {_pct(c.min_coverage)}`、"
            f"`cs_autocorr >= {c.min_cs_autocorr}`、"
            f"`val abs(IC) >= {c.min_val_abs_ic}`、"
            f"`val/train IC 保留比 >= {_pct(c.min_val_ic_retention)}` 且方向不反转、"
            f"`val 多头端年化超额 >= {_pct(c.min_val_long_excess)}`、"
            f"与已有因子最大截面相关 `< {c.max_abs_corr}`；"
            "通过后写入轻量候选 registry（不物化全量因子值）。"
        )
        stage_two = (
            "第二阶段（精筛正式库，双窗口口径）："
            f"train `abs(IC) >= {p.min_train_abs_ic}`、`abs(ICIR) >= {p.min_train_icir}`、"
            f"val `abs(IC) >= {p.min_val_abs_ic}`、"
            f"val/train IC 保留比 >= {_pct(p.min_val_ic_retention)}、"
            f"val 多头端年化超额 >= {_pct(p.min_val_long_excess)}、"
            f"截尾 IC 衰减 <= {_pct(p.max_winsorized_abs_ic_decay)}、"
            f"与已有因子最大截面相关 `< {p.max_abs_corr}`。"
        )
        gate_max_to = (
            eg.max_avg_daily_turnover
            if eg.max_avg_daily_turnover is not None
            else self.turnover_gate_limit
        )
        # 换手与收益段按各自开关条件渲染（数值全部同源，禁用时不给模型留
        # 已失效的门槛数字，避免模型按幻影门槛自我审查）。
        # 2026-12-05 修缺陷 DJ 之一：两个分支此前都以 `、` 结尾，而调用处是
        # `...{turnover_txt}）` ⇒ 渲染出 `…>= 80.0%、单因子换手不设门（…）、）`
        # 这种断在括号前的多余顿号。分隔符交给调用处拼接，本变量只出内容。
        if self.candidate.enforce_turnover_gate:
            # 「日均」不是随口加的定语（缺陷 GR，§70.119）：引擎回测的换手判据
            # 是 `Σ调仓日单边换手 / 交易日数`，与本节档位同为日频刻度。
            # 修前写「调仓口径单边换手」，与判据实际比的量不一致，模型会按
            # 「每次调仓」自我审查（低频档上差一个持有期）。
            turnover_txt = f"回测日均单边换手 <= {gate_max_to}"
        else:
            turnover_txt = "单因子换手不设门（ML 终局口径，组合层消化）"
        if eg.enforce_nav_gates:
            # 净超额年化 / 超额夏普同样按「是否有阈值」三分支（2026-12-05 降级为
            # 记录，docs §70.21）：两个量在 1.98 年裁决窗口里的标准误分别是
            # 阈值的 12 倍与 3 倍 ⇒ 默认不裁决，必须明说，否则模型会以为
            # 有一道看不见的超额门。
            def _nav_item(name: str, thr, unit: str) -> str:
                if thr is None:
                    return f"{name}仅记录、不裁决"
                val = _pct(thr) if unit == "pct" else f"{thr}"
                return f"{name} >= {val}"

            nav_ex = _nav_item("净超额年化", eg.min_excess_annual, "pct")
            nav_es = _nav_item("超额夏普", eg.min_excess_sharpe, "raw")
            # 回撤项按「是否有阈值」三分支（2026-12-05 降级为记录）：None 时
            # 必须明说「只记录不裁决」，否则模型会以为有一道看不见的回撤门。
            dd_txt = (
                f"回撤 <= {_pct(eg.max_drawdown)}、"
                if eg.max_drawdown is not None
                else "回撤仅记录、不裁决（2026-12-05 降级为诊断量）、"
            )
            nav_txt = f"{nav_ex}、{nav_es}、{dd_txt}"
        else:
            nav_txt = "收益/回撤类净值门不裁决（ML 终局口径）、"
        engine = (
            f"最终还需通过 engine_gate 完整回测（调仓频率 {eg.freq}、"
            f"动态 top {_pct(eg.selection_pct)} 选股、{nav_txt}"
            f"仓位利用率 >= {_pct(eg.min_invested_ratio)}、"
            # 句号此前随「、」一起丢了：渲染成 `…（ML 终局口径，组合层消化））submit_factor`
            # ——两个右括号直接粘下一句。括号收口后补回句读。
            f"{turnover_txt}）。"
            f"submit_factor 的 rebalance_freq 必须传 \"{eg.freq}\""
            f"（用户指定档位；可选范围 {', '.join(eg.allowed_freqs)}）。"
        )
        return (
            "`submit_factor` 会先执行 pre-submit Reviewer，再在 train-start~val-end 全区间复核。"
            + blind_test + screener_text + stage_one + stage_two + engine
            + " 全部通过才写正式库并返回 `stored=true`。"
            "ICIR 按绝对值判断（|ICIR|），负 ICIR 的负向 alpha 同样有效。"
        )


def format_turnover_gate(limit: float | None) -> str:
    """turnover_gate_limit 的展示格式（prompt 模块 / MCP 展示共用）。

    inf = 换手门已禁用（2026-10-26 ML 终局口径），渲染为说明文字而非数字，
    避免给模型/前端展示 ``inf`` 这类魔法值。
    """
    if limit is None or limit == float("inf"):
        return "不限（2026-10-26 ML 终局：单因子换手门已禁用，组合层消化）"
    return str(limit)


# ── 换手门的唯一读数出口（缺陷 GT，2026-12-09）──────────────────────────
# 门槛真源（`turnover_gate_limit` / `turnover_thresholds_by_freq` /
# `max_avg_daily_side_turnover` / `EngineGateCriteria.max_avg_daily_turnover`）**全是日频刻度**，
# 所以判定读数只能是日频口径。这两个常量就是「键名 ↔ 口径」的登记表，
# 判据、prompt、验收脚本都从这里取，禁止在各处再手写键名字符串（纪律 80 的换手版）。
TURNOVER_GATE_METRIC = "avg_daily_side_turnover"  # 每日单边换手 = Σ调仓日换手 / 交易日数
TURNOVER_GATE_CALIBER = "per_trading_day"
TURNOVER_DIAGNOSTIC_METRIC = "avg_rebalance_side_turnover"  # 每次调仓单边换手，仅作诊断

_TURNOVER_CALIBER_WARNED: set[str] = set()


def daily_side_turnover(
    metrics: dict[str, Any] | None,
    keys: tuple[str, ...] = (TURNOVER_GATE_METRIC,),
) -> tuple[float | None, str]:
    """按**日频**口径取单边换手，返回 ``(值, 口径标签)``。

    换手硬门（``turnover_gate_limit`` / 分档表）与 diagnostics 预警线都是日频刻度，
    所以判据统一走本函数：只认 ``avg_daily_side_turnover`` 系列键。

    不拿 ``avg_rebalance_side_turnover``（每次调仓，= 日频 × 持有天数）顶日频——
    那是量纲混装（缺陷 GT）：同一批 144 条候选里两种口径给出 74 条相反结论，
    周频档实测比值中位 2.82、最大 14.01。也不拿历史键 ``avg_daily_turnover``
    （名字说日均、值是每次调仓，见缺陷 BN/GS）顶日频。

    ``keys`` 允许调用方补自己的别名键（如 ``harness_mine`` 的 ``turnover_daily``），
    但每个别名都必须**已经是日频口径**。

    返回值：
    - ``(值, "per_trading_day")``：可判；
    - ``(None, "unavailable")``：无日频读数 ⇒ 调用方跳过判定（不误伤），并在
      有调仓口径读数时打一行可见告警（纪律 44：降级必须可见）。
    """
    if not isinstance(metrics, dict):
        return None, "unavailable"
    value = None
    for key in keys:
        raw = metrics.get(key)
        if raw is None:
            continue
        try:
            candidate = float(raw)
        except (TypeError, ValueError):
            continue
        if candidate == candidate and candidate not in (float("inf"), float("-inf")):
            value = candidate
            break
    if value is not None:
        return value, TURNOVER_GATE_CALIBER
    if metrics.get(TURNOVER_DIAGNOSTIC_METRIC) is not None and not _TURNOVER_CALIBER_WARNED:
        _TURNOVER_CALIBER_WARNED.add(TURNOVER_DIAGNOSTIC_METRIC)
        import sys

        print(
            f"警告: 只有调仓口径换手 {TURNOVER_DIAGNOSTIC_METRIC}="
            f"{metrics.get(TURNOVER_DIAGNOSTIC_METRIC)}、缺日频 {TURNOVER_GATE_METRIC}"
            " ⇒ 换手门跳过判定（两口径不可互换，缺陷 GT）",
            file=sys.stderr,
        )
    return None, "unavailable"
