# -*- coding: utf-8 -*-
"""研究记忆共享常量：verdict 分类、AlphaMemo 校准阈值、起源权重。"""

from __future__ import annotations

# ── 数据版本 ──
# v3：cells 键升级为 (family, motif, parent_bucket)，显式/隐式父本分列 + 同桶残差基线
# v4：memory_entries 加 facets_json（数据面标签）；family 允许面对组合键（跨组融合）
# v5：因子中台 ID——memory_factors 维表（uid 主键）+ memory_entries.factor_uid；
#     uid = identity.factor_uid(factor_name) 确定性派生，回填按 factor_name 聚类
# v6：verdict 语义修正——评估未产出（面板缺列/超时/参数错）从 rejected 分离为
#     eval_error（"没算出来 ≠ 被否定"）；存量迁移把 rejected 中带 error 的条目重分类
# v7：SSPM 编辑统计层重构——cells 按 9 大粗族与细化 motif 重聚合，提升每 cell 观测密度与信噪比
DATA_VERSION = "7"

# ── 记忆层算子清单（memory/expressions._operator_names）──
# DSL 注册表不可用 / 扩展算子加载失败时的降级重试冷却（秒）。
# 语义：降级结果**不写永久缓存**（否则一次瞬时失败会把进程钉死在失明态），但也不允许
# 每条表达式都重试——持续性故障（扩展模块配置错、import 期报错）下
# `registry.load_operator_module` 会逐次重新 exec_module，批量回放/大量解析时开销可观。
# 取值 60s：足够让部署/导入竞态这类瞬时抖动自愈，又把持续故障的重试压到每分钟一次。
# 调大 → 故障恢复更慢；调小 → 持续故障下重复加载更频繁。
OPERATOR_NAMES_RETRY_COOLDOWN_S = 60.0

# ── Verdict 分类 ──
# near_miss（2026-09-05）：IC 达门槛 80%、ICIR/coverage 达标但未过线——
# 弱负向（不算正向证据，不触发重复提交拦截；但比 weak 多一次二次机会提示）
# eval_error（2026-09-07）：评估未产出结果（面板缺列/超时/参数错）——
# "没算出来 ≠ 被否定"，与机制性 reject 分离；负向权重最弱（-0.2）
#
# train_passed（2026-10-01 由 "promising" 改名而来）：
#   语义 = **只过训练集海选线**（train_passed），不是质量结论。旧名 "promising"
#   与 validated/candidate_approved 并列在 POSITIVE_VERDICTS 里，被误读成"已成候选"，
#   实测在多次复盘中被当成"达标"引用（包括本会话的两次误判），故改名消除歧义。
VERDICT_TRAIN_PASS = "train_passed"
# 改名前的旧字面量：**仅用于读取历史记忆数据**（memory_entries 里已落库的行）。
# 新写入一律用 VERDICT_TRAIN_PASS；查询侧用 POSITIVE_VERDICTS_READ 兼顾两代数据。
LEGACY_VERDICT_TRAIN_PASS = "promising"
LEGACY_VERDICT_ALIASES = {LEGACY_VERDICT_TRAIN_PASS: VERDICT_TRAIN_PASS}

POSITIVE_VERDICTS = frozenset(
    {"production_approved", "validated", "candidate_approved", VERDICT_TRAIN_PASS}
)
# 查询/聚合专用：把旧字面量也算进来，保证改名不改变历史数据的统计口径。
POSITIVE_VERDICTS_READ = POSITIVE_VERDICTS | frozenset({LEGACY_VERDICT_TRAIN_PASS})
# 判定「训练过线」时的可接受字面量（新写 train_passed，历史行仍是 promising）。
TRAIN_PASS_VERDICTS = (VERDICT_TRAIN_PASS, LEGACY_VERDICT_TRAIN_PASS)
NEGATIVE_VERDICTS = frozenset({"rejected", "revise_required", "weak", "near_miss", "eval_error"})
# cold_dead（2026-10-17，spec: alphaagent_mining_anti_convergence_spec.md M1）：冷门赛道
# 残差化后无独立信息/数据缺失/样本不足的负证据。与 weak 的区别：带 fail_detail 三标签
# （no_alpha / data_gap / underpowered），其中 data_gap 与 underpowered 属可重试方向，
# 检索注入时不按永久死路展示（COLD_DEAD_RETRYABLE）。归入负集但不加 VERDICT_ORDER。
COLD_TRACK_VERDICT_DEAD = "cold_dead"
NEGATIVE_VERDICTS = NEGATIVE_VERDICTS | frozenset({COLD_TRACK_VERDICT_DEAD})
# cold_approved（2026-10-17，spec: alphaagent_mining_anti_convergence_spec.md M1 §3.3）：
# 冷门赛道通过（val 残差 IC 达标 + 与拥挤族代表相关 < 上限），但**未过任何综合门槛**
# （stage_one/正交/换手/engine_gate 均未跑）。独立档位：不进 POSITIVE_VERDICTS_READ
# （避免被当作"已验证父本"注入正池/父本排序，防止假正证据），也不进负集。
# VERDICT_ORDER 仅保证展示顺序（介于 train_passed 与 near_miss 之间）。
COLD_TRACK_VERDICT_APPROVED = "cold_approved"


def normalize_verdict(verdict: object) -> str:
    """把历史字面量归一到当前标识（promising → train_passed）；其它原样返回。"""
    raw = str(verdict or "")
    return LEGACY_VERDICT_ALIASES.get(raw, raw)

# Verdict 显示顺序（正值优先，负值在后）
# 注：legacy "promising" 与 "train_passed" 同序（同一判定的两代字面量），
# 保留旧键是为了让历史记忆行在排序/过滤里不掉队（改名不改变历史口径）。
VERDICT_ORDER = {
    "production_approved": 0,
    "validated": 1,
    "candidate_approved": 2,
    "train_passed": 3,
    LEGACY_VERDICT_TRAIN_PASS: 3,
    COLD_TRACK_VERDICT_APPROVED: 3.5,
    "near_miss": 4,
    "revise_required": 5,
    "rejected": 6,
    "weak": 7,
    "eval_error": 8,
}

# ── AlphaMemo 校准常量 ──
EQ7_KAPPA_DEFAULT = 8          # Eq.7 置信度正则化常数
APV_TAU_C_DEFAULT = 0.35       # APV 置信度门控阈值
APV_TAU_V_DEFAULT = 0.80       # APV 失败率否决阈值
BASELINE_HALF_LIFE_DAYS = 90   # 残差基线时间衰减半衰期

# ── 编辑先验注入门控（retrieval._edit_prior_block）──
# 硬档（硬推荐/硬否决）共用；软推荐与软否决分向设阈值，
# 否决向放宽（默认 0.3）以放行「一致失败」的避坑证据
EDIT_PRIOR_HARD_CONF_DEFAULT = 0.7
# 拥挤族（饱和度超过该值）不再主动推荐微调；原硬编码在 retrieval.py（2026-10-02 P5 收口）
SATURATION_FAMILY_SKIP = 0.4
EDIT_PRIOR_RECOMMEND_CONF_DEFAULT = 0.4
EDIT_PRIOR_VETO_CONF_DEFAULT = 0.3

# ── 检索排序与观测判定阈值（2026-10-26 收口：原裸数字散落 retrieval/ingestion）──
# 换手软惩罚线：介于 prompt 建议红线（0.4）与 stage_one 硬门槛（0.5）之间；
# 检索排序对超标候选降权排后，不一刀切排除。
RETRIEVAL_TURNOVER_SOFT_PENALTY = 0.45
# MULTIPLY 结构拒绝比：历史 n_MULTIPLY 次中拒绝占比 ≥ 该值 → 注入「禁用乘法结构」提示
MULTIPLY_REJECT_RATIO = 0.4
# 编辑增量观测（parent→child）success/failure 判定门槛：|ΔIC| 超过该值才算
# 方向性证据，否则记 neutral（原 ingestion.py 函数内局部常量）。
EDIT_DELTA_IC_SUCCESS_THRESHOLD = 0.003

# ── near_miss 判定阈值（单一真源）──
# schema._classify 与 tools/_dispatch._near_miss_verdict 共用，避免两处硬编码漂移。
# IC 达门槛的 80%、ICIR/coverage 达标但未过线 → near_miss（2026-09-05 记忆分析：
# technical 档 239 个 near-miss 因子直接进死档，无二次机会）
NEAR_MISS_IC_RATIO = 0.8
NEAR_MISS_ICIR_SOFT = 0.2
NEAR_MISS_COVERAGE = 0.85

# ── 起源权重 ──
# explicit 父本（LLM 明确声明变异轨）权重 1.0
# implicit 父本（结构相似度自动链接）权重 0.5
PARENT_ORIGIN_WEIGHT = {"explicit": 1.0, "implicit": 0.5}

# 无效尝试（报错）入账失败观测的权重
INVALID_WEIGHT = 0.5

# 纯技术性失败模式：参数格式、DSL 解析、面板列缺失、预测格式等纯工程报错
# 不代表量化经济机制或编辑方向失效，SSPM cell 统计时直接短路跳过，不计入失败观测
TECHNICAL_ERROR_PATTERNS = frozenset({
    "ToolArgumentsError",
    "DSL_PARSE_ERROR",
    "dsl_compile_failed",
    "panel_column_missing",
    "missing column",
    "prediction_missing",
    "prediction_invalid",
    "prediction_check_error",
    "Tool execution timed out",
    "MemoryAdvisoryBlock",
})

# ── 「年化收益 / 年化超额」口径登记表（缺陷 DH，2026-12-09）──
# 研究总结（recent 列表）的「年化超额」一列此前由 `_flatten_backtest_metrics` 的
# `setdefault` 决定胜者，而 setdefault 是「谁先写谁赢」：quantile_portfolio（十分位
# 组内口径）排第一，engine_backtest / topn_portfolio 永远轮不到；值为 None 时也会
# 占位把后来源挡掉。结果是**同一列混着三个互不相同的量、且没有任何来源标记**。
# 实测（artifacts/alphaagent/research_memory.db，68,584 行）：带扁平
# `annualized_excess_return` 1,817 条、带 `long_group_annual_excess_return` 861 条、
# 两者并存 375 条且前者**恒高于**后者（均值 +8.99pp、中位 +2.65pp）；候选库同一批
# 131 条里 engine_gate 与十分位口径差值均值 −14.49pp、符号不一致 89/131。
#
# 每项：(落库键名, 来源标签, 语义说明)。**顺序即优先级**，越靠前越接近
# 「可交易组合净值」——交付门禁与实盘名单用的是 engine_gate 那一档。
# 新增来源必须同时进这张表（消费方 `_flatten_backtest_metrics` 与
# `advisory._RECENT_SORT_EXPRS` 都从它派生，手挑白名单必漏第 N+1 个来源）。
EXCESS_CALIBERS: tuple[tuple[str, str, str], ...] = (
    (
        "excess_annual_engine_gate",
        "engine_gate",
        "引擎组合净值超额（含成本/拒单/整手，与交付门禁同口径；freq 见 headline_freq）",
    ),
    (
        "excess_annual_topn_portfolio",
        "topn_portfolio",
        "top-N 组合超额（含成本；名数与 freq 由 profile 决定）",
    ),
    (
        "excess_annual_quantile_top_group",
        "quantile_top_group",
        "十分位组内超额（十分位等权宽截面，无整手/拒单；不能当组合净值读）",
    ),
    (
        "long_group_annual_excess_return",
        "long_group",
        "毛值十分组多头组超额（无成本，最乐观；仅 submit 的 ingest 指标提供）",
    ),
)

# 绝对年化收益的同族登记表（同一处 setdefault 病）：无 long_group 对应物。
RETURN_CALIBERS: tuple[tuple[str, str, str], ...] = (
    (
        "annualized_return_engine_gate",
        "engine_gate",
        "引擎组合净值年化（含成本/拒单/整手，总回报口径）",
    ),
    (
        "annualized_return_topn_portfolio",
        "topn_portfolio",
        "top-N 组合年化（含成本）",
    ),
    (
        "annualized_return_quantile_top_group",
        "quantile_top_group",
        "十分位组内年化（宽截面，无整手/拒单）",
    ),
)

# ── 「组合年换手」口径登记表（缺陷 GQ，2026-12-09）──
# 与 EXCESS_CALIBERS 同一个病：`annual_turnover` 这个键名说的是**年**换手，落进去的
# 却是 `quantile_portfolio.avg_daily_side_turnover`（**日频单边换手**，stage_one 换手门
# 的输入）。两个量差着「每年调仓次数」这一整个量级（日频 0.20 ≈ 年 48 倍/年），
# 而研究总结的「组合年换手」列、服务端排序（`advisory._RECENT_SORT_EXPRS`）、CSV 导出
# 全部按「年」读它 ⇒ 用户会得出「这批因子几乎不换手」的结论，与实测成本
# 8.36%/年（单边 46 倍/年，§70.32）正好相反。
#
# 每项：(落库键名, 来源标签, 语义说明)。**顺序即优先级**，越靠前越接近
# 「可交易组合的年化单边换手」。
TURNOVER_CALIBERS: tuple[tuple[str, str, str], ...] = (
    (
        "annual_turnover_quantile_top_group",
        "quantile_top_group",
        "十分位组内年化单边换手（= 每次调仓单边换手 × 244/holding_days 折算；"
        "宽截面、无整手/拒单，不能当可交易组合的换手读）",
    ),
)

# 日频口径的同族登记表：排序必须**按同一单位**比较（否则「46 倍/年」与「0.19/日」
# 混在一把尺子上）。存量记录的 `annual_turnover` 实为日频值，故登记为 legacy_daily：
# 它只作排序兜底，不再冒充年换手（前端按 `annual_turnover_flag=daily_caliber` 标出来）。
DAILY_TURNOVER_CALIBERS: tuple[tuple[str, str, str], ...] = (
    (
        "daily_side_turnover",
        "quantile_top_group",
        "日频单边换手（stage_one 换手门的输入；× 年调仓次数才是年换手）",
    ),
    (
        "annual_turnover",
        "legacy_daily",
        "存量键：名字叫年换手，实际存的是日频单边换手（缺陷 GQ，不得按年读）",
    ),
)

# 存量换手口径一次性回填（缺陷 KZ，2026-12-09）。
# GQ 起 `_flatten_backtest_metrics` 只对**新写入**打 `annual_turnover_source` /
# `daily_caliber` 标记；此前落库的 `annual_turnover`（2026-12-09 实测 1,817 条，占
# 带换手键记录的 100%）一个标签都没有 ⇒ 研究总结「组合年换手」列不显示「日频旧」角标、
# 服务端排序把存量全当缺值沉底。判据不是猜：GQ 之前唯一的写入路径是
# `flat.setdefault("annual_turnover", qp.get("avg_daily_side_turnover"))`，所以这些值
# 一律是日频单边换手，与 `daily_side_turnover` 同一个量 —— 补标签、值一个字节不改。
# 幂等标记落在 `store_meta` 的这个键上（写过就不再扫全表）：
LEGACY_TURNOVER_BACKFILL_KEY = "turnover_caliber_backfill_v1"
# 安全阀：日频单边换手 20 倍/年已是极端（存量实测最大 1.796），超过它更像年化值 ⇒
# 这种记录跳过不猜（宁可留空标签，也不要给错标签——纪律⑨/纪律 89）。
LEGACY_DAILY_TURNOVER_CEILING = 20.0
# 「这个 annual_turnover 其实是日频值」的标记键值，写侧（`_flatten`）、回填
# （`backfill_turnover_caliber`）、读侧（`annotate_metric_calibers` / 后端 `caliber`）
# 三处必须同一个字面量，否则前端按标记判定的「日频旧」角标会漏（缺陷 LB，§70.199）。
TURNOVER_LEGACY_DAILY_FLAG = "daily_caliber"

# 「日单边换手」这一格的来源标签键（缺陷 LC，§70.200）。读侧早就读它
# （`alphaagent_service._turnover_readout` 的 `daily_src`），但**写侧从来没有生产者**
# ——`_flatten_backtest_metrics` 块④ 两条路径（十分位腿 / 从被标日频的年化值复制）
# 都只写值不写标签，`_compact_metrics` 也没白名单这个字符串 ⇒ 库里 68,584 行实测
# `daily_side_turnover_source` **0 条**：那一格永远拿不到标签，只能靠标记键间接推断。
DAILY_TURNOVER_SOURCE_KEY = "daily_side_turnover_source"
# 摊平形状里「payload 自带、口径未登记」的标签值（与超额/年化两支同一个字面量）。
CALIBER_PAYLOAD_LABEL = "payload"

# 交易日/年：与 `core/metrics.py::periods_per_year` 默认值同源（不是日历天 365）。
# 用来把「每次调仓单边换手」折算成年换手：× 244 / holding_days。
TRADING_DAYS_PER_YEAR = 244

# ── 引擎执行换手口径登记表（缺陷 GR，2026-12-09）──
# `engine_gate` 的 `diag["avg_daily_turnover"]` 是 `trades["turnover"].mean()`，
# 而 `trades` 的**行只出现在调仓日**（`core/engine/simulate.py:241 if t in exec_set`）
# ⇒ 这个「日均」其实是「**每次调仓**的单边换手均值」（免调日记 0 的那几行也在里面）。
# 两处消费者按日频读它：①`max_avg_daily_turnover` 硬门（阈值真源是
# `candidate.max_avg_daily_side_turnover` 一档**日频**数字）；②`stacking_service`
# 的 `gate_daily_turnover` 展示列。低频口径下差着整个持有期（weekly 约 5 倍），
# 于是「换手 0.9/次」会被当成「0.9/日」直接顶爆 0.5 的门。
#
# 每项：(诊断键名, 来源标签, 语义说明)。**顺序即优先级**，越靠前越接近
# 「每个交易日的单边换手」。
ENGINE_TURNOVER_CALIBERS: tuple[tuple[str, str, str], ...] = (
    (
        "avg_daily_side_turnover",
        "per_trading_day",
        "每个**交易日**的单边执行换手（= Σ调仓日单边换手 / 交易日数；非调仓日记 0）",
    ),
    (
        "avg_rebalance_side_turnover",
        "per_rebalance",
        "每个**调仓日**的单边执行换手均值（只统计真正调仓的日子，成本口径）",
    ),
)

# 存量键：名字说「日均」，实际是「每次调仓」（缺陷 GR）。只作回溯读，不得当门槛口径。
LEGACY_ENGINE_TURNOVER_KEY = "avg_daily_turnover"

# ── 「建仓方向来源」登记表（缺陷 KU，2026-12-09）──
# KR / KS / KT 三处已经让「这个方向是怎么定的」随读数返回，但**各写各的键名、各走各的路径**：
#   · engine_gate：`ruler_extra["direction_source"]` ⇒ 摊在 `engine_gate_ruler.direction_source`；
#   · topn_portfolio：插件产物 `direction_source` / `direction_ic`；
#   · quantile_top_group：`direction_source` / `direction_ric` / `direction_ric_days`（KS）；
#   · long_group：扁平 `long_group_annual_excess_direction_source`（KT）。
# 于是「读侧要知道方向来源」得自己拼四条路径 —— 而实际一条都没拼：
# `_flatten_backtest_metrics` 只给 quantile / long_group 写过规范键
# `annualized_excess_return_direction_source`，**最关键的 engine_gate 那一档根本没写过**
# （那正是交付门禁与实盘名单用的口径）；后端 `_portfolio_view` 的 caliber 表连一个方向键都
# 不返回；前端也没有任何方向标签。⇒ 方向标签止步于「落库」，到不了「读数的人」。
#
# 每项：(来源标签, source 键路径, 定号统计量键路径, 说明)。路径用点号分层，
# 空串表示该档没有这个键。**这里只登记素材形状，口径标签真源仍是 `EXCESS_CALIBERS`**——
# 两表按同一个「来源标签」对齐，新增一档时两张表都要加行（纪律 196：按登记表清点）。
DIRECTION_CALIBERS: tuple[tuple[str, str, str, str], ...] = (
    (
        "engine_gate",
        "engine_gate_ruler.direction_source",
        "",
        "交付门禁的建仓方向：train 段 IC 定号（来源标 `train_ic`，无 train 段时 `pooled_ic`）",
    ),
    (
        "topn_portfolio",
        "topn_portfolio.direction_source",
        "topn_portfolio.direction_ic",
        "top-N 组合的方向：评估插件拿不到 train 段 ⇒ `in_sample_ic`，调用方可显式 override",
    ),
    (
        "quantile_top_group",
        "quantile_portfolio.direction_source",
        "quantile_portfolio.direction_ric",
        "十分位组内口径的方向：`in_sample_ic` / `override`（缺陷 KS，§70.190）",
    ),
    (
        "long_group",
        "long_group_annual_excess_direction_source",
        "long_group_annual_excess_direction_ic",
        "毛值十分组多头组的方向：`in_sample_ic` / `override` / `ic_unavailable`（缺陷 KT，§70.191）",
    ),
)

# 规范键：随「年化超额」这一列一起落库 / 一起读的方向来源与定号统计量。
CANONICAL_DIRECTION_SOURCE_KEY = "annualized_excess_return_direction_source"
CANONICAL_DIRECTION_IC_KEY = "annualized_excess_return_direction_ic"

# ── 「绝对年化」的方向来源（缺陷 KV，2026-12-09）──
# KU 只把方向标签接到「年化超额」这一列上，**绝对年化那一列同样是方向调整量**：
# `RETURN_CALIBERS` 的三档（engine_gate / topn_portfolio / quantile_top_group）拿的都是
# 「选中的那一侧」的收益——`direction=-1` 时那一侧是最低分组/Q1，不是高分侧。
# 实测（68,584 行存量、1,817 条带 `annualized_return`）：其中有 `rank_ic` 的 1,755 条里
# **467 条（25.7%）的 `rank_ic<0`** ⇒ 这些记录的「年化」是**反向那一侧**的读数，
# 而带任何方向键的记录 **0 条**。于是页面上「年化 +30%」读起来像「高分侧赚了 30%」，
# 实际可能是「最低分组涨了 30%」——与超额那列同族、且更容易被误读（超额至少还有个
# 「相对谁」的语感）。
# 方向是**同一个组合**的属性，两列共用同一份素材，但各自跟着**自己选中的来源标签**走
# （纪律 89/91：同名量必须同源；两列的胜出来源可能不同档）。
RETURN_DIRECTION_SOURCE_KEY = "annualized_return_direction_source"
RETURN_DIRECTION_IC_KEY = "annualized_return_direction_ic"

# 年化收益/超额的「口径可疑」界限：|值| > 300%/年 即标记，**只标记不裁剪**。
# 取证（缺陷 DH 二）：存量 1817 条带 `annualized_excess_return` 的记录里有 17 条
# |值| > 300%（最大 2400%），同记录 `long_group` 同量级（24.00 vs 36.36）、
# `annualized_return` 185%~253%、`max_drawdown` 0.99、`sharpe` 4.3~5.5
# ⇒ 不是「小数/百分数单位混用」，是**短窗口年化把几天的极端涨幅放大**的退化读数。
# 这类格子继续参与排序就会霸榜（研究总结按超额降序时第一屏全是它），
# 但年度化本身没有数学错误，所以不做裁剪、只随读数返回一个 flag。
METRIC_SANITY_ABS_MAX = 3.0

# Verdict 权重（用于统计聚合）
# 注：legacy "promising" 与 "train_passed" 同权（同一判定的两代字面量）——
# 缺了旧键会让历史行的证据权重从 0.6 掉到默认 0.2。
VERDICT_WEIGHT = {
    "production_approved": 1.0,
    "validated": 1.0,
    "candidate_approved": 0.8,
    "train_passed": 0.6,
    LEGACY_VERDICT_TRAIN_PASS: 0.6,
    "near_miss": -0.2,
    "revise_required": -0.3,
    "rejected": -1.0,
    "weak": -0.5,
    "eval_error": -0.2,
}
