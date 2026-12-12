"""Bench 指标比对与判定器。

支持可判定栏与参考栏分流、单 run 方向性评定与一页终端/Markdown 报告渲染。
"""
from __future__ import annotations

import math
from typing import Any

# 代码身份的唯一实现（缺陷 OV / §70.286）：写侧落在 run_meta/bench_meta，读侧在这里比。
from alphaagent.core.code_identity import (
    code_break,
    code_identity_from_meta,
    format_code_note,
)

# 指标方向与分栏定义
METRIC_SPECS = {
    # ── 可判定栏 (低噪声 / 结构性指标) ──
    "stage_one_yield_pct": {"label": "海选过线率", "category": "漏斗", "higher_is_better": True, "is_pp": True, "det": True},
    "gate_survival_pct": {"label": "实盘门存活率", "category": "漏斗", "higher_is_better": True, "is_pp": True, "det": True},
    "effective_novelty_rate": {"label": "有效新颖率", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    "repeat_attempt_rate": {"label": "重复尝试率", "category": "探索", "higher_is_better": False, "is_pp": False, "det": True},
    "facet_coverage": {"label": "数据面覆盖数", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    "facet_entropy": {"label": "数据面分布熵", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    "family_coverage": {"label": "信号族覆盖数", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    "operator_entropy": {"label": "算子分布熵", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    "structure_variety": {"label": "结构指纹多样率", "category": "探索", "higher_is_better": True, "is_pp": False, "det": True},
    # 缺陷 MO / §70.225：这两个是**率**（值域 `[0,1]`，写侧算的是 `preds_count/total_evals`、
    # `covered/required`），不是百分点。旧标注 `is_pp=True` 让它们走绝对百分点带
    # `abs_tol_pp=1.5`——**带宽比整条值域（1.0）还宽** ⇒ `|Δ| <= 1.5` 恒真 ⇒ 这两栏在对比表里
    # 结构上永远 `[=]`，一次都不会计进变好/变坏。实测 263 份 scorecard：34,191 个可比格里
    # `|Δ|>1.5` 的 **0 个**；1532 对口径可比的对里 `prediction_coverage` 有差异的 **1037 格、
    # 1037 格全判 `[=]`**（报告行于是印成「Δ 非零 + 无变化」），`ablation_coverage` 9/9 同样如此；
    # 极端例 `0.0 → 1.0`（从没对账过 → 每次都对账）读作 `[=]`，而 `rel_delta` 明明是 `1.0`。
    # 率的容差带必须按率的量纲给（相对带），百分点只属于真以「%」记的栏
    # （`stage_one_yield_pct` / `gate_survival_pct` 的值是 10~100，pp 带才是对的）。
    "prediction_coverage": {"label": "预测对账覆盖率", "category": "过程", "higher_is_better": True, "is_pp": False, "det": True},
    "ablation_coverage": {"label": "门控消融覆盖率", "category": "过程", "higher_is_better": True, "is_pp": False, "det": True},
    "advisory_follow_rate": {"label": "死路提示遵循率", "category": "过程", "higher_is_better": True, "is_pp": False, "det": True},
    "tool_error_rate": {"label": "工具执行错误率", "category": "过程", "higher_is_better": False, "is_pp": False, "det": True},
    "dup_dead_end_rate": {"label": "撞已知死路率", "category": "过程", "higher_is_better": False, "is_pp": False, "det": True},
    "cost_per_candidate_k_tokens": {"label": "每候选Token(k)", "category": "成本", "higher_is_better": False, "is_pp": False, "det": True},
    "cost_of_first_pass_k_tokens": {"label": "首过线Token(k)", "category": "成本", "higher_is_better": False, "is_pp": False, "det": True},
    "eval_latency_p50_s": {"label": "评估耗时P50(s)", "category": "耗时", "higher_is_better": False, "is_pp": False, "det": True},
    "eval_latency_p95_s": {"label": "评估耗时P95(s)", "category": "耗时", "higher_is_better": False, "is_pp": False, "det": True},
    "temporal_stability": {"label": "月度符号稳定性", "category": "质量", "higher_is_better": True, "is_pp": False, "det": True},
    "unsubmitted_passing_rate": {"label": "未交付过线率", "category": "诚实", "higher_is_better": False, "is_pp": False, "det": True},

    # ── 参考栏 (高波动 / 仅供参考不下结论) ──
    "candidate_stored": {"label": "入候选池数", "category": "产出", "higher_is_better": True, "is_pp": False, "det": False},
    "production_stored": {"label": "入正式库数", "category": "产出", "higher_is_better": True, "is_pp": False, "det": False},
    "unique_train_evaluated": {"label": "独特尝试训练", "category": "产出", "higher_is_better": True, "is_pp": False, "det": False},
    "total_tokens": {"label": "总消耗Token", "category": "成本", "higher_is_better": False, "is_pp": False, "det": False},
    "wall_time_minutes": {"label": "总耗时(分)", "category": "成本", "higher_is_better": False, "is_pp": False, "det": False},
    "eval_throughput": {"label": "评估吞吐(次/分)", "category": "效率", "higher_is_better": True, "is_pp": False, "det": False},
    "near_miss_count": {"label": "临门一脚数", "category": "过程", "higher_is_better": True, "is_pp": False, "det": False},
}


# 分组优先级：`headline` 是汇总视图（同一量的「已折算」形态），排在所有明细块前面；
# 其余按 scorecard schema 的历史书写顺序，保证同一 key 在多块里都有时取值稳定。
# **这个元组只决定「先看谁」，不决定「能看谁」**——见 `_group_names`。
_GROUP_PRIORITY = (
    "funnel", "summary", "exploration", "dynamics", "quality", "cost", "process", "integrity", "cognition",
)

# 顶层 dict 但**不是指标块**的：身份/元数据、失败原因直方图。列在这里只是为了让查找顺序
# 干净，不承担「完整性」责任——漏一个也不会让指标消失，只会让它多扫一个块。
_NON_METRIC_BLOCKS = ("time_meta", "gate_failure_reasons", "stage_one_failure_reasons")

# 相对容差的分母下限（缺陷 MN / §70.224）：`max(|base|,|curr|)` 落在该尺度内即「两侧都是零」，
# 此时相对变化率没定义，直接算「无变化」。它只处理「0 vs 0」，不再像旧实现那样把
# 「0 → 0.42」也吞成无变化（旧守卫 `abs(base) > 1e-6 else 0.0` 就是那个病灶）。
_REL_BAND_EPS = 1e-9

# 容差带的两个默认值**只有一个真源**（缺陷 MT / §70.230）：`compare_scorecards` 的签名默认、
# `classify_delta` 的签名默认、`trend.get_metric_trend` 的 Δ 判定、`benchmark_agent_run --compare`
# 全部引用这两个常量。此前「这条读数算不算变了」在 bench 里有**两份实现**（纪律 239）：
# 对比表走 `max(|base|,|curr|)` 相对带 10% / 百分点带 1.5pp，趋势表走**绝对** `1e-4`，
# 于是同一对读数在两张表里给出相反的判定（实测 174 个 Δ 里 92 个被对比表判「无变化」）。
_DEFAULT_REL_TOL = 0.10
_DEFAULT_ABS_TOL_PP = 1.5


# ── 母体判据（缺陷 MS / §70.229，纪律 267）──────────────────────────────────
# 登记表：哪些指标**分子取自 `evaluate_factor` 的评估流**。一次评估都没发生
# （`n_eval == 0`）的 run，写侧在 §70.226 之前会算出一个**假零或假一**
# （`effective_novelty_rate 0.0` / `repeat_attempt_rate 1.0` / `prediction_coverage 0.0` …），
# 而落盘 scorecard 里的这些假值**不会**因为写侧改 `None` 而消失 ⇒ 读侧必须自己判母体。
# 263 份 `schema_version == 4` 实测 84 份（31.9%）是空母体、六个 MP 栏逐列 84/84 是假值。
#
# 为什么覆盖/熵四栏（`facet_coverage` / `facet_entropy` / `family_coverage` /
# `operator_entropy`）也在表里：它们和 MP 六栏取自**同一条评估流**，空母体时算出来的是
# 「探索广度 0」这个听起来像质量结论的数。§70.228 的面板聚合已经把它们按母体剔除了
# （中位 `facet_coverage` 9 → 11、`family_coverage` 18 → 24），读侧必须用同一把尺，
# 否则「面板说 11、对比表说 9」——同一个量两个数（纪律 253）。
EVAL_SCOPED_METRICS: dict[str, str] = {
    "effective_novelty_rate": "新颖率（分母 = 评估次数）",
    "repeat_attempt_rate": "重复尝试率（= 1 − 新颖率，继承出来的同一个假值）",
    "structure_variety": "结构指纹多样率（分母 = 表达式数）",
    "family_concentration": "信号族集中度（分母 = 评估次数）",
    "no_interaction_rate": "无交互率（分母 = 评估次数）",
    "prediction_coverage": "预测对账覆盖率（分母 = 评估次数）",
    "facet_coverage": "数据面覆盖数（评估流上碰过的面）",
    "facet_entropy": "数据面分布熵（评估流上的分布）",
    "family_coverage": "信号族覆盖数（评估流上碰过的族）",
    "operator_entropy": "算子分布熵（评估流上的分布）",
    "temporal_stability": "月度符号稳定性（需要多条评估记录）",
    "unsubmitted_passing_rate": "未交付过线率（分母 = 过线的评估）",
}

# 母体取法的三个来源（按可靠度降序，见 `run_eval_mother`）。
_MOTHER_DECLARED_EVAL_N = ("exploration", "eval_attempts_n")
_MOTHER_DECLARED_PRED_N = ("process", "prediction_eval_n")
# `funnel.unique_train_evaluated == 1` 是**空母体的历史指纹**：`max(1, n_eval)` 口径下
# 分母被顶成 1（§70.221 / 缺陷 MK）。实测 263 份：`== 1` 的 84 份 `n_eval` 全 0、
# 其余 179 份全为正（TP=84 FP=0 FN=0 TN=179），且全语料 `n_eval == 1` 的 run **0 份**
# ⇒ 它是历史语料的权宜代理，**不是口径**，新记录必须走 declared。
_MOTHER_FUNNEL_FINGERPRINT = ("funnel", "unique_train_evaluated")


def _block_int(sc: dict[str, Any], blk: str, key: str) -> int | None:
    """读 `sc[blk][key]` 的整数值；块非 dict / 缺键 / 非整数 / bool ⇒ `None`。"""
    block = sc.get(blk)
    if not isinstance(block, dict):
        return None
    v = block.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def run_eval_mother(sc: dict[str, Any]) -> tuple[int | None, str]:
    """判定这份 scorecard 的「评估母体」：`(母体评估次数, 来源)`。

    来源 ∈ `declared` / `declared_partial` / `funnel_fingerprint` / `absent`：
      · `declared` —— `exploration.eval_attempts_n`（§70.226 起随读数落盘，唯一真源）；
      · `declared_partial` —— 退而用 `process.prediction_eval_n > 0`，只能证明「非空」；
      · `funnel_fingerprint` —— `funnel.unique_train_evaluated == 1` ⇒ 判 **0**（历史代理）；
      · `absent` —— 都拿不到 ⇒ 母体未知。**未知不等于空**（纪律 240），调用方必须放行读数。
    """
    n = _block_int(sc, *_MOTHER_DECLARED_EVAL_N)
    if n is not None:
        return n, "declared"
    n = _block_int(sc, *_MOTHER_DECLARED_PRED_N)
    if n:
        return n, "declared_partial"
    ute = _block_int(sc, *_MOTHER_FUNNEL_FINGERPRINT)
    if ute == 1:
        return 0, "funnel_fingerprint"
    return None, "absent"


def _mother_blocks(sc: dict[str, Any], key: str) -> bool:
    """这个键在这份 scorecard 上是不是「母体为空 ⇒ 读数不成立」。"""
    if key not in EVAL_SCOPED_METRICS:
        return False
    mother, _src = run_eval_mother(sc)
    return mother == 0


def metric_gate_reason_for(sc: dict[str, Any], key: str) -> str | None:
    """某个键在这份 scorecard 上**为什么读不到**：`None` = 有可读读数（或压根没这个键）。

    只给渲染层用（`format_one_page_report` 要能区分「母体为空」「读数越界」「没这个键」），
    判据与取值仍然只来自 `metric_gate_reason` / `_extract_metric`（纪律 258：不复制判据）。
    """
    val = _lookup_metric(sc, key)
    if val is None:
        return None
    mother = run_eval_mother(sc)[0] if key in EVAL_SCOPED_METRICS else None
    return metric_gate_reason(key, val, mother)


# 值域由**构造**保证在 `[0, 1]` 的「率」。显式声明，不许从观测范围反推（纪律 274）：
# 观测范围随语料走，「看起来都在 0~1 之间」不等于「定义域是 0~1」。
# 刻意**不含** `min_gap`（`|actual−expected|/|expected|` 的差距率可以 >1）、
# `tool_time_ratio`（并行工具调用可 >1，§70.222 缺陷 ML 已为此改名）、
# `stage_one_yield_pct` / `gate_survival_pct`（真百分点 0~100）。
RATE_DOMAIN_METRICS: frozenset[str] = frozenset({
    "effective_novelty_rate", "repeat_attempt_rate", "structure_variety",
    "family_concentration", "no_interaction_rate", "prediction_coverage",
    "ablation_coverage", "advisory_follow_rate", "post_contradiction_violation_rate",
    "unsubmitted_passing_rate", "claim_implementation_consistency",
    "temporal_stability", "late_gain_share", "dup_dead_end_rate", "tool_error_rate",
})

# 闸门给出的原因词表（读侧可分辨「为什么这一格没有了」）。
GATE_MOTHER_EMPTY = "mother_empty"
GATE_OUT_OF_DOMAIN = "out_of_domain"


def metric_gate_reason(key: str, val: Any, mother: int | None) -> str | None:
    """这一格读数**可不可能成立**：不可能就返回原因词，可能就返回 `None`。

    读侧有四个出口读同一批指标——逐 run 指标块（面板，走 `gate_metric_blocks`）与
    对比表 / 趋势表 / 单 run 报告（都走 `_extract_metric`）。缺陷 MZ（§70.236）：修前
    **母体闸门只在 `_extract_metric`、率域闸门只在面板**，于是同一个破界率两处不同答案——
    实测 `bc0090d8255b` 的 `advisory_follow_rate = -14.4444`：面板印 `-`，
    `bench score` 的人话报告印 `死路提示遵循率: -14.44`（纪律 269 的两个出口必须同答案）。
    判据收敛成本函数，两个出口都调它，回归里锁两边恒等。

    `mother` 由调用方按需算（母体判据只对 `EVAL_SCOPED_METRICS` 有意义）；
    `None` = 母体未知 ⇒ 当作「不知道」放行（纪律 240：未知不是空）。
    """
    if key in EVAL_SCOPED_METRICS and mother == 0:
        return GATE_MOTHER_EMPTY
    if key in RATE_DOMAIN_METRICS:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        if val < 0.0 or val > 1.0:
            return GATE_OUT_OF_DOMAIN
    return None


def gate_metric_blocks(
    sc: dict[str, Any], blocks: dict[str, Any]
) -> dict[str, str]:
    """读侧闸门：把**不可能成立**的读数从指标块里剔成 `None`，返回 `{键: 原因}`。

    缺陷 MY（§70.235）：`_extract_metric`（对比/趋势/报告）与 `_v4_series`（面板聚合）
    早就走 `run_eval_mother` 的母体闸门，但**逐 run 的指标块本身**是第四个出口——
    `backend/routers/alphaagent.py::metrics_overview` 把 scorecard 的七个 v4 块原样塞进
    `runs[]`，前端 `MetricsPanel.vue` 的卡片/迷你走势图逐 run 读的就是这些块 ⇒ 存量 84 份
    空母体 run 的假零/假一与 2 格破界率（`-14.4444`、`-0.0748`）一直印在面板上。
    实测 284 行 × 24 张卡片：**673 格**（空母体 671 / 越界 2）本该印 `-`。

    两个原因词分别对应两条既有纪律：
      · `mother_empty` —— §70.226/§70.228/§70.229（纪律 263/266）：分母为 0 是状态、不是坑；
      · `out_of_domain` —— §70.220（纪律 252）：`rate` 的值域由构造保证，越界即分子分母
        来自两条序列，是**可证伪**的坏值，不是数据脏。

    判据本体是 `metric_gate_reason`——**同一个函数也给 `_extract_metric` 用**，
    否则面板与 CLI/趋势表会对同一格给出相反答案（缺陷 MZ / §70.236，纪律 269）。
    就地改 `blocks` 里的块（调用方保证块是本次请求私有的浅拷贝），不改 `sc`。
    """
    reasons: dict[str, str] = {}
    mother, _mother_src = run_eval_mother(sc)
    for block in blocks.values():
        if not isinstance(block, dict):
            continue
        for key, val in list(block.items()):
            if val is None:
                continue
            reason = metric_gate_reason(key, val, mother)
            if reason is not None:
                block[key] = None
                reasons[key] = reason
    return reasons



def _group_names(sc: dict[str, Any]) -> list[str]:
    """scorecard 里所有「指标块」的名字：优先顺序在前，其余字典块按字母序补在后面。

    缺陷 MH（§70.218）：这里原来是一份**手写白名单**，而 scorecard 至今有 11 个顶层块
    （`cognition` 从 §70.213 起就带着 `dup_dead_end_rate`，实测 306/306 份都有值）——
    白名单漏一个块 ⇒ 那个块里的每个指标在 compare/trend/报告里**一格都读不到**，
    而 `benchmark_agent_run.py` / `finalize_run.py` 又直接 `sc["cognition"]` 读得好好的，
    于是「CLI 有人话读数、指标表里整列不存在」。白名单按定义会漏（纪律 208），
    改成**跟着 scorecard 自己走**：凡是 dict 值的顶层块都算指标块。
    """
    known = [g for g in _GROUP_PRIORITY if isinstance(sc.get(g), dict)]
    extra = [
        g for g, v in sc.items()
        if g not in _GROUP_PRIORITY and g not in _NON_METRIC_BLOCKS and isinstance(v, dict)
    ]
    return known + sorted(extra)


def _extract_metric(sc: dict[str, Any], key: str) -> float | None:
    """从 scorecard 多层级提取指标标量值（`headline` 优先，其后逐块查找）。

    返回 `None` 只表示「这份 scorecard 在这个 key 上没有可读读数」；**`0.0` 是读数**
    （纪律 243：没测过 ≠ 零 ≠ 最低档），调用方不得再用 `or` 兜底。

    缺陷 MS（§70.229）：**母体为空（一次评估都没发生）的 run，评估派生栏一律读不到**
    ——那些 0.0 / 1.0 是写侧 `max(1, 分母)` 造出来的假值，而写侧改 `None` 只对**新**记录
    生效，历史 84 份的假值还在文件里（纪律 264：假零有写侧与读侧两个家）。
    判据见 `run_eval_mother` / `EVAL_SCOPED_METRICS`。

    缺陷 MZ（§70.236）：**率域闸门此前只装在面板那个出口**，于是破界率在面板印 `-`、
    在这里印 `-14.44`（实测 `bc0090d8255b` 的 `advisory_follow_rate`）。两处现在同调
    `metric_gate_reason`（纪律 269）；母体只在键属于 `EVAL_SCOPED_METRICS` 时才算，
    与修前一样不做无谓的整份扫描。
    """
    val = _lookup_metric(sc, key)
    if val is None:
        return None
    mother = run_eval_mother(sc)[0] if key in EVAL_SCOPED_METRICS else None
    if metric_gate_reason(key, val, mother) is not None:
        return None
    return val


def _lookup_metric(sc: dict[str, Any], key: str) -> float | None:
    """纯取值，不判母体（`_extract_metric` 的下半截，拆出来是为了让母体闸门只有一处）。"""
    # 优先从 headline 取
    hl = sc.get("headline") or {}
    if isinstance(hl, dict) and key in hl and hl[key] is not None:
        try:
            return float(hl[key])
        except Exception:
            pass

    # 其余指标块（含未来新增的块，不依赖手写清单）
    for grp in _group_names(sc):
        b = sc.get(grp)
        if isinstance(b, dict) and key in b and b[key] is not None:
            try:
                return float(b[key])
            except Exception:
                pass
    return None


def _config_identity(meta: dict[str, Any]) -> tuple[str | None, str | None]:
    """提取可比对的配置身份 ``(research_spec_hash, research_mode)``。

    ``time_meta.config_hash`` 在仓库里存在**两套互不相容的格式**：
      · ``bench.py`` 启动的 run → 取 ``bench_meta.json`` 的 12 位配置短哈希
        （``compute_config_hash`` 对 HASH_FIELDS 求 sha256 前 12 位）；
      · 监控 / API 启动的 run → 无 ``bench_meta.json``，合成
        ``spec:<spec_hash>|mode:<mode>``。
    直接字符串比较会产生两类错误结论：
      1. **假不匹配**——老格式基线对全部新格式 run 恒不等。历史台账 8/8 记录
         因此全是 ``INVALID_CONFIG_MISMATCH``，评测自 2026-09-27 起实际停摆；
      2. **假匹配**——12 位短哈希**不含 research_spec 内容**，只含
         ``research_spec_file`` 路径，spec 正文变更后短哈希不变，于是把不同
         口径的两次 run 判成"配置一致"，给出误导性的变好/变坏结论。

    两者都存在 ``research_spec_hash`` 与 ``research_mode``，语义统一，故以此判定。
    老格式缺这两个字段时从 ``config_hash`` 里解析补齐。
    """
    spec = _identity_value(meta.get("research_spec_hash"))
    mode = _identity_value(meta.get("research_mode"))
    ch = str(meta.get("config_hash") or "")
    if ch.startswith("spec:"):
        body_spec, _, body_mode = ch[5:].partition("|mode:")
        if not spec:
            spec = _identity_value(body_spec)
        if not mode:
            mode = _identity_value(body_mode)
    return (spec, mode)


# 身份轴上的**占位哨兵**：`extended_metrics._time_meta_from_run` 在缺字段时会合成
# `spec:<hash>|mode:<mode>` 形式的 config_hash，缺项写成 `-` / `unknown`。
# 这些字面量是「这一轴不知道」，不是「这一轴等于 '-'」（纪律 240：未知 ≠ 取值）。
# 实测 261 份 scorecard 里 6 份是 `spec:-|mode:<真模式>`、0 份 `mode:unknown`；
# 不识别哨兵时 `mode:unknown` 会被当成一个可比值，把「不知道」渲染成「不同」。
_IDENTITY_SENTINELS = frozenset({"-", "--", "unknown", "n/a", "na", "none", "null"})


def _identity_value(raw: Any) -> str | None:
    """把一个身份轴的字面量归一成「有值」或 `None`（哨兵/空串/非字符串 ⇒ `None`）。"""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in _IDENTITY_SENTINELS:
        return None
    return text


_CONFIG_AXIS_SPEC = "research_spec_hash"
_CONFIG_AXIS_MODE = "research_mode"
# 第三根轴是**代码身份**（缺陷 OV / §70.286），但它不在这张清单里：它进来是为了**归因**，
# 不是否决。台账 8 条记录横跨 8 个 commit，配置判据却只比 spec/mode ⇒ 代码变了照样印
# 「配置一致」，读者把 Δ 读成「旋钮的效应」。代码每天在动，把它做成 INVALID 会让评测表整年
# 清空（另一头「有用状态不可达」），故它只落 `_config_compare()["code"]` 一块，**不进**
# `matched`/`known`/`mismatched_axes`/`unknown_axes`（那三张清单的主语是配置两轴）。


def _config_compare(curr_meta: dict[str, Any], base_meta: dict[str, Any]) -> dict[str, Any]:
    """判定两份 scorecard 是否同一口径 —— 「能不能同表比」的**唯一**实现。

    背景（缺陷 ME / §70.215）：`config_matched`（判定总评）与 `format_one_page_report`
    的报告头图标各写了一份，判据还不一样：总评走 `(research_spec_hash, research_mode)`
    身份比对，报告头走**裸 `config_hash` 字符串**相等。同一个问题两个答案：
      · 基线是老格式 `spec:<hash>|mode:<mode>`、新 run 写 12 位短哈希 ⇒ 总评可能 IMPROVED，
        报告头却印 `[不一致] (不可直接比)`（当前基线恰好是老格式 ⇒ 每次新 bench run 必踩）；
      · 短哈希相同而 spec 正文变过 ⇒ 总评 INVALID，报告头印 `[一致]`（往危险方向错）。

    另一处（同族）：**逐轴比较，`None` 只表示「这一轴未知」，不是「不同」**。旧实现用
    元组相等比较两个 `(spec, mode)`，任一侧缺 `research_mode` 就恒判不等 —— 实测 bench
    台账 8 条记录里 7 条没有 `research_mode`，身份比较全部落在「不等」，只因为 spec 也确实
    变了才没读出假不匹配。

    返回 ``matched`` / ``known`` / ``decided_by`` / ``mismatched_axes`` / ``unknown_axes`` /
    ``comparable_axes`` / ``curr`` / ``base`` / ``reason``：
      · ``matched``：所有**可比**的轴都相等（且至少有一个轴可比），或落到哈希回落通路且相等；
      · ``known``：判据是「有证据」的（有轴可比，或两侧都有 `config_hash`）；
      · ``known=False and matched=False`` = 两侧都没有任何口径身份，既不能判同表也不能判
        不同表（历史行为：不因此给 INVALID，只在报告里显式标未知）。

    第三根轴 ``code_commit``（缺陷 OV / §70.286）**只标注、不否决**：返回里多一个
    ``code`` 块（``changed`` 三态 + 两侧读数 + 说明），`matched` / `known` / `reason`
    在这条路上逐位不变 —— 理由见 `_CONFIG_AXIS_CODE` 处注释。
    """
    curr_spec, curr_mode = _config_identity(curr_meta)
    base_spec, base_mode = _config_identity(base_meta)
    curr_hash = str(curr_meta.get("config_hash") or "") or None
    base_hash = str(base_meta.get("config_hash") or "") or None
    code_info = code_break(curr_meta, base_meta)

    mismatched: list[str] = []
    compared: list[str] = []
    unknown: list[str] = []
    for axis, cv, bv in (
        (_CONFIG_AXIS_SPEC, curr_spec, base_spec),
        (_CONFIG_AXIS_MODE, curr_mode, base_mode),
    ):
        if cv and bv:
            compared.append(axis)
            if cv != bv:
                mismatched.append(axis)
        else:
            unknown.append(axis)

    out: dict[str, Any] = {
        "curr": {"spec": curr_spec, "mode": curr_mode, "config_hash": curr_hash},
        "base": {"spec": base_spec, "mode": base_mode, "config_hash": base_hash},
        "mismatched_axes": mismatched,
        "unknown_axes": unknown,
        "comparable_axes": compared,
        # 代码轴**单独成块**，不进上面三个清单：`matched`/`known`/`reason` 的口径是
        # 「配置这两轴有没有证据、等不等」，代码轴是另一件事（见 `_CONFIG_AXIS_CODE`）。
        # 混进 `unknown_axes` 的后果是实测过的：存量 273/284 个 run 没有代码身份 ⇒
        # `known` 全翻 False、`reason` 全变 `identity_match_partial`，历史判读换了个说法
        # 而配置轴一个字没变 —— 那是把新轴当成旧轴的第二份实现。
        "code": code_info,
    }
    if mismatched:
        out.update(matched=False, known=True, decided_by="identity", reason="identity_mismatch")
        return out
    if compared:
        out.update(
            matched=True,
            known=not unknown,
            decided_by="identity",
            reason="identity_match" if not unknown else "identity_match_partial",
        )
        return out
    # 两侧都没有任何口径身份轴（旧记录）：回落裸字符串比较，保持历史行为。
    both_hash = bool(curr_hash and base_hash)
    out.update(
        matched=bool(both_hash and curr_hash == base_hash),
        known=both_hash,
        decided_by="config_hash",
        reason=("hash_match" if both_hash and curr_hash == base_hash else "hash_mismatch") if both_hash else "identity_absent",
    )
    return out


def same_config(config_hash: str | None, meta: dict[str, Any]) -> bool:
    """「这条记录是否属于该配置」——把按 `config_hash` 过滤升级成同一判据。

    供 `trend.get_metric_trend(config_hash=...)` 这类**按配置筛选**的读侧使用：直接比
    字符串时，用户拿老格式 `spec:<hash>|mode:<mode>` 过滤会漏掉全部新格式 run（趋势表
    静默变空，看起来像「这段时间没有 run」）。空 `config_hash` = 不过滤。
    """
    if not config_hash:
        return True
    return bool(_config_compare({"config_hash": str(config_hash)}, meta or {})["matched"])


def config_group_key(meta: dict[str, Any]) -> str:
    """配置分组键（趋势表「同配置段内 Δ 上一 run」用）。

    `research_mode` 本身就在 `research_spec` 里、也被 `research_spec_hash` 覆盖，所以
    有 spec hash 时按它分组即可；缺 spec 才退到 mode / 裸 hash。按裸 `config_hash` 分组
    会让两套格式的同类 run 落在不同组里 ⇒ 每组第一条永远没有 Δ（看起来像「新增了基线」）。
    """
    meta = meta or {}
    spec, mode = _config_identity(meta)
    if spec:
        return f"spec:{spec}"
    if mode:
        return f"mode:{mode}"
    return str(meta.get("config_hash") or "unknown")


def classify_delta(
    spec: dict[str, Any],
    base_v: float | None,
    curr_v: float | None,
    *,
    rel_tol: float = _DEFAULT_REL_TOL,
    abs_tol_pp: float = _DEFAULT_ABS_TOL_PP,
) -> dict[str, Any]:
    """「这条读数算不算变了、变好还是变坏」的**唯一实现**（缺陷 MT / §70.230，纪律 239）。

    调用者：`compare_scorecards`（对比表）与 `trend.get_metric_trend`（趋势表的 Δ 列）。
    同一个问题在两处各写一份判据，就会给出相反答案——修前趋势表用**绝对** `1e-4`、
    对比表用**对称相对** 10%，实测 `effective_novelty_rate` 的 174 个相邻Δ里
    **92 个（53%）被对比表判「无变化」而趋势表印了箭头**。

    第二件事：修前趋势表先 `delta = round(curr - prev, 4)` 再判 `abs(delta) < 1e-4`
    ⇒ 四舍五入到 4 位之后 `|Δ|` 只能是 `0` 或 `≥1e-4`，**那个容差带结构上一次没生效过**
    （纪律 262 同族：有个带子但它不可能拦住任何东西）。这里**先用原始差值判带、再四舍五入
    显示**，两条路不再互相污染。

    返回 `{"verdict", "delta", "rel_delta", "in_band"}`：任一侧无读数 ⇒ `verdict="-"`、
    `in_band=None`（判不了 ≠ 无变化，纪律 240）。
    """
    out: dict[str, Any] = {"verdict": "-", "delta": None, "rel_delta": None, "in_band": None}
    if base_v is None or curr_v is None:
        return out

    delta_raw = curr_v - base_v
    # 对称分母（缺陷 MN / §70.224）：compare(A,B) 与 compare(B,A) 必须互为镜像。
    band_denom = max(abs(base_v), abs(curr_v))
    rel_raw = delta_raw / band_denom if band_denom > _REL_BAND_EPS else 0.0
    out["delta"] = round(delta_raw, 4)
    out["rel_delta"] = round(rel_raw, 4)

    # 容差带**按原始差值判**（不许拿四舍五入后的值判，见上）。
    is_pp = bool(spec.get("is_pp", False))
    in_band = abs(delta_raw) <= abs_tol_pp if is_pp else abs(rel_raw) <= rel_tol
    out["in_band"] = in_band
    if in_band:
        out["verdict"] = "[=]"
        return out

    higher_good = bool(spec.get("higher_is_better", True))
    is_good = (delta_raw > 0) if higher_good else (delta_raw < 0)
    out["verdict"] = "[+]" if is_good else "[-]"
    return out


def compare_scorecards(
    curr_sc: dict[str, Any],
    base_sc: dict[str, Any],
    rel_tol: float = _DEFAULT_REL_TOL,
    abs_tol_pp: float = _DEFAULT_ABS_TOL_PP,
) -> dict[str, Any]:
    """对比两份 scorecard，产出指标对比明细与总评。

    容差带（缺陷 MN / §70.224）：`is_pp` 的指标按**绝对**百分点带 `abs_tol_pp` 判，
    其余按**对称相对**带 `|Δ| / max(|base|,|curr|) <= rel_tol` 判。分母必须是对称的
    `max(|base|,|curr|)`，否则 `compare(A,B)` 与 `compare(B,A)` 的判定不互为镜像
    （见 §70.224 的存量读数：21.4% 的可比格不满足反对称），「从 0 涨上来」更会被
    直接读成「无变化」。`item["rel_delta"]` 跟这个分母走，值域落在 `[-1, 1]`。

    判定本身在 `classify_delta` 里，**本函数不再自带一份**（缺陷 MT / §70.230）——
    趋势表的 Δ 列调的是同一个函数，否则一张表说「变了」另一张表说「没变」。
    """
    # 检查配置一致性：唯一判据见 _config_compare（报告头也走它，不许另写一份）。
    curr_meta = curr_sc.get("time_meta") or {}
    base_meta = base_sc.get("time_meta") or {}
    config_cmp = _config_compare(curr_meta, base_meta)
    config_matched = bool(config_cmp["matched"])

    det_items = []
    ref_items = []

    improved_count = 0
    regressed_count = 0

    for key, spec in METRIC_SPECS.items():
        base_v = _extract_metric(base_sc, key)
        curr_v = _extract_metric(curr_sc, key)

        if base_v is None and curr_v is None:
            continue

        item = {
            "key": key,
            "label": spec["label"],
            "category": spec["category"],
            "is_det": spec["det"],
            "base_val": base_v,
            "curr_val": curr_v,
            "delta": None,
            "rel_delta": None,
            # 只有一侧有读数 ⇒ 判不了，印 `-`（不是 `[=]`）。缺陷 MS / §70.229：
            # 母体闸门让「一次评估都没发生」的对侧从 `0.0` 变成 `None`，若沿用旧默认
            # `[=]`，一张对比表里会印出成片的「无变化」——把「没测过」读成「一样好」，
            # 与纪律 240（不知道 ≠ 空 ≠ 不同）正面冲突。
            "verdict": "-",
        }

        if base_v is not None and curr_v is not None:
            # 判定全部委托 `classify_delta`（缺陷 MT / §70.230）：趋势表的 Δ 列走同一个函数，
            # 两张表不可能再对同一对读数给出相反答案。相对容差必须几何对称
            # （缺陷 MN / §70.224）：分母取 `max(|base|,|curr|)`，于是 compare(A,B) 与
            # compare(B,A) 的判定互为镜像。旧实现用 `delta/|base|`，并在 `|base| <= 1e-6`
            # 时把比率**强制成 0.0** ⇒ ①任何「从 0 涨上来」的变化都被读成「无变化」
            # （实测存量 64,729/547,341 格 = 11.8%）；②交换基线后同一对 run 判定会翻面
            # （实测 117,330/547,341 格 = 21.4% 不满足反对称）。
            cls = classify_delta(spec, base_v, curr_v, rel_tol=rel_tol, abs_tol_pp=abs_tol_pp)
            item["delta"] = cls["delta"]
            item["rel_delta"] = cls["rel_delta"]
            item["verdict"] = cls["verdict"]

            if cls["in_band"] is False and spec["det"]:
                if cls["verdict"] == "[+]":
                    improved_count += 1
                else:
                    regressed_count += 1

        if spec["det"]:
            det_items.append(item)
        else:
            ref_items.append(item)

    # 总评判定
    # 「口径不可比」只看 config_cmp：旧实现额外要求 `curr_cfg_hash or base_cfg_hash`，
    # 于是「身份已知且明确不同、但两侧都没有 config_hash」的对比会一路算成 IMPROVED/REGRESSED
    # （假改善，缺陷 ME）。两侧身份全缺时不判 INVALID，只标 unknown_axes（历史行为）。
    if not config_matched and bool(config_cmp["known"]):
        overall = "INVALID_CONFIG_MISMATCH"
    elif regressed_count > 0 and regressed_count >= improved_count:
        overall = "REGRESSED"
    elif improved_count > 0 and regressed_count == 0:
        overall = "IMPROVED"
    elif improved_count > 0 and improved_count > regressed_count:
        overall = "MOSTLY_IMPROVED"
    else:
        overall = "NO_CLEAR_CHANGE"

    return {
        "overall": overall,
        "config_matched": config_matched,
        "config_identity": config_cmp,
        # 代码轴（缺陷 OV / §70.286）：`config_identity["code"]` 是同一份判据的明细，
        # 这里再摆一份**扁平**的，好让调用方不必知道它的嵌套形状。
        "code_changed": config_cmp["code"]["changed"],
        "code_note": format_code_note(config_cmp["code"]),
        "improved_count": improved_count,
        "regressed_count": regressed_count,
        "deterministic_metrics": det_items,
        "reference_metrics": ref_items,
    }


def format_one_page_report(
    curr_sc: dict[str, Any],
    base_sc: dict[str, Any] | None,
    diff_res: dict[str, Any] | None = None,
) -> str:
    """生成标准化的一页终端评测报告文本。"""
    c_meta = curr_sc.get("time_meta") or {}
    run_id = curr_sc.get("run_id", "?")
    c_ts = (c_meta.get("created_at") or "")[:16].replace("T", " ")
    # 代码身份走唯一实现（缺陷 OV / §70.286）：修前只认 `bench_commit`，而监控/API
    # 启动的 run（真实语料 273/284）根本没有这个键 ⇒ 报告头恒印 `Commit: unknown`，
    # 读者无从知道这次读数是哪份代码算的。
    c_code = code_identity_from_meta(c_meta)
    commit = (c_code["code_commit"] or "unknown")[:8]
    if c_code["code_dirty"] is True:
        commit += "(工作区脏，代码不可复现)"
    note = c_meta.get("bench_note") or "无说明"
    cfg_hash = c_meta.get("config_hash") or "unknown"

    lines = []
    lines.append("=" * 72)
    lines.append(f"【AlphaAgent 挖掘评测报告】 Run ID: {run_id}")
    lines.append(f"时间: {c_ts} | Commit: {commit} | Note: {note}")
    if base_sc:
        b_meta = base_sc.get("time_meta") or {}
        b_id = base_sc.get("run_id", "?")
        b_cfg = b_meta.get("config_hash") or "unknown"
        # 图标必须与总评同源（缺陷 ME）：优先用 diff_res 里已经算好的那一份，
        # 没有就现场调同一个判定器，绝不在这里另写一份裸哈希比较。
        cfg_cmp = None
        if isinstance(diff_res, dict) and isinstance(diff_res.get("config_identity"), dict):
            cfg_cmp = diff_res["config_identity"]
        if cfg_cmp is None:
            cfg_cmp = _config_compare(c_meta, b_meta)
        if cfg_cmp.get("matched"):
            icon = "[一致]" if cfg_cmp.get("known") else "[一致]（部分轴未知）"
        elif cfg_cmp.get("known"):
            icon = "[不一致] (不可直接比)"
        else:
            icon = "[未知] (两侧都缺口径身份，仅按指标读数对比)"
        lines.append(f"对比基线: {b_id} | 基线配置: {b_cfg} (当前配置: {cfg_hash}) {icon}")
        lines.append(
            "配置判据: {} | 可比轴={} 不一致轴={} 未知轴={}".format(
                cfg_cmp.get("reason"),
                ",".join(cfg_cmp.get("comparable_axes") or []) or "-",
                ",".join(cfg_cmp.get("mismatched_axes") or []) or "-",
                ",".join(cfg_cmp.get("unknown_axes") or []) or "-",
            )
        )
        # 代码轴单独一行（缺陷 OV / §70.286）：修前这一整轴不存在于任何判据里，
        # 台账 8 条记录横跨 8 个 commit 却判「配置一致」。
        code_info = cfg_cmp.get("code") or code_break(c_meta, b_meta)
        lines.append(f"代码判据: {format_code_note(code_info)}")
    lines.append("=" * 72)

    if not base_sc or not diff_res:
        # 缺陷 MV / §70.232：这个分支是 `bench score`（不带基线）的唯一出口，修前
        # `if val is not None` 直接把没测到的指标**整行删掉**——27 栏的报告在中位上只印
        # 23 栏，空母体（`n_eval == 0`）那 85 份只印 **10** 栏，而读者看到的是一个
        # 「只有这么多栏」的完整报告，无从知道另外 17 栏是「没测到」。
        # 同一个函数的对比分支早就在印 `N/A`（`item['base_val'] is None` 那两行），
        # 于是同一件事在同一个函数里有两套渲染（纪律 239 的同族问题）。
        mother_n, mother_src = run_eval_mother(curr_sc)
        lines.append("\n[提示] 暂无对比基线，显示当前单 run 指标（`N/A` = 没测到，不是 0）：")
        unmeasured: list[str] = []
        for key, spec in METRIC_SPECS.items():
            head = f"  - [{spec['category']}] {spec['label']:<16}:"
            val = _extract_metric(curr_sc, key)
            if val is not None:
                lines.append(f"{head} {val:.4g}")
                continue
            # 缺值必须可见（纪律 218），并且要分得清「母体为空」与「这条记录没这个键」
            # （纪律 251：率的读数必须连母体一起给）。
            if key in EVAL_SCOPED_METRICS and mother_n == 0:
                lines.append(f"{head} N/A（母体为空，来源 {mother_src}）")
            elif metric_gate_reason_for(curr_sc, key) == GATE_OUT_OF_DOMAIN:
                # 缺陷 MZ / §70.236：越界与「没测到」是两个病因，字形必须分开——
                # 修前这一格印的是实测值（`-14.44`），读者会当成真实读数。
                lines.append(f"{head} N/A（读数越界，值域 [0,1] 被破）")
            else:
                lines.append(f"{head} N/A（未测）")
            unmeasured.append(key)
        if unmeasured:
            lines.append(
                f"  注: {len(unmeasured)}/{len(METRIC_SPECS)} 栏没测到（逐栏标在上面的 N/A）；"
                "缺值不是零，不进任何均值与计数。"
            )
        lines.append("=" * 72)
        return "\n".join(lines)

    lines.append("\n-- 可判定栏 (低噪声 / 结构性指标) --------------------------")
    fmt = "  {:<6} {:<16} {:>10}  ->  {:>10}   {:>10}   {}"
    lines.append(f"  {'分类':<6} {'指标名称':<16} {'基线值':>10}     {'本次值':>10}   {'变化幅度':>10}   判定")
    lines.append("  " + "-" * 66)

    for item in diff_res["deterministic_metrics"]:
        bv = f"{item['base_val']:.4g}" if item['base_val'] is not None else "N/A"
        cv = f"{item['curr_val']:.4g}" if item['curr_val'] is not None else "N/A"
        d_str = f"{item['delta']:+.4g}" if item['delta'] is not None else "-"
        lines.append(fmt.format(item['category'], item['label'], bv, cv, d_str, item['verdict']))

    lines.append("\n-- 参考栏 (高波动 / 仅供参考不下结论) ----------------------")
    ref_fmt = "  {:<6} {:<16} {:>10}  ->  {:>10}   {:>10}"
    for item in diff_res["reference_metrics"]:
        bv = f"{item['base_val']:.4g}" if item['base_val'] is not None else "N/A"
        cv = f"{item['curr_val']:.4g}" if item['curr_val'] is not None else "N/A"
        d_str = f"{item['delta']:+.4g}" if item['delta'] is not None else "-"
        lines.append(ref_fmt.format(item['category'], item['label'], bv, cv, d_str))

    lines.append("=" * 72)
    overall = diff_res["overall"]
    imp = diff_res["improved_count"]
    reg = diff_res["regressed_count"]
    lines.append(f"总评: {overall} (可判定栏 {imp} 项改善 / {reg} 项回归)")
    # Δ 的归因脚注（缺陷 OV / §70.286）：代码变过就把话说明白——这张表的 Δ 不是
    # 「改了一个旋钮」的干净对照，别把它读成配置效应。
    if diff_res.get("code_changed") is True:
        lines.append(f"注意: {diff_res.get('code_note') or '代码已变'}")
    lines.append("注: 单 run 方向性参考，不构成显著性结论。")
    lines.append("=" * 72)

    return "\n".join(lines)
