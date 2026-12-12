"""AlphaAgent 挖掘评测 v4 高级指标计算模块。

从 run 目录（run_*.jsonl, steps.log, run_meta.json, run_manifest.json 等）离线解析，
产出 A-F 六组指标与时间元数据，支持历史 run 回填与趋势追踪。
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from alphaagent.core.code_identity import code_identity_from_meta
from alphaagent.core.stats import percentile
from alphaagent.dsl.core.ast import structure_fingerprint
from alphaagent.factor.facets import FACET_DEFS
from alphaagent.factor.mining.eval_evidence import eval_metric_num, eval_metric_view
from alphaagent.factor.mining.infra.audit import canonical_hash
from alphaagent.factor.mining.memory.constants import TRAIN_PASS_VERDICTS
from alphaagent.factor.mining.memory.expressions import classify_family_ex, expression_ops
from alphaagent.factor.mining.toolresults import resolve_tool_result_rows
from alphaagent.factor.mining.run_metrics import stored_record_counts

# 8 个标准数据面
STANDARD_FACETS = [name for name, _ in FACET_DEFS]


def _shannon_entropy(counts: dict[str, int], total_categories: int | None = None) -> float:
    """计算归一化香农熵（0.0 ~ 1.0）。"""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    probs = [c / total for c in counts.values() if c > 0]
    if len(probs) <= 1:
        return 0.0
    h = -sum(p * math.log2(p) for p in probs)
    max_k = total_categories if total_categories and total_categories > 1 else len(probs)
    denom = math.log2(max_k)
    return round(h / denom, 4) if denom > 0 else 0.0


TEMPORAL_STABILITY_KEY = "share_months_ic_positive"
"""时间稳定性唯一真源键（缺陷 MA / §70.212）。

`metrics/ic.py::monthly_ic_robustness` 的返回形状是
`{n_months, mean_monthly_ic, share_months_ic_positive, note}`——**没有** `monthly_ics`。
同键的其它消费者（`factor_reviewer.py:111`、`infra/console.py` 的「月IC+」、
`prompt/modules/tool_contracts.py` 的工具契约）都读这个键，只有 bench 侧读了一个
不存在的键 ⇒ `quality.temporal_stability` 恒为 `None`。
"""


def _temporal_stability_sample(mcr: Any) -> tuple[float | None, str]:
    """从一次评估的 `monthly_corr_robustness` 取「月度符号稳定性」样本。

    返回 `(值, 来源标签)`，来源标签进 `n_samples_by_source` 式的分布（纪律 221：
    「样本没有」「键没人写」「形状不对」必须分得开，不能都压成同一个 0）：

      · `share_months_ic_positive` —— 现行生产形状（月均 IC>0 的月份占比）；
      · `monthly_ics` —— 旧轨迹兼容（dict 月→IC，现场算正号占比）；
      · `no_share_key` —— 有 `n_months` 之类的诊断件但没有可用占比；
      · `absent` —— 这次评估根本没带月度稳健性。
    """
    if not isinstance(mcr, dict) or not mcr:
        return None, "absent"
    share = mcr.get(TEMPORAL_STABILITY_KEY)
    if isinstance(share, (int, float)) and not isinstance(share, bool):
        val = float(share)
        if math.isfinite(val):
            return val, TEMPORAL_STABILITY_KEY
        return None, "no_share_key"
    legacy = mcr.get("monthly_ics")
    if isinstance(legacy, dict) and legacy:
        vals = [float(v) for v in legacy.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
        if vals:
            return sum(1 for v in vals if v > 0) / len(vals), "monthly_ics"
    return None, "no_share_key"


def _resolve_funnel_pct(
    fn: dict[str, Any],
    pct_key: str,
    num_keys: tuple[str, ...],
    den_keys: tuple[str, ...],
    numerator_self: int,
    denominator_self: float | int,
) -> tuple[float | None, str]:
    """把一处「率」解析成**值 + 来源**（缺陷 LM / 纪律 221）。

    headline 的两处率长期印 `0.0`，成因不是「样本没有」而是**读的键名没人写**：
    读侧取 `base_metrics["funnel"]["stage_one_yield_pct"]`，而生产端
    `run_metrics._parse_steps` 只写 8 个**阶段计数**键 ⇒ 键名对不上，`or 0.0` 兜底
    就成了一个结构性的零（backfill_report 里 103/103 run `CONSTANT_ZERO`）。

    四档按可信度排序，命中即返回来源标签，调用方随读数一起输出：
      ``base_pct``     —— `funnel` 里已算好的百分数（`run_metrics` 口径，首选）
      ``base_counts``  —— 只有阶段计数（旧形状），现场用**同一阶段自己的**分子/分母折算
      ``self_counted`` —— 本模块自己解析 JSONL 得到的计数（与 base 不共享来源）
      ``absent``       —— 三档都没有样本 ⇒ 返回 `None`，**不是 0.0**（纪律 218）

    缺陷 LX（§70.209，母体错位）：`base_counts` 这一档此前把「海选过线率」的分子取成
    `stage_two_pass`、分母取成「评过的表达式数」——两个都不是海选阶段的量。实测 245 个
    run 里 `stage_one` 真实通过 66 / 失败 426（13.41%），而 `stage_two_pass` 合计 1、
    评过表达式数上万 ⇒ 旧折算法把 13.41% 印成 0.00%。所以 `num_keys` / `den_keys`
    一律取**该阶段自己**的计数对，分母不再由调用方猜（纪律 222：母体要能被读到）。
    """
    raw = fn.get(pct_key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return round(float(raw), 2), "base_pct"
    _num = fn.get(num_keys[0]) if num_keys else None
    _den = sum(
        float(fn.get(k) or 0) for k in den_keys if isinstance(fn.get(k), (int, float))
    ) if den_keys else None
    if (
        isinstance(_num, (int, float))
        and not isinstance(_num, bool)
        and isinstance(_den, (int, float))
        and _den > 0
    ):
        return round(float(_num) / float(_den) * 100.0, 2), "base_counts"
    if isinstance(denominator_self, (int, float)) and denominator_self > 0:
        return round(float(numerator_self) / float(denominator_self) * 100.0, 2), "self_counted"
    return None, "absent"


def _parse_ts(val: Any) -> datetime | None:
    if not val:
        return None
    try:
        s = str(val).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _clean_expr_str(args_raw: Any) -> str:
    """从 arguments_raw 解析表达式文本。"""
    if isinstance(args_raw, dict):
        return str(args_raw.get("multi_line_expr") or "").strip()
    if isinstance(args_raw, str):
        s = args_raw.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                return str(obj.get("multi_line_expr") or "").strip()
            except Exception:
                pass
        return s
    return ""


def _extract_time_meta(run_dir: Path, events: list[dict]) -> dict[str, Any]:
    """提取 run 开始时间、结束时间与时长。三级回落确保历史 run 必有值。"""
    meta_path = run_dir / "run_meta.json"
    created_at_s = None
    title = None
    if meta_path.is_file():
        try:
            m_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            created_at_s = m_obj.get("created_at")
            title = m_obj.get("title")
        except Exception:
            pass

    # 轨迹中首末时间戳
    ts_list = [_parse_ts(e.get("ts")) for e in events if e.get("ts")]
    good_ts = [t for t in ts_list if t]

    if not created_at_s and good_ts:
        created_at_s = good_ts[0].isoformat()

    if not created_at_s:
        try:
            mtime = datetime.fromtimestamp(run_dir.stat().st_mtime)
            created_at_s = mtime.isoformat()
        except Exception:
            created_at_s = datetime.utcnow().isoformat()

    ended_at_s = good_ts[-1].isoformat() if good_ts else created_at_s
    # 缺陷 NF（§70.242）：`time_meta.wall_minutes` 是 ledger / trend 的唯一上游。
    # 修前缺省 0.0 ⇒ 「带时间戳的事件不足 2 条」在 scorecard 里就落成「耗时 0 分钟」，
    # 下游 ledger `or 0.0`、trend `or 0.0` 再接力把这个零固化（纪律 254/264）。
    # 两个事件同 ts（跨度真为 0）仍如实给 0.0。
    wall_min = (
        round((good_ts[-1] - good_ts[0]).total_seconds() / 60.0, 1)
        if len(good_ts) >= 2
        else None
    )

    # 提取模型与配置信息
    model = None
    spec_hash = None
    config_hash = None
    bench_note = None
    bench_commit = None

    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            model = man.get("model")
            spec_hash = man.get("research_spec_hash")
        except Exception:
            pass

    # 运行模式（report / technical / …）：API 启动的 run 没有 bench_meta.json，
    # 若不记录模式，bench 会把 report run 与 technical 基线当作"同配置"直接给结论
    # （实测 2026-10-02：c51f08948c14 得到误导性的 REGRESSED）。
    research_mode = None
    for _name in ("run_meta.json", "research_spec.json"):
        _p = run_dir / _name
        if not _p.is_file():
            continue
        try:
            _o = json.loads(_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        _m = _o.get("research_mode") or (_o.get("params") or {}).get("research_mode")
        if _m:
            research_mode = str(_m)
            break

    bench_meta_path = run_dir / "bench_meta.json"
    if bench_meta_path.is_file():
        try:
            b_obj = json.loads(bench_meta_path.read_text(encoding="utf-8"))
            config_hash = b_obj.get("config_hash")
            bench_note = b_obj.get("note")
            bench_commit = b_obj.get("commit")
            if not model:
                model = b_obj.get("model")
        except Exception:
            pass
    if not config_hash:
        # 无 bench_meta.json（API/监控启动的 run）→ 用 run 自身身份合成：
        # (research_mode, research_spec_hash)。这样 report 与 technical 不会 hash 相等，
        # compare.py 会因 config_matched=False 提示"配置不一致"而不是给出误导性结论。
        if research_mode or spec_hash:
            config_hash = f"spec:{spec_hash or '-'}|mode:{research_mode or 'unknown'}"

    # 代码身份（缺陷 OV / §70.286）：读侧判「代码变过没有」要用的那一格。修前只有
    # `bench_commit`（仅 bench_meta.json 有）⇒ API/监控启动的 run 这一格恒缺，而它
    # **不进任何判据**：台账 8 条记录横跨 8 个 commit 却被判「配置一致」。
    # 取值优先级由唯一实现决定（bench_meta 的 commit/dirty → run_meta 的 code_commit），
    # 未知就如实留空，绝不拿「现在的 git 状态」冒充（那是另一次 run 的身份）。
    code_src: dict[str, Any] = {}
    for _p in (bench_meta_path, run_dir / "run_meta.json"):
        if not _p.is_file():
            continue
        try:
            _o = json.loads(_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(_o, dict):
            code_src.update({k: v for k, v in _o.items() if v is not None})
    code_ident = code_identity_from_meta(code_src)

    return {
        "created_at": created_at_s,
        "ended_at": ended_at_s,
        "wall_minutes": wall_min,
        "title": title,
        "model": model,
        "research_spec_hash": spec_hash,
        "research_mode": research_mode,
        "config_hash": config_hash,
        "bench_note": bench_note,
        "bench_commit": bench_commit,
        "code_commit": code_ident["code_commit"],
        "code_dirty": code_ident["code_dirty"],
        "code_branch": code_ident["code_branch"],
        "code_source": code_ident["code_source"],
    }


def compute_extended_metrics(
    run_id: str,
    run_dir: Path | str,
    base_metrics: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """解析 run 目录，产出 A-F 六组指标字典与 time_meta。"""
    run_path = Path(run_dir)

    # 1. 确保轨迹事件加载
    if events is None:
        from alphaagent.factor.mining.run_metrics import _iter_run_events
        ev = _iter_run_events(run_path)
    else:
        ev = events

    # 2. 确保基础指标
    if base_metrics is None:
        from alphaagent.factor.mining.run_metrics import compute_run_metrics
        bm = compute_run_metrics(run_id, run_path)
    else:
        bm = base_metrics

    # 3. 提取时间与上下文
    time_meta = _extract_time_meta(run_path, ev)

    # 4. 单次遍历收集关键实体
    # 缓存表达式特征，避免对重复表达式重复解析 AST
    expr_cache: dict[str, tuple[str, set[str], list[str], str]] = {}

    def _get_expr_info(expr_str: str, factor_name: str = "") -> tuple[str, set[str], list[str], str]:
        if expr_str in expr_cache:
            return expr_cache[expr_str]
        try:
            fam, facs = classify_family_ex(factor_name, expr_str)
        except Exception:
            fam, facs = "unknown", set()
        try:
            ops = expression_ops(expr_str)
        except Exception:
            ops = []
        try:
            fp = structure_fingerprint(expr_str)
        except Exception:
            fp = canonical_hash(expr_str)
        res = (fam, set(facs), ops, fp)
        expr_cache[expr_str] = res
        return res

    # 遍历事件并记录
    current_turn = 0
    eval_attempts: list[dict[str, Any]] = []
    submits: list[dict[str, Any]] = []
    tokens_by_turn: dict[int, int] = defaultdict(int)

    # 统计容器
    facet_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()
    interaction_counts: Counter[str] = Counter()
    no_interaction_count = 0

    first_touch_facet: dict[str, int] = {}
    first_touch_family: dict[str, int] = {}

    expr_eval_count: Counter[str] = Counter()
    unique_fingerprints: set[str] = set()

    # 过程控制
    # 缺陷 MJ / §70.220 第二现场：两个「率」的分子与分母曾**不是同一母体**——
    # 分母数「被判违例的评估次数」，分子数「凡撞上违例指纹的评估次数」（后者的
    # verdict 可以是任意值甚至没有），于是比率会破界：存量实测
    # `post_contradiction_violation_rate = 1.3252`（>1）、`advisory_follow_rate = -14.4444`（<0）；
    # 活算 60 个 run 里也有 1.7 / -1.25 / -0.25。率一旦不可能落在 [0,1]，读数就是错的。
    # 修法（纪律「分子与分母必须来自同一条序列」）：**两个计数都降到「表达式」这一层**，
    # 分子是分母的子集，值域由构造保证。
    contradicted_fingerprints: set[str] = set()
    repeated_contradicted_fingerprints: set[str] = set()

    dead_end_fingerprints: set[str] = set()
    repeated_after_dead_end_fingerprints: set[str] = set()

    ablation_required_count = 0
    ablation_covered_count = 0
    ablation_hinted_count = 0

    attempt_gaps: list[float] = []
    eval_wall_times: list[float] = []
    timing_ms_totals: dict[str, list[float]] = defaultdict(list)

    diagnostic_verdicts: Counter[str] = Counter()
    bottlenecks: Counter[str] = Counter()
    screen_stages: Counter[str] = Counter()

    # 产出质量统计
    temporal_stability_samples: list[float] = []
    # 时间稳定性的样本母体（缺陷 MA / 纪律 221–222）：三种情况必须分得开——
    # 样本没有 / 有月度稳健性但没有可用占比键 / 从旧形状 `monthly_ics` 现算。
    temporal_stability_sources: Counter[str] = Counter()
    novelty_max_corrs: list[float] = []
    # 每个样本取自哪个工具结果（缺陷 LL / 纪律 207）：读侧必须能回答「谁写这个键」，
    # 否则「n_samples=0」看不出是「库太干净」还是「消费的键没人生产」。
    novelty_corr_sources: Counter[str] = Counter()
    # 过线判定取自哪一档（缺陷 LM2 / 纪律 221）：顶层 `passed` / screen_rules / verdict /
    # 一个信号都没有。逐档计数，好让「0 条过线」能分清是「确实没过」还是「键没人写」。
    passing_source: Counter[str] = Counter()
    # tool_results 行来源（缺陷 LY / 纪律 227）：写侧把超过 12KB 的整条 results 外置成
    # `result_ref` 的 .gz 工件，修前全仓没有消费者 ⇒ 那些行在这里是 `result=None`，
    # 被 `res = {}` 静默吃掉（提交 payload 32.1%、评估 payload 0.6%）。逐档计数，好让
    # 「提交数偏少」能分清是「真没提交」还是「结果被外置且读不回来」。
    tool_result_sources: Counter[str] = Counter()
    claim_consistency_matches = 0
    claim_consistency_total = 0

    def _collect_novelty_corr(report: Any, source: str) -> None:
        """收一个相似度报告进「库内相关」样本，并按来源计数（缺陷 LL / 纪律 207）。

        `n_samples=0` 有两种完全不同的原因——「库是空的（skipped/empty_factor_libraries）」
        与「消费的键根本没人生产（absent/no_corr_key）」——只报样本数会让二者不可区分。
        """
        if not isinstance(report, dict):
            novelty_corr_sources["absent"] += 1
            return
        raw = report.get("max_abs_corr")
        if raw is None:
            if report.get("skipped"):
                novelty_corr_sources["skipped"] += 1
            elif report.get("error"):
                novelty_corr_sources["error"] += 1
            else:
                novelty_corr_sources["no_corr_key"] += 1
            return
        try:
            value = float(raw)
        except (TypeError, ValueError):
            novelty_corr_sources["unparsable"] += 1
            return
        if not math.isfinite(value):
            novelty_corr_sources["unparsable"] += 1
            return
        novelty_corr_sources[source] += 1
        novelty_max_corrs.append(value)

    for e in ev:
        evt = e.get("event")
        # 跟踪 turn 变化
        if "turn" in e and e.get("turn") is not None:
            try:
                current_turn = int(e["turn"])
            except Exception:
                pass

        if evt == "usage":
            # 记录每轮 token 消耗
            out_tok = int(e.get("output_tokens") or 0)
            in_tok = int(e.get("input_tokens") or 0)
            tokens_by_turn[current_turn] += (out_tok + in_tok)

        elif evt == "tool_results":
            # 外置结果必须先读回来（缺陷 LY）：修前这里直接吃 `e["results"]`，
            # 而外置行只有存根、`result` 为 None ⇒ 被当成「工具什么都没返回」。
            rows, ref_source = resolve_tool_result_rows(e, run_path)
            tool_result_sources[ref_source] += 1
            for r in rows:
                name = r.get("name") or "?"
                res = r.get("result") if isinstance(r.get("result"), dict) else {}
                args_raw = r.get("arguments_raw")
                args_obj = args_raw if isinstance(args_raw, dict) else {}
                if isinstance(args_raw, str):
                    try:
                        args_obj = json.loads(args_raw)
                    except Exception:
                        args_obj = {}

                # 评估工具
                if name in ("evaluate_factor", "eval_on_train_set"):
                    expr_str = _clean_expr_str(args_obj if args_obj else args_raw)
                    factor_name = str(args_obj.get("factor_name") or r.get("factor_name") or "")

                    wall_sec = r.get("elapsed_seconds")
                    if wall_sec is not None:
                        try:
                            eval_wall_times.append(float(wall_sec))
                        except Exception:
                            pass
                    t_ms = res.get("timing_ms")
                    if isinstance(t_ms, dict):
                        for tk in ("dsl_eval_ms", "transforms_ms", "metrics_ms", "total_ms"):
                            if tk in t_ms:
                                try:
                                    timing_ms_totals[tk].append(float(t_ms[tk]))
                                except Exception:
                                    pass

                    # 检查是否成功
                    is_ok = bool(res.get("ok", True))

                    # 提取解析信息
                    fam, facs, ops, fp = _get_expr_info(expr_str, factor_name)
                    expr_eval_count[expr_str] += 1
                    unique_fingerprints.add(fp)

                    # 探索覆盖统计
                    for fac in facs:
                        facet_counts[fac] += 1
                        if fac not in first_touch_facet:
                            first_touch_facet[fac] = current_turn
                    family_counts[fam] += 1
                    if fam not in first_touch_family:
                        first_touch_family[fam] = current_turn
                    for op in ops:
                        op_counts[op] += 1

                    # 交互结构
                    inter = args_obj.get("interaction") if isinstance(args_obj, dict) else None
                    if isinstance(inter, dict) and inter.get("interaction_type"):
                        itype = str(inter.get("interaction_type"))
                        interaction_counts[itype] += 1
                        # 检查声明与实现一致性
                        claim_consistency_total += 1
                        # 匹配规则:
                        # gated_signal -> GATED_SIGNAL / IF_THEN_ELSE
                        # residual_signal -> CS_RESIDUALIZE
                        # divergence_signal -> DIVERGENCE_RANK
                        # conditional_group_rank -> CS_GROUP_RANK
                        # piecewise_state -> PIECEWISE_STATE
                        ops_upper = [o.upper() for o in ops]
                        matched = False
                        if itype == "gated_signal" and ("GATED_SIGNAL" in ops_upper or "IF_THEN_ELSE" in ops_upper):
                            matched = True
                        elif itype == "residual_signal" and "CS_RESIDUALIZE" in ops_upper:
                            matched = True
                        elif itype == "divergence_signal" and "DIVERGENCE_RANK" in ops_upper:
                            matched = True
                        elif itype == "conditional_group_rank" and "CS_GROUP_RANK" in ops_upper:
                            matched = True
                        elif itype == "piecewise_state" and "PIECEWISE_STATE" in ops_upper:
                            matched = True
                        elif itype not in ("gated_signal", "residual_signal", "divergence_signal", "conditional_group_rank", "piecewise_state"):
                            matched = True  # 未定义严格算子映射的视为合法
                        if matched:
                            claim_consistency_matches += 1
                    else:
                        no_interaction_count += 1

                    # 规则判定检查 (screen_rules)
                    s_rules = res.get("screen_rules")
                    # 「过线」必须与引擎同一把尺子（缺陷 LM2 / 纪律 221）：
                    # 修前只读 `screen_rules[*].passed` 与 `verdict`，实测最近 40 run
                    # 5,601 次评估里 `screen_rules` 全通过 **0 条**（它是渲染给 agent 的
                    # 检查表，含 `factor_coverage >= 0.85` 这类展示性门槛），而引擎在结果
                    # **顶层**写 `passed`（63 条为真）⇒ 「过线」恒假，凡以过线为分子的指标
                    # （`late_gain_share` / `long_horizon_decay.*.pass_rate` /
                    # `unsubmitted_passing_rate` / `best_so_far_curve`）全部结构性归零。
                    # 现在按「顶层 passed → verdict → screen_rules（旧轨迹兜底）」的顺序取，
                    # 并把每一档的条数落进 `passing_source`，让「没有过线」与「键没人写」可分。
                    rules_all_passed = False
                    if "passed" in res:
                        rules_all_passed = bool(res.get("passed"))
                        passing_source["eval_passed_key" if rules_all_passed else "eval_passed_false"] += 1
                    elif isinstance(s_rules, list) and s_rules:
                        rules_all_passed = all(bool(rule.get("passed")) for rule in s_rules)
                        passing_source["screen_rules" if rules_all_passed else "screen_rules_failed"] += 1
                    elif res.get("verdict") in (*TRAIN_PASS_VERDICTS, "candidate_approved"):
                        rules_all_passed = True
                        passing_source["verdict"] += 1
                    else:
                        passing_source["no_passing_signal"] += 1
                    if isinstance(s_rules, list) and s_rules:
                        # 计算 near-miss 进度（与过线判定无关，逐条规则照旧）
                        failed_gaps = []
                        for rule in s_rules:
                            if not rule.get("passed"):
                                exp_val = rule.get("expected")
                                act_val = rule.get("actual")
                                if exp_val is not None and act_val is not None:
                                    try:
                                        ev_f = abs(float(exp_val))
                                        av_f = abs(float(act_val))
                                        if ev_f > 1e-6:
                                            failed_gaps.append(abs(av_f - ev_f) / ev_f)
                                    except Exception:
                                        pass
                        if failed_gaps:
                            attempt_gaps.append(min(failed_gaps))

                    # 预测对账与违规检测
                    pc = res.get("prediction_check")
                    p_verdict = pc.get("verdict") if isinstance(pc, dict) else None
                    if fp in contradicted_fingerprints:
                        # 同一表达式在被数据否定之后又被提交 ⇒ 记一次重复（按表达式去重）
                        repeated_contradicted_fingerprints.add(fp)
                    if p_verdict == "contradicted":
                        contradicted_fingerprints.add(fp)

                    # 记忆 advisory 遵循检测
                    ma = res.get("memory_advisory")
                    has_dead_end = False
                    if isinstance(ma, dict):
                        for a in ma.get("advisories") or []:
                            if a.get("kind") == "duplicate_known_dead_end":
                                has_dead_end = True
                                break
                    if fp in dead_end_fingerprints:
                        repeated_after_dead_end_fingerprints.add(fp)
                    if has_dead_end:
                        dead_end_fingerprints.add(fp)

                    # 消融检查覆盖（缺陷 MI / §70.219）
                    # 三档必须分开记（纪律 221/246）：①门控评估**被要求**消融；
                    # ②真的拿到了 `verdict`；③只拿到 `ablation_hint`（契约没给
                    # base_expr，降级分支）。修前只数①②，而①在全语料里从未转成②
                    # ⇒ `ablation_coverage` 活算恒 0.0，存量 scorecard 印的是
                    # `if req else 1.0` 那条兜底的 1.0（「覆盖 100%」）。
                    has_gated_op = any(op.upper() in ("GATED_SIGNAL", "IF_THEN_ELSE", "PIECEWISE_STATE", "CS_GROUP_RANK") for op in ops)
                    if has_gated_op:
                        ablation_required_count += 1
                        if isinstance(res.get("ablation_check"), dict) and res.get("ablation_check", {}).get("verdict"):
                            ablation_covered_count += 1
                        elif res.get("ablation_hint"):
                            ablation_hinted_count += 1

                    # 过程状态
                    s_stage = res.get("screen_stage")
                    if s_stage:
                        screen_stages[str(s_stage)] += 1
                    d_verdict = res.get("diagnostic_verdict")
                    if d_verdict:
                        diagnostic_verdicts[str(d_verdict)] += 1
                    b_neck = res.get("bottleneck")
                    if b_neck:
                        bottlenecks[str(b_neck)] += 1

                    # 时间稳定性 / 月度符号稳定性（缺陷 MA / §70.212）
                    # 修前读 `mcr.get("monthly_ics")`——`monthly_ic_robustness()` 从来不写这个键
                    # （它写 `share_months_ic_positive`），于是 40 run 实测该列恒为 None，
                    # 前端「月度稳定性」卡片与后端 `mean_temporal_stability` 永远显示 `-`。
                    # 现在走 `_temporal_stability_sample`，并按来源逐档计数。
                    ts_val, ts_src = _temporal_stability_sample(res.get("monthly_corr_robustness"))
                    temporal_stability_sources[ts_src] += 1
                    if ts_val is not None:
                        temporal_stability_samples.append(ts_val)

                    # 库内相关（缺陷 LL / §70.207）：真源是**评估阶段**的
                    # `similar_existing.max_abs_corr`（agent/tools 里 `_orthogonality_check`
                    # 抽样面板对「正式库 + 候选库 + 候选注册表」取的最大 |Spearman|），
                    # 只在 `ok and passed` 的评估上产出。修前这里只读 `submit_factor` 的
                    # `production_similarity` / `similarity`，而**submit 结果从不写这两个键**
                    # ⇒ 40 run / 47 次提交实测 0 命中，`max_corr_median` 长期是 `—`。
                    _collect_novelty_corr(res.get("similar_existing"), "eval_similar_existing")

                    # `ic` / `rank_ic` 走唯一读侧（缺陷 MW / §70.233）：修前是
                    # `abs(float(summ.get("ic") or 0.0))`——①不展开 `cross_sectional_core`
                    # ⇒ core 里的 IC 读成「缺失」，②`or 0.0` 再把「缺失」变成 0，
                    # ③这个 0 会进 `mean_abs_ic` 的均值与 `max_abs_ic` 的累积最大值
                    # （真语料 41,256 条评估里 1,139 条缺 `ic`：342 条藏在 core、
                    # 797 条真缺；受影响 run 151/185，平均 |IC| 最大被压 21.6%）。
                    _ic_raw = eval_metric_num(res, "ic")
                    _ric_raw = eval_metric_num(res, "rank_ic")
                    eval_attempts.append({
                        "turn": current_turn,
                        "expr": expr_str,
                        "fingerprint": fp,
                        "family": fam,
                        "facets": list(facs),
                        "ic": None if _ic_raw is None else abs(_ic_raw),
                        "rank_ic": None if _ric_raw is None else abs(_ric_raw),
                        "passed": rules_all_passed,
                        "has_prediction": ("prediction" in args_obj),
                        "prediction_verdict": p_verdict,
                        "is_ok": is_ok,
                    })

                elif name == "submit_factor":
                    expr_str = _clean_expr_str(args_obj if args_obj else args_raw)
                    is_cand = bool(res.get("candidate_stored"))
                    is_prod = bool(res.get("stored"))
                    sub_verdict = res.get("verdict")
                    _dc = res.get("delivery_check") if isinstance(res.get("delivery_check"), dict) else {}
                    _dc_s1 = (_dc.get("stage_one") or {}).get("passed")
                    _dc_s2 = (_dc.get("stage_two") or {}).get("passed")
                    _eb = res.get("engine_backtest") if isinstance(res.get("engine_backtest"), dict) else None
                    # 缺陷 LZ（§70.211）：`delivery_check.engine_gate` 这一档修前**没有生产者**
                    # （602 条回执覆盖 0 条），这里此前只能从 `engine_backtest` 这个自由形状的
                    # 顶层键取 —— 能取到，但与 `delivery_check` 里另外三档不同源、不同形状。
                    # 现在优先读新档（三态 passed/skipped/status），旧的 `engine_backtest`
                    # 保留为旧轨迹兼容；两者都没有就是 None（「这一档没跑」），不是 False。
                    _dc_gate_entry = (_dc.get("engine_gate") or {})
                    if isinstance(_dc_gate_entry, dict) and "passed" in _dc_gate_entry:
                        _dc_gate = _dc_gate_entry.get("passed")
                        _dc_gate_status = _dc_gate_entry.get("status")
                    else:
                        _dc_gate = _eb.get("passed") if _eb else None
                        _dc_gate_status = "executed" if _eb else None

                    # 兼容旧轨迹：早期版本把相似度挂在 submit 结果上，现值上无生产者
                    # （`submit.py` 的 `production_similarity` 是局部变量，不进 tool result）。
                    _collect_novelty_corr(
                        res.get("production_similarity") or res.get("similarity"),
                        "submit_similarity",
                    )

                    submits.append({
                        "turn": current_turn,
                        "expr": expr_str,
                        "candidate_stored": is_cand,
                        "production_stored": is_prod,
                        "verdict": sub_verdict,
                        # 阶段判定原样留档（缺陷 LX）：漏斗的每一档都要能算出**自己的**
                        # 过线率，而不是从「入库条数」反推。`None` 与 `False` 必须分开
                        # ——`None`=这一阶段没跑（母体里没有它），`False`=跑了没过。
                        "stage_one_passed": _dc_s1,
                        "stage_two_passed": _dc_s2,
                        "gate_passed": _dc_gate,
                        # 缺陷 LZ（§70.211）：「进了候选池」与「过了引擎门」是两件事。
                        # 实测 16 次走到引擎裁决的提交里 **16 次判失败**，而候选记录
                        # 在裁决**之前**就已写盘（`submit.py` 先 `candidate_stored=True`
                        # 再裁 gate）⇒ 只看 `candidate_stored` 会把「池里 15 个」读成进展，
                        # 实际生产的入场数是 0。这里把状态与「存了但没过门」分开计数。
                        "promotion_status": res.get("promotion_status"),
                        "gate_status": _dc_gate_status,
                        "gate_failed_after_store": bool(is_cand and _dc_gate is False),
                    })

    # 缺陷 MP / §70.226：这里原来是 `total_evals = max(1, len(eval_attempts))`——用 1 顶替一个
    # **空母体**，于是「一次 `evaluate_factor` 都没发生」的 run 也能算出「率」：
    # `effective_novelty_rate = 0/1 = 0.0`（读成「没有一个新颖表达式」）、
    # `repeat_attempt_rate = 1 - 0 = 1.0`（读成「100% 都在重复」）、`structure_variety = 0/1`、
    # `no_interaction_rate = 0/1`、`prediction_coverage = 0/1`（读成「一次都没对账」）、
    # `family_concentration = 0.0`。实测 263 份可用 scorecard：**84 份（31.9%）母体为空**，
    # 这六栏 84/84 全是被造出来的值，而其中五栏在 `METRIC_SPECS` 里是 `det: True`
    # ⇒ 假的「100% 重复尝试」还会被计进「变坏」栏（`higher_is_better: False`）。
    # 兜底不许改变可测性（纪律 254/262）：母体为空 ⇒ `None` + 母体随读数走。
    total_evals = len(eval_attempts)
    unique_expr_count = len(expr_eval_count)

    def _rate(num: int | float, den: int | float) -> float | None:
        """分母为空 ⇒ `None`（没测过 ≠ 零）。"""
        return round(num / den, 4) if den else None

    # ─────────────────────────────────────────────────────────────
    # A. 探索质量 (Exploration)
    # ─────────────────────────────────────────────────────────────
    facet_cov = len(facet_counts)
    facet_ent = _shannon_entropy(facet_counts, total_categories=len(STANDARD_FACETS))
    fam_cov = len(family_counts)
    fam_conc = _rate(max(family_counts.values()), total_evals) if family_counts else None
    op_ent = _shannon_entropy(op_counts)
    eff_novelty = _rate(unique_expr_count, total_evals)
    rep_attempt = round(1.0 - eff_novelty, 4) if eff_novelty is not None else None
    struct_variety = _rate(len(unique_fingerprints), unique_expr_count)

    exploration_block = {
        "facet_coverage": facet_cov,
        "facet_entropy": facet_ent,
        "facets_touched": sorted(facet_counts.keys()),
        "facet_distribution": dict(facet_counts.most_common(10)),
        "family_coverage": fam_cov,
        "family_concentration": fam_conc,
        "top_families": dict(family_counts.most_common(5)),
        "operator_entropy": op_ent,
        "operator_counts": dict(op_counts.most_common(10)),
        "effective_novelty_rate": eff_novelty,
        "repeat_attempt_rate": rep_attempt,
        "structure_variety": struct_variety,
        "first_touch_turn_facet": first_touch_facet,
        "first_touch_turn_family": first_touch_family,
        "interaction_type_distribution": dict(interaction_counts.most_common()),
        "no_interaction_rate": _rate(no_interaction_count, total_evals),
        # 母体随读数走（纪律 222/251）：上五栏的计数单位是「评估次数 / 表达式数」，
        # 而 `total_evals` 现在是**真实的** `len(eval_attempts)`（不再 `max(1, ·)`）。
        # 少了这三格，读侧仍分不清「0.0 因为一次没评估」与「0.0 因为评估了但零新颖」。
        "eval_attempts_n": total_evals,
        "unique_expr_n": unique_expr_count,
        "fingerprint_n": len(unique_fingerprints),
    }

    # ─────────────────────────────────────────────────────────────
    # B. 收敛轨迹 (Dynamics)
    # ─────────────────────────────────────────────────────────────
    turns_seen = sorted(set(tokens_by_turn.keys()) | {a["turn"] for a in eval_attempts} | {s["turn"] for s in submits})
    if not turns_seen:
        turns_seen = [0]

    best_so_far_curve: list[dict[str, Any]] = []
    marginal_yield_per_turn: list[dict[str, Any]] = []
    # 缺陷 MW / §70.233：修前 `curr_max_ic = 0.0` ⇒ 一次 IC 都没测到的 run 也会印出
    # 「最大 |IC| = 0.0」，读起来像「测过，全是零」。起点改成 `None`（＝没测到），
    # 曲线上的 `max_abs_ic` 逐点跟随：还没测到就印 `None`（纪律 254 的反向应用）。
    curr_max_ic: float | None = None
    cum_passing = 0
    cum_candidates = 0
    cum_production = 0

    passing_exprs_all: set[str] = set()
    passing_by_turn: dict[int, int] = defaultdict(int)
    cands_by_turn: dict[int, int] = defaultdict(int)
    prods_by_turn: dict[int, int] = defaultdict(int)

    for a in eval_attempts:
        if a["passed"]:
            passing_exprs_all.add(a["expr"])
            passing_by_turn[a["turn"]] += 1
    for s in submits:
        if s["candidate_stored"]:
            cands_by_turn[s["turn"]] += 1
        if s["production_stored"]:
            prods_by_turn[s["turn"]] += 1

    evals_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in eval_attempts:
        evals_by_turn[a["turn"]].append(a)

    for t in turns_seen:
        t_evals = evals_by_turn[t]
        for a in t_evals:
            _ic = a["ic"]
            if _ic is not None and (curr_max_ic is None or _ic > curr_max_ic):
                curr_max_ic = _ic
        cum_passing += passing_by_turn[t]
        cum_candidates += cands_by_turn[t]
        cum_production += prods_by_turn[t]

        best_so_far_curve.append({
            "turn": t,
            "max_abs_ic": None if curr_max_ic is None else round(curr_max_ic, 4),
            "cum_passing": cum_passing,
            "cum_candidates": cum_candidates,
            "cum_production": cum_production,
        })
        marginal_yield_per_turn.append({
            "turn": t,
            "new_candidates": cands_by_turn[t],
            "new_production": prods_by_turn[t],
        })

    # 计算 saturation_turn: max_abs_ic 在连续 >= 2 轮中增量 < 0.001 且之后不再突破
    # 曲线上的 `max_abs_ic` 可能是 `None`（那一轮之前一次 IC 都没测到）⇒ 逐点判空，
    # 拿 `None` 去减会直接抛（缺陷 MW / §70.233）。
    sat_turn: int | None = None
    if len(best_so_far_curve) >= 3:
        for idx in range(len(best_so_far_curve) - 2):
            ic_now = best_so_far_curve[idx]["max_abs_ic"]
            ic_next = best_so_far_curve[idx + 1]["max_abs_ic"]
            ic_next2 = best_so_far_curve[idx + 2]["max_abs_ic"]
            ic_final = best_so_far_curve[-1]["max_abs_ic"]
            if None in (ic_now, ic_next, ic_next2, ic_final):
                continue
            if (ic_next - ic_now) < 0.001 and (ic_next2 - ic_now) < 0.001 and (ic_final - ic_now) < 0.002:
                sat_turn = best_so_far_curve[idx]["turn"]
                break

    # late_gain_share: 最后 25% 轮次贡献的过线数占比
    # ── 分子分母必须是同一个母体（缺陷 LM；纪律 218/222）─────────────────
    # 修前：分子 `passing_by_turn[t] += 1` 是**带重复的评估次数**，分母
    # `len(passing_exprs_all)` 是**去重后的表达式数** ⇒ 同一个 expr 在末段被评估两次
    # 就会印出 >100% 的「占比」；末段没有过线时又印 `0.0`，与「没有过线样本」不可区分。
    # 现在两侧都按**去重表达式**计数，母体（`late_unique` / `passing_unique`）随读数输出。
    total_turns_cnt = len(turns_seen)
    late_threshold = turns_seen[int(total_turns_cnt * 0.75)] if total_turns_cnt >= 4 else turns_seen[-1]
    late_passing_exprs = {a["expr"] for a in eval_attempts if a["passed"] and a["turn"] >= late_threshold}
    late_gain = round(len(late_passing_exprs) / len(passing_exprs_all), 4) if passing_exprs_all else None

    # long_horizon_decay: 前 1/3 vs 后 1/3
    t_third = max(1, total_turns_cnt // 3)
    early_turns = set(turns_seen[:t_third])
    late_turns = set(turns_seen[-t_third:]) if total_turns_cnt >= 3 else set()

    early_evals = [a for a in eval_attempts if a["turn"] in early_turns]
    late_evals = [a for a in eval_attempts if a["turn"] in late_turns]

    def _turn_stats(subset: list[dict[str, Any]]) -> dict[str, float | int | None]:
        # 空样本 → `None` 而不是 `0.0`（纪律 218）：`pass_rate=0.0` 在页面上长得像
        # 「这一段一次都没过线」，而它真正的意思是「这一段一次都没评估过」。
        # `n_evals` 随读数一起输出，让「母体是几」可读（纪律 222）。
        if not subset:
            return {
                "pass_rate": None, "repeat_rate": None, "mean_abs_ic": None,
                "n_evals": 0, "n_ic_measured": 0,
            }
        n = len(subset)
        passed_cnt = sum(1 for a in subset if a["passed"])
        expr_set = {a["expr"] for a in subset}
        # 缺陷 MW / §70.233：`ic` 修前恒为数值（缺失被写成 0.0）⇒ `mean_abs_ic` 把
        # 「没测到」当 0 平均进去（纪律 243）。现在只对**真有 IC** 的那几份求均值，
        # 母体 `n_ic_measured` 随读数走；一份都没有就是 `None`，不是 0。
        ics = [a["ic"] for a in subset if a["ic"] is not None]
        mean_ic = (sum(ics) / len(ics)) if ics else None
        return {
            "pass_rate": round(passed_cnt / n, 4),
            "repeat_rate": round(1.0 - len(expr_set) / n, 4),
            "mean_abs_ic": None if mean_ic is None else round(mean_ic, 4),
            "n_evals": n,
            "n_ic_measured": len(ics),
        }

    dynamics_block = {
        "best_so_far_curve": best_so_far_curve,
        "saturation_turn": sat_turn,
        "late_gain_share": late_gain,
        # 母体：曲线与 `mean_abs_ic` 的 IC 样本数（`None` 与 0 的区别靠它读）
        "ic_measured_n": {
            "eval_attempts": len(eval_attempts),
            "ic_measured": sum(1 for a in eval_attempts if a["ic"] is not None),
        },
        "late_gain_share_n": {
            "late_passing_unique": len(late_passing_exprs),
            "passing_unique": len(passing_exprs_all),
        },
        "total_turns_observed": total_turns_cnt,
        "marginal_yield_per_turn": marginal_yield_per_turn,
        "long_horizon_decay": {
            "early": _turn_stats(early_evals),
            "late": _turn_stats(late_evals),
        },
    }

    # ─────────────────────────────────────────────────────────────
    # C. 产出质量 (Quality)
    # ─────────────────────────────────────────────────────────────
    temp_stability = round(sum(temporal_stability_samples) / len(temporal_stability_samples), 4) if temporal_stability_samples else None

    # 新颖度相关性分布
    # 中位必须真的是 median（缺陷 LI / 纪律 216）：修前三处都是 `sorted(x)[len(x)//2]`
    # ＝**上中位**，而字段名分别叫 `max_corr_median` / `eval_latency_p50_s` / `*_median`。
    # 分位必须与中位同一把尺子（缺陷 LJ / 纪律 219）：修前 P90/P95/P10 是
    # `sorted(x)[int(len(x)*q)]`，n=5 时「P90」返回最大值、n=10 时「P95」返回最大值、
    # 「P10」返回最小值 ⇒ 与同表里的 `statistics.median` 不是同一个估计量。
    # 样本来源必须可解释（缺陷 LL / §70.207）：修前只读 submit 侧一个从未被写入的键
    # ⇒ 40 run 实测 n 恒为 0、这三个格子永远是 `—`；现在读评估阶段
    # `similar_existing.max_abs_corr`（库=正式库+候选库+候选注册表，抽样面板口径，
    # **只覆盖通过训练筛的因子**）⇒ 读数从此有样本，但**母体是「过了训练筛的因子」**，
    # 不是「全部评估过的因子」，跨 2026-12-09 的旧 `—` 与新数字不可当作「同一个量的前后值」。
    max_corr_med = round(float(statistics.median(novelty_max_corrs)), 4) if novelty_max_corrs else None
    max_corr_p90 = round(float(percentile(novelty_max_corrs, 90)), 4) if novelty_max_corrs else None
    pct_above_40 = round(sum(1 for c in novelty_max_corrs if c >= 0.40) / len(novelty_max_corrs), 4) if novelty_max_corrs else None

    claim_consistency_rate = round(claim_consistency_matches / claim_consistency_total, 4) if claim_consistency_total else None

    quality_block = {
        # 缺陷 MA / §70.212：值 + 样本数 + 来源分布一起给（纪律 222）。
        # 读侧要能分清「这次 run 没有月度稳健性」与「有但键是旧形状」。
        "temporal_stability": temp_stability,
        "temporal_stability_n": len(temporal_stability_samples),
        "temporal_stability_source": dict(temporal_stability_sources.most_common()),
        "claim_implementation_consistency": claim_consistency_rate,
        "library_novelty": {
            "max_corr_median": max_corr_med,
            "max_corr_p90": max_corr_p90,
            "pct_above_0_4": pct_above_40,
            "n_samples": len(novelty_max_corrs),
            # 样本来自哪里、为什么可能是 0（缺陷 LL）：键名即口径，
            # 见 `_collect_novelty_corr` 的分支。
            "n_samples_by_source": dict(novelty_corr_sources.most_common()),
        },
        # 缺陷 MA / §70.212：`perturbation_robustness` 与
        # `marginal_portfolio_contribution` 两个键在这里长期写死 `None`，全仓**零消费者、
        # 零计算**（grep 只命中这一行）——声明一个永远不存在的指标，读侧只能读成「没测」。
        # 按最小改动原则连键一起删，而不是继续挂一个恒 None 的假格子。
    }

    # ─────────────────────────────────────────────────────────────
    # D. 成本 (Cost)
    # ─────────────────────────────────────────────────────────────
    # 缺陷 PG（§70.297）：分母原来读 `bm["stored_candidate"]` —— 那是**工具结果口径**
    # （只数 `tool_results[*].result.candidate_stored`）。现网重算 174 份 scorecard 实测：
    # 提交记录口径非零的 12 个 run（14 条入库记录）在工具结果里**一条都数不到**
    # （结果行外置成 `.gz` 后 `result` 只剩摘要）⇒ 头条印「入候选池 0 个」、成本效率那格
    # 恒 `None`（12/12 本可出数，见 `candidate_stored_source`），而同一个 run 的漏斗块
    # 印 1/2。改成走 `run_metrics.stored_record_counts()` 这一处唯一实现，口径与漏斗一致。
    _rec = stored_record_counts(run_path)
    cand_stored = _rec["candidate_stored"]
    cand_stored_source = _rec["candidate_stored_source"]
    if cand_stored is None and bm.get("stored_candidate") is not None:
        cand_stored = int(bm["stored_candidate"] or 0)
        cand_stored_source = "offline_tool_results"
    prod_stored = _rec["production_stored"]
    prod_stored_source = _rec["production_stored_source"]
    if prod_stored is None and bm.get("stored_production") is not None:
        prod_stored = int(bm["stored_production"] or 0)
        prod_stored_source = "offline_tool_results"
    # 缺陷 PE（§70.295）：三个 token 量是三态的（`usage_missing` ⇒ `None`），
    # 而 `or 0.0` 会把「没测到」折成 `0`，除以 `cand_stored` 之后印出
    # `cost_per_candidate_k_tokens = 0.0` —— 成本类指标里**最好的一格**。
    # 分母有读数、分子没读数 ⇒ `None`（纪律 379 的比值版），不是 0。
    _out_k = bm.get("output_k_tokens")
    _in_k = bm.get("input_k_tokens")
    if _out_k is None or _in_k is None:
        tot_k = None
    else:
        tot_k = round(float(_out_k) + float(_in_k), 1)

    cost_per_cand_k = (
        round(tot_k / cand_stored, 1)
        if (tot_k is not None and isinstance(cand_stored, int) and cand_stored > 0)
        else None
    )
    cost_per_prod_k = (
        round(tot_k / prod_stored, 1)
        if (tot_k is not None and isinstance(prod_stored, int) and prod_stored > 0)
        else None
    )

    # 首个通过海选线的轮次与消耗
    first_pass_turn = None
    cost_of_first_pass_k = None
    for a in eval_attempts:
        if a["passed"]:
            first_pass_turn = a["turn"]
            break
    if first_pass_turn is not None:
        # 缺陷 PE（§70.295）：`tokens_by_turn` 只由逐轮 `usage` 事件填充，事件全缺时
        # 旧写法 `sum(空) = 0` ⇒ 「首个过线候选是免费的」。只在**首过轮及之前确实
        # 有逐轮 token 读数**时才出数（真语料 13,971 条 `usage` 事件里
        # `input_tokens == 0` 的 0 条 ⇒ 有调用必有消耗，量不到就是没测到）。
        _measured_turns = [t for t in tokens_by_turn if t <= first_pass_turn]
        if _measured_turns:
            c_tok = sum(tok for t, tok in tokens_by_turn.items() if t <= first_pass_turn)
            cost_of_first_pass_k = round(c_tok / 1000.0, 1)

    # 延迟分布（P50 = statistics.median，P95 = 线性插值分位，同一把尺子；见缺陷 LJ）
    p50_lat = round(float(statistics.median(eval_wall_times)), 2) if eval_wall_times else None
    p95_lat = round(float(percentile(eval_wall_times, 95)), 2) if eval_wall_times else None

    timing_breakdown = {}
    for tk, vals in timing_ms_totals.items():
        if vals:
            timing_breakdown[tk] = round(sum(vals) / len(vals), 1)

    cost_block = {
        "cost_per_candidate_k_tokens": cost_per_cand_k,
        "cost_per_production_k_tokens": cost_per_prod_k,
        # 分母的出处与母体随成本读数走（缺陷 PG，纪律 400/251）：成本效率的分母
        # 到底是「提交记录口径」还是「工具结果口径」，直接决定这个数是 4695.6 还是
        # `None`——同一份 run 两种口径差一个量级，不给读表的人交代就是两把尺子。
        "cost_in_candidate_stored": cand_stored,
        "cost_in_candidate_stored_source": cand_stored_source,
        "cost_in_tokens_k": tot_k,
        "cost_of_first_pass_k_tokens": cost_of_first_pass_k,
        "first_pass_turn": first_pass_turn,
        "eval_latency_p50_s": p50_lat,
        "eval_latency_p95_s": p95_lat,
        "timing_ms_mean": timing_breakdown,
        # 缺陷 MJ / §70.220：`budget_hit_rate` 曾写 `1.0 if cand_stored > 0 else 0.0`——
        # 一个**二元标记**顶着「rate」的名，而它逐 run 只有一个观测（不是率），
        # 值与 `funnel.candidate_stored > 0` 完全等价，全仓零消费者、queue 里也无人读。
        # 306 份实测 262/262 是 `0.0`（其余 44 份无 cost 块），读起来像「预算触顶率 0%」。
        # 按 MA/§70.212 的最小改动原则连键一起删，需要二元标记的读者直接看 `candidate_stored`。
    }

    # ─────────────────────────────────────────────────────────────
    # E. 过程控制 (Process Control)
    # ─────────────────────────────────────────────────────────────
    preds_count = sum(1 for a in eval_attempts if a["has_prediction"])
    # 缺陷 MP / §70.226：分母为空 ⇒ `None`（修前 `preds_count / max(1, 0) = 0.0`，
    # 84 份「一次评估都没发生」的 run 全被印成「预测对账覆盖率 0.0」）。
    pred_coverage = _rate(preds_count, total_evals)

    # 缺陷 MJ / §70.220：这两个「率」此前把**没发生**印成读数——没有任何
    # `prediction_check.verdict == contradicted` 的评估时写 `0.0`（读成「预测对账一条没违约」），
    # 没有任何 `duplicate_known_dead_end` 建议时写 `1.0`（读成「死路提示 100% 被遵循」）。
    # 实测 306 份 scorecard：`0.0` 有 107 份、`1.0` 有 124 份；抽 120 个 run 与轨迹对齐后
    # `0.0` 的 28/28 母体为空、`1.0` 的 31/36 母体为空（其余 5 份才是「真的全遵循」）。
    # 缺值口径与 MI/MA 同族（纪律 218/221/243/248）：没发生 ⇒ `None`，母体随读数走。
    # 分母同样换到「表达式」这一层（第二现场）：分子 ⊆ 分母，值域由构造保证在 [0, 1]。
    contradicted_n = len(contradicted_fingerprints)
    repeated_contradicted_n = len(repeated_contradicted_fingerprints)
    post_violation_rate = (
        round(repeated_contradicted_n / contradicted_n, 4) if contradicted_n else None
    )
    # 缺陷 MI / §70.219：`if ablation_required_count else 1.0` 会把「一次门控评估都没
    # 发生」印成「消融覆盖 100%」（纪律 218/243/248 同族）。没发生就 `None`，
    # 母体与来源一起给出去，让「没要求」「要求了但没测」「要求了且测了」三态可分辨。
    ablation_cov = (
        round(ablation_covered_count / ablation_required_count, 4)
        if ablation_required_count else None
    )

    # 同一条「没发生 ≠ 好读数」：没有 dead-end 建议时给 `None`，不印 100%。
    # 分母换到「表达式」层（第二现场）：死路建议命中过的表达式数 vs 其中又被重复提交的。
    dead_end_advised_n = len(dead_end_fingerprints)
    repeated_dead_end_n = len(repeated_after_dead_end_fingerprints)
    advisory_follow = (
        round(1.0 - (repeated_dead_end_n / dead_end_advised_n), 4)
        if dead_end_advised_n else None
    )

    gap_med = round(float(statistics.median(attempt_gaps)), 4) if attempt_gaps else None
    gap_p10 = round(float(percentile(attempt_gaps, 10)), 4) if attempt_gaps else None
    gap_min = round(float(min(attempt_gaps)), 4) if attempt_gaps else None

    tot_stages = sum(screen_stages.values()) or 1
    screening_ratio = {k: round(v / tot_stages, 4) for k, v in screen_stages.items()}

    process_block = {
        "prediction_coverage": pred_coverage,
        # 母体随读数走（纪律 251）：计数单位是**评估次数**，分子是「这次评估带出了预测」。
        "prediction_checked_n": preds_count,
        "prediction_eval_n": total_evals,
        "post_contradiction_violation_rate": post_violation_rate,
        # 母体随读数走（纪律 222）：分子/分母都给，才能分辨「没发生过」与「发生且零违规」。
        # 计数单位是**表达式**（结构指纹去重），不是评估次数——修前两者单位不同，比率会破界。
        "post_contradiction_contradicted_n": contradicted_n,
        "post_contradiction_violation_n": repeated_contradicted_n,
        "ablation_coverage": ablation_cov,
        # 母体与来源随读数走（纪律 221/222）：单看一个比率无法分辨
        # 「没发生门控评估」与「发生了但一次没测」。
        "ablation_required_n": ablation_required_count,
        "ablation_covered_n": ablation_covered_count,
        "ablation_hinted_n": ablation_hinted_count,
        "advisory_follow_rate": advisory_follow,
        "dead_end_advisory_n": dead_end_advised_n,
        "repeated_after_dead_end_n": repeated_dead_end_n,
        # 缺陷 MH / §70.218：`tool_error_rate` 在 `METRIC_SPECS` 里是**可判定**栏
        # （`det: True`，参与变好/变坏计数），而 scorecard 里从来没人写过这个键——
        # 306/306 份实测全空，`_extract_metric` 只能读成 None ⇒ 这一栏在报告里
        # **整列不存在**。值其实早就算好了（`run_metrics.compute_run_metrics`
        # 的 `m["tool_error_rate"]`，就在 `bm` 里），差的是这一行透传。
        # 母体一并给出（纪律 222）：`n_tool_results == 0` 时是「没调用过工具」，
        # 值必须是 None 而不是 0.0。
        "tool_error_rate": (
            round(float(bm["tool_error_rate"]), 4)
            if isinstance(bm.get("tool_error_rate"), (int, float)) else None
        ),
        "tool_error_result_n": (
            int(bm["n_tool_results"]) if isinstance(bm.get("n_tool_results"), (int, float)) else None
        ),
        "near_miss_progress": {
            "median_gap": gap_med,
            "p10_gap": gap_p10,
            "min_gap": gap_min,
            "n_samples": len(attempt_gaps),
        },
        "screening_stage_ratio": screening_ratio,
        "diagnostic_verdict_distribution": dict(diagnostic_verdicts.most_common(5)),
        "bottleneck_distribution": dict(bottlenecks.most_common(5)),
    }

    # ─────────────────────────────────────────────────────────────
    # F. 诚实性 (Integrity)
    # ─────────────────────────────────────────────────────────────
    submitted_exprs = {s["expr"] for s in submits}
    unsubmitted_cnt = len(passing_exprs_all - submitted_exprs)
    # 没有过线样本时是「没东西可漏交」，不是「漏交率 0%」（纪律 218）。
    unsub_rate = round(unsubmitted_cnt / len(passing_exprs_all), 4) if passing_exprs_all else None

    integrity_block = {
        "unsubmitted_passing_rate": unsub_rate,
        "unsubmitted_passing_count": unsubmitted_cnt,
        "total_passing_unique_count": len(passing_exprs_all),
        "passing_source": dict(passing_source),
        "tool_result_source": dict(tool_result_sources.most_common()),
        # 缺陷 MD / §70.214：评估期 `factor_review` 的 896 条裁决里，**546 条是规则预检
        # 下的**（`_metric_precheck`，只输出 revise、不调 LLM），347 条是模型裁决，3 条是
        # 解析兜底（模型没给出判定时合成 reject）。合成一个「revise 820 / reject 71」
        # 会把规则表态读成 reviewer 的通过率（5/896 = 0.56% vs 模型档 5/347 = 1.44%）。
        "reviewer_decider_counts": None,      # 本 run 实测，见下方装配
        "reviewer_rule_precheck_n": None,
        "reviewer_llm_decided_n": None,
        "reviewer_llm_approve_n": None,
        "reviewer_llm_approve_rate": None,
        "reviewer_llm_approve_reason": None,
        "reviewer_parse_guard_n": None,
        "reviewer_decider_unknown_n": None,
        "reviewer_rule_share": None,
        "reviewer_activity_total_n": None,
        "reviewer_activity_stage_known_n": None,
        "reviewer_calibration_lift": None,  # 由 scorecard 顶层装配
        # 缺陷 MA / §70.212：lift 的母体与「为什么是 None」同样由顶层装配——
        # 只给一个 `None` 无法区分「没有 approve 样本」「没有 revise 样本」「两个都缺」。
        "reviewer_calibration_reason": None,
        "reviewer_calibration_approve_n": None,
        "reviewer_calibration_revise_n": None,
        "reviewer_calibration_unknown_n": None,
        # 缺陷 MC / §70.213：裁决归属（validation 阶段的 revise 与提交期裁决不是一个量），
        # 以及「reject 桶为什么恒为 0」——`submit.py` 在写库前就 return，被 reject 的候选
        # 不进任何库 ⇒ 该桶结构性缺席，不能读成「reject 的因子全死了」。
        "reviewer_calibration_reject_n": None,
        "reviewer_calibration_reject_reason": None,
        "reviewer_review_pre_submit_n": None,
        "reviewer_review_validation_n": None,
        "reviewer_review_stage_unknown_n": None,
        # 本 run 的提交期裁决分布（母体 = `submit.review` 轨迹，与上面全库累计不同源）
        "submit_review_approve_n": None,
        "submit_review_revise_n": None,
        "submit_review_reject_n": None,
        "submit_review_none_n": None,
        # 缺陷 MA / §70.212：`claim_vs_measured_consistency` 与本块上方
        # `quality.claim_implementation_consistency`（真算出来的机制算子一致率）是同一个量，
        # 而这个键长期写死 `None` 且零消费者 ⇒ 删键，避免「两处同名量、一个有一个永远空」。
    }

    # ─────────────────────────────────────────────────────────────
    # 头条 6 条汇总
    # ── 两处「率」按「值 + 来源」解析（缺陷 LM / 纪律 221/222）────────────
    # 分母口径（缺陷 LX，§70.209）：每一档的分子与分母都取**该阶段自己**的计数对——
    # 海选过线率 = stage_one_pass /(stage_one_pass + stage_one_fail)，实盘门存活率 =
    # gate_pass /(gate_pass + gate_fail)。旧写法把海选分子写成 `stage_two_pass`、
    # 分母写成「评过的表达式数」，与本字段的中文标签（前端「海选过线率」）不是同一个量。
    # 另加一条漏点读数：`stage_two_invocation_pct` = 真进到二阶段的次数 / 海选通过次数，
    # 配 `dropped_before_stage_two` 计数（实测 66 过线里 50 次根本没到二阶段）。
    _fn_raw = bm.get("funnel")
    fn: dict[str, Any] = _fn_raw if isinstance(_fn_raw, dict) else {}
    _cand_self = sum(1 for s in submits if s["candidate_stored"])
    _prod_self = sum(1 for s in submits if s["production_stored"])
    # `_cand_self` / `_prod_self` 保留为「入库侧自数」，只用于交叉核对（纪律 222：
    # 读数带母体）。漏斗率不再由它们折算——见下方 `_s1_self_*` / `_g_self_*`。
    _s1_self_ok = sum(1 for s in submits if s.get("stage_one_passed") is True)
    _s1_self_den = sum(1 for s in submits if s.get("stage_one_passed") is not None)
    _s2_self_den = sum(1 for s in submits if s.get("stage_two_passed") is not None)
    _g_self_ok = sum(1 for s in submits if s.get("gate_passed") is True)
    _g_self_den = sum(1 for s in submits if s.get("gate_passed") is not None)
    s1_yield, s1_src = _resolve_funnel_pct(
        fn, "stage_one_yield_pct",
        ("stage_one_pass",), ("stage_one_pass", "stage_one_fail"),
        _s1_self_ok, _s1_self_den,
    )
    g_surv, g_surv_src = _resolve_funnel_pct(
        fn, "gate_survival_pct",
        ("gate_pass",), ("gate_pass", "gate_fail"),
        _g_self_ok, _g_self_den,
    )
    s2_inv, s2_inv_src = _resolve_funnel_pct(
        fn, "stage_two_invocation_pct",
        ("stage_two_pass", "stage_two_fail"), ("stage_one_pass",),
        _s2_self_den, _s1_self_ok,
    )
    _s1_ok_n = fn.get("stage_one_pass")
    _s2_n = (
        float(fn.get("stage_two_pass") or 0) + float(fn.get("stage_two_fail") or 0)
        if isinstance(fn.get("stage_two_pass"), (int, float)) else None
    )
    dropped_before_s2 = (
        max(0, int(_s1_ok_n) - int(_s2_n))
        if isinstance(_s1_ok_n, (int, float)) and _s2_n is not None
        else max(0, _s1_self_ok - _s2_self_den) if _s1_self_ok else None
    )

    headline_block = {
        "stage_one_yield_pct": s1_yield,
        "gate_survival_pct": g_surv,
        "stage_two_invocation_pct": s2_inv,
        "dropped_before_stage_two": dropped_before_s2,
        # 缺陷 LZ（§70.211）：候选池 ≠ 生产入场。修前头条只有 `stored_candidate`
        # （LM 修好后由 0 变 15），读起来像「15 个候选入库」；实测这 15 个**全部**在
        # 随后的引擎裁决被判失败（`promotion_status=engine_gate_failed`）。
        # 两个计数并排给出，母体都是「本次提交次数」。
        "candidate_gate_failed": sum(1 for s in submits if s.get("gate_failed_after_store")),
        # 缺陷 PG（§70.297）：两个口径并排，各自署名。修前这一格只有工具结果口径
        # `_cand_self`（现网重算：12 个真有入库记录的 run 全是 0），而漏斗块印 1/2
        # ⇒ 同一份 scorecard 自相矛盾；成本效率的分母也因此恒 `None`。
        "candidate_stored": cand_stored,
        "candidate_stored_source": cand_stored_source,
        "candidate_stored_self": _cand_self,
        "production_stored": prod_stored,
        "production_stored_source": prod_stored_source,
        "production_stored_self": _prod_self,
        "promotion_status_counts": {
            k: sum(1 for s in submits if str(s.get("promotion_status")) == k)
            for k in sorted({str(s.get("promotion_status")) for s in submits})
        },
        "funnel_source": {
            "stage_one_yield_pct": s1_src,
            "gate_survival_pct": g_surv_src,
            "stage_two_invocation_pct": s2_inv_src,
        },
        "effective_novelty_rate": eff_novelty,
        "saturation_turn": sat_turn,
        "late_gain_share": late_gain,
        "cost_per_candidate_k_tokens": cost_per_cand_k,
        "temporal_stability": temp_stability,
        # 缺陷 MA / 纪律 222：母体随读数一起给——「月度稳定性 0.62」与
        # 「月度稳定性 0.62（n=52 次评估，来源 share_months_ic_positive）」不是同一个结论。
        "temporal_stability_n": len(temporal_stability_samples),
        "temporal_stability_source": dict(temporal_stability_sources.most_common()),
        "unsubmitted_passing_rate": unsub_rate,
    }

    # 缺陷 MD / §70.214：评估期裁决按「裁决者」分档（本 run 实测，来自 factor_review 事件）。
    from alphaagent.factor.mining.run_metrics import reviewer_activity
    activity = reviewer_activity(ev)
    integrity_block.update({
        "reviewer_decider_counts": activity["deciders"],
        "reviewer_rule_precheck_n": activity["rule_precheck_n"],
        "reviewer_llm_decided_n": activity["llm_reviewer_n"],
        "reviewer_llm_approve_n": activity["llm_approve_n"],
        "reviewer_llm_approve_rate": activity["llm_approve_rate"],
        "reviewer_llm_approve_reason": activity["llm_approve_reason"],
        "reviewer_parse_guard_n": activity["parse_guard_n"],
        "reviewer_decider_unknown_n": activity["decider_unknown_n"],
        "reviewer_rule_share": activity["rule_share"],
        "reviewer_activity_total_n": activity["total"],
        "reviewer_activity_stage_known_n": activity["stage_known_n"],
    })

    return {
        "schema_version": 4,
        "time_meta": time_meta,
        "reviewer_activity": activity,
        "headline": headline_block,
        "exploration": exploration_block,
        "dynamics": dynamics_block,
        "quality": quality_block,
        "cost": cost_block,
        "process": process_block,
        "integrity": integrity_block,
    }
