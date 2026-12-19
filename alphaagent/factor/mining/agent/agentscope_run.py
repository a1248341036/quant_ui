"""AgentScope 版因子挖掘编排：复用 prompt/工具上下文，终端流式输出。"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import logging
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agentscope.agent import Agent, ContextConfig, ReActConfig
from agentscope.credential import OpenAICredential
from agentscope.message import UserMsg
from agentscope.model import OpenAIChatModel
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState
from agentscope.workspace import LocalWorkspace

from alphaagent.factor.mining.audit import build_manifest, canonical_hash
from alphaagent.factor.mining.env_settings import (
    parse_max_parallel_eval,
    resolve_turnover_gate_limit,
)
from alphaagent.factor.mining.infra.jsonutil import json_safe
from alphaagent.factor.mining.memory.constants import TRAIN_PASS_VERDICTS
from alphaagent.factor.mining.schemas import SessionCreateRequest
from alphaagent.factor.mining.service import StockEvalService
# 缺陷 OY（§70.289）：缓存命中率唯一实现（读侧 run_metrics 与本文件同源）。
from alphaagent.factor.mining.usage import cache_hit_rate
from alphaagent.factor.mining import eval_counts
# 缺陷 PH（§70.298）：样本外过拟合审计的状态词表与三态判决唯一实现。
from alphaagent.factor.mining import overfit_audit
from alphaagent.factor.mining.agentscope_tools import build_factor_eval_toolkit, context_to_openai_messages
from alphaagent.factor.mining.cli_stream import MiningStreamObserver, stream_to_cli

# 2026-09-16：宽松版压缩摘要 schema。agentscope 默认 SummarySchema 全字段必填，
# LLM 压缩时偶尔漏 task_overview 等字段 → pydantic ValidationError → run 崩溃。
# 全字段可选 + 空串默认，漏字段时降级为缺省摘要，压缩不阻断挖掘。
_LENIENT_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "task_overview": {
            "type": "string",
            "description": "The user's core request and success criteria.",
            "default": "",
        },
        "current_state": {
            "type": "string",
            "description": "What has been completed so far.",
            "default": "",
        },
        "important_discoveries": {
            "type": "string",
            "description": "Technical constraints, decisions, errors encountered.",
            "default": "",
        },
        "next_steps": {
            "type": "string",
            "description": "Specific actions needed to complete the task.",
            "default": "",
        },
        "context_to_preserve": {
            "type": "string",
            "description": "User preferences, domain-specific details, promises.",
            "default": "",
        },
    },
    "required": [],
}
from alphaagent.factor.mining.infra.provider_compat import is_payload_poison_error, ProviderSafeChatModel
from alphaagent.factor.mining.infra.usage_capture import UsageBridge
from alphaagent.factor.mining.config import MiningConfig
from alphaagent.factor.mining.console import ConsolePrinter, ensure_utf8_stream
from alphaagent.factor.mining.agent.loop import NUDGE_MSG, submit_record
from alphaagent.factor.mining.prompt.operators import list_operator_names
from alphaagent.factor.mining.prompts import build_system_prompt
from alphaagent.factor.mining.submit import FactorSubmitService, default_factorlib_path
from alphaagent.factor.mining.tools import FactorEvalTools
from alphaagent.factor.mining.factor_reviewer import FactorReviewer
from alphaagent.factor.mining.research_memory import (
    APV_TAU_C_DEFAULT,
    APV_TAU_V_DEFAULT,
    EDIT_PRIOR_HARD_CONF_DEFAULT,
    EDIT_PRIOR_RECOMMEND_CONF_DEFAULT,
    EDIT_PRIOR_VETO_CONF_DEFAULT,
    ResearchMemoryStore,
)
from alphaagent.factor.evaluation.profile import resolve_profiles
from core import factor_categories


_NUDGE_MSG = NUDGE_MSG

# 可重试异常类型名（字符串匹配：兼容 httpx2/httpx/httpcore 的命名差异与异常包装）。
# ToolJSONDecodeError（2026-09-11）：deepseek 偶发把 tool arguments JSON 截断
# （Unterminated string）——生成抖动，重发同轮调用即可恢复，不应杀 run。
_RETRYABLE_ERROR_NAMES = frozenset({
    "RemoteProtocolError", "ReadError", "ConnectError", "ReadTimeout",
    "ToolJSONDecodeError",
})


def _is_transport_error(exc: BaseException) -> bool:
    """判断异常（沿 __cause__ 链）是否为可安全重发的瞬态错误（传输中断/生成截断）。"""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in _RETRYABLE_ERROR_NAMES:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _is_compression_error(exc: BaseException) -> bool:
    """判断异常是否为上下文压缩失败（LLM 结构化摘要漏字段 → pydantic
    ValidationError，或 summary_template.format 缺 key → KeyError）。

    压缩失败不应终结 run：压缩只是把旧段浓缩成摘要，失败 = 上下文不压缩，
    run 仍可继续（代价是 input 继续膨胀）。调用方应把 trigger_ratio 抬到
    接近上限跳过本轮压缩后重试，避免重试再次触发压缩死循环。
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in ("ValidationError", "KeyError"):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _cache_hit_rate(totals: dict[str, Any]) -> float | None:
    """缓存命中率（**唯一实现**在 `alphaagent.factor.mining.usage`，此处只做转发）。

    缺陷 OY（docs §70.289）：修前这里自带一份实现，分母为 0 时返回 **`0.0`**，而读侧
    `run_metrics` 对同一个真实情况返回 `None` —— 同一个量、同一个 run（`calls=0` /
    `input_tokens=0`），`run_summary.json` 写「命中率 0%」、scorecard 写「没测到」。
    真实语料 **36/174 个 run** 落在这一格（全部 `calls=0`，无一个是「跑过但零命中」）。
    `0.0` 是命中率最差的一格，所以这不是保守，是把「没测到」写成「最坏读数」（纪律 381）。
    """
    return cache_hit_rate(totals)


def _client_kwargs() -> dict[str, Any]:
    """Return extra kwargs for the OpenAI AsyncClient.

    Some third-party relay providers (e.g. okmcode behind Cloudflare) block
    requests whose ``User-Agent`` contains "OpenAI/Python".  Override it
    with a neutral value so the request goes through CC Switch unmodified.

    timeout（2026-09-11）：CC Switch 半开连接会永久挂起流式读取（无数据、
    无异常、无超时）——过夜实测单 run 两次挂死各 28/20 分钟且 openai 默认
    timeout 未生效。显式收紧：块间 read 300s / connect 30s，挂起 5 分钟必抛
    ReadTimeout，由 ProviderSafeChatModel 的可重试集合兜底重发。
    """
    try:
        import httpx2  # noqa: PLC0415

        timeout: Any = httpx2.Timeout(300.0, connect=30.0)
    except Exception:  # noqa: BLE001 — httpx2 不可导入时退回裸秒数
        timeout = 300.0
    return {
        "default_headers": {"User-Agent": "quant-ui/1.0"},
        "timeout": timeout,
    }


def _repo_root() -> Path:
    # 本文件位于 <repo>/alphaagent/factor/mining/agent/ 下：parents[4] 才是仓库根。
    # （从 mining/ 迁入 agent/ 子包时曾误留 parents[3]，导致 submit 写候选池时
    #   dsl_path.relative_to(repo_root) 抛 "not in the subpath"——所有提交全部失败。）
    return Path(__file__).resolve().parents[4]


from alphaagent.core.code_identity import code_identity
from alphaagent.core.timeutil import utc_now_iso

_now = utc_now_iso


def _efficiency_self_check(live_metrics: dict[str, Any], tool_call_rows: list[dict[str, Any]] | None) -> str:
    """本 run 效率自省块（S2）：**只给事实统计，不给指令**。

    数据来源：
    - ``live_metrics``：train/val 评估计数、提交/入库计数、重复死路拦截（全为
      train/val split 的结果，**不触达 test 段**——submit 的 test 段返回不计入）；
    - ``tool_call_rows``：仅统计评估类工具（evaluate_factor / eval_on_train_set /
      eval_on_val_set）的表达式族分布——submit/precheck/screen 等非评估调用不计入
      "最近尝试"。

    设计意图：整夜 run 实测 2930 次评估仅 5 次 submit（0.17%），模型在饱和族反复
    变异而不提交。此处每轮注入一段极短的"本 run 已评估 X 次 / 0 提交 / 族分布"，
    让模型对空转有实时感知。**只陈述事实，不写成祈使指令**（消融已证伪注入型说教）：
    模型看到"20 次评估 / 0 次 submit / 最近 8 次 6 次集中在 X 族"自会反思，无需我们
    告诉它"应该怎么做"。
    """
    try:
        from collections import Counter

        from alphaagent.factor.mining.run_metrics import build_metrics_snapshot

        snap = build_metrics_snapshot(live_metrics)
        n_eval = int(snap.get("n_eval") or 0)
        n_val = int(snap.get("n_eval_val") or 0)
        n_submit = int(snap.get("n_submit") or 0)
        n_stored = int(snap.get("stored_candidate") or 0) + int(snap.get("stored_production") or 0)
        n_dup = int(snap.get("dup_dead_end") or 0)
        if n_eval < 3:
            return ""
        lines = [
            "",
            "### 本 run 效率自省（事实统计，非指令）",
            f"- 已评估 train {n_eval} 次 / val {n_val} 次 / 提交 {n_submit} 次 / "
            f"累计入库 {n_stored} 条 / 重复死路拦截 {n_dup} 次",
        ]
        eval_rows = [
            r for r in (tool_call_rows or [])
            if r.get("name") in ("evaluate_factor", "eval_on_train_set", "eval_on_val_set")
        ]
        recent = [str(r.get("expression") or "") for r in eval_rows[-8:] if r.get("expression")]
        fam_counter: Counter[str] = Counter()
        for expr in recent:
            try:
                from alphaagent.factor.mining.memory.expressions import classify_family

                fam = classify_family("", expr)
            except Exception:  # noqa: BLE001 — 族统计失败不影响注入
                continue
            if fam and fam != "other":
                fam_counter[fam] += 1
        total = sum(fam_counter.values())
        if total >= 4:
            top = fam_counter.most_common(1)[0]
            lines.append(
                f"- 最近 8 次评估尝试中 {total} 次可归族，{top[0]} 族 {top[1]} 次"
                + (f"（其中 {top[1]} 次集中于该族）" if top[1] >= 5 else "")
            )
        if n_eval >= 8 and n_submit == 0:
            lines.append(
                f"- 已评估 train {n_eval} 次，submit_factor 调用 0 次（本 run 尚未尝试提交）"
            )
        return "\n".join(lines)
    except Exception:  # noqa: BLE001 — 效率自省绝不影响挖掘
        return ""


def _build_model(
    config: MiningConfig,
    *,
    api_key: str,
    base_url: str | None,
    extra_body: dict[str, Any] | None,
    usage_listener: Callable[[Any], None] | None = None,
) -> OpenAIChatModel:
    params: dict[str, Any] = {
        "max_tokens": config.max_tokens,
        "parallel_tool_calls": True,
    }
    if getattr(config, "temperature", None) is not None:
        params["temperature"] = config.temperature
    if getattr(config, "reasoning_effort", None) is not None:
        params["reasoning_effort"] = config.reasoning_effort
    return ProviderSafeChatModel(
        usage_listener=usage_listener,
        credential=OpenAICredential(api_key=api_key, base_url=base_url),
        model=config.model,
        parameters=OpenAIChatModel.Parameters(**params),
        stream=True,
        extra_body=extra_body,
        client_kwargs=_client_kwargs(),
        max_retries=config.model_max_retries,
        retry_delay=config.model_retry_delay,
    )


async def create_mining_agent(
    *,
    config: MiningConfig,
    system_prompt: str,
    factor_tools: FactorEvalTools,
    workspace: LocalWorkspace,
    api_key: str,
    base_url: str | None,
    extra_body: dict[str, Any] | None,
    reviewer: FactorReviewer | None = None,
    interaction_policy: dict[str, Any] | None = None,
    usage_bridge: UsageBridge | None = None,
) -> Agent:
    from alphaagent.factor.mining.agent.agentscope_tools import set_runtime_config
    set_runtime_config(config)
    toolkit = build_factor_eval_toolkit(
        factor_tools,
        max_workers=config.max_tool_workers,
        reviewer=reviewer,
        interaction_policy=interaction_policy,
        population_max=config.population_max,
    )
    react_iters = max(config.max_turns * config.max_tool_calls_per_round, config.max_turns, 20)
    return Agent(
        name="FactorMiner",
        system_prompt=system_prompt,
        model=_build_model(
            config,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            usage_listener=usage_bridge.record if usage_bridge else None,
        ),
        toolkit=toolkit,
        offloader=workspace,
        react_config=ReActConfig(max_iters=react_iters),
        state=AgentState(
            permission_context=PermissionContext(mode=PermissionMode.BYPASS),
        ),
        context_config=ContextConfig(
            # 2026-09-06 调优：默认 0.75（128K 窗口 → 96K tokens 才触发）来得太晚，
            # 10 轮 run 的历史 tool 结果把 input 推到 50K+ tokens。0.5 → ~64K 触发，
            # input 有界；被压段的浓缩信息由研究记忆层每轮注入兜底，决策无损失。
            # 压缩由 agentscope 内置（LLM 结构化摘要 + 旧段 offload 工作区）。
            trigger_ratio=0.5,
            reserve_ratio=0.15,
            tool_result_limit=5000,
            # 2026-09-16 修复：默认 SummarySchema 全字段必填，LLM 压缩时偶尔漏
            # task_overview 等字段 → pydantic ValidationError → 整个 run 崩溃。
            # 改为全字段可选 + 空串默认，漏字段时降级为缺省摘要，压缩不阻断挖掘。
            summary_schema=_LENIENT_SUMMARY_SCHEMA,
        ),
    )


def rescue_unsubmitted_promising(
    submit_service: Any,
    session_id: str | None,
    rows: list[dict[str, Any]],
    top: int,
    log_fn: Any = None,
) -> dict[str, int]:
    """run 末尾兜底补交：把"训练过线但轮次耗尽未提交"的因子，按 |ICIR| 取前 ``top`` 个补交。

    走**与正常提交完全相同的** submit 通路（盲测 / stage_one / stage_two / engine gate
    一个都不跳过），失败原因照常记录。设计为**纯函数 + 依赖注入**，便于单测：
    2026-10-02 实测端到端验证需要"恰好有过线未提交因子"的 run（不确定），改为确定性单测。

    返回 ``{"attempted","stored","candidate","failed"}`` 计数。

    ⚠ 缺陷 PF（§70.296）：``candidate`` 这个计数修前读的是回执上的 ``out["candidate"]``，
    而 ``submit_factor`` 的回执**从来没有这个键**（它写的是 ``candidate_stored``，见
    delivery/submit.py 的两条出口）⇒ 兜底补交**写进了候选池也一律记 0**，漏斗、日志、
    outcome 三处都读不到（真语料 246 份 steps.log 里 69 条 ``auto_submit_rescue`` 全是
    ``candidate=False``）。现在读真实键名（读键名要去问产出方，纪律 380）。
    """
    summary = {"attempted": 0, "stored": 0, "candidate": 0, "failed": 0}
    if not submit_service or not session_id or not rows or int(top or 0) <= 0:
        return summary
    ranked = sorted(
        rows, key=lambda r: -abs(float((r.get("metrics") or {}).get("icir") or 0.0))
    )[:int(top)]
    for r in ranked:
        expr = str(r.get("expression") or "")
        name = str(r.get("factor_name") or "unnamed")
        if not expr:
            continue
        summary["attempted"] += 1
        try:
            out = submit_service.submit(
                session_id,
                multi_line_expr=expr,
                factor_name=f"{name}__autorescue",
                comment="run 末尾兜底补交：训练集过线但轮次耗尽未提交（2026-10-02 兜底机制）",
            ) or {}
        except Exception as rescue_err:  # noqa: BLE001 —— 单个失败不影响其余
            summary["failed"] += 1
            if log_fn:
                log_fn("auto_submit_rescue", f"{name} 兜底补交异常: {rescue_err}",
                       level=logging.WARNING)
            continue
        stored = bool(out.get("stored"))
        # 缺陷 PF（§70.296）：回执的键是 ``candidate_stored``（submit.py 两处出口都这么写），
        # 不是 ``candidate``。读错键 ⇒ 候选池写入恒 0。
        cand = bool(out.get("candidate_stored"))
        summary["stored"] += int(stored)
        summary["candidate"] += int(cand)
        if log_fn:
            log_fn(
                "auto_submit_rescue",
                f"{name} 兜底补交: stored={stored} candidate={cand} "
                f"skipped={out.get('skipped') or '-'} "
                f"error={str(out.get('error') or '-')[:80]}",
                level=logging.INFO if (stored or cand) else logging.WARNING,
            )
    return summary


def submitted_factor_names(submit_records: list[dict[str, Any]]) -> set[str]:
    """已提交过的**因子名/因子 id** 集合（审计的第二层兜底键）。

    为什么需要：审计原先只按**表达式哈希**判"是否已提交"（``submitted_expression_keys``）。
    但模型常以同一因子名迭代多个表达式 → train_passed 那条表达式确实从未提交，同名因子却提交过
    （实测 run ca6371b8bc8c：``dv_vwap_turn_sub120`` 已提交 5 次仍被判"未提交"，兜底重复提交）。
    按名字兜底是**保守**方向：宁可少补一次，也不重复提交已提交过的因子。
    """
    names: set[str] = set()
    for sr in submit_records or []:
        for key in ("factor_name", "factor_id"):
            v = str(sr.get(key) or "").strip()
            if v:
                names.add(v)
    return names


def submitted_expression_keys(submit_records: list[dict[str, Any]]) -> set[str]:
    """收尾审计用：把**已提交**的表达式归一化哈希集合。

    ⚠ 2026-10-03 实测缺陷（run b7d8eee01152）：``loop.submit_record()`` 把表达式存在键
    ``multi_line_expr``（见 ``loop.py:79``），而此处原先只读 ``expression`` → 已提交集合
    **恒为空** → 任何 train_passed 因子都被判成"未提交"：① ``unsubmitted_promising`` 计数虚高；
    ② 兜底补交（``rescue_unsubmitted_promising``）会把**模型早就提交过**的因子再提交一遍
    （实测：3 个补交对象中 1 个此前已提交，白花一次盲测+stage_one）。
    两个键都读，向后兼容。
    """
    keys: set[str] = set()
    for sr in submit_records or []:
        expr = str(sr.get("multi_line_expr") or sr.get("expression") or "")
        if expr:
            keys.add(canonical_hash(expr))
    return keys


# ── 「训练过线未提交」审计清单的单条形状（2026-12-13，缺陷 PC）───────────────────
# 修前 `run_summary.json` 的 `unsubmitted_promising` 里 `expression` 取的是 ``arguments_raw``
# ——``tool_call_rows`` 上**没有这个键**（行上叫 ``expression``，值来自解析后的
# ``multi_line_expr``，见本文件 1416 行），于是真语料 174 份 run_summary 里 **3,876 条
# 审计记录 100% 写的是 ``null``**：清单读得出「漏了几个」，读不出「漏了谁」，
# 而它存在的唯一理由就是回答后者（steps.log 只印前 8 个名字、rescue 用的是内存行）。
#
# ``criterion`` 必须随记录落盘：这个数只执法到**训练集海选线**（``train_passed`` /
# 旧名 ``promising``，见 memory/constants.py），**不是**通过交付门的因子数——bench 的
# 「未交付过线率」用的是另一条链（评估 payload 的 ``passed``，同一 run 实测 618 vs 17，
# 差 21~36 倍）。两个数都合法，混读则全错（纪律 400：读数带出处）。
UNSUBMITTED_PROMISING_CRITERION = "train_screen"

# ── 候选漏斗每级转化率的**母体**（2026-12-13，缺陷 PF / §70.296）──────────────────
# 漏斗三个计数器不是同一个量纲：``unique_train_evaluated``/``unique_val_evaluated`` 是
# **去重表达式数**，``candidate_stored``/``production_stored`` 是**提交记录条数**
# （同一个表达式可以提交多次）。修前 ``val_to_production_rate`` 直接拿后者除前者，
# 两个不同母体除出来的比值可以 >1，读起来却与真转化率一模一样。
# 现在每个率都必须把母体写在自己旁边的 ``*_basis`` 里（纪律 379：分子分母同源；
# 纪律 400：读数带出处）。
RATE_BASIS_RECORDS_PER_EXPR = "records_per_unique_val_expression"
RATE_BASIS_RECORD_TO_RECORD = "records_per_stored_candidate_record"


def _finite_number(value: Any) -> float | None:
    """``bool``/``None``/``NaN``/``inf``/不可解析一次归位成 ``None``（``0.0`` 如实返回）。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def funnel_rate(numerator: Any, denominator: Any, *, digits: int = 4) -> float | None:
    """漏斗级转化率：分母缺测/为 0 ⇒ ``None``（``0.0`` 会被读成「转化率为零」）。

    分子分母母体不同是**允许**的（漏斗天然跨级），但调用方必须同时落一条
    ``*_basis`` 说明各自数的是什么（缺陷 PF / §70.296，纪律 379/400）。
    ``bool``/``NaN``/``inf``/不可解析一次归位成 ``None``，``0`` 如实返回。
    """
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return None
    if isinstance(numerator, bool) or isinstance(denominator, bool):
        return None
    if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
        return None
    return round(num / den, digits)


def unsubmitted_promising_payload(
    rows: list[dict[str, Any]] | None,
    *,
    criterion: str = UNSUBMITTED_PROMISING_CRITERION,
) -> tuple[list[dict[str, Any]], int]:
    """把"训练过线但未提交"的行压成**可复现**的落盘清单。

    返回 ``(记录列表, 缺表达式条数)``。缺表达式**必须让调用方看见**：清单的全部价值就是
    表达式本身，写 ``null`` 等于交出一张空壳（这里把条数回给调用方去打告警，不静默）。
    同时带上 ``expression_sha256``（去重键）与 ``train_ic``/``train_icir``（
    ``rescue_unsubmitted_promising`` 的排序键）——审计清单要与补交逻辑同源，否则
    "为什么补交的是这 3 个"在盘上无法复算。
    """
    out: list[dict[str, Any]] = []
    missing = 0
    for r in rows or []:
        expr = str(r.get("expression") or r.get("arguments_raw") or "").strip()
        metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        if not expr:
            missing += 1
        out.append(
            {
                "factor_name": r.get("factor_name"),
                "expression": expr or None,
                "expression_sha256": r.get("expression_sha256"),
                "verdict": r.get("verdict"),
                "train_ic": _finite_number(metrics.get("ic")),
                "train_icir": _finite_number(metrics.get("icir")),
                "criterion": criterion,
            }
        )
    return out, missing


async def run_factor_mining_agentscope(
    config: MiningConfig,
    user_message: str,
    *,
    api_key: str,
    base_url: str | None = None,
    log_dir: str | Path = "logs/factor_mining",
    include_operator_catalog: bool = True,
    extra_instructions: str = "",
    extra_body: dict[str, Any] | None = None,
    service: StockEvalService | None = None,
    verbose: bool = True,
    repo_root: Path | None = None,
    control_file: Path | None = None,
    research_memory_path: Path | None = None,
) -> dict[str, Any]:
    """AgentScope 版挖掘入口：与 run_factor_mining 配置一致，CLI 流式输出。"""
    service = service or StockEvalService(
        max_parallel_eval=parse_max_parallel_eval(str(config.max_parallel_eval)) if config.max_parallel_eval is not None else parse_max_parallel_eval(),
        profiles=resolve_profiles(config.research_spec),
        turnover_gate_limit=resolve_turnover_gate_limit(config),
    )
    root = repo_root or _repo_root()
    ctx = config.eval
    # 按需取列（2026-10-20）：Web run 过去恒载全量 158 列 —— 实测加载 5.80GB、
    # 求值峰值 11.01GB，而同一份缓存只取 19 列时是 1.37GB / 2.28GB。列数是唯一
    # 杠杆（评估引擎的 winsorize/中性化/分组临时量与面板同量级），所以按"用户
    # 勾选的数据面"或"档位默认面集"把列传给 session。
    # 与 focus_facets 的区别：focus_facets 换**缓存签名**（按面各建一份缓存）；
    # columns 不改签名，只是读现有全量缓存时少构造列视图。这里**不**用默认面集
    # 去改 focus_facets，避免顺手触发聚焦缓存重建。
    _user_focus = tuple(getattr(config, "focus_facets", None) or ())
    _keep_columns: tuple[str, ...] = ()
    try:
        _focus_for_columns = _user_focus
        if not _focus_for_columns:
            from core.research_modes import default_focus_facets

            _focus_for_columns = default_focus_facets(
                (config.research_spec or {}).get("research_mode", "technical")
            )
        if _focus_for_columns:
            from alphaagent.data.adapters.cnequity import columns_for_facets, is_cne_source

            if is_cne_source(ctx.panel_path):
                _keep_columns = columns_for_facets(_focus_for_columns)
    except Exception as exc:  # noqa: BLE001 — 裁列是优化，失败必须退回全量而不是中断 run
        logging.warning("按需取列失败，退回全量加载: %s", exc)
        _keep_columns = ()
    session_resp = service.create_session(
        SessionCreateRequest(
            panel_path=str(ctx.panel_path),
            train_start=ctx.train_start,
            train_end=ctx.train_end,
            val_start=ctx.val_start,
            val_end=ctx.val_end,
            test_start=ctx.test_start,
            test_end=ctx.test_end,
            label_col=ctx.label_col,
            include_fundamentals=ctx.include_fundamentals,
            asset_type=ctx.asset_type,
            focus_facets=_user_focus,
            columns=_keep_columns,
            engine_gate_policy=((config.research_spec or {}).get("delivery_policy") or {})
            .get("production", {})
            .get("engine_gate"),
        )
    )

    submit_service: FactorSubmitService | None = None
    research_mode = (config.research_spec or {}).get("research_mode", "technical")
    # run 启动即确定的门禁调仓频率：随每条记忆落库（研究总结频率列的数据源）
    _gate_cfg = ((config.research_spec or {}).get("delivery_policy") or {}).get("production", {}).get("engine_gate") or {}
    run_freq_context = {
        "rebalance_freq": _gate_cfg.get("freq"),
        "research_mode": research_mode,
        "freq_source": "run_spec",
    }
    lib_path = (config.factorlib_path or factor_categories.production_dir(research_mode)).resolve()
    registry_path = config.registry_path or factor_categories.production_registry_path(research_mode)
    expr_dir = config.expr_dir or factor_categories.production_expr_dir(research_mode)
    submit_service = FactorSubmitService(
        service,
        factorlib_path=lib_path,
        registry_path=registry_path if Path(registry_path).is_absolute() else root / Path(registry_path),
        expr_dir=expr_dir if Path(expr_dir).is_absolute() else root / Path(expr_dir),
        repo_root=root,
        research_mode=research_mode,
        max_cs_corr=config.max_cs_corr,
    delivery_policy=(config.research_spec or {}).get("delivery_policy"),
    evaluation_policy=(config.research_spec or {}).get("evaluation_policy"),
    similar_top_k=config.similar_top_k,
        overwrite=config.ingest_overwrite,
    )

    # 冷门赛道骨架快照（run 启动一次性，run 内冻结；enabled=false -> None 零注入）
    try:
        from alphaagent.factor.mining.memory.cold_track import build_snapshot_for_run

        _crowd_snap = build_snapshot_for_run(
            config.research_spec or {},
            production_registry=registry_path,
            candidate_registry=(
                getattr(config, "candidate_registry_path", None)
                or factor_categories.candidate_registry_path(research_mode)
            ),
            repo_root=root,
        )
    except Exception as exc:  # noqa: BLE001 - 快照失败不阻断 run 启动
        print(
            "[cold_track] snapshot build failed (run continues): "
            f"{type(exc).__name__}: {str(exc)[:160]}"
        )
        _crowd_snap = None

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_jsonl = log_dir / f"run_{stamp}.jsonl"
    # 步骤日志：每一步（评估/门禁/审查/记忆）一行，落 steps.log + stdout 镜像
    from alphaagent.factor.mining.runlog import log_step, set_turn, setup_run_logger
    setup_run_logger(log_dir)
    if _crowd_snap:
        try:
            log_step(
                "cold_track.snapshot",
                f"signature={_crowd_snap.get('signature')} "
                f"n_skeletons={len(_crowd_snap.get('skeletons') or {})}",
            )
        except Exception:  # noqa: BLE001 - 日志失败不影响 run 启动
            pass
    artifact_dir = log_dir / f"artifacts_{stamp}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    factorlib_for_manifest = (config.factorlib_path or default_factorlib_path(root)).resolve()
    manifest = build_manifest(
        root=root,
        config=config,
        user_message=user_message,
        research_spec=config.research_spec or {},
        panel_path=ctx.panel_path,
        factorlib_path=factorlib_for_manifest,
        model=config.model,
    )
    (log_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    # v3-lite：记忆策略参数（research_spec.memory_policy）注入存储构造
    memory_policy = (config.research_spec or {}).get("memory_policy") or {}
    # env 紧急开关：ALPHA_MEMORY_HARD_BLOCK_DUPLICATES=0 临时关闭死路硬拦（不改代码回滚）
    _hard_block_env = os.environ.get("ALPHA_MEMORY_HARD_BLOCK_DUPLICATES")
    if _hard_block_env is not None:
        memory_policy["hard_block_duplicates"] = _hard_block_env.lower() in ("1", "true", "yes")
    # 总开关（消融 A1）：enabled=False → 零记忆探索（等价 research_memory_path=None），
    # 默认 True 不改行为；CLI 传空 memory 路径关闭时同样得到 None。
    _memory_enabled = bool(memory_policy.get("enabled", True))
    memory_store = (
        ResearchMemoryStore(
            research_memory_path,
            apv_tau_c=float(memory_policy.get("apv_tau_c") or APV_TAU_C_DEFAULT),
            apv_tau_v=float(memory_policy.get("apv_tau_v") or APV_TAU_V_DEFAULT),
            max_inject_chars=int(memory_policy.get("max_inject_chars") or 2400),
            hard_block_duplicates=bool(memory_policy.get("hard_block_duplicates") or False),
            dead_end_min_attempts=int(memory_policy.get("dead_end_min_attempts") or 3),
            edit_prior_hard_conf=float(memory_policy.get("edit_prior_hard_conf") or EDIT_PRIOR_HARD_CONF_DEFAULT),
            edit_prior_recommend_conf=float(memory_policy.get("edit_prior_recommend_conf") or EDIT_PRIOR_RECOMMEND_CONF_DEFAULT),
            edit_prior_veto_conf=float(memory_policy.get("edit_prior_veto_conf") or EDIT_PRIOR_VETO_CONF_DEFAULT),
            suggest_slots=int(memory_policy.get("suggest_slots") if memory_policy.get("suggest_slots") is not None else 2),
            enable_advisory_cache=bool(memory_policy.get("enable_advisory_cache", True)),
        )
        if research_memory_path is not None and _memory_enabled
        else None
    )
    workspace_dir = log_dir / f"agentscope_workspace_{stamp}"
    workspace = LocalWorkspace(workdir=str(workspace_dir))
    await workspace.initialize()

    factor_tools = FactorEvalTools(
        service, session_resp.session_id, submit_service=submit_service, memory_store=memory_store,
        focus_facets=getattr(config, "focus_facets", None),
        cognition_policy=(config.research_spec or {}).get("cognition_policy"),
        operator_policy=(config.research_spec or {}).get("operator_policy"),
        homogenization_policy=(config.research_spec or {}).get("homogenization_policy"),
        run_id=log_dir.name,
        cold_track_policy=(config.research_spec or {}).get("cold_track") or None,
        crowd_skeletons=_crowd_snap,
    )
    # 正交门策略（2026-12-18）：非研报模式没有 second gate，统一由 tools 携带，
    # _orthogonality_check 读取 active_only / allow_ortho_replacement / 倍数。
    factor_tools.orthogonality_policy = dict(
        (config.research_spec or {}).get("evaluation_policy") or {}
    )
    # OpenViking 冷路径长期记忆：run 启动检索跨 session 策略教训，注入 system prompt。
    # ov_store 实例保留到 run 结束复用（写回摘要 + 更新死路族）；失败静默，降级纯 SQLite。
    ov_store = None
    if bool((config.research_spec or {}).get("memory_policy", {}).get("enable_ov_long_term_memory", True)):
        try:
            from alphaagent.factor.mining.memory.ov_store import OVStore

            _ov_mp = (config.research_spec or {}).get("memory_policy", {})
            ov_store = OVStore(
                endpoint=_ov_mp.get("ov_endpoint", "http://127.0.0.1:1933"),
                inject_max_chars=int(_ov_mp.get("ov_inject_max_chars") or 2400),
            )
            ov_block = ov_store.retrieve_lessons(getattr(config, "focus_facets", None), research_mode, limit=5)
            if ov_block:
                log_step("ov_retrieve", f"chars={len(ov_block)}")
                extra_instructions = (extra_instructions + "\n" + ov_block).strip() if extra_instructions else ov_block
        except Exception as exc:  # noqa: BLE001
            log_step("ov_retrieve", "error", error=str(exc)[:200], level=logging.ERROR)
            ov_store = None

    system_prompt = build_system_prompt(
        include_operator_catalog=include_operator_catalog,
        extra_instructions=extra_instructions,
        label_col=ctx.label_col,
        include_fundamentals=ctx.include_fundamentals,
        panel_columns=session_resp.available_columns,
        population_max=config.population_max,
        research_spec=config.research_spec,
        asset_type=ctx.asset_type,
        focus_facets=getattr(config, "focus_facets", None),
        max_tool_calls_per_round=config.max_tool_calls_per_round,
        model_name=str(getattr(config, "model", "") or ""),
    )

    # Windows 控制台默认 GBK：模型/工具输出含 emoji 时会中断会话，统一转 UTF-8 容错。
    ensure_utf8_stream(sys.stdout)
    ensure_utf8_stream(sys.stderr)
    printer = ConsolePrinter(stream=sys.stderr) if verbose else None
    if printer is not None:
        printer.session_start(config.model, len(list_operator_names()))

    def _emit(event: str, payload: dict[str, Any]) -> None:
        record = {"ts": _now(), "event": event, **payload}
        if event == "tool_results":
            raw = json.dumps(json_safe(record.get("results", [])), ensure_ascii=False, default=str)
            if len(raw.encode("utf-8")) > 12_000:
                artifact_name = f"tool_results_{record.get('turn', 0)}_{hashlib.sha1(raw.encode()).hexdigest()[:10]}.json.gz"
                artifact_path = artifact_dir / artifact_name
                with gzip.open(artifact_path, "wt", encoding="utf-8") as artifact:
                    artifact.write(raw)
                record["results"] = [{
                    "tool_call_id": row.get("tool_call_id"),
                    "name": row.get("name"),
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "result_ref": str(artifact_path.relative_to(log_dir)),
                    "result_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                } for row in record.get("results", [])]
                record["results_externalized"] = True
        with log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(record), ensure_ascii=False, default=str) + "\n")
            f.flush()

    # ── Numba JIT 预热：在 Agent 启动前预编译慢算子，避免首次评估超时 ──
    _emit("jit_warmup_start", {"turn": 0})
    try:
        from alphaagent.dsl.core.jit_warmup import warmup_numba_jit
        warmup_results = warmup_numba_jit()
        _emit("jit_warmup_done", {"turn": 0, "results": warmup_results})
    except Exception as exc:
        _emit("jit_warmup_failed", {"turn": 0, "error": str(exc)})

    # ── 管道自检：Agent 开工前验证生产库/索引契约/evaluate/submit 全链路，
    #    快速失败而非让 LLM 中途反复重试同一基础设施错误（历史 run 一半时间
    #    浪费在 factorlib_not_initialized / MultiIndex.rows 的重复重试上）。──
    if submit_service is not None:
        from alphaagent.factor.mining.preflight import PreflightError, preflight_summary, run_preflight
        _emit("preflight_start", {"turn": 0})
        try:
            preflight = run_preflight(
                service=service,
                session_id=session_resp.session_id,
                submit_service=submit_service,
            )
            _emit("preflight_done", {"turn": 0, "checks": preflight.checks, "duration_s": preflight.duration_s})
            if printer is not None:
                printer.info(preflight_summary(preflight))
        except PreflightError as exc:
            _emit("preflight_failed", {"turn": 0, "error": str(exc)})
            if printer is not None:
                printer.error(f"启动自检失败，终止挖掘：\n{exc}")
            raise
        except Exception as exc:  # noqa: BLE001
            _emit("preflight_failed", {"turn": 0, "error": f"{type(exc).__name__}: {exc}"})
            raise

    started_at = _now()
    _emit("session_start", {
        "schema_version": 2,
        "run_id": log_dir.name,
        "started_at": started_at,
        "model": config.model,
        "max_turns": config.max_turns,
        "framework": "agentscope",
        "manifest": "run_manifest.json",
    })
    log_step(
        "run_start",
        f"run={log_dir.name} model={config.model}",
        train=f"{ctx.train_start}~{ctx.train_end}",
        val=f"{ctx.val_start}~{ctx.val_end}",
        label=ctx.label_col,
        panel=ctx.panel_path,
        mode=(config.research_spec or {}).get("research_mode"),
        max_turns=config.max_turns,
        max_parallel_eval=config.max_parallel_eval,
        memory_slots=(memory_store.suggest_slots if memory_store is not None else 0),
    )
    _emit("user_message", {"turn": 0, "content": user_message})

    # 写 run_meta.json：与 backend/alphaagent_service.save_meta 同 schema，
    # 让 CLI 直启的 run 也能被后端 hydrate_runs 恢复进前端任务列表。
    try:
        (log_dir / "run_meta.json").write_text(
            json.dumps(
                {
                    "run_id": log_dir.name,
                    "created_at": started_at,
                    "params": {
                        "user_message": user_message,
                        # 档位一并落盘：本文件会覆盖后端 start_run 写的 run_meta.json，
                        # 原来只留 user_message，导致后端重启后 hydrate 回来的 run 丢了
                        # 档位（页头无从判断是 technical 还是 report）。
                        "research_mode": (config.research_spec or {}).get("research_mode"),
                    },
                    "parent_run_id": None,
                    "title": user_message.strip().replace("\n", " ")[:32] or log_dir.name,
                    "archived": False,
                    "pinned": False,
                    # 代码身份（缺陷 OV / §70.286）：CLI / 监控直启的 run 不经过后端
                    # `AgentRun.save_meta`，这条路径是它们唯一的落盘口。四键形状恒定。
                    **code_identity(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    tool_call_rounds = 0
    outer_turn = 0
    tool_call_rows: list[dict[str, Any]] = []
    submit_records: list[dict[str, Any]] = []
    usage_total: dict[str, int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "calls": 0,
    }
    # 实时指标累计器：每个 usage / tool_results 节点发 metrics_snapshot 事件
    # （JSONL → SSE 直达前端实时面板），口径与 alphaagent.factor.mining.
    # run_metrics 的离线解析一致（脚本 alphaagent_metrics.py、API 同源）。
    from alphaagent.factor.mining.run_metrics import (
        build_metrics_snapshot,
        new_live_state,
        observe_event,
    )

    live_metrics = new_live_state(datetime.fromisoformat(started_at))

    def _emit_metrics_snapshot(turn: int) -> None:
        try:
            _emit("metrics_snapshot", {"turn": turn, **build_metrics_snapshot(live_metrics)})
        except Exception:  # 指标异常绝不阻断挖掘
            pass
    end_reason = "no_tool_calls"
    pending = user_message
    turn_limit = config.max_turns
    control_offset = 0

    def _compute_prompt_phase(turn: int, limit: int, spec: dict | None) -> str:
        """按 outer_turn 比例计算 prompt 注入阶段。

        - research_spec.prompt_policy.phase_mode == "auto" → 按比例分三段；
        - 否则 → "full"（默认，全量注入，向后兼容）。
        """
        policy = (spec or {}).get("prompt_policy") or {}
        mode = policy.get("phase_mode", "full")
        if mode != "auto" or limit < 3:
            return "full"
        ratios = policy.get("phase_ratio", [1 / 3, 1 / 3, 1 / 3])
        t1 = max(1, int(limit * ratios[0]))
        t2 = max(t1 + 1, int(limit * (ratios[0] + ratios[1])))
        if turn < t1:
            return "explore"
        elif turn < t2:
            return "deepen"
        else:
            return "deliver"

    def _review_emit(event: str, payload: dict[str, Any]) -> None:
        _emit(event, payload)
        if event != "reviewer_usage":
            return
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_input_tokens",
            "cache_creation_input_tokens",
        ):
            usage_total[key] += int(payload.get(key, 0) or 0)
        usage_total["calls"] += 1
        _emit("usage_total", {"turn": payload.get("turn", 0), **usage_total, "cache_hit_rate": _cache_hit_rate(usage_total)})
        observe_event(live_metrics, "usage", {"input_tokens": payload.get("input_tokens", 0) or 0,
                                              "output_tokens": payload.get("output_tokens", 0) or 0,
                                              "cache_input_tokens": payload.get("cache_input_tokens", 0) or 0})
        _emit_metrics_snapshot(payload.get("turn", 0))

    usage_bridge = UsageBridge()
    reviewer = (
        FactorReviewer(
            config=config,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            workspace=workspace,
            emit=_review_emit,
            usage_bridge=usage_bridge,
        )
        if config.enable_reviewer
        else None
    )

    agent = await create_mining_agent(
        config=config,
        system_prompt=system_prompt,
        factor_tools=factor_tools,
        workspace=workspace,
        api_key=api_key,
        base_url=base_url,
        extra_body=extra_body,
        reviewer=reviewer,
        interaction_policy=(config.research_spec or {}).get("interaction_policy"),
        usage_bridge=usage_bridge,
    )

    async def _recreate_agent():
        """重建挖掘 agent（丢弃会话历史）。

        毒 payload 恢复专用（2026-09-29）：模型偶发产出畸形工具参数 JSON，该轮历史
        被原样重放会让上游每次都判 400 Bad Request，重试同一 payload 无意义；重建
        会话后本轮可继续，而 run 级状态（已评估因子、记忆库、提交记录）都在 agent
        之外，不受影响。
        """
        return await create_mining_agent(
            config=config,
            system_prompt=system_prompt,
            factor_tools=factor_tools,
            workspace=workspace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            reviewer=reviewer,
            interaction_policy=(config.research_spec or {}).get("interaction_policy"),
            usage_bridge=usage_bridge,
        )

    def _take_control_messages() -> list[str]:
        nonlocal control_offset
        if control_file is None or not control_file.exists():
            return []
        messages: list[str] = []
        try:
            with control_file.open("r", encoding="utf-8") as handle:
                handle.seek(control_offset)
                lines = handle.readlines()
                control_offset = handle.tell()
        except OSError:
            return []
        for line in lines:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = item.get("content") if isinstance(item, dict) else None
            if isinstance(content, str) and content.strip():
                messages.append(content.strip())
        return messages

    # 研报阶段跨作用域传递：`_rag_phase` 是嵌套函数 _dynamic_memory_context() 的局部量，
    # 外层（while 循环）读不到；用这个 dict 把它带出来（2026-09-30 review 修：原先在外层
    # 直接引用 `_rag_phase` 会 NameError，report 模式 run 第一轮即崩）。
    _report_phase_box: dict[str, Any] = {}

    def _dynamic_memory_context() -> str:
        """Retrieve compact evidence at every outer turn, not only at startup."""
        if memory_store is None:
            return ""
        policy = (config.research_spec or {}).get("memory_policy") or {}
        limit = int(policy.get("dynamic_retrieve_limit", 6))
        if limit <= 0:
            return ""

        from alphaagent.factor.mining.memory.expressions import facet_allowed_scope

        query = memory_store.query_for_attempts(
            user_message,
            tool_call_rows,
            max_recent_attempts=8,
            max_expression_chars=1200,
        )
        # 数据面聚焦（用户多选）：与多样性块互斥——用户显式指定的数据面优先，
        # 聚焦生效时不再注入"去探索其他面"的自动多样性引导。
        focus = getattr(config, "focus_facets", None) or []
        facet_scope = facet_allowed_scope(focus) if focus else None
        facet_required = {str(f) for f in focus} or None
        # M3 记忆父本屏蔽（spec §5.2）：冷门赛道实验模式（cold_track.enabled=true 且
        # 骨架已生成）时，注入证据块不展示拥挤族强者表达式——切断套壳回归路径；
        # 默认/关闭时 crowd_filter=None，黄金基线零改动。
        crowd_filter = None
        try:
            _cold = (config.research_spec or {}).get("cold_track") or {}
            if _cold.get("enabled") and _crowd_snap and _crowd_snap.get("crowd_families"):
                crowd_filter = set(_crowd_snap["crowd_families"])
        except Exception:  # noqa: BLE001 - 屏蔽失败按基线（零改动）
            crowd_filter = None
        block = memory_store.context_for(
            query,
            limit=limit,
            include_rejected=bool(policy.get("include_rejected_paths", True)),
            prefer_orthogonal=bool(policy.get("prefer_orthogonal_to_approved", True)),
            include_expression=bool(policy.get("include_expression", True)),
            max_expression_chars=int(policy.get("max_expression_chars", 320)),
            enable_factor_retrieval=bool(policy.get("enable_factor_retrieval", False)),
            enable_edit_patterns=bool(policy.get("enable_edit_patterns", False)),
            enable_experience_block=bool(policy.get("enable_experience_block", True)),
            enable_saturation_block=bool(policy.get("enable_saturation_block", True)),
            enable_yield_block=bool(policy.get("enable_yield_block", True)),
            enable_diversity_block=bool(policy.get("enable_diversity_block", True)),
            enable_structure_stats_block=bool(policy.get("enable_structure_stats_block", True)),
            enable_operator_diversity_block=bool(policy.get("enable_operator_diversity_block", True)),
            recent_batch=None if focus else [
                {"expression": r.get("expression")}
                for r in tool_call_rows[-8:]
                if r.get("expression")
            ] or None,
            all_attempts=tool_call_rows or None,
            facet_scope=facet_scope,
            facet_required=facet_required,
            crowd_filter=crowd_filter,
        )
        # 数据面聚焦（用户多选）：每轮追加聚焦提醒，持续引导数据面方向。
        if focus:
            facets_exprs = [
                r.get("expression") for r in tool_call_rows[-8:] if r.get("expression")
            ]
            from alphaagent.factor.mining.memory.expressions import expr_facets

            touched = set()
            for e in facets_exprs:
                touched |= expr_facets(e)
            off_focus = [f for f in focus if f not in touched]
            lines = [
                "",
                "### 数据面聚焦指令（用户指定，持续生效）",
                f"聚焦面: {'、'.join(focus)}。",
            ]
            if len(focus) >= 2:
                lines.append(
                    "- 本轮优先构造同时触及 ≥2 个聚焦面的融合因子"
                    "（CS_GROUP_RANK 分组条件 / DIVERGENCE_RANK 分歧 / GATED_SIGNAL 门控 / "
                    "CS_RESIDUALIZE 正交残差 / DIVIDE 比值；禁止 MULTIPLY——默认 spec 直接拦截，"
                    "历史 106 次尝试仅 5.7% 过线、85% 被拒）。"
                )
                lines.append(
                    "- ⚠ 融合算子必须随调用传 interaction 契约，缺参即被拒（实测高频错误）：\n"
                    "  DIVERGENCE_RANK 示例：interaction={\"interaction_type\":\"divergence_signal\","
                    " \"base_signal\":\"量能冲击\", \"condition_signal\":\"价格滞涨\", "
                    "\"economic_mechanism\":\"放量滞涨=出货分歧，看空\"}\n"
                    "  GATED_SIGNAL 示例：interaction={\"interaction_type\":\"gated_signal\","
                    " \"base_expr\":\"<基础信号表达式>\", \"condition_expr\":\"<条件表达式>\", "
                    "\"expected_subgroup_pattern\":\"高条件组更强\", \"ablation_required\":true}\n"
                    "  链式结构（分歧→门控→平滑）只需一个契约：interaction_type 填表达式"
                    "末位结构算子（末位算子定义输出结构），economic_mechanism 描述整条链的机制。"
                )
            else:
                lines.append(
                    "- 本轮表达式应触及该面的算子或数据列（单面聚焦，不要求跨面融合）。"
                    "使用结构算子（CS_GROUP_RANK/GATED_SIGNAL/CS_RESIDUALIZE/DIVERGENCE_RANK/PIECEWISE_STATE）"
                    "时必须随调用传 interaction 契约：{interaction_type, base_signal, condition_signal, "
                    "economic_mechanism(≥20字)}——未传会自动补占位并警告，机制描述请显式写。"
                )
            lines.append(
                "- 硬性锁定：上下文已按聚焦面裁剪（字段表/示例/历史证据里的未选面内容已隐藏），"
                "唯一可用列见系统提示「数据面聚焦」板块的白名单；触达未选面列/算子或完全未触及"
                "聚焦面 = 越界，evaluate/submit 会直接 facet_lock_violation 拦截（不执行），按报错重写即可。"
            )
            if off_focus:
                lines.append(f"- 聚焦面 {'、'.join(off_focus)} 至今未出现在任何尝试中，本轮必须至少给出 1 条触及它的表达式。")
            block = f"{block}\n{chr(10).join(lines)}" if block else "\n".join(lines).lstrip("\n")

        eff_block = _efficiency_self_check(live_metrics, tool_call_rows)
        if eff_block:
            block = f"{block}\n\n{eff_block}" if block else eff_block

        # R4 方案：研报研究问题队列驱动（RDAgent 范式）+ 每轮动态关联 R3 文献 RAG 召回
        spec = getattr(config, "research_spec", None) or {}
        report_policy = spec.get("report_policy") or {}
        current_question = None
        sid = getattr(session_resp, "session_id", None) if 'session_resp' in locals() or 'session_resp' in globals() else None
        if bool(report_policy.get("enable_question_queue", True)):
            try:
                from alphaagent.factor.mining.agent.question_queue import (
                    get_question_for_turn,
                    render_question_task,
                )

                # 本 run 实际可用列（会话面板）——课题字段门控的唯一真源：纯缺列题跳过、
                # 部分缺列题保留并注入缺列提示（2026-09-28，见 docs/specs/alphaagent_question_field_gate_spec.md）
                _available_fields = list(getattr(session_resp, "available_columns", None) or [])
                _q_stats: dict[str, Any] = {}
                _report_phase_from_state = None
                # 注意：函数后面才 `from ...report_channels import report_flow_enabled`，
                # 在本函数内该名字是局部变量——此处必须用别名导入，否则 UnboundLocalError
                # 会被下面的宽泛 except 吞掉（2026-09-29 实测：题面/状态机整块被跳过）。
                from alphaagent.factor.mining.report_channels import (
                    report_flow_enabled as _report_flow_enabled,
                )

                if _report_flow_enabled(spec):
                    # 研报模式（Phase 2）：走课题状态机——复现 1 轮 + 锁定 N 轮发散，
                    # 跨 run 累积；其他模式仍用原有逐轮推进逻辑。
                    from alphaagent.factor.mining.agent.question_queue import (
                        load_question_queue,
                    )
                    from alphaagent.factor.mining.agent.question_state import (
                        select_question,
                    )
                    from alphaagent.factor.mining.report_channels import (
                        reproduce_lock_rounds,
                    )

                    _q, _report_phase_from_state = select_question(
                        str(getattr(config, "research_mode", "report") or "report"),
                        load_question_queue(spec) or [],
                        lock_rounds=reproduce_lock_rounds(spec),
                        max_attempts=int(report_policy.get("reproduce_max_attempts", 2)),
                    )
                    if _q is not None:
                        # 状态机选出的题**优先**（复现/发散必须锁在同一课题上）。
                        # 这里只借 get_question_for_turn 做字段门控**统计**，绝不用它替换课题
                        # ——2026-09-30 实测：替换后发散轮题号会漂到下一题（RQ_712 → RQ_713），
                        # 变成"复现完就换题"，'围绕复现版发散'名存实亡。
                        _gate_stats: dict[str, Any] = {}
                        try:
                            get_question_for_turn(
                                outer_turn, spec=spec, focus_facets=getattr(config, "focus_facets", None),
                                session_id=sid, available_fields=_available_fields, stats=_gate_stats,
                            )
                        except Exception:  # noqa: BLE001
                            _gate_stats = {}
                        current_question = _q
                        _q_stats.update(_gate_stats)
                        log_step(
                            "report_state_machine",
                            f"turn={outer_turn} qid={(current_question or {}).get('question_id')} "
                            f"phase={_report_phase_from_state}",
                        )
                    else:
                        current_question = None
                else:
                    current_question = get_question_for_turn(
                        outer_turn,
                        spec=spec,
                        focus_facets=getattr(config, "focus_facets", None),
                        session_id=sid,
                        available_fields=_available_fields,
                        stats=_q_stats,
                        # 连续锚失败护栏：本 run 内已放弃的课题（run 级，不影响其它 run）
                        exclude_qids=getattr(factor_tools, "_anchor_blocked_qids", None),
                    )
                if _q_stats:
                    log_step(
                        "question_gate",
                        f"qid={(current_question or {}).get('question_id')} "
                        f"status={_q_stats.get('status')} scanned={_q_stats.get('scanned')}",
                        missing=",".join(_q_stats.get("missing") or []) or "-",
                        available_cols=len(_available_fields),
                    )
                if current_question:
                    q_task = render_question_task(
                        current_question,
                        missing_fields=_q_stats.get("missing") or [],
                        spec=spec,
                    )
                    if q_task:
                        block = f"{block}\n\n{q_task}" if block else q_task
            except Exception as _e:
                logging.warning("研报问题队列获取异常（失败静默）: %s", _e)

        # 研报模式网关：**放在 try 之外**，确保永远被设置（原先在 try 内，
        # 任何异常都被"失败静默"吞掉 → 判定侧读到空字典 → 复现永不通过）。
        # 全部用别名导入：本函数后面还 import 了同名的 report_flow_enabled 等，
        # 直接用原名会触发 UnboundLocalError（2026-09-30 实测 report 模式 run 直接崩）。
        from alphaagent.factor.mining.report_channels import (
            diverge_parent_required as _dpr,
            lineage_parent_autofill as _lpa,
            report_flow_enabled as _rfe,
            reproduce_lock_rounds as _rlr,
            reproduce_of_required as _ror,
            resolve_report_phase as _rrp,
            set_run_gate as _srg,
        )

        if _rfe(spec):
            try:
                from alphaagent.factor.mining.agent.question_state import (
                    reproduce_factor_of as _rfo,
                )

                _rm = str(getattr(config, "research_mode", "report") or "report")
                _qid2 = str((current_question or {}).get("question_id") or "")
                _g2 = {
                    "required": _ror(spec),
                    "phase": locals().get("_report_phase_from_state") or _rrp(spec, outer_turn),
                    "qid": _qid2,
                    "mode": _rm,
                    "lock_rounds": _rlr(spec),
                    "diverge_parent": _dpr(spec),
                    "parent_name": _rfo(_rm, _qid2),
                    "parent_autofill": _lpa(spec),
                }
                # `turn_phase` = **本轮任务实际所属阶段**：`phase` 会被 `_dispatch` 在复现过线时
                # 翻成 diverge（推进后续轮），但本轮题面仍是复现。豁免/缓存这类"按轮"判定必须
                # 读 turn_phase（2026-10-04 实测：读 phase 会让复现轮的已知死路豁免失效 6 次）。
                _g2["turn_phase"] = _g2["phase"]
                try:
                    factor_tools.report_reproduce_gate = _g2
                except Exception:  # noqa: BLE001
                    pass
                _srg(_g2)
            except Exception as _eg:  # noqa: BLE001
                logging.warning("研报模式网关设置失败: %s", _eg)

        # R3 方案每轮动态联动：如果启用了 RAG，每轮根据当前派发的具体课题动态检索最相关研报段落注入
        from alphaagent.factor.mining.report_channels import report_rag_enabled

        from alphaagent.factor.mining.report_channels import (
            diverge_parent_required,
            lineage_parent_autofill,
            reproduce_lock_rounds,
            reproduce_of_required,
            report_flow_enabled,
            resolve_report_phase,
        )

        _rag_phase = locals().get("_report_phase_from_state") or resolve_report_phase(spec, outer_turn)
        _report_phase_box["phase"] = _rag_phase   # 供外层按阶段装配系统提示词
        _report_phase_box["qid"] = str((current_question or {}).get("question_id") or "")
        # ── 研报模式 Phase 1：复现阶段注入「复现题面」并把硬门禁状态挂到 tools ──
        if report_flow_enabled(spec) and current_question:
            _qid = str(current_question.get("question_id") or "")
            if _rag_phase == "reproduce":
                from alphaagent.factor.mining.agent.question_queue import (
                    find_card_for_question,
                    render_reproduce_task,
                )

                _card = find_card_for_question(current_question)
                _evidence = ""
                try:  # 复现阶段也拉一次"该课题对应研报"的原文片段（含公式），作为复现依据
                    from alphaagent.factor.mining.memory.ov_store import OVStore

                    _store = OVStore(endpoint=report_policy.get("ov_endpoint", "http://127.0.0.1:1933"),
                                     inject_max_chars=1000)
                    _qtext = (f"{current_question.get('topic', '')} "
                              f"{(_card or {}).get('source', {}).get('title', '') if _card else ''} "
                              f"{current_question.get('hypothesis', '')}")
                    _evidence = _store.retrieve_report_knowledge(
                        focus_facets=getattr(config, "focus_facets", None),
                        research_mode=getattr(config, "research_mode", "report"),
                        query_text=_qtext, limit=2, max_chars=1000,
                    ) or ""
                except Exception:  # noqa: BLE001
                    _evidence = ""
                # §7：把抽取侧的"本报告因子清单"接进复现题面（只读 jsonl + 渲染，不改判定）。
                # 字段可用性过滤用本 run 真实可用列（题面不得承诺未载入的字段）。
                _rep_task = render_reproduce_task(
                    current_question, spec, card=_card, evidence=_evidence,
                    available_fields=locals().get("_available_fields") or [],
                )
                if _rep_task:
                    block = f"{block}\n\n{_rep_task}" if block else _rep_task
                    log_step("report_reproduce_task", f"turn={outer_turn} qid={_qid} chars={len(_rep_task)} card={(_card or {}).get('card_id') or '-'} evidence={len(_evidence)} factor_block={'yes' if '本报告因子清单' in _rep_task else 'no'}")
            if _rag_phase == "diverge":
                try:
                    from alphaagent.factor.mining.agent.question_queue import render_diverge_task
                    from alphaagent.factor.mining.agent.question_state import (
                        reproduce_detail_of,
                        reproduce_factor_of,
                    )

                    _rmode = str(getattr(config, "research_mode", "report") or "report")
                    from alphaagent.factor.mining.agent.question_queue import (
                        find_card_for_question,
                    )

                    from alphaagent.factor.mining.agent.question_state import (
                        reproduce_profile_of as _rprof,
                    )

                    _div = render_diverge_task(
                        current_question,
                        reproduce_factor_of(_rmode, _qid),
                        parent_detail=reproduce_detail_of(_rmode, _qid),
                        card=find_card_for_question(current_question),
                        parent_profile=_rprof(_rmode, _qid),
                    )
                    if _div:
                        block = f"{block}\n\n{_div}" if block else _div
                        log_step("report_diverge_task", f"turn={outer_turn} qid={_qid} chars={len(_div)}")
                except Exception:  # noqa: BLE001
                    pass
            try:
                # 2026-09-30 review 修：原代码依赖发散分支里 import 的
                # `reproduce_factor_of`；复现轮（_rag_phase == "reproduce"）不进那个分支 →
                # NameError 被 `except Exception: pass` 吞掉 → 网关静默不更新。此处显式导入。
                from alphaagent.factor.mining.agent.question_state import (
                    reproduce_factor_of as _rfo_of,
                )
                from alphaagent.factor.mining.report_channels import set_run_gate

                _gate_state = {
                    "required": reproduce_of_required(spec),
                    "phase": _rag_phase,
                    "qid": _qid,
                    "mode": str(getattr(config, "research_mode", "report") or "report"),
                    "lock_rounds": reproduce_lock_rounds(spec),
                    "diverge_parent": diverge_parent_required(spec),
                    "parent_name": _rfo_of(
                        str(getattr(config, "research_mode", "report") or "report"), _qid
                    ),
                    # 2026-10-03 血统自动补全开关（漏传 parent_factor 时按阶段补齐）
                    "parent_autofill": lineage_parent_autofill(spec),
                    # 本轮任务实际阶段（`phase` 会在复现过线时被翻成 diverge，见上面 _g2 注释）
                    "turn_phase": _rag_phase,
                    # 判定侧需要但工具对象上没有的配置（2026-10-01 修）：`self.report_policy`
                    # 全仓从未被赋值 → 复现判定读不到 report_policy，保真度门槛被**静默跳过**
                    # （本夜实测 0 条 report_fidelity_check），reproduce_min_abs_ic/icir 也一直
                    # 吃硬编码默认。随网关（判定侧唯一可靠通道）传递。
                    "reproduce_min_abs_ic": report_policy.get("reproduce_min_abs_ic", 0.010),
                    "reproduce_min_icir": report_policy.get("reproduce_min_icir", 0.10),
                    "reproduce_shape_requirement": report_policy.get(
                        "reproduce_shape_requirement", "strong_side"
                    ),
                    "reproduce_fidelity": report_policy.get("reproduce_fidelity"),
                    "factor_records_file": report_policy.get("factor_records_file"),
                    "question_queue_file": report_policy.get("question_queue_file"),
                    "inject_factor_records": report_policy.get("inject_factor_records", True),
                    # 2026-10-03 连续锚失败护栏：阈值随网关传递（判定侧 `_effective_report_policy`
                    # 只带网关键，工具对象上没有 spec → 不传则护栏恒关，实测已踩）
                    "anchor_block_skip_threshold": int(
                        report_policy.get("anchor_block_skip_threshold", 8) or 0
                    ),
                    # 2026-10-02 P5 收口：正交门阈值随网关传递（工具对象上没有 spec）
                    "orthogonality_max_corr": (
                        (spec.get("evaluation_policy") or {}).get("orthogonality_max_corr", 0.7)
                    ),
                    "orthogonality_scope": (
                        (spec.get("evaluation_policy") or {}).get("orthogonality_scope", "active_only")
                    ),
                    "allow_ortho_replacement": bool(
                        (spec.get("evaluation_policy") or {}).get("allow_ortho_replacement", False)
                    ),
                    "ortho_replacement_min_val_ratio": float(
                        (spec.get("evaluation_policy") or {}).get("ortho_replacement_min_val_ratio", 1.15)
                    ),
                }
                factor_tools.report_reproduce_gate = _gate_state
                set_run_gate(_gate_state)   # 判定侧唯一可靠通道
                # 复现版因子名也带出：发散阶段的记忆推荐若指向"本课题复现版"是**合法**的
                # （名字常不含课题号，如 `amtcap120_x_prem20_x_prem10q4_rank_med`），
                # 只按 qid 过滤会误杀 → 一起交给 filter_lineage_recs 判定。
                _report_phase_box["parent_name"] = str(_gate_state.get("parent_name") or "")
            except Exception as _gate_err:  # noqa: BLE001
                # 原为静默 pass：失败后判定侧会读到上一轮网关 → fail-open 且无任何痕迹
                logging.warning("研报模式第二网关设置失败（判定侧可能读到旧网关）: %s", _gate_err)
        if report_rag_enabled(spec, phase=_rag_phase) and current_question:
            try:
                from alphaagent.factor.mining.memory.ov_store import OVStore
                _endpoint = report_policy.get("ov_endpoint", "http://127.0.0.1:1933")
                _budget = int(report_policy.get("report_rag_max_chars", 1200))
                _top_k = int(report_policy.get("report_rag_top_k", 2))
                _store = OVStore(endpoint=_endpoint, inject_max_chars=_budget)
                q_text = f"{current_question.get('topic', '')} {current_question.get('hypothesis', '')}"
                q_rag_block = _store.retrieve_report_knowledge(
                    focus_facets=getattr(config, "focus_facets", None),
                    # research_mode 默认值必须与全文件其余位置一致（"report"）：原为
                    # "technical"，config.research_mode 缺失时会查错索引，RAG 命中为空
                    # （2026-09-30 review 修）。
                    research_mode=getattr(config, "research_mode", "report"),
                    query_text=q_text,
                    limit=_top_k,
                    max_chars=_budget,
                )
                if q_rag_block:
                    block = f"{block}\n\n{q_rag_block}" if block else q_rag_block
                    log_step("report_rag_dynamic", f"turn={outer_turn} qid={current_question.get('question_id')} chars={len(q_rag_block)}")
            except Exception as _re:
                logging.warning("本轮动态研报 RAG 检索异常（失败静默）: %s", _re)

        return block

    def _queued_prompt(messages: list[str]) -> str:
        return "用户在当前研究会话追加了指令，请优先结合已有评估结果执行：\n" + "\n\n".join(messages)

    while outer_turn < turn_limit:
        # ── 分阶段动态注入：按 outer_turn 比例切换 prompt_phase ──
        _phase = _compute_prompt_phase(outer_turn, turn_limit, config.research_spec)
        if _phase != getattr(agent, "_current_prompt_phase", None):
            _new_prompt = build_system_prompt(
                include_operator_catalog=include_operator_catalog,
                extra_instructions=extra_instructions,
                label_col=ctx.label_col,
                include_fundamentals=ctx.include_fundamentals,
                panel_columns=session_resp.available_columns,
                population_max=config.population_max,
                research_spec=config.research_spec,
                asset_type=ctx.asset_type,
                focus_facets=getattr(config, "focus_facets", None),
                prompt_phase=_phase,
                max_tool_calls_per_round=config.max_tool_calls_per_round,
                model_name=str(getattr(config, "model", "") or ""),
                report_phase=_report_phase_box.get("phase"),
            )
            if hasattr(agent, "_system_prompt"):
                agent._system_prompt = _new_prompt
                agent._current_prompt_phase = _phase
                # steps.log 统一出口（runlog.log_step 自带异常吞噬；不要裸用 logger 全局，
                # 本模块未定义 logger——曾经导致 run 第一轮 phase 切换即 NameError 崩溃）
                log_step("prompt_phase", f"turn={outer_turn} phase={_phase}")
                _emit("prompt_phase", {"turn": outer_turn, "phase": _phase})

        if outer_turn == 0:
            # 清空批次历史，避免跨 run 污染
            FactorEvalTools._batch_history.clear()
        if reviewer is not None:
            reviewer.current_turn = outer_turn
        if printer is not None:
            printer.turn(outer_turn)

        observer = MiningStreamObserver(printer=printer, emit=_emit, turn=outer_turn, usage_bridge=usage_bridge)
        set_turn(outer_turn)
        log_step("turn_start", "")

        def _on_stream_emit(event: str, payload: dict[str, Any]) -> None:
            _emit(event, payload)
            if event in ("agent_thinking", "usage"):
                observe_event(live_metrics, event, payload)
            if event == "usage":
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_input_tokens",
                    "cache_creation_input_tokens",
                ):
                    usage_total[key] += int(payload.get(key, 0) or 0)
                usage_total["calls"] += 1
                _emit("usage_total", {"turn": outer_turn, **usage_total, "cache_hit_rate": _cache_hit_rate(usage_total)})
                _emit_metrics_snapshot(outer_turn)
            if event != "tool_results":
                return
            observe_event(live_metrics, "tool_results", payload)
            for row in payload.get("results") or []:
                res = row.get("result") if isinstance(row.get("result"), dict) else {}
                args_raw = row.get("arguments_raw")
                args_obj: dict[str, Any] = {}
                if isinstance(args_raw, dict):
                    args_obj = args_raw
                elif isinstance(args_raw, str):
                    try:
                        parsed_args = json.loads(args_raw)
                        args_obj = parsed_args if isinstance(parsed_args, dict) else {}
                    except json.JSONDecodeError:
                        args_obj = {}
                args_hash = canonical_hash(args_raw or "")
                summary_metrics = res.get("summary") if isinstance(res.get("summary"), dict) else {}
                if not summary_metrics.get("ic"):
                    metrics = res.get("metrics") if isinstance(res.get("metrics"), dict) else {}
                    cross_sectional = metrics.get("cross_sectional_core")
                    if isinstance(cross_sectional, dict) and cross_sectional:
                        summary_metrics = cross_sectional
                    elif "ic" in metrics:
                        summary_metrics = metrics
                sim_obj = res.get("similarity") if isinstance(res.get("similarity"), dict) else {}
                top_neighbors = sim_obj.get("top_neighbors") if isinstance(sim_obj.get("top_neighbors"), list) else []
                memory_entry = None
                if memory_store is not None:
                    memory_entry = memory_store.record_tool_result(
                        run_id=log_dir.name,
                        row=row,
                        run_freq_context=run_freq_context,
                        enable_sspm_write=bool(memory_policy.get("enable_sspm_write", True)),
                    )
                tool_call_rows.append(
                    {
                        "turn": outer_turn,
                        "tool_call_id": row.get("tool_call_id"),
                        "name": row.get("name"),
                        "arguments_sha256": args_hash,
                        "elapsed_seconds": row.get("elapsed_seconds"),
                        "ok": bool(res.get("ok")),
                        "factor_name": args_obj.get("factor_name"),
                        "expression": args_obj.get("multi_line_expr") or "",
                        "expression_sha256": canonical_hash(args_obj.get("multi_line_expr")) if args_obj.get("multi_line_expr") else None,
                        "split": res.get("split"),
                        # 系统自动 val（force_val_on_promising）的验证结果嵌在本条 train 评估里。
                        # 单独记下来，供漏斗统计"实际经过样本外验证"的覆盖——2026-10-01 整夜实测：
                        # run jsonl 里 val_verification 出现 29 次，而旧口径只统计 LLM 显式
                        # eval_on_val_set（3 次），train_to_val_rate 被低估到 2.1%。
                        "auto_val_verified": isinstance(res.get("val_verification"), dict),
                        "auto_val_passed": (
                            bool((res.get("val_verification") or {}).get("passed"))
                            if isinstance(res.get("val_verification"), dict) else None
                        ),
                        "metrics": {key: summary_metrics.get(key) for key in ("ic", "icir", "rank_ic", "factor_coverage", "coverage") if summary_metrics.get(key) is not None},
                        "error_type": res.get("error_type"),
                        "error": str(res.get("error") or res.get("skipped_reason") or "")[:500],
                        "max_corr": sim_obj.get("max_abs_corr"),
                        "correlated_with": (
                            (top_neighbors[0].get("factor_id") or top_neighbors[0].get("factor_name"))
                            if top_neighbors and isinstance(top_neighbors[0], dict) else None
                        ),
                        "stored": bool(res.get("stored")),
                        "candidate_stored": bool(res.get("candidate_stored")),
                        "fail_detail": memory_entry.get("fail_detail") if memory_entry else None,
                        "verdict": memory_entry.get("verdict") if memory_entry else None,
                        "conclusion": memory_entry.get("conclusion") if memory_entry else None,
                    }
                )
                if row.get("name") == "submit_factor":
                    submit_records.append(
                        submit_record(
                            turn=outer_turn,
                            arguments_raw=row.get("arguments_raw"),
                            result=res,
                        )
                    )
                if row.get("name") == "submit_factor":
                    log_step(
                        "submit_result",
                        str(args_obj.get("factor_name") or "?"),
                        verdict=(memory_entry or {}).get("verdict") if memory_entry else None,
                        stored=bool(res.get("stored")),
                        candidate=bool(res.get("candidate_stored")),
                        skipped=str(res.get("skipped_reason") or "") or None,
                        error=str(res.get("error_type") or "") or None,
                        elapsed=row.get("elapsed_seconds"),
                    )
                elif row.get("name") in ("evaluate_factor", "eval_on_train_set", "eval_on_val_set"):
                    # 三段耗时（engine.timing_ms）+ 最慢算子（operator_timing）：
                    # dsl=DSL 求值 / tf=transforms 预处理 / mtc=metrics 指标计算，
                    # 用于定位单因子评估 55-83s 的耗时分布。
                    timing_obj = res.get("timing_ms") if isinstance(res.get("timing_ms"), dict) else {}
                    op_timing = res.get("operator_timing") if isinstance(res.get("operator_timing"), dict) else {}
                    top_op, top_op_s = None, None
                    if op_timing:
                        try:
                            _ranked = sorted(
                                ((str(k), float(v.get("total_s") or 0)) for k, v in op_timing.items()),
                                key=lambda kv: -kv[1],
                            )
                            if _ranked:
                                top_op, _top_s = _ranked[0]
                                top_op_s = round(_top_s, 2)
                        except (TypeError, ValueError):
                            top_op, top_op_s = None, None
                    log_step(
                        "evaluate",
                        f"{row.get('name')} {args_obj.get('factor_name') or '?'}",
                        split=res.get("split"),
                        ic=summary_metrics.get("ic"),
                        icir=summary_metrics.get("icir"),
                        rank_ic=summary_metrics.get("rank_ic"),
                        cov=summary_metrics.get("factor_coverage", summary_metrics.get("coverage")),
                        verdict=(memory_entry or {}).get("verdict") if memory_entry else None,
                        err=res.get("error_type"),
                        elapsed=row.get("elapsed_seconds"),
                        dsl_ms=timing_obj.get("dsl_eval_ms"),
                        tf_ms=timing_obj.get("transforms_ms"),
                        mtc_ms=timing_obj.get("metrics_ms"),
                        slow_op=top_op,
                        slow_op_s=top_op_s,
                    )
                else:
                    log_step(
                        "tool",
                        str(row.get("name") or "?"),
                        err=res.get("error_type"),
                        elapsed=row.get("elapsed_seconds"),
                    )
                if memory_entry is not None:
                        _emit(
                            "research_memory_updated",
                            {
                                "turn": outer_turn,
                                "factor_name": memory_entry["factor_name"],
                                "verdict": memory_entry["verdict"],
                                "conclusion": memory_entry["conclusion"],
                            },
                        )
                _emit_metrics_snapshot(outer_turn)

        observer.emit = _on_stream_emit
        _emit_metrics_snapshot(outer_turn)

        if outer_turn > 0 or pending != user_message:
            _emit("user_message", {"turn": outer_turn, "content": pending})

        turn_memory = _dynamic_memory_context()
        # 研报模式：系统提示词的知识通道按**本轮实际阶段**装配。阶段由上面的状态机在
        # _dynamic_memory_context() 内算出（经 _report_phase_box 带出），与上一次装配
        # 不同则重建一次——否则发散轮会按复现阶段装配知识通道（mechanism_cards 而非
        # report_rag）（2026-09-30 review 修 #7；注意必须放在本函数调用**之后**）。
        _turn_phase = _report_phase_box.get("phase")
        if _turn_phase and _turn_phase != getattr(agent, "_current_report_phase", None):
            try:
                _phase_prompt = build_system_prompt(
                    include_operator_catalog=include_operator_catalog,
                    extra_instructions=extra_instructions,
                    label_col=ctx.label_col,
                    include_fundamentals=ctx.include_fundamentals,
                    panel_columns=session_resp.available_columns,
                    population_max=config.population_max,
                    research_spec=config.research_spec,
                    asset_type=ctx.asset_type,
                    focus_facets=getattr(config, "focus_facets", None),
                    prompt_phase=getattr(agent, "_current_prompt_phase", _phase),
                    max_tool_calls_per_round=config.max_tool_calls_per_round,
                    model_name=str(getattr(config, "model", "") or ""),
                    report_phase=_turn_phase,
                )
                if hasattr(agent, "_system_prompt"):
                    agent._system_prompt = _phase_prompt
                    # 只有真的写进 agent 才推进跟踪标记，否则下一轮会被判为"已装配"而跳过
                    # 重建（第二轮 review 修：原先无条件赋值）。
                    agent._current_report_phase = _turn_phase
                    log_step("report_phase_prompt", f"turn={outer_turn} phase={_turn_phase} rebuilt=yes")
            except Exception as _rp_err:  # noqa: BLE001
                logging.warning("研报阶段系统提示词重建失败（知识通道可能仍按 reproduce 装配）: %s", _rp_err)
        agent_prompt = pending
        if turn_memory:
            agent_prompt = f"{turn_memory}\n\n# 当前研究任务 / 最新反馈\n{pending}"
            retrieved_count = sum(
                1 for line in turn_memory.splitlines() if line.startswith("- [")
            )
            _emit("research_memory_retrieved", {
                "turn": outer_turn,
                "entry_count": retrieved_count,
                "recent_attempt_count": len(tool_call_rows),
                # 注入块审计字段：block_chars=记忆块长度；preview 含经验/证据段
                # 开头（user_message 事件只记 pending，从这里看每轮实际注入了什么）
                "block_chars": len(turn_memory),
                "block_preview": turn_memory[:400],
            })
            log_step("memory_retrieve", f"entries={retrieved_count} chars={len(turn_memory)}")

        user_msg = UserMsg(name="user", content=agent_prompt)
        # 传输错误重试（2026-09-10）：agentscope 的重试只包 _call_api 发起阶段，
        # 流式响应消费中途的断连（CC Switch 链路 RemoteProtocolError/incomplete
        # chunked read）直达 run 循环终结整个挖掘。此处兜底：传输类异常重发同
        # 一轮调用（最多 3 次）；半截响应未完成工具链，最坏情况是上下文多一条
        # 截断 assistant 消息，远好于 run 直接报废。
        transport_attempts = 0
        poison_attempts = 0  # 毒 payload（请求体非法）恢复次数；见 is_payload_poison_error
        had_tools = False  # 兜底初始化：模型调用失败(如 429 配额)直接走 error 终态，避免 UnboundLocalError
        while True:
            try:
                had_tools = await stream_to_cli(
                    agent,
                    user_msg,
                    show_thinking=True,
                    auto_confirm=True,
                    observer=observer,
                    quiet=not verbose,
                )
                break
            except Exception as exc:
                if transport_attempts < 3 and _is_transport_error(exc):
                    transport_attempts += 1
                    _emit(
                        "transport_retry",
                        {
                            "turn": outer_turn,
                            "attempt": transport_attempts,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        },
                    )
                    log_step(
                        "transport_retry",
                        f"turn={outer_turn} attempt={transport_attempts} err={type(exc).__name__}",
                    )
                    await asyncio.sleep(min(30, 5 * transport_attempts))
                    continue
                # 2026-09-29：请求体非法（毒 payload）——上游 400 被包装成 500，
                # 基类会把它当可重试并重发同一 payload 10 次，必然全败、整 run 报废。
                # 正确处理：丢弃该轮会话上下文（重建 agent）后重试本轮，最多 2 次。
                if poison_attempts < 2 and is_payload_poison_error(exc):
                    poison_attempts += 1
                    _emit(
                        "poison_payload_recovery",
                        {
                            "turn": outer_turn,
                            "attempt": poison_attempts,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        },
                    )
                    log_step(
                        "poison_payload_recovery",
                        f"turn={outer_turn} attempt={poison_attempts} err={type(exc).__name__}",
                    )
                    try:
                        agent = await _recreate_agent()
                    except Exception as rebuild_exc:  # noqa: BLE001
                        log_step(
                            "poison_payload_recovery_failed",
                            f"turn={outer_turn} err={type(rebuild_exc).__name__}",
                        )
                    else:
                        await asyncio.sleep(min(10, 2 * poison_attempts))
                        continue
                elif poison_attempts and is_payload_poison_error(exc):
                    log_step(
                        "poison_payload_exhausted",
                        f"turn={outer_turn} attempts={poison_attempts} err={type(exc).__name__}",
                    )
                # 2026-09-16：上下文压缩失败（LLM 结构化摘要漏字段 → pydantic
                # ValidationError / summary_template.format KeyError）不应终结 run。
                # 压缩只是把旧段浓缩成摘要，失败 = 上下文不压缩，run 仍可继续
                # （代价是 input 继续膨胀）。把 trigger_ratio 抬到接近上限跳过
                # 本轮压缩后重试，避免重试再次触发压缩死循环。
                if _is_compression_error(exc):
                    _emit(
                        "compression_skipped",
                        {
                            "turn": outer_turn,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        },
                    )
                    log_step(
                        "compression_skipped",
                        f"turn={outer_turn} err={type(exc).__name__}",
                    )
                    try:
                        agent.context_config.trigger_ratio = 0.89
                    except Exception:  # noqa: BLE001 — 改配置失败不阻断
                        pass
                    continue
                end_reason = "error"
                _emit(
                    "session_error",
                    {
                        "turn": outer_turn,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=20),
                    },
                )
                break

        queued_messages = _take_control_messages()
        if end_reason == "error":
            # 模型调用失败（如 429 配额耗尽/认证失败）：直接终止本轮，
            # 不进入 nudge/续跑逻辑，避免带病配置无限重试刷屏。
            break
        if queued_messages:
            pending = _queued_prompt(queued_messages)
            _emit("continuation_accepted", {"turn": outer_turn, "count": len(queued_messages)})
            outer_turn += 1
            # A live user instruction earns one extra outer turn, bounded so
            # an unattended UI cannot extend the session indefinitely.
            turn_limit = min(config.max_turns + 20, turn_limit + 1)
            if outer_turn >= turn_limit:
                end_reason = "max_turns_reached"
                break
            continue

        if had_tools:
            tool_call_rounds += 1

        if not had_tools:
            if tool_call_rounds < config.min_tool_call_rounds_before_allow_stop:
                _emit("nudge", {"turn": outer_turn, "tool_call_rounds": tool_call_rounds})
                pending = _NUDGE_MSG
                outer_turn += 1
                continue
            end_reason = "no_tool_calls"
            break

        outer_turn += 1
        if outer_turn >= turn_limit:
            end_reason = "max_turns_reached"
            break

        # ── 轮间反思注入：结构化汇总 + 方向建议 ──
        turn_rows = [r for r in tool_call_rows if r.get("turn") == outer_turn - 1 and r.get("name") in ("evaluate_factor", "eval_on_train_set", "eval_on_val_set")]
        if turn_rows:
            reflection_lines = ["[轮间反思] 上一轮评估汇总："]
            for r in turn_rows:
                m = r.get("metrics", {})
                ic = m.get("ic")
                icir = m.get("icir")
                status = "PASS" if r.get("ok") and ic is not None and abs(ic) >= 0.02 else "fail"
                ic_str = f"{ic:+.4f}" if ic is not None else "N/A"
                icir_str = f"{icir:+.3f}" if icir is not None else "N/A"
                reflection_lines.append(f"  [{status}] {r.get('factor_name','?')}: IC={ic_str} ICIR={icir_str}")
            # 同质化检测
            repeat_fams: set[str] = set()
            exprs_this_turn = [r.get("expression_sha256") for r in turn_rows if r.get("expression_sha256")]
            if exprs_this_turn:
                from collections import Counter
                common = Counter(exprs_this_turn).most_common(1)[0]
                if common[1] >= 2:
                    reflection_lines.append("⚠ 警告: 本轮有重复表达式！请在下一轮尝试完全不同的信号维度。")
                    for r in turn_rows:
                        if r.get("expression_sha256") == common[0]:
                            fn = str(r.get("factor_name", "")).lower()
                            for dim in ("vwap", "reversal", "momentum", "volume", "volatility", "chip", "overnight", "gap"):
                                if dim in fn:
                                    repeat_fams.add(dim)
            # IC 趋势
            all_ics = [r.get("metrics", {}).get("ic") for r in tool_call_rows if r.get("metrics", {}).get("ic") is not None]
            if len(all_ics) >= 3:
                recent_ics = all_ics[-5:]
                avg_ic = sum(recent_ics) / len(recent_ics)
                reflection_lines.append(f"📊 累计 {len(all_ics)} 个因子评估，近5个平均IC={avg_ic:+.4f}")
                if all(abs(ic) < 0.02 for ic in recent_ics):
                    reflection_lines.append("⚠ 近5个因子IC全部低于0.02，当前方向可能无效。请：① 完全换一个信号族 ② 尝试不同时间窗口 ③ 考虑交互信号")
            # 方向建议
            explored_dims = set()
            for r in turn_rows:
                expr_hash = r.get("expression_sha256", "")
                # 粗略检测信号维度
                fname = str(r.get("factor_name", "")).lower()
                if "reversal" in fname or "pctchange" in fname:
                    explored_dims.add("reversal")
                if "momentum" in fname or "ma" in fname:
                    explored_dims.add("momentum")
                if "volume" in fname or "amount" in fname:
                    explored_dims.add("volume")
                if "vol" in fname and "volume" not in fname:
                    explored_dims.add("volatility")
                if "vwap" in fname:
                    explored_dims.add("vwap")
                if "chip" in fname:
                    explored_dims.add("chip")
                if "overnight" in fname or "gap" in fname:
                    explored_dims.add("overnight")
            if (
                not getattr(config, "focus_facets", None)
                and len(explored_dims) <= 1
                and len(all_ics) >= 3
            ):
                # 数据面聚焦时不给这套"换维度"建议——列出的全是价量维度，会把 LLM 推向越界
                reflection_lines.append(f"💡 已探索维度: {explored_dims or {'unknown'}}。未探索: 动量(TS_MEAN($ret,N)), 波动率(TS_STD($ret,N)), 量价关系(TS_CORR), 隔夜跳空($adj_open vs prev_close), VWAP偏离, 筹码(CHIP_*). 请选一个未尝试的维度。")

            # ── 记忆出题（AlphaMemo 口径）：每轮前 k 个名额由记忆推荐驱动 ──
            # 与注入块（阅卷统计）不同，这里直接指定"本轮该试什么"：
            # 父本 × 编辑类型按 cells 残差×置信排序，APV 否决方向不推荐。
            if memory_store is not None and getattr(memory_store, "suggest_slots", 0) > 0:
                try:
                    from alphaagent.factor.mining.memory.expressions import facet_allowed_scope

                    _focus_faces = {str(f) for f in (getattr(config, "focus_facets", None) or ())}
                    # 父本字段门控（2026-09-28）：父本表达式引用本 run 未载入字段时不推荐
                    # （实测 funda_* 父本在 --no-fundamentals 下连续 8 轮白占名额）
                    _mem_policy = (getattr(config, "research_spec", None) or {}).get("memory_policy") or {}
                    _field_gate_on = bool(_mem_policy.get("suggest_field_gate", True))
                    _avail_fields = (
                        set(getattr(session_resp, "available_columns", None) or [])
                        if _field_gate_on
                        else None
                    )
                    _blocked_parents: list[str] = []
                    recs = memory_store.recommend_edits(
                        int(memory_store.suggest_slots),
                        facet_scope=facet_allowed_scope(_focus_faces) if _focus_faces else None,
                        facet_required=_focus_faces or None,
                        excluded_families=repeat_fams or None,
                        available_fields=_avail_fields,
                        blocked_out=_blocked_parents,
                    )
                    if _blocked_parents:
                        log_step(
                            "memory_suggest_skip",
                            "field_gate",
                            blocked=len(_blocked_parents),
                            reasons="|".join(_blocked_parents[:4]),
                        )
                except Exception:
                    recs = []
                # 研报模式：跨课题的记忆推荐在血统门禁下**必被拦**（复现要求含本课题号、
                # 发散要求指向复现版）→ 留着只会白烧当轮评估名额（实测 17 条/晚）。
                # 阶段/课题号经 `_report_phase_box` 带出（阶段变量是嵌套函数局部量，
                # 外层裸引用会 NameError——见 tests/test_report_judge_gates.py 作用域守卫）。
                if recs and str(_report_phase_box.get("phase") or "") in ("reproduce", "diverge"):
                    from alphaagent.factor.mining.report_channels import filter_lineage_recs

                    _kept = filter_lineage_recs(
                        recs,
                        _report_phase_box.get("qid"),
                        parent_name=_report_phase_box.get("parent_name"),
                    )
                    if len(_kept) != len(recs):
                        log_step(
                            "memory_suggest_lineage_filter",
                            f"phase={_report_phase_box.get('phase')} "
                            f"qid={_report_phase_box.get('qid')} kept={len(_kept)}/{len(recs)}",
                            dropped="|".join(
                                str((r or {}).get("parent_factor")) for r in recs
                                if r not in _kept
                            )[:200],
                        )
                    recs = _kept
                if recs:
                    reflection_lines.append("")
                    if repeat_fams:
                        reflection_lines.append(f"（注：已自动排除重复探索的 {', '.join(sorted(repeat_fams))} 族，以下推荐其它未拥挤方向）")
                    reflection_lines.append(
                        f"## 本轮记忆推荐（前 {len(recs)} 个评估名额请优先用于以下方向，"
                        f"evaluate_factor 调用时必须带 parent_factor + edit_note）"
                    )
                    log_step(
                        "memory_suggest",
                        " | ".join(
                            f"{rec.get('family')}×{rec.get('motif') or '邻域'}:{rec.get('parent_factor')}"
                            for rec in recs
                        ),
                        slots=len(recs),
                    )
                    for i, rec in enumerate(recs, 1):
                        if rec.get("motif"):
                            reflection_lines.append(
                                f"{i}. 【{rec['family']}族 × {rec['motif_cn']}】"
                                f"父本: {rec['parent_factor']}（|IC|={rec['parent_ic']:.4f}）"
                                f"表达式: {rec['parent_expression']}"
                                f" → 按此父本做 1 条「{rec['motif_cn']}」变异，edit_note 写 "
                                f"edit={rec['motif']} <参数变化>。理由: {rec['reason']}"
                            )
                        else:
                            reflection_lines.append(
                                f"{i}. 【{rec['family']}族】"
                                f"父本: {rec['parent_factor']}（|IC|={rec['parent_ic']:.4f}）"
                                f"表达式: {rec['parent_expression']}"
                                f" → 在该族邻近空间构造 1 条（换窗口/修饰算子/交互项均可，"
                                f"edit_note 照实写）。理由: {rec['reason']}"
                            )

            reflection_lines.append("请基于以上分析，发起下一轮 evaluate_factor 调用（建议并行2-3条不同维度的假设）。")
            pending = "\n".join(reflection_lines)

            # ── 批次蒸馏：FactorMiner 式经验记忆（成功模式/禁忌方向/洞察）──
            # 组件消融 M11（enable_distill=False）：跳过 form_memory + distill_batch_experience，
            # 验证经验蒸馏是否真实驱动了经验块注入质量。
            if memory_store is not None and bool(memory_policy.get("enable_distill", True)):
                batch_for_form = []
                for r in tool_call_rows:
                    if r.get("turn") != outer_turn - 1:
                        continue
                    if r.get("name") not in ("evaluate_factor", "eval_on_train_set", "eval_on_val_set", "submit_factor"):
                        continue
                    metrics = r.get("metrics") or {}
                    ic = metrics.get("ic")
                    admitted = bool(r.get("stored") or r.get("candidate_stored")) or (
                        r.get("ok") and isinstance(ic, (int, float)) and abs(ic) >= 0.02
                    )
                    batch_for_form.append({
                        "factor_name": r.get("factor_name") or "",
                        "expression": r.get("expression") or "",
                        "metrics": metrics,
                        "admitted": admitted,
                        "verdict": r.get("verdict") or "",
                        "conclusion": r.get("conclusion") or "",
                        "rejection_reason": str(r.get("error") or ""),
                        "max_corr": r.get("max_corr"),
                        "correlated_with": r.get("correlated_with"),
                        "fail_detail": r.get("fail_detail"),
                    })
                try:
                    formed = memory_store.form_memory(
                        run_id=log_dir.name,
                        turn=outer_turn - 1,
                        batch_results=batch_for_form,
                    )
                    log_step(
                        "memory_form",
                        f"success={formed.get('success_patterns', 0)} forbidden={formed.get('forbidden', 0)} insights={formed.get('insights', 0)}",
                    )
                    if any(formed.values()):
                        _emit("memory_formed", {"turn": outer_turn - 1, **formed})
                except Exception as exc:
                    log_step("memory_form", "error", error=str(exc)[:200], level=logging.ERROR)
                    _emit("memory_form_error", {
                        "turn": outer_turn - 1,
                        "error": str(exc),
                    })
                # 批次经验蒸馏（规则式，零 LLM 成本）：v3 经验层（family 饱和/机制可用/全局洞察）
                try:
                    distilled = memory_store.distill_batch_experience(
                        run_id=log_dir.name,
                        turn=outer_turn - 1,
                        batch_results=batch_for_form,
                    )
                    log_step(
                        "memory_distill",
                        f"success={distilled.get('success_patterns', 0)} forbidden={distilled.get('forbidden', 0)} insights={distilled.get('insights', 0)}",
                    )
                    if any(distilled.values()):
                        _emit("experience_distilled", {
                            "turn": outer_turn - 1,
                            **distilled,
                        })
                except Exception as exc:
                    log_step("memory_distill", "error", error=str(exc)[:200], level=logging.ERROR)
                    _emit("experience_distill_error", {
                        "turn": outer_turn - 1,
                        "error": str(exc),
                    })
        # ── end: if turn_rows ──
    else:
        end_reason = "max_turns_reached"

    if printer is not None:
        ok = sum(1 for r in tool_call_rows if r.get("ok"))
        printer.session_end(end_reason, ok, len(tool_call_rows))

    # 训练/验证尝试去重口径：LLM 既可能用 evaluate_factor（按 profile_id 决定
    # split），也可能用 eval_on_train_set / eval_on_val_set 两个显式工具。
    # 历史坑（2026-09-15 消融实测定位）：原先只按工具名 "eval_on_train_set"
    # 统计 train_attempts，而本轮 LLM 全部走 evaluate_factor ⇒
    # unique_train_evaluated 记为 1（实际 ~60），stage_one_yield 分母失真、
    # 与 unsubmitted_promising=20 自相矛盾。改为按 split 字段归口。
    # 第二坑（缺陷 PD / §70.294）：只看工具名与 split 不够——还必须看「这次调用有没有
    # 真的跑起引擎」。判据收口到 `eval_counts`，与离线重算（`run_metrics`）共用一份实现。
    def _is_train_eval(r: dict[str, Any]) -> bool:
        # 判据的唯一实现在 `alphaagent.factor.mining.eval_counts`（缺陷 PD / §70.294）：
        # 修前这里按「工具名 or split」归口而**不看这次调用有没有真的跑起引擎**，于是被
        # 记忆新意/预审/参数契约拦住的 `eval_on_train_set`（真实语料 2,764 行）照样进分母，
        # 而同样被拦住的 `evaluate_factor` 不进——同一件事两个答案取决于工具名。
        return eval_counts.is_train_eval(r)

    def _is_val_eval(r: dict[str, Any]) -> bool:
        return eval_counts.is_val_eval(r)

    train_attempts = {
        h for h in (eval_counts.row_expression_hash(r) for r in tool_call_rows if _is_train_eval(r)) if h
    }
    val_attempts = {
        h for h in (eval_counts.row_expression_hash(r) for r in tool_call_rows if _is_val_eval(r)) if h
    }
    # 分母的兄弟计数器（缺陷 PD / §70.294）：调用过但没跑起引擎的不同表达式。
    _eval_census = eval_counts.eval_counts(tool_call_rows)
    # 系统 auto-val（force_val_on_promising）有效覆盖 = 显式 val ∪ 被自动验证过的表达式。
    # 既有 unique_val_evaluated / train_to_val_rate 语义**保持不变**（冻结基线可比），
    # 另加 *_incl_auto 字段反映"实际经过样本外验证"的真实比例。
    auto_val_attempts = {
        r.get("expression_sha256") for r in tool_call_rows
        if r.get("auto_val_verified") and r.get("expression_sha256")
    }
    val_effective = val_attempts | auto_val_attempts
    candidate_stored = sum(1 for row in submit_records if row.get("candidate_stored"))
    production_stored = sum(1 for row in submit_records if row.get("stored"))
    # 兜底补交自己的计数（缺陷 PF / §70.296）：None = 没走到补交（不是 0 条），
    # 跑过就是实际条数。与上面两个「记录条数」分开落盘，「模型 0 条 / 兜底 3 条」
    # 才读得出是谁写入的（纪律 400）。
    _rescue_counts: dict[str, int | None] = {
        "attempted": None, "production": None, "candidate": None, "failed": None,
    }
    failure_counts: dict[str, int] = {}
    for row in tool_call_rows:
        if not row.get("ok"):
            code = str(row.get("error_type") or "tool_failed")
            failure_counts[code] = failure_counts.get(code, 0) + 1
    train_by_expr = {
        h: r for r in tool_call_rows
        if _is_train_eval(r) and (h := eval_counts.row_expression_hash(r))
    }
    val_by_expr = {
        h: r for r in tool_call_rows
        if _is_val_eval(r) and (h := eval_counts.row_expression_hash(r))
    }
    matched_audits: list[dict[str, Any]] = []
    _ep = ((config.research_spec or {}).get("evaluation_policy") or {})
    from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
    _default_ep = DEFAULT_RESEARCH_SPEC["evaluation_policy"]
    _train_thr = float(_ep.get("min_train_abs_ic", _default_ep["min_train_abs_ic"]))
    _val_thr = float(_ep.get("min_val_abs_ic", _default_ep["min_val_abs_ic"]))
    # 缺陷 PH（§70.298）：判据不变，falsy 陷阱（`0`/`None`/`NaN` 被 `and`/`not` 吞掉）
    # 换成显式有限性检查；IC 读不动的配对**计入缺测**，不静默丢行。
    _overlap_hashes = train_by_expr.keys() & val_by_expr.keys()
    _audit_unmeasured = 0
    for expr_hash in sorted(_overlap_hashes):
        _row = overfit_audit.audit_row(
            expression_sha256=expr_hash,
            train_ic=(train_by_expr[expr_hash].get("metrics") or {}).get("ic"),
            val_ic=(val_by_expr[expr_hash].get("metrics") or {}).get("ic"),
            train_thr=_train_thr,
            val_thr=_val_thr,
        )
        if _row is None:
            _audit_unmeasured += 1
            continue
        matched_audits.append(_row)
    # P0-1 收尾审计（2026-09-05）：训练过线（promising）却未提交的因子汇总——
    # 记忆实证：201 个 promising 中 93 个无 candidate_id，断在 LLM 决策。本汇总
    # 让 run 结束时这笔产出损失可见（steps.log + outcome 归因）。
    submitted_expr_keys = submitted_expression_keys(submit_records)
    # 残余边界（2026-10-03 实测 run ca6371b8bc8c）：模型会用**同一因子名**迭代多个不同表达式，
    # 于是 train_passed 的那条表达式哈希确实没提交过，但同名因子已提交 5 次 → 仍被判"未提交"，
    # 兜底会重复提交。故再加一层**按因子名**的兜底判定（保守：宁少补、不重复）。
    submitted_names = submitted_factor_names(submit_records)
    unsubmitted_promising = [
        r for r in tool_call_rows
        if r.get("verdict") in TRAIN_PASS_VERDICTS
        and r.get("expression_sha256")
        and r.get("expression_sha256") not in submitted_expr_keys
        and str(r.get("factor_name") or "") not in submitted_names
        and r.get("name") in ("evaluate_factor", "eval_on_train_set")
    ]
    # 同表达式多次评估去重（取首次）
    seen_expr_hashes: set = set()
    unsubmitted_promising_unique = []
    for r in unsubmitted_promising:
        h = r.get("expression_sha256")
        if h in seen_expr_hashes:
            continue
        seen_expr_hashes.add(h)
        unsubmitted_promising_unique.append(r)
    if unsubmitted_promising_unique:
        names = ", ".join(
            f"{(r.get('factor_name') or 'unnamed')}({r.get('metrics', {}).get('ic', 0):+.4f})"
            if isinstance(r.get("metrics"), dict) and isinstance(r.get("metrics", {}).get("ic"), (int, float))
            else str(r.get("factor_name") or "unnamed")
            for r in unsubmitted_promising_unique[:8]
        )
        log_step(
            "unsubmitted_promising",
            f"{len(unsubmitted_promising_unique)} 个训练过线因子未提交入库: {names}",
            count=len(unsubmitted_promising_unique),
            level=logging.WARNING,
        )
        # ── 兜底补交（2026-10-02）────────────────────────────────────────────
        # 问题：轮次耗尽（max_turns_reached）时训练过线因子直接丢失——2026-10-02 整夜实测
        # 两段 run 分别丢 32 / 30 个，而全仓既无 auto_submit 通路、`unsubmitted_promising`
        # 也只是审计日志。逻辑抽在模块级 rescue_unsubmitted_promising()（可单测）。
        # 开关与代价见 `auto_submit_unsubmitted_top`（0=关闭，默认 3）。
        #
        # ⚠ 2026-10-02 实测教训（run f65e4436c6b4）：本函数体层级**没有** `spec`（它定义在
        # 上面的嵌套函数里），原先写成 `spec.get(...)` → NameError → **整个 run 在收尾处崩溃**
        # （run_summary.json 缺失、outcome/funnel 全丢、兜底也没跑成）。两处修正：
        #   ① 改用 `config.research_spec`；② **整段包 try/except** —— 收尾代码绝不允许弄崩 run。
        try:
            _rescue_spec = getattr(config, "research_spec", None) or {}
            _rescue_stat = rescue_unsubmitted_promising(
                submit_service,
                getattr(session_resp, "session_id", None),
                unsubmitted_promising_unique,
                int(_rescue_spec.get("auto_submit_unsubmitted_top") or 0),
                log_step,
            )
            # 让 run_end 的产出计数反映兜底结果（下面 outcome 判定会读这两个变量）
            # 缺陷 PF（§70.296）：这两个变量是 `sum(...)` **计数**，修前在这里被直接赋成
            # `True` ⇒ 漏斗字段类型随路径在 int/bool 之间翻转（`finalize_run` 的台账与
            # `run_ablation_study` 的 ProdStored 列会印出 "True"），一次补交 3 条被压成 1，
            # 且 `val_to_production_rate` 的分子变成 bool。改成**累加**。
            _rescue_counts["attempted"] = int(_rescue_stat.get("attempted") or 0)
            _rescue_counts["production"] = int(_rescue_stat.get("stored") or 0)
            _rescue_counts["candidate"] = int(_rescue_stat.get("candidate") or 0)
            _rescue_counts["failed"] = int(_rescue_stat.get("failed") or 0)
            production_stored += _rescue_counts["production"]
            candidate_stored += _rescue_counts["candidate"]
        except Exception as _rescue_fatal:  # noqa: BLE001
            # 护栏：兜底机制自身出任何问题都只记日志，**绝不能影响 run 收尾**
            log_step("auto_submit_rescue",
                     f"兜底补交整体异常（已忽略，不影响 run 收尾）: "
                     f"{type(_rescue_fatal).__name__}: {_rescue_fatal}",
                     level=logging.WARNING)
    if production_stored:
        outcome, success = "production_factor", True
    elif candidate_stored:
        outcome, success = "candidate_only", False
    elif end_reason == "error":
        outcome, success = "error", False
    elif end_reason == "max_turns_reached":
        outcome, success = "interrupted", False
    else:
        outcome, success = "no_candidate", False

    messages = context_to_openai_messages(agent.state.context)
    snapshot = log_jsonl.with_suffix(".messages.json.gz")
    with gzip.open(snapshot, "wt", encoding="utf-8") as handle:
        json.dump(messages, handle, ensure_ascii=False, separators=(",", ":"), default=str)

    times = [r["elapsed_seconds"] for r in tool_call_rows if r.get("elapsed_seconds") is not None]
    submitted_factors = [r for r in submit_records if r.get("stored")]
    submit_failures = [r for r in submit_records if not r.get("stored")]
    # 审计清单在这里成型（缺陷 PC）：形状与出处一次定好，summary 里只放成品。
    unsubmitted_promising_records, _unsub_missing_expr = unsubmitted_promising_payload(
        unsubmitted_promising_unique
    )
    if _unsub_missing_expr:
        log_step(
            "unsubmitted_promising",
            f"{_unsub_missing_expr}/{len(unsubmitted_promising_records)} 条审计记录拿不到表达式"
            "（tool_call_rows 缺 expression）——清单读得出个数、读不出是谁",
            level=logging.WARNING,
        )
    summary = {
        "schema_version": 2,
        "run_id": log_dir.name,
        "log_jsonl": str(log_jsonl),
        "framework": "agentscope",
        "agent_session_id": agent.state.session_id,
        "outcome": outcome,
        "success": success,
        "termination_reason": end_reason,
        "tool_calls": {
            "count": len(tool_call_rows),
            "ok": sum(1 for r in tool_call_rows if r.get("ok")),
            "failed": sum(1 for r in tool_call_rows if not r.get("ok")),
            "elapsed_seconds_total": round(sum(times), 4) if times else 0.0,
        },
        "candidate_funnel": {
            "unique_train_evaluated": len(train_attempts),
            "unique_val_evaluated": len(val_attempts),
            "candidate_stored": candidate_stored,
            "production_stored": production_stored,
            "train_to_val_rate": round(len(val_attempts) / len(train_attempts), 4) if train_attempts else None,
            # 含系统 auto-val 的口径（旧字段语义不变，单纯补充真实覆盖率）
            "unique_auto_val_verified": len(auto_val_attempts),
            "unique_val_effective": len(val_effective),
            "train_to_val_rate_incl_auto": (
                round(len(val_effective) / len(train_attempts), 4) if train_attempts else None
            ),
            "val_to_production_rate": funnel_rate(production_stored, len(val_attempts)),
            # 缺陷 PF（§70.296）：漏斗缺了「val → 候选」这一段，而上一级的分子是
            # **记录条数**、分母是**去重表达式数** —— 两个不同母体除出来的比值可以 >1，
            # 读起来却是标准转化率（纪律 379）。三个率各自把母体写在旁边的 `*_basis` 里，
            # 并补上真正同母体的最后一级 `candidate_to_production_rate`（记录/记录）。
            "val_to_production_rate_basis": RATE_BASIS_RECORDS_PER_EXPR,
            "val_to_candidate_rate": funnel_rate(candidate_stored, len(val_attempts)),
            "val_to_candidate_rate_basis": RATE_BASIS_RECORDS_PER_EXPR,
            "candidate_to_production_rate": funnel_rate(production_stored, candidate_stored),
            "candidate_to_production_rate_basis": RATE_BASIS_RECORD_TO_RECORD,
            # 兜底补交自己的计数（None = 没走到补交，不是 0 条）
            "auto_rescue": _rescue_counts,
            # 判据与兄弟计数随读数落盘（缺陷 PD / §70.294，纪律 379/400）：
            # `unique_train_evaluated` 数的是「真的跑过引擎」的表达式；另有
            # `unique_train_blocked` 个表达式调用过但被拦住、根本没进引擎。
            # 只报前者会被读成「试过这么多」。判据名由 eval_counts 提供。
            "unique_train_criterion": _eval_census.get("criterion"),
            "unique_train_blocked": _eval_census.get("train_blocked"),
            "unique_val_blocked": _eval_census.get("val_blocked"),
        },
        "failure_counts": failure_counts,
        # 缺陷 PH（§70.298）：status 不再是硬编码 "partial"（修前 174/174 同值、零信息），
        # `overfit_suspected` 在「一对都没配上」时是 `None`（未测到）而不是 `False`（无嫌疑）。
        "overfit_audit": overfit_audit.audit_block(
            rows=matched_audits,
            n_overlap=len(_overlap_hashes),
            n_train=len(train_by_expr),
            n_val=len(val_by_expr),
            n_unmeasured=_audit_unmeasured,
            n_val_attempts=len(val_attempts),
            train_thr=_train_thr,
            val_thr=_val_thr,
        ),
        "usage": {**usage_total, "cache_hit_rate": _cache_hit_rate(usage_total)},
        "submitted_factors": submitted_factors,
        "submit_failures": submit_failures,
        "unsubmitted_promising": unsubmitted_promising_records,
        # 执法线声明（纪律 400）：这个数只到训练集海选线，不是「通过交付门的因子数」。
        "unsubmitted_promising_criterion": UNSUBMITTED_PROMISING_CRITERION,
        "messages_snapshot": str(snapshot),
        "manifest": str(log_dir / "run_manifest.json"),
    }
    summary_path = log_jsonl.with_suffix(".summary.json")
    summary_text = json.dumps(json_safe(summary), ensure_ascii=False, indent=2, default=str) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    (log_dir / "run_summary.json").write_text(summary_text, encoding="utf-8")
    # 内存峰值写回 run_meta.json（run 开始时写的那份不含内存；前端任务列表/详情
    # 可直接看到本 run 吃了多少内存）。取不到内存时静默跳过。
    try:
        from alphaagent.core import memlog

        mem_peak = memlog.peak()
        if mem_peak:
            meta_f = log_dir / "run_meta.json"
            meta_obj = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
            meta_obj["memory"] = mem_peak
            meta_f.write_text(
                json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    except Exception:  # noqa: BLE001 — 打点失败不影响 run 收尾
        pass

    _emit("run_summary", summary)
    _emit("metrics_snapshot", {"turn": outer_turn, **build_metrics_snapshot(live_metrics)})
    
    # 自动生成 scorecard.json
    try:
        from alphaagent.factor.mining.run_metrics import generate_scorecard
        generate_scorecard(log_dir.name, log_dir, summary_dict=summary)
    except Exception as exc:  # noqa: BLE001
        log_step("scorecard", "error", error=str(exc)[:200], level=logging.ERROR)

    _emit("session_end", {"turn": outer_turn, "reason": end_reason})
    log_step(
        "run_end",
        f"outcome={outcome} reason={end_reason}",
        tool_calls=len(tool_call_rows),
        candidate_stored=candidate_stored,
        production_stored=production_stored,
        usage_calls=usage_total.get("calls"),
    )

    # OpenViking 冷路径长期记忆：run 结束写回摘要 + 更新死路族（失败静默）
    if ov_store is not None:
        try:
            if ov_store.write_run_summary(log_dir.name, config.model, summary):
                log_step("ov_summary", f"run={log_dir.name}")
        except Exception as exc:  # noqa: BLE001
            log_step("ov_summary", "error", error=str(exc)[:200], level=logging.ERROR)
        try:
            saturated: dict[str, str] = {}
            if memory_store is not None:
                for fam, info in memory_store.compute_saturation().items():
                    score = float(info.get("saturation_score") or 0.0)
                    if score > 0.4:
                        saturated[fam] = f"饱和度 {score:.2f}"
            if saturated:
                ov_store.update_dead_families(list(saturated.keys()), details=saturated)
                log_step("ov_dead_families", f"families={len(saturated)}")
        except Exception as exc:  # noqa: BLE001
            log_step("ov_dead_families", "error", error=str(exc)[:200], level=logging.ERROR)

    return {
        "session_id": session_resp.session_id,
        "agent_session_id": agent.state.session_id,
        "n_messages": len(messages),
        "log_jsonl": str(log_jsonl),
        "messages_snapshot": str(snapshot),
        "summary": str(log_jsonl.with_suffix(".summary.json")),
        "framework": "agentscope",
    }
