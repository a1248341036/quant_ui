"""Independent pre-submission reviewer for mined factors."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Callable

from agentscope.agent import Agent, ContextConfig, ReActConfig
from agentscope.credential import OpenAICredential
from agentscope.message import UserMsg
from agentscope.model import OpenAIChatModel

from alphaagent.factor.mining.infra.provider_compat import ProviderSafeChatModel
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState
from agentscope.workspace import LocalWorkspace

from alphaagent.factor.mining.cli_stream import MiningStreamObserver, stream_to_cli
from alphaagent.factor.mining.config import MiningConfig
from alphaagent.factor.mining.runlog import log_step


REVIEW_PROMPT = """你是独立的量化因子评估子 Agent（FactorReviewer），职责是阻止伪创新和经典风险暴露改名进入正式因子库。

只审查用户给出的一个候选因子。重点检查：
1. 表达式是否只是教科书因子或其单调变换，例如规模、原始动量、短期反转、低波、流动性；
2. 它是否仅通过 LOG/NEG/RANK/CS_ZSCORE/CS_WINSORIZE 等保序或尺度变换包装已有信号；
3. train 到 val 是否明显衰减，统计显著性和经济量级是否足够；
4. 是否有明确且可检验的新增经济假设，而非只复述指标。
5. 多因子交互是否有 interaction 契约；未声明契约的
   MULTIPLY(CS_ZSCORE(...), CS_ZSCORE(...)) 属于随机组合，应 reject。
   即使有契约，乘法也必须有 base-only / condition-only / combined 消融证据，
   且 combined 相对最强单腿有稳定增量。

判定原则：
- 对 `NEG(LOG($float_cap))` 一类仅由流通市值构成的因子，判定为 `reject`。
- 筹码/成交量类因子天然高偏度（|skew|>5, kurtosis>100 是常态），**不应仅因分布偏态判定 reject**；应关注 IC 稳定性和月度一致性。
- 两个已知信号的交互/条件组合属于组合创新，若验证集稳定且方向一致，应判 `revise` 而非 `reject`。
- 两个已知信号的交互必须区分门控、组内排名、残差化、背离、滚动关系、分段状态和乘法；
  缺少交互类型、因果机制或消融证据时不得 approve。
- 只有确认是教科书因子的纯单调变换（无新增信息源）时才判 `reject`。
- 统计指标达标（abs(IC)>0.02, abs(ICIR)>0.25, val IC 未灾难性衰减）且有合理经济逻辑的因子，倾向于 `approve` 或 `revise`，不要 `reject`。

输出严格 JSON，不能使用 Markdown：
{"verdict":"approve|revise|reject","novelty":"high|medium|low","canonical_form":"一句话标准因子名称","reasons":["最多三条可审计原因"],"required_changes":["具体可执行的重构方向"]}
**字符串值内禁止使用英文双引号**：需要引用术语、字段名或取值时一律改用中文引号「」或单引号。
（实测教训：reasons 里写了 split="val" 这类未转义引号，导致整条 JSON 解析失败、
判定退化为"不可解析"。）
只有在确认是教科书因子单调变换、无任何新增信息源时才 `reject`。
**无法给出合规 JSON 时，输出 `{"verdict":"revise"}`——不得因格式问题判 reject。**"""


def _expr_key(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "")


class FactorReviewer:
    """A separate AgentScope agent with its own prompt and per-expression evidence."""

    def __init__(
        self,
        *,
        config: MiningConfig,
        api_key: str,
        base_url: str | None,
        extra_body: dict[str, Any] | None,
        workspace: LocalWorkspace,
        emit: Callable[[str, dict[str, Any]], None],
        usage_bridge: Any | None = None,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self.base_url = base_url
        self.extra_body = extra_body
        self.workspace = workspace
        self.emit = emit
        self.usage_bridge = usage_bridge
        self.evaluations: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        self.eval_expr_head: dict[str, str] = {}
        self.reviews: dict[str, dict[str, Any]] = {}
        self.current_turn = 0

    @property
    def policy(self) -> dict[str, Any]:
        return self.config.research_spec or {}

    @property
    def review_on(self) -> set[str]:
        return set(self.policy.get("review_policy", {}).get("review_on", ["validation", "pre_submit"]))

    def record_evaluation(self, split: str, arguments: dict[str, Any], result: dict[str, Any]) -> None:
        expr = arguments.get("multi_line_expr")
        if isinstance(expr, str) and expr.strip() and result.get("ok", True):
            key = _expr_key(expr)
            self.evaluations[key][split].append(result)
            self.eval_expr_head.setdefault(key, expr.replace("\n", " | ")[:200])

    @staticmethod
    def _extract_eval_metrics(entry: dict[str, Any]) -> dict[str, Any]:
        """从评估结果中提取审查可读的指标摘要（兼容 summary/metrics 两种存放位）。"""
        summary = entry.get("summary") or entry.get("metrics") or {}

        def _num(name: str) -> Any:
            v = summary.get(name)
            return round(float(v), 4) if isinstance(v, (int, float)) else None

        out = {k: _num(k) for k in ("ic", "icir", "rank_ic", "factor_coverage", "coverage")}
        rob = entry.get("monthly_corr_robustness") or {}
        share = rob.get("share_months_ic_positive")
        if isinstance(share, (int, float)):
            out["monthly_ic_positive"] = round(float(share), 3)
        return {k: v for k, v in out.items() if v is not None}

    def ablation_matrix(self, exclude_key: str, limit: int = 20) -> list[dict[str, Any]]:
        """本会话全部其它表达式的消融矩阵：逐表达式给出各口径（train/val/profile）最新指标。

        让提交期审查包携带完整的逐腿/变体消融对照表，而非仅组合自身记录——
        此前证据包缺失该矩阵，Reviewer 反复以「缺少消融」为由 revise。
        """
        rows: list[dict[str, Any]] = []
        for key, by_split in self.evaluations.items():
            if key == exclude_key:
                continue
            row: dict[str, Any] = {"expr_head": self.eval_expr_head.get(key, ""), "splits": {}}
            for split, entries in by_split.items():
                if entries:
                    metrics = self._extract_eval_metrics(entries[-1])
                    if metrics:
                        row["splits"][split] = metrics
            if row["splits"]:
                rows.append(row)
        return rows[-limit:]

    def _model(self) -> OpenAIChatModel:
        # 思考型模型（hy3 等）的推理 token 计入 max_tokens：旧版硬钳 2048 会把
        # 正文截没，审查输出恒为空 → parse_guard 兜底 revise/novelty=low。
        # 默认放开到主循环同款预算；需要收紧成本时用
        # ResearchSpec.review_policy.reviewer_max_tokens 显式指定。
        policy_max = (self.policy.get("review_policy") or {}).get("reviewer_max_tokens")
        if isinstance(policy_max, (int, float)) and int(policy_max) > 0:
            max_tokens = int(policy_max)
        else:
            max_tokens = int(self.config.max_tokens)
        params: dict[str, Any] = {"max_tokens": max_tokens, "parallel_tool_calls": False}
        if self.config.temperature is not None:
            params["temperature"] = self.config.temperature
        return ProviderSafeChatModel(
            usage_listener=self.usage_bridge.record if self.usage_bridge else None,
            credential=OpenAICredential(api_key=self.api_key, base_url=self.base_url),
            model=self.config.model,
            parameters=OpenAIChatModel.Parameters(**params),
            stream=True,
            extra_body=self.extra_body,
            client_kwargs={"default_headers": {"User-Agent": "quant-ui/1.0"}},
            max_retries=self.config.model_max_retries,
            retry_delay=self.config.model_retry_delay,
        )

    async def review(self, arguments: dict[str, Any], *, turn: int, stage: str = "validation") -> dict[str, Any]:
        expr = str(arguments.get("multi_line_expr") or "")
        factor_name = str(arguments.get("factor_name") or "expr")
        key = _expr_key(expr)
        has_comment = bool(str(arguments.get("comment") or "").strip())
        # 仅缓存「带 comment 的提交期审查」：val 抽检等无 comment 的早期审查不落缓存，
        # 否则其 revise 判定会遮蔽后续携带完整证据的正式审查（author_comment 恒为空的老毛病）。
        if key in self.reviews:
            return self.reviews[key]
        review_policy = self.policy.get("review_policy", {})

        metric_precheck = self._metric_precheck(expr, stage=stage)
        if metric_precheck is not None:
            self.emit("factor_review", {"turn": turn, "factor_name": factor_name, "multi_line_expr": expr, **metric_precheck})
            log_step("review", f"{factor_name} metric_precheck verdict=revise stage={stage}",
                     source=metric_precheck.get("source"),
                     # 规则层不产新颖性证据，这里恒为 None（缺陷 MG，§70.217）；
                     # 同时记下「用了哪些量裁决、哪些量没有证据」，否则事后无法判定
                     # 这条 revise 是真未达标还是缺值被读成了 0。
                     novelty=metric_precheck.get("novelty"),
                     evidence_used=",".join(metric_precheck.get("evidence_used") or []) or None,
                     evidence_missing=",".join(metric_precheck.get("evidence_missing") or []) or None)
            if has_comment:
                self.reviews[key] = metric_precheck
            return metric_precheck

        packet = {
            "factor_name": factor_name,
            "multi_line_expr": expr,
            "author_comment": arguments.get("comment", ""),
            "evaluations": self.evaluations.get(_expr_key(expr), {}),
        }
        # 注入本会话全部其它表达式的消融矩阵（逐腿/变体 × 各口径最新指标）。
        ablation_rows = self.ablation_matrix(_expr_key(expr))
        if ablation_rows:
            packet["ablation_matrix"] = ablation_rows
        self.emit("reviewer_start", {"turn": turn, "factor_name": factor_name})

        def review_emit(event: str, payload: dict[str, Any]) -> None:
            mapping = {
                "agent_thinking": "reviewer_thinking",
                "assistant_message": "reviewer_message",
                "usage": "reviewer_usage",
            }
            self.emit(mapping.get(event, event), {"turn": turn, "factor_name": factor_name, **payload})

        observer = MiningStreamObserver(emit=review_emit, turn=turn, usage_bridge=self.usage_bridge)
        agent = Agent(
            name="FactorReviewer",
            system_prompt=REVIEW_PROMPT,
            model=self._model(),
            offloader=self.workspace,
            react_config=ReActConfig(max_iters=1),
            state=AgentState(permission_context=PermissionContext(mode=PermissionMode.BYPASS)),
            context_config=ContextConfig(trigger_ratio=0.8, reserve_ratio=0.1),
        )
        await stream_to_cli(
            agent,
            UserMsg(name="researcher", content=json.dumps(packet, ensure_ascii=False, default=str)),
            show_thinking=False,
            auto_confirm=True,
            observer=observer,
            quiet=True,
        )
        raw = "\n".join(observer.completed_texts).strip()
        verdict = self._parse_verdict(raw)
        self._apply_novelty_gate(verdict, review_policy)
        self.emit("factor_review", {"turn": turn, "factor_name": factor_name, "multi_line_expr": expr, **verdict})
        log_step(
            "review",
            f"{factor_name} llm verdict={verdict.get('verdict')} stage={stage}",
            novelty=verdict.get("novelty"),
            canonical=str(verdict.get("canonical_form") or "")[:80] or None,
            reasons=str(verdict.get("reasons") or "")[:160] or None,
        )
        if has_comment:
            self.reviews[key] = verdict
        return verdict

    #: 新颖性档位 → 序数。**只有这三个字面量是「表态」**（缺陷 MG，§70.217）。
    _NOVELTY_LEVELS = {"low": 0, "medium": 1, "high": 2}

    @classmethod
    def _apply_novelty_gate(cls, verdict: dict[str, Any], review_policy: dict[str, Any]) -> dict[str, Any]:
        """把「新颖性低于 ResearchSpec 要求」落成 revise。

        旧写法 `required_novelty.get(str(verdict.get("novelty")), 0)` 把**任何未知取值**
        （`None`、缺键、自由文本）一律读成最低档 ⇒ 「模型没表态」被当成「模型说它不新颖」，
        凭空压一条 revise。缺值与低值是两件事：只有**两侧都表态**（模型给出合法档位、
        policy 给出合法档位）才比较，否则不判。
        """
        model_level = str(verdict.get("novelty") or "").strip().lower()
        required_level = str(review_policy.get("minimum_novelty", "medium")).strip().lower()
        if model_level in cls._NOVELTY_LEVELS and required_level in cls._NOVELTY_LEVELS:
            if cls._NOVELTY_LEVELS[model_level] < cls._NOVELTY_LEVELS[required_level]:
                verdict["verdict"] = "revise"
                verdict.setdefault("required_changes", []).append(
                    f"当前新颖性低于本次 ResearchSpec 要求的 {required_level}。"
                )
        return verdict

    @staticmethod
    def _precheck_summary(entry: dict[str, Any]) -> dict[str, Any]:
        """取证据条目里的指标摘要——与 `_extract_eval_metrics` 同一把尺。

        旧写法只认 `entry["summary"]`，而真实评估结果有 `summary` 为空、指标落在
        `metrics.cross_sectional_core` 的形状（实测 421 条 `evaluate_factor` 如此）
        ⇒ 每个量都读成「缺失」，再被 `or 0` 说成未达标。**证据缺位不该由读侧自负**。
        """
        summary = entry.get("summary")
        if not isinstance(summary, dict) or not summary:
            summary = entry.get("metrics")
        if not isinstance(summary, dict):
            return {}
        core = summary.get("cross_sectional_core")
        if isinstance(core, dict):
            merged = dict(core)
            merged.update({k: v for k, v in summary.items() if k != "cross_sectional_core"})
            return merged
        return summary

    def _metric_precheck(self, expr: str, *, stage: str = "validation") -> dict[str, Any] | None:
        if stage != "validation":
            # pre_submit 不做证据口径统计预检：review_hook 在 stage_one 之后触发，
            # 同一批统计门槛已由 ingest 口径（CandidateCriteria，无 winsorize）裁决
            # 完毕且因子已入池；证据口径（train_screen 截面 winsorize）与 ingest 口径
            # 数字不同源（Pearson IC 系统性偏低、rank IC 一致），再跑只会产出与门禁
            # 矛盾的 revise（例：证据 IC 0.0186 vs ingest 0.0224，被记「未达门槛」
            # 实则已进候选池）。
            return None
        evidence = self.evaluations.get(_expr_key(expr), {})
        train = (evidence.get("train") or [])[-1:]
        val = (evidence.get("val") or [])[-1:]
        if not train or not val:
            return None
        train_summary = self._precheck_summary(train[0])
        val_summary = self._precheck_summary(val[0])
        policy = self.policy.get("evaluation_policy", {})
        from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
        _ep = DEFAULT_RESEARCH_SPEC["evaluation_policy"]

        def _thr(key: str) -> float:
            value = policy.get(key, _ep[key])
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(_ep[key])

        def _num(summary: dict[str, Any], key: str) -> float | None:
            """证据里**有没有**这个量。

            **缺值不是 0**（缺陷 MG，§70.217）。旧写法 `float(summary.get(k) or 0)` 让
            「这条评估没算出 IC」与「IC 恰好等于 0」在下面每个比较里完全等价 ⇒
            凭空产出「训练集 abs(IC) 未达标」「训练集 abs(ICIR) 未达标」
            「训练集 Coverage 未达标」，并顺带把 `0 × val_ic = 0 ≤ 0` 读成
            「方向不一致」——一次 val 评估最多伪造 5 条理由与一个 revise。
            非数值（`"-"` / `"unknown"` / NaN）同样归「无证据」，且**不抛**。
            """
            value = summary.get(key)
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            return None if value != value else value

        train_ic = _num(train_summary, "ic")
        val_ic = _num(val_summary, "ic")
        train_icir = _num(train_summary, "icir")
        coverage = _num(train_summary, "factor_coverage")

        reasons: list[str] = []
        checked: list[str] = []
        missing: list[str] = []

        if train_ic is None:
            missing.append("train.ic")
        else:
            checked.append("train.ic")
            if abs(train_ic) < _thr("min_train_abs_ic"):
                reasons.append("训练集 abs(IC) 未达到 ResearchSpec 门槛。")
        if train_icir is None:
            missing.append("train.icir")
        else:
            checked.append("train.icir")
            if abs(train_icir) < _thr("min_train_icir"):
                reasons.append("训练集 abs(ICIR) 未达到 ResearchSpec 门槛。")
        if coverage is None:
            missing.append("train.factor_coverage")
        else:
            checked.append("train.coverage")
            if coverage < _thr("min_train_coverage"):
                reasons.append("训练集 Coverage 未达到 ResearchSpec 门槛。")
        if val_ic is None:
            missing.append("val.ic")
        else:
            checked.append("val.ic")
            if abs(val_ic) < _thr("min_val_abs_ic"):
                reasons.append("验证集 abs(IC) 未达到 ResearchSpec 门槛。")
        # 保留比只在「两侧 IC 都有值、且训练侧不贴 0」时才是一个量。
        # 旧写法 `abs(val)/max(abs(train), 1e-12)`：train 缺失 ⇒ 分母 1e-12 ⇒ 比值爆表
        # ⇒ **恒通过**，与同一个缺值在 abs(IC) 上的「恒不达标」正好相反。同一个缺值
        # 在两处取相反的默认值，是这条缺陷的第二半（纪律 218 同族）。
        if train_ic is None or val_ic is None:
            missing.append("val.ic_retention")
        elif abs(train_ic) < 1e-9:
            missing.append("val.ic_retention")
        else:
            checked.append("val.ic_retention")
            if abs(val_ic) / abs(train_ic) < _thr("min_val_ic_retention_ratio"):
                reasons.append("验证集相对训练集的 IC 保留比例不足。")
        # 符号一致性是**两个数**的比较：任一侧无值就不成立（0 参与乘积恒 ≤ 0）。
        if bool(policy.get("require_sign_consistency", True)):
            if train_ic is None or val_ic is None:
                missing.append("sign_consistency")
            else:
                checked.append("sign_consistency")
                if train_ic * val_ic <= 0:
                    reasons.append("训练集与验证集 IC 方向不一致。")
        for rule in val[0].get("rule_results", []) if isinstance(val[0].get("rule_results"), list) else []:
            if isinstance(rule, dict) and rule.get("passed") is False:
                checked.append("profile_rule")
                reasons.append(
                    f"EvaluationProfile 规则未通过：{rule.get('metric')} {rule.get('op')} {rule.get('expected')}。"
                )
        if not reasons:
            # 有证据且都过（或全无证据）⇒ 不表态，交模型审查（原逻辑）。
            return None
        return {
            "verdict": "revise",
            # 规则层对新颖性**没有任何证据**：不表态，而不是填一个 `"medium"`
            # （缺陷 MG，§70.217）。旧值是被造出来的（§70.214 记 546 条 medium），
            # 它还会被 `review()` 拿去和 `minimum_novelty` 比 ⇒ 用没测过的值压分。
            "novelty": None,
            "novelty_evidence": "rule_layer_no_novelty",
            "evidence_used": sorted(set(checked)),
            "evidence_missing": sorted(set(missing)),
            "canonical_form": "统计验证未满足本次 ResearchSpec",
            "reasons": reasons,
            "required_changes": ["修改经济机制或信号结构后重新完成 train/val 评估。"],
            "source": "research_spec_metric_precheck",
        }

    _VERDICT_RE = re.compile(r'"verdict"\s*:\s*"(approve|revise|reject)"')
    _NOVELTY_RE = re.compile(r'"novelty"\s*:\s*"(high|medium|low)"')

    @staticmethod
    def _parse_verdict(raw: str) -> dict[str, Any]:
        """解析 Reviewer 输出；**绝不因解析失败把因子判死**（2026-10-01 修）。

        实测（run fcc9a4618fe2）：模型在字符串值里写了未转义引号
        （``...split="val" 结果与...``），``json.loads`` 在 char 425 报
        ``Expecting ',' delimiter`` —— 输出**完整、未被截断**，且有 ```json 围栏。
        旧实现对任何解析失败一律合成 ``verdict=reject``，等于**因格式问题硬拦候选池**
        （delivery/submit.py:890 对 reject 是硬拦，且在候选池入库前 return）。
        现改为三级容错：
          ① 剥围栏后正常解析；
          ② 失败则正则捞回顶层 verdict/novelty（模型判断其实就在文本里）；
          ③ 连 verdict 都捞不到才降级 **revise**（不阻断，交统计门槛裁决）。
        """
        text = re.sub(r"^\s*```[a-zA-Z]*\s*", "", raw or "")
        text = re.sub(r"\s*```\s*$", "", text).strip()
        match = re.search(r"\{[\s\S]*\}", text)
        value: Any = {}
        try:
            value = json.loads(match.group(0) if match else text)
        except (json.JSONDecodeError, AttributeError):
            value = {}
        if isinstance(value, dict) and value.get("verdict") in {"approve", "revise", "reject"}:
            value.setdefault("novelty", "low")
            value.setdefault("canonical_form", "未分类")
            value.setdefault("reasons", [])
            value.setdefault("required_changes", [])
            value["source"] = "agentscope_factor_reviewer"
            return value

        # ② 正则兜底：常见故障只是引号未转义，顶层字段仍在文本里。
        #    但**只在全文取值唯一时才采信**——正文/reasons 里可能二次引用别的判定，
        #    取首个匹配（旧写法 re.search）会伪造 approve/reject，比降级 revise 更危险
        #    （OCR 2026-10-01 medium：伪造 approve 会让因子前移，伪造 reject 会硬拦）。
        verdict_hits = set(FactorReviewer._VERDICT_RE.findall(text))
        novelty_hits = set(FactorReviewer._NOVELTY_RE.findall(text))
        if len(verdict_hits) == 1:
            return {
                "verdict": verdict_hits.pop(),
                "novelty": novelty_hits.pop() if len(novelty_hits) == 1 else "low",
                "canonical_form": "审查输出需容错解析",
                "reasons": ["Reviewer 输出含未转义引号等格式问题，已容错解析出判定。"],
                "required_changes": [],
                "source": "agentscope_factor_reviewer_repaired",
                "raw": (raw or "")[:2000],
            }
        # ③ 完全无法判定 / 出现互相矛盾的判定 → 降级 revise（不阻断），不合成 reject
        ambiguous = len(verdict_hits) > 1
        return {
            "verdict": "revise",
            "novelty": "low",
            "canonical_form": ("审查输出含矛盾判定（已降级，不阻断）" if ambiguous
                               else "审查输出不可解析（已降级，不阻断）"),
            "reasons": [
                "Reviewer 输出含互相矛盾的 verdict 取值，无法可信恢复，已降级为 revise 不阻断。"
                if ambiguous else
                "FactorReviewer 未返回可解析的判定；已降级为 revise，不阻断入库。"
            ],
            "required_changes": ["修订表达式并重新完成 train/val 评估后再提交。"],
            "source": "reviewer_parse_guard",
            "raw": (raw or "")[:2000],
        }
