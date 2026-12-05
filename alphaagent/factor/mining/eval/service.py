"""股票因子挖掘评估服务：会话管理与 train/val 评估。"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from alphaagent.factor.evaluation.rules import evaluate_rules
from alphaagent.factor.mining.eval.context import StockEvalContext, _test_end_default
from alphaagent.factor.mining.eval.env_settings import parse_max_parallel_eval
from alphaagent.factor.mining.eval.response import format_eval_response
from alphaagent.factor.mining.eval.schemas import (
    EvalProfileRequest,
    EvalTrainRequest,
    EvalValRequest,
    SessionCreateRequest,
    SessionCreateResponse,
)
from alphaagent.factor.evaluation.engine import EvaluationEngine
from alphaagent.factor.evaluation.profile import EvaluationProfile, default_evaluation_profiles
from alphaagent.factor.mining.eval.session import SessionStore, StockEvalSession


def _eval_lite_enabled() -> bool:
    """两段式海选开关（默认开）；``ALPHA_EVAL_LITE=0`` 退回单段全量。"""
    return (os.environ.get("ALPHA_EVAL_LITE") or "").strip() != "0"


def _turnover_prescreen_enabled() -> bool:
    """换手率预筛开关（默认开）；``ALPHA_EVAL_TURNOVER_PRESCREEN=0`` 关闭。

    lite 过线后单独跑 quantile_portfolio 取换手率，> 分档硬门
    （``self.turnover_gate_limit``，与 delivery_checker 同口径）直接短路不跑全量。
    实测 lite 过线因子 89% 换手率 > 0.5，此预筛省掉绝大多数全量评估。
    """
    return (os.environ.get("ALPHA_EVAL_TURNOVER_PRESCREEN") or "").strip() != "0"


# 分箱塌缩预筛硬门：与 delivery_checker 的 collapse_ratio 门槛同源，杜绝口径漂移。
_COLLAPSE_GATE_LIMIT = 0.30


def _collapse_prescreen_enabled() -> bool:
    """分箱塌缩预筛开关（默认开）；``ALPHA_EVAL_COLLAPSE_PRESCREEN=0`` 关闭。

    lite 过线后那次 quantile_portfolio 本就带 ``collapse_ratio``（此前被丢弃），
    此处复用同一份结果做短路，零额外算力：把塌缩反馈从「submit 阶段（分钟~小时级）」
    提前到「首次评估（≤3 秒）」，避免模型在高塌缩的常数簇结构上自旋。
    """
    return (os.environ.get("ALPHA_EVAL_COLLAPSE_PRESCREEN") or "").strip() != "0"


def _collapse_hint(collapse: float) -> str:
    """短路时回给模型的塌缩说明。

    措辞校正（2026-12-05，缺陷 DI）：旧文案写「该结构在 stage_one（要求组数 ≥ 8）
    必然失败」——把两个不同口径当成一个。``collapse_ratio`` 是**逐日**统计
    （``portfolio.py`` 数的是当天 qcut 实际组数 < n_groups 的天），而 stage_one 的
    ``decile_bins`` 是**聚合**口径（``delivery_checker`` 数的是
    ``decile_mean_label`` 的长度）。30% 的日级塌缩率推不出聚合后 < 8 组。
    抽成独立函数是为了让文案本身可被单测锁定（此前它埋在一个 40 行的分支里，
    没有任何测试碰过）。
    """
    return (
        f"分箱塌缩：{float(collapse):.0%} 的交易日十分位切不满 10 组"
        "（截面常数簇扎堆，等频切分会把它们并进同一箱、边界失真）。"
        "注意这是**逐日**口径，与 stage_one 的 decile_bins"
        "（**聚合**口径，要求 ≥ 8）不是同一个量，要等 stage_one 实测才知道。"
        "但别押它自己会好起来：池内塌缩率 > 0.5 的 6 个因子全部 "
        "available=0（连逐日都用不了）。"
        "修法请改用 SOFT_GATE(signal, state, strength=0.5) 做连续加权，"
        "或 CS_GROUP_RANK(signal, CS_BUCKET(state, 5)) 做组内排名。"
    )


def _engine_result_to_legacy(raw: dict[str, Any]) -> dict[str, Any]:
    """把 EvaluationEngine 结果映射回旧 split 评估契约（format_eval_response 输入）。

    train/val 评估在收敛后走 evaluation_engine（与因子实验室同一引擎），
    但 LLM 工具契约仍要求旧结构：扁平 summary + monthly_corr_robustness
    + label_quantile_buckets。此处只做字段重组，不重算任何指标。
    """
    metrics = raw.get("metrics") or {}
    cs = metrics.get("cross_sectional_core") or {}
    mls = metrics.get("mls_fmb") or {}
    out: dict[str, Any] = {
        "ok": bool(raw.get("ok")),
        "split": raw.get("split"),
        "date_range": raw.get("date_range"),
        "label_col": raw.get("label_col"),
        "bar_interval": "1d",
        "timing_ms": raw.get("timing_ms") or {},
        "summary": {
            "ic": cs.get("ic"),
            "icir": cs.get("icir"),
            "rank_ic": cs.get("rank_ic"),
            "n_days": cs.get("n_days"),
            "n_instruments": cs.get("n_instruments"),
            "factor_coverage": cs.get("factor_coverage"),
            "factor_skewness": cs.get("factor_skewness"),
            "factor_kurtosis": cs.get("factor_kurtosis"),
            "cs_pearson_autocorr": cs.get("cs_pearson_autocorr"),
            "decile_mean_label": cs.get("decile_mean_label"),
            "mls_fmb": mls,
        },
        "monthly_corr_robustness": metrics.get("monthly_robustness") or {},
        "label_quantile_buckets": raw.get("label_quantile_buckets", []),
        "label_quantile_n": raw.get("label_quantile_n"),
        "eval_wall_seconds": (raw.get("timing_ms") or {}).get("total_ms", 0) / 1000.0,
    }
    # 行业/风格轮动 P1 诊断透传（2026-10-12）：rotation_policy.enabled 时
    # train_screen/validation 挂载的 3 个行业指标（只披露、不参与准入规则）。
    # 挂在顶层（summary 走 _format_summary 白名单会被滤掉），与 quantile_portfolio
    # 的换手透传同款，供 harness 直驱 / MCP / agentscope 统一读取。
    _rot_keys = (
        "industry_within_rank_ic",
        "industry_exposure_r2",
        "industry_ic_dispersion",
        "state_conditional_ic",
    )
    _rot = {k: metrics[k] for k in _rot_keys if metrics.get(k) is not None}
    if _rot:
        out["industry_rotation"] = _rot

    # L1 深度曲线透传（quantile_portfolio 插件的追加键；不存在时整体缺省）
    qp = metrics.get("quantile_portfolio")
    if isinstance(qp, dict) and qp.get("depth_curve"):
        out["quantile_portfolio"] = {
            "depth_curve": qp.get("depth_curve"),
            "depth_curve_tradable": qp.get("depth_curve_tradable"),
            "tradable_domain": qp.get("tradable_domain"),
        }
    # 换手透传：LLM 需要看到 avg_daily_side_turnover 才能遵守换手红线
    # （behavior_rules rule 2 要求检查该字段，但此前 evaluate 结果不透传，
    #  导致 LLM 盲目提交高换手因子被 stage_one 反复拦截）
    if isinstance(qp, dict):
        _turnover_out = out.setdefault("quantile_portfolio", {})
        # ⚠️ 换手必须**同时**写顶层与嵌套，两处消费口径保持一致：
        # agentscope 链路的 response.py 写顶层；本函数此前只写嵌套
        # ``quantile_portfolio`` 下，而 ``scripts/harness_mine._extract`` 与
        # ``alphaagent/mcp_server/tools.py`` 都读**顶层** → 拿到 None →
        # ``harness_mine._flags`` 的换手门（``turn is None → fail``）**结构性永不通过**，
        # 即 harness/MCP 直驱的任何因子都无法判定 stage_one 过门
        # （2026-10-19 实测：15/15 因子全部额外报 ``turnover>0.8`` 而 turn=None）。
        # 顶层级供 harness/MCP/agentscope 统一读取，嵌套层保留向后兼容。
        for _key in ("avg_daily_side_turnover", "avg_rebalance_side_turnover"):
            _val = qp.get(_key)
            if _val is not None:
                _turnover_out[_key] = _val
                out[_key] = _val
    if raw.get("by_month") is not None:
        out["by_month"] = raw["by_month"]
    if raw.get("by_symbol") is not None:
        out["by_symbol"] = raw["by_symbol"]
    return out


class StockEvalService:
    """进程内评估服务，供 mining FactorEvalTools 调用。"""

    def __init__(
        self,
        *,
        sessions: SessionStore | None = None,
        max_parallel_eval: int | None = None,
        profiles: dict[str, EvaluationProfile] | None = None,
        turnover_gate_limit: float | None = None,
    ) -> None:
        self.sessions = sessions or SessionStore()
        self.max_parallel_eval = parse_max_parallel_eval(str(max_parallel_eval)) if max_parallel_eval is not None else parse_max_parallel_eval()
        self._eval_semaphore = threading.Semaphore(self.max_parallel_eval)
        self.evaluation_engine = EvaluationEngine(profiles or default_evaluation_profiles())
        # 换手预筛阈值：由调用方从 run 的 research_spec 按 freq 分档注入
        # （DeliveryCriteria.turnover_gate_limit）；None 回落 defaults 分档。
        # 预筛是省算力的短路优化、不是准入门——阈值必须与 checker 硬门同口径，
        # 否则分档后 0.5~0.65（weekly）的候选在海选被拦，永远到不了 full/stage_one。
        from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
        self.turnover_gate_limit = (
            turnover_gate_limit
            if turnover_gate_limit is not None
            else DeliveryCriteria.defaults().turnover_gate_limit
        )

    def create_session(self, req: SessionCreateRequest) -> SessionCreateResponse:
        from alphaagent.data.adapters.cnequity import CNE_SOURCE
        raw_path = req.panel_path
        if raw_path == CNE_SOURCE:
            # Keep the logical URI intact; Path('cne://') collapses it to 'cne:'.
            resolved_path = CNE_SOURCE
        else:
            resolved_path = Path(raw_path).expanduser().resolve()
        ctx = StockEvalContext(
            panel_path=resolved_path,
            train_start=req.train_start,
            train_end=req.train_end,
            val_start=req.val_start,
            val_end=req.val_end,
            test_start=req.test_start,
            test_end=req.test_end or _test_end_default(req.asset_type),
            label_col=req.label_col,
            include_fundamentals=req.include_fundamentals,
            asset_type=req.asset_type,
            focus_facets=tuple(getattr(req, "focus_facets", ()) or ()),
            columns=tuple(getattr(req, "columns", ()) or ()),
            engine_gate_policy=getattr(req, "engine_gate_policy", None),
            universe=getattr(req, "universe", "all") or "all",
        )
        session = self.sessions.create(ctx)
        # 板块口径一致性检测：面板开关与因子库建库口径不一致时警告（不阻断）
        try:
            from alphaagent.factor.zoo.consistency import warn_if_inconsistent
            from alphaagent.factor.mining.submit import default_factorlib_path

            lib = default_factorlib_path(Path(__file__).resolve().parents[3])
            warn_if_inconsistent(lib)
        except Exception:  # noqa: BLE001  检测失败不阻断会话创建
            pass
        cols = list(session.panel.columns[:12])
        return SessionCreateResponse(
            session_id=session.session_id,
            panel_rows=len(session.panel),
            load_ms=float(session.meta.get("load_ms", 0)),
            columns_sample=cols,
            available_columns=list(session.panel.columns),
        )

    def _run_one(
        self,
        session_id: str,
        *,
        split: str,
        multi_line_expr: str,
        factor_name: str,
        include_detail_tables: bool,
        label_quantile_n: int,
        expected_sign: int | None = None,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        # 收敛：train/val 评估与因子实验室共用同一 EvaluationEngine + profile
        # （train_screen / validation），保持同一预处理与指标管线。
        if profile_id is None:
            profile_id = "train_screen" if split == "train" else "validation"
        # 挖掘批量评估跳过图表生成（逐日 IC/多空/月度分解纯为前端可视化服务，
        # 在 800 万行面板上每次评估额外耗数秒；图表仅因子实验室 eval_profile 需要）
        raw = self.evaluation_engine.evaluate(
            session,
            profile_id=profile_id,
            multi_line_expr=multi_line_expr,
            factor_name=factor_name,
            label_quantile_n=label_quantile_n,
            include_detail_tables=include_detail_tables,
            include_charts=False,
        )
        if not raw.get("ok"):
            return raw
        legacy = _engine_result_to_legacy(raw)
        if include_detail_tables:
            legacy["include_detail_tables"] = True
        return format_eval_response(legacy, expected_sign=expected_sign)

    def _eval_train_two_stage(
        self,
        req: EvalTrainRequest,
    ) -> dict[str, Any]:
        """两段式海选（2026-09-06，docs/alphaagent_对比结果_run1.md）：

        第一段跑 ``train_screen_lite``（仅 cross_sectional_core，门槛规则唯一
        数据源），过线才跑全量 ``train_screen`` 补齐 fmb/组合回测/月度稳健性
        等诊断件。并发基准实测：全量 profile 因诊断件的 GIL 段，4 路并发吞吐
        卡死 0.42 eval/s；core-only 1.99 eval/s。未过线因子占绝大多数，
        这笔诊断开销基本是白付的。引擎零改动；``ALPHA_EVAL_LITE=0`` 退回全量。
        """
        try:
            lite_profile = self.evaluation_engine.profile("train_screen_lite")
        except (KeyError, ValueError):
            lite_profile = None
        if lite_profile is None or lite_profile.rules == ():
            return self._run_one(
                req.session_id,
                split="train",
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                include_detail_tables=req.include_detail_tables,
                label_quantile_n=req.label_quantile_n,
            )
        session = self.sessions.get(req.session_id)
        with self._eval_semaphore:
            raw_lite = self.evaluation_engine.evaluate(
                session,
                profile_id="train_screen_lite",
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                label_quantile_n=req.label_quantile_n,
                include_detail_tables=req.include_detail_tables,
                include_charts=False,
            )
        if not raw_lite.get("ok"):
            return raw_lite
        rule_results = evaluate_rules(raw_lite.get("metrics") or {}, lite_profile.rules)
        if not all(r.get("passed") for r in rule_results):
            legacy = _engine_result_to_legacy(raw_lite)
            resp = format_eval_response(legacy, expected_sign=None)
            # format_eval_response 重建 dict，筛选标记在格式化之后附加
            resp["screen_stage"] = "lite"
            resp["screen_rules"] = rule_results
            resp["skipped_diagnostics"] = [
                m["plugin"] for m in self.evaluation_engine.profile("train_screen").metrics
                if m["plugin"] != "cross_sectional_core"
            ]
            return resp
        # 换手率预筛（2026-09-19，2026-09-22 改分档）：lite 过线后单独跑
        # quantile_portfolio 取换手率，> 分档硬门（self.turnover_gate_limit，
        # 与 delivery_checker 同口径，注入见 ctor）直接短路，省掉全量 fmb/
        # monthly/long_short 等剩余诊断件。实测 lite 过线因子 89% 换手率
        # > 0.5，此预筛短路绝大多数全量评估。ALPHA_EVAL_TURNOVER_PRESCREEN=0 关闭退回全量。
        if _turnover_prescreen_enabled():
            raw_to = self.evaluation_engine.evaluate(
                session,
                profile_id="train_screen_turnover",
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                label_quantile_n=req.label_quantile_n,
                include_detail_tables=False,
                include_charts=False,
            )
            if raw_to.get("ok"):
                qp = (raw_to.get("metrics") or {}).get("quantile_portfolio") or {}
                # 分箱塌缩短路（2026-09-27）：与换手率同一次 quantile_portfolio 结果，
                # 零额外算力。此前只读 turnover、把同一份结果里的 collapse_ratio 丢弃，
                # 导致模型在探索期拿到虚高 IC（lite 只看 core，不含分箱），一路自旋到
                # submit 才被 decile_collapse 拦下。阈值与 delivery_checker 同源（0.30）。
                if _collapse_prescreen_enabled():
                    collapse = qp.get("collapse_ratio") if isinstance(qp, dict) else None
                    if collapse is not None and float(collapse) > _COLLAPSE_GATE_LIMIT:
                        legacy = _engine_result_to_legacy(raw_lite)
                        resp = format_eval_response(legacy, expected_sign=None)
                        resp["screen_stage"] = "collapse_rejected"
                        resp["decile_collapse_ratio"] = float(collapse)
                        # 措辞校正见 _collapse_hint 的 docstring（缺陷 DI）。
                        resp["collapse_hint"] = _collapse_hint(float(collapse))
                        resp["skipped_diagnostics"] = [
                            m["plugin"] for m in self.evaluation_engine.profile("train_screen").metrics
                            if m["plugin"] not in ("cross_sectional_core", "quantile_portfolio")
                        ]
                        return resp
                turnover_val = qp.get("avg_daily_side_turnover") if isinstance(qp, dict) else None
                if turnover_val is not None and float(turnover_val) > self.turnover_gate_limit:
                    # 换手超标短路：用 lite 的 core 指标 + 换手率组装响应，
                    # 标记 screen_stage="turnover_rejected" 让 LLM 看到换手反馈
                    legacy = _engine_result_to_legacy(raw_lite)
                    resp = format_eval_response(legacy, expected_sign=None)
                    resp["screen_stage"] = "turnover_rejected"
                    resp["avg_daily_side_turnover"] = float(turnover_val)
                    resp["avg_rebalance_side_turnover"] = qp.get("avg_rebalance_side_turnover")
                    resp["skipped_diagnostics"] = [
                        m["plugin"] for m in self.evaluation_engine.profile("train_screen").metrics
                        if m["plugin"] not in ("cross_sectional_core", "quantile_portfolio")
                    ]
                    return resp
        raw_full = self.evaluation_engine.evaluate(
            session,
            profile_id="train_screen",
            multi_line_expr=req.multi_line_expr,
            factor_name=req.factor_name,
            label_quantile_n=req.label_quantile_n,
            include_detail_tables=req.include_detail_tables,
            include_charts=False,
        )
        if not raw_full.get("ok"):
            return raw_full
        legacy = _engine_result_to_legacy(raw_full)
        if req.include_detail_tables:
            legacy["include_detail_tables"] = True
        resp = format_eval_response(legacy, expected_sign=None)
        resp["screen_stage"] = "full"
        # 引擎预演：train 过线因子附 val 窗口可交易口径（对齐用户"统计↔实盘"意图）
        self._maybe_engine_preview(session, req.multi_line_expr, resp)
        return resp

    def _maybe_engine_preview(
        self, session: StockEvalSession, multi_line_expr: str, result: dict[str, Any]
    ) -> None:
        """train 过线因子 → val 窗口引擎预演（就地注入 ``result["engine_preview"]``）。

        用户设计意图（2026-09-11 确认）：统计口径（分位组前瞻收益）与实盘口径
        （core.engine 完整约束）必须对齐——此前引擎只在 submit 时首次出现，
        LLM 整个迭代期都在用统计口径选方向，"统计好引擎差"的因子烧掉大量轮次。

        - 直接复用 ``run_engine_gate``（单一真源，零语义漂移）；
        - 窗口 = val（样本外可交易预演）；盲测段仍只属于 submit 链路；
        - 策略 = 本 run 的 engine_gate 配置（用户显式调仓/档位默认/top_pct）；
        - 异常全吞：预演是增益信息，绝不阻断评估。
        """
        try:
            policy = getattr(session.ctx, "engine_gate_policy", None)
            if not isinstance(policy, dict) or not policy.get("enabled", True):
                return
            panel = session.panel
            if panel is None or len(panel) == 0:
                return
            from alphaagent.dsl import eval_factor
            from alphaagent.factor.mining.engine_gate import run_engine_gate

            import numpy as np

            # 辅频聚合表复用：engine_preview 在 full panel 上跑，与 eval 共享
            # "full" split 的辅表缓存（2026-10-06 内存优化）。
            _aux_cache = None
            _get_aux_cache = getattr(session, "get_aux_cache", None)
            if callable(_get_aux_cache):
                try:
                    _aux_cache = _get_aux_cache("full")
                except Exception:  # noqa: BLE001
                    _aux_cache = None
            out = eval_factor(multi_line_expr, panel, aux_cache=_aux_cache)
            values = out.reindex(panel.index).to_numpy(dtype=np.float64)
            # ST 剔除：与 submit 的 engine_gate 同口径（预演不能比终审宽）
            from alphaagent.factor.metrics.st_mask import mask_values as _st_mask_values

            values = _st_mask_values(
                values, panel, asset_type=getattr(session.ctx, "asset_type", None)
            )
            cs = (result.get("metrics") or {}).get("cross_sectional_core") or {}
            ic = cs.get("ic")
            if ic is None:
                ic = (result.get("summary") or {}).get("ic")
            sign = 1 if (isinstance(ic, (int, float)) and ic >= 0) else -1
            gate = run_engine_gate(
                panel,
                values,
                val_start=session.ctx.val_start,
                val_end=session.ctx.val_end,
                direction=sign,
                policy=policy,
                asset_type=getattr(session.ctx, "asset_type", "stock"),
                # 缺陷 CQ：挖掘循环的实时预览，与 submit 交付口径不同
                # （此处 ST mask 已在上面手工施加、物化方式随 session 走），
                # 必须自报来源，避免预览数字被误当成交付数字。
                ruler_source="engine_preview",
                # 缺陷 CR：口径特征必须能被下游重建。本链路在 :402-406 显式
                # 调用了 _st_mask_values ⇒ st_mask=True；物化方式继承
                # session 传入的 panel（本函数不自己 materialize）。
                ruler_extra={"st_mask": True, "materialize": "inherited"},
            )
            m = gate.get("metrics") or {}
            result["engine_preview"] = {
                "window": {"start": session.ctx.val_start, "end": session.ctx.val_end},
                "freq": policy.get("freq"),
                "passed": bool(gate.get("passed")),
                "annual_return": m.get("annual_return"),
                "excess_annual": m.get("excess_annual"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "fail_reasons": gate.get("fail_reasons") or [],
                "note": (
                    "val 窗口可交易口径预演：完整 T+1/涨跌停/停牌/流动性/成本约束，"
                    "选股口径同交付策略（与分位组前瞻收益统计口径不可直接比较）"
                ),
            }
        except Exception as exc:  # noqa: BLE001 — 预演绝不阻断评估
            result["engine_preview"] = {"error": f"{type(exc).__name__}: {exc}"}

    def eval_train(self, req: EvalTrainRequest) -> dict[str, Any]:
        if _eval_lite_enabled():
            return self._eval_train_two_stage(req)
        with self._eval_semaphore:
            return self._run_one(
                req.session_id,
                split="train",
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                include_detail_tables=req.include_detail_tables,
                label_quantile_n=req.label_quantile_n,
            )

    def eval_val(self, req: EvalValRequest) -> dict[str, Any]:
        with self._eval_semaphore:
            return self._run_one(
                req.session_id,
                split="val",
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                include_detail_tables=req.include_detail_tables,
                label_quantile_n=req.label_quantile_n,
                expected_sign=req.expected_sign,
            )

    def eval_profile(self, req: EvalProfileRequest) -> dict[str, Any]:
        with self._eval_semaphore:
            session = self.sessions.get(req.session_id)
            result = self.evaluation_engine.evaluate(
                session,
                profile_id=req.profile_id,
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                include_charts=req.include_charts,
            )
            if result.get("ok"):
                record = session.candidates.record_evaluation(result)
                result["candidate"]["candidate_id"] = record.candidate_id
                result["candidate_state"] = record.state
            return result

    def record_candidate_review(self, session_id: str, candidate_id: str, review: dict[str, Any]) -> dict[str, Any] | None:
        session = self.sessions.get(session_id)
        record = session.candidates.record_review(candidate_id, review)
        if record is None:
            return None
        return {"candidate_id": record.candidate_id, "state": record.state}

    def release_session(self, session_id: str) -> None:
        """释放一次性会话（丢弃 panel 引用），让几 GB 内存可回收。

        仅用于单次评估 API（评估完即释放，不做 LRU 缓存）；
        批量挖掘场景的会话由 run 生命周期管理，不调用此方法。
        """
        self.sessions.remove(session_id)
