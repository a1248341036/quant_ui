# -*- coding: utf-8 -*-
"""评估前 advisory、尝试查询和管理接口。"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import OrderedDict
from typing import Any

from .calibration import _apv_gate, _eq7_confidence
from .constants import (
    DAILY_TURNOVER_CALIBERS,
    EXCESS_CALIBERS,
    POSITIVE_VERDICTS_READ,
    TURNOVER_CALIBERS,
    VERDICT_ORDER,
)
from .diagnostics import _parse_args
from .expressions import _structure_fingerprint, classify_family, motif_from_note


def _effective_phase() -> str:
    """当前**轮次**的研报阶段：优先 `turn_phase`，回落 `phase`。

    `phase` 会被 `_dispatch` 在复现过线时翻成 `diverge`（推进后续轮），而本轮题面仍是复现
    → "按轮"的判定（豁免/缓存）读 `phase` 会在同一轮内自相矛盾（2026-10-04 实测：
    run `eb785f4298b9` 06:34:09 PASS 后、06:34:43 起 6 次复现轮硬拦）。
    """
    try:
        from alphaagent.factor.mining.report_channels import get_run_gate

        gate = get_run_gate() or {}
        return str(gate.get("turn_phase") or gate.get("phase") or "")
    except Exception:  # noqa: BLE001
        return ""


def _reproduce_phase_active() -> bool:
    """当前是否处于研报**复现阶段**（复现是任务强制动作，非自由探索）。

    2026-10-04 实测（run `6597fe0e0c84`）：死路硬拦 17 次里 **14 次发生在复现阶段**
    （`RQ_2f2436` 单题 11 次）—— 复现门要求"忠实复现研报机制"，而记忆层把该结构判成已知
    死路并硬拦，两条硬约束互锁：该题永远无法过复现门，且每轮白烧调用。
    复现阶段改为**只提醒不硬拦**（advisory 照旧输出，模型仍能看到"这个方向历史上弱"）；
    发散阶段与非研报模式行为不变。
    """
    try:
        from alphaagent.factor.mining.report_channels import get_run_gate

        gate = get_run_gate() or {}
        return _effective_phase() == "reproduce" and bool(gate.get("required"))
    except Exception:  # noqa: BLE001 — 判定失败按"非复现"处理（保持原硬拦语义，不静默放宽）
        return False


def _phase_tag() -> str:
    """当前研报阶段标签（`reproduce` / `diverge` / 其他模式的 `''`）——**只用于 advisory 缓存键**。

    2026-10-04：`exempt_from_block` 依赖阶段，缓存键必须同步含阶段；且必须用**轮次阶段**
    （`_effective_phase`）——否则复现过线把 `phase` 翻成 diverge 后，本轮剩余调用写下的缓存
    条目会在下一轮复现时被复用（实测 run `eb785f4298b9` 复现轮仍硬拦 6 次）。
    """
    try:
        from alphaagent.factor.mining.report_channels import get_run_gate

        gate = get_run_gate() or {}
        return f"{_effective_phase()}:{int(bool(gate.get('required')))}"
    except Exception:  # noqa: BLE001
        return ""

# recent() 服务端排序白名单：前端排序列 → SQL 表达式（metrics 为 JSON 字段）。
# 覆盖率存在双键（新键缺失时回退旧键）；年化超额的排序链从 EXCESS_CALIBERS 派生。其余直接取单键。
_RECENT_SORT_EXPRS: dict[str, str] = {
    "updated_at": "updated_at",
    "factor_name": "factor_name",
    "stage": "stage",
    "attempts": "CAST(attempts AS REAL)",
    "ic": "CAST(json_extract(metrics_json, '$.ic') AS REAL)",
    "icir": "CAST(json_extract(metrics_json, '$.icir') AS REAL)",
    # 分窗口 IC：训练 IC 回退旧条目的 ic（历史记录 ic 即评估窗口 IC）
    "train_ic": (
        "COALESCE(CAST(json_extract(metrics_json, '$.train_ic') AS REAL), "
        "CAST(json_extract(metrics_json, '$.ic') AS REAL))"
    ),
    "val_ic": "CAST(json_extract(metrics_json, '$.val_ic') AS REAL)",
    "test_ic": "CAST(json_extract(metrics_json, '$.test_ic') AS REAL)",
    "coverage": (
        "COALESCE(CAST(json_extract(metrics_json, '$.coverage') AS REAL), "
        "CAST(json_extract(metrics_json, '$.factor_coverage') AS REAL))"
    ),
    "sharpe": "CAST(json_extract(metrics_json, '$.sharpe') AS REAL)",
    "excess_sharpe": "CAST(json_extract(metrics_json, '$.excess_sharpe') AS REAL)",
    "annualized_return": "CAST(json_extract(metrics_json, '$.annualized_return') AS REAL)",
    # 缺陷 DH：年化超额有多个来源口径。排序链**从 EXCESS_CALIBERS 派生**（与落库侧
    # `_flatten_backtest_metrics` 同一张表、同一顺序），不再手写第二份 COALESCE——
    # 手写的第二份会漏掉后来新增的来源（纪律：手挑白名单必漏第 N+1 个）。
    # 规范键排第一（落库时已按「可交易组合净值优先」定过），显式键兜住「规范键缺、
    # 但某个来源有值」的记录。
    "annualized_excess_return": "COALESCE("
    + ", ".join(
        [f"CAST(json_extract(metrics_json, '$.annualized_excess_return') AS REAL)"]
        + [f"CAST(json_extract(metrics_json, '$.{key}') AS REAL)" for key, _label, _note in EXCESS_CALIBERS]
    )
    + ")",
    "max_drawdown": "CAST(json_extract(metrics_json, '$.max_drawdown') AS REAL)",
    # 缺陷 GQ：「组合年换手」列曾把**日频单边换手**当成年值（键名说年、值说日），
    # 排序链因此把「年 46 倍」与「日 0.19」混在一把尺子上。现在：
    #   ① 优先年化口径（TURNOVER_CALIBERS，登记表派生）；
    #   ② 规范键 `annual_turnover` 只在**来源已登记又不是日频旧值**时参与；
    #   ③ 旧记录（无 source / source=legacy_daily）不再冒充年换手，排序里视为缺值——
    #      它们的真实信息在 `daily_side_turnover`，单位不同不能与年值比大小。
    "annual_turnover": "COALESCE("
    + ", ".join(
        f"CAST(json_extract(metrics_json, '$.{key}') AS REAL)" for key, _label, _note in TURNOVER_CALIBERS
    )
    + ", CASE WHEN json_extract(metrics_json, '$.annual_turnover_source') IS NOT NULL"
    " AND json_extract(metrics_json, '$.annual_turnover_flag') IS NULL"
    " THEN CAST(json_extract(metrics_json, '$.annual_turnover') AS REAL) END)",
    "daily_side_turnover": "COALESCE("
    + ", ".join(
        f"CAST(json_extract(metrics_json, '$.{key}') AS REAL)" for key, _label, _note in DAILY_TURNOVER_CALIBERS
    )
    + ")",
    "daily_overlap": "CAST(json_extract(metrics_json, '$.daily_overlap') AS REAL)",
    "monotonicity": "CAST(json_extract(metrics_json, '$.monotonicity') AS REAL)",
}


# 正向 verdict 集合的 SQL IN 占位（①b 指纹正证据查重；sorted 保证参数顺序稳定）
_POSITIVE_VERDICTS_READ = sorted(POSITIVE_VERDICTS_READ)
_POSITIVE_PH = ",".join("?" * len(_POSITIVE_VERDICTS_READ))

_ADVISORY_CACHE_TTL = 60.0
_ADVISORY_CACHE_MAXSIZE = 512


class AdvisoryMixin:
    """评估前 advisory（硬提醒）与查询/管理接口。"""

    def _get_advisory_cache(self) -> OrderedDict[tuple[str, str | None, str | None], tuple[float, dict[str, Any] | None]]:
        if not hasattr(self, "_advisory_cache"):
            self._advisory_cache = OrderedDict()
        return self._advisory_cache

    def clear_advisory_cache(self) -> None:
        """清空 advisory 缓存（写入或测试重置时调用）。"""
        if hasattr(self, "_advisory_cache"):
            self._advisory_cache.clear()

    # ── 评估前 advisory ──

    def advisory_for(
        self,
        expression: str | None,
        *,
        edit_note: str | None = None,
        current_run_id: str | None = None,
        enable_advisory_cache: bool = True,
    ) -> dict[str, Any] | None:
        """评估前硬提醒通道（v3：指纹负证据 / 指纹正证据 / 意向编辑 APV 双门）。默认只提醒不拦截。

        返回 None（无提醒）或 {"advisories": [...], "blocked": False}。
        - duplicate_known_dead_end：同结构指纹负证据累计 ≥dead_end_min_attempts 次尝试
          （同表达式重试，或同骨架换窗口/参数的多个变体）→ 已知死路，
          `hard_block_duplicates=True` 时由调用方（tools.dispatch）升级为拦截；
          过线豁免条目 exempt_from_block=True 不硬拦；
        - duplicate_prior_result：同结构指纹曾有正向结果（promising/入库）→ 重复劳动
          提醒（历史条目名/verdict/IC/未晋升原因），仅提醒、永不拦截——建议直接 submit 走入库门槛；
        - edit_veto：意向编辑 APV 双门否决。

        组件消融 M12（enable_advisory_cache=False）：每次评估直查库，跳过 LRU 缓存，
        验证 advisory 缓存对吞吐的贡献。
        """
        if not expression:
            return None
        expression = str(expression).strip()
        if not expression:
            return None

        fingerprint = _structure_fingerprint(expression)
        # 缓存键含**阶段**：`exempt_from_block` 依赖阶段（复现阶段豁免硬拦），
        # 阶段不入键会让上一阶段的判定被复用（2026-10-04 实测：复现阶段仍被硬拦 11 次）。
        cache_key = (fingerprint or expression, edit_note, current_run_id, _phase_tag())
        cache = self._get_advisory_cache()
        now = time.monotonic()
        if enable_advisory_cache:
            if cache_key in cache:
                cached_ts, cached_val = cache[cache_key]
                if now - cached_ts < _ADVISORY_CACHE_TTL:
                    # 命中即移动到末尾（刷新 LRU 活跃度，P2-2）
                    cache.move_to_end(cache_key)
                    return cached_val
                else:
                    cache.pop(cache_key, None)

        findings: list[dict[str, Any]] = []
        family = classify_family("", expression)
        with self._open() as conn:
            # ① 指纹负证据：同一结构指纹的已否定条目累计 ≥dead_end_min_attempts 次尝试 → 已知死路。
            #    跨变体聚合：同骨架换窗口/参数刷出的 weak/revise_required 变体各自
            #    attempts=1，但同构已多轮失败、再测同构无新增信息，一并计入死路。
            #    三重过线豁免：
            #      a) 当前 run 内豁免：若表达式在当前 run 内已出过正向信号（promising/通过海选），绝对不拦；
            #      b) 历史正向豁免：该指纹已有正向历史条目时不判死路（结构已被证明出过信号，失败变体为迭代噪声）；
            #      c) **复现阶段豁免**（2026-10-04）：复现是任务强制动作，硬拦会让该题永远过不了复现门
            #         （实测 run 6597fe0e0c84：同题被拦 11 次）→ 只提醒不硬拦，见 _reproduce_phase_active()。
            if fingerprint:
                # 检查当前 run 内是否有过线记录
                curr_run_passed = False
                if current_run_id:
                    curr_run_row = conn.execute(
                        f"""
                        SELECT 1 FROM memory_entries
                        WHERE structure_fingerprint = ?
                          AND last_run_id = ?
                          AND verdict IN ({_POSITIVE_PH})  -- 含历史字面量 promising（POSITIVE_VERDICTS_READ）
                        LIMIT 1
                        """,
                        (fingerprint, str(current_run_id), *_POSITIVE_VERDICTS_READ),
                    ).fetchone()
                    curr_run_passed = curr_run_row is not None

                pos_exists = conn.execute(
                    f"""
                    SELECT 1 FROM memory_entries
                    WHERE structure_fingerprint = ?
                      AND verdict IN ({_POSITIVE_PH})  -- 含历史字面量 promising（POSITIVE_VERDICTS_READ）
                    LIMIT 1
                    """,
                    (fingerprint, *_POSITIVE_VERDICTS_READ),
                ).fetchone()
                has_positive = pos_exists is not None or curr_run_passed
                agg = conn.execute(
                    """
                    SELECT COUNT(*) AS n_entries, COALESCE(SUM(attempts), 0) AS n_tries
                    FROM memory_entries
                    WHERE structure_fingerprint = ?
                      AND verdict IN ('rejected', 'revise_required', 'weak')
                    """,
                    (fingerprint,),
                ).fetchone()
                if agg and not has_positive and (
                    int(agg["n_entries"]) >= self.dead_end_min_attempts
                    or int(agg["n_tries"]) >= self.dead_end_min_attempts
                ):
                    row = conn.execute(
                        """
                        SELECT factor_name, verdict, fail_detail, attempts FROM memory_entries
                        WHERE structure_fingerprint = ?
                          AND verdict IN ('rejected', 'revise_required', 'weak')
                        ORDER BY updated_at DESC LIMIT 1
                        """,
                        (fingerprint,),
                    ).fetchone()
                    verdict = str(row["verdict"] or "") if row else ""
                    if row and row["fail_detail"]:
                        reason = str(row["fail_detail"])
                    else:
                        reason = f"已累计 {int(agg['n_tries'])} 次评估未通过（最新 {verdict}）"
                    scope = f"，{int(agg['n_entries'])} 个变体" if int(agg["n_entries"]) > 1 else ""
                    latest = f"，最新 {row['factor_name']}" if row else ""
                    findings.append({
                        "kind": "duplicate_known_dead_end",
                        "message": (
                            f"该表达式结构与历史死路相同：同构已评估 {int(agg['n_tries'])} 次"
                            f"{scope}{latest}（{reason}），不建议继续同构重复评估。"
                        ),
                        "exempt_from_block": bool(curr_run_passed) or _reproduce_phase_active(),
                    })

            # ①b 指纹正证据：同结构曾有正向 verdict（promising/入库）→ 重复劳动提醒。
            #    结构已证明出过信号，永不判死路（① 已豁免）、仅提醒不拦截——
            #    hard_block_duplicates 只作用于纯失败指纹。正证据与失败变体并存时，
            #    只输出本提醒：正确动作是变异或以父本继续提交通过晋升卡点，而非机械重测。
            if fingerprint:
                pos_row = conn.execute(
                    f"""
                    SELECT factor_name, verdict, fail_detail, attempts, metrics_json, updated_at,
                           COUNT(*) OVER () AS n_positive
                    FROM memory_entries
                    WHERE structure_fingerprint = ?
                      AND verdict IN ({_POSITIVE_PH})  -- 含历史字面量 promising（POSITIVE_VERDICTS_READ）
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (fingerprint, *_POSITIVE_VERDICTS_READ),
                ).fetchone()
                if pos_row:
                    metrics = json.loads(pos_row["metrics_json"] or "{}")
                    metric_bits = []
                    for key in ("ic", "val_ic", "icir", "rank_ic"):
                        v = metrics.get(key)
                        if isinstance(v, (int, float)) and v == v:
                            metric_bits.append(f"{key}={v:+.4f}")
                    fail = str(pos_row["fail_detail"] or "").strip()
                    name = str(pos_row["factor_name"])
                    when = str(pos_row["updated_at"] or "")[:10]
                    metrics_txt = ("，" + "，".join(metric_bits)) if metric_bits else ""
                    fail_txt = f"，未晋升原因：{fail}" if fail else ""
                    action_advice = (
                        "若当前换手/ICIR未过门槛请勿盲目提交，建议先降噪重构；若已全面达标建议直接 submit 走入库门槛；"
                        "或以其为父本做显式变异（parent_factor=该历史因子 + edit_note 说明改动点）。"
                    )
                    # 同 run 内已评估过同构 → 事实前缀（依赖 current_run_id 传入，None 时为空串）
                    curr_run_evaluated = False
                    if current_run_id:
                        curr_run_evaluated = bool(conn.execute(
                            "SELECT 1 FROM memory_entries WHERE structure_fingerprint=? AND last_run_id=? LIMIT 1",
                            (fingerprint, str(current_run_id)),
                        ).fetchone())
                    run_prefix = "本 run 内已测过同构，" if curr_run_evaluated else ""
                    findings.append({
                        "kind": "duplicate_prior_result",
                        "message": (
                            f"{run_prefix}该表达式结构与历史条目重复：{name}（{when}，verdict={pos_row['verdict']}"
                            f"{metrics_txt}，已评估 {int(pos_row['attempts'])} 次{fail_txt}）。"
                            f"同结构已测出过信号，勿原样重测：{action_advice}"
                        ),
                        "prior_factor": name,
                        "prior_verdict": str(pos_row["verdict"]),
                        "prior_updated_at": pos_row["updated_at"],
                        "n_prior_positive": int(pos_row["n_positive"]),
                        "exempt_from_block": True,
                    })

            # ② 意向编辑 APV：从 edit_note 解析 motif，查 cells 统计否决
            motif = motif_from_note(edit_note) if edit_note else None
            if motif and motif != "other":
                self._edit_veto_findings(conn, family, motif, findings)

        res = {"advisories": findings, "blocked": False} if findings else None
        if enable_advisory_cache:
            # 超限时按 LRU 淘汰最久未命中的条目（OrderedDict 首端 = 最久未用，P2-2）
            while len(cache) >= _ADVISORY_CACHE_MAXSIZE:
                cache.popitem(last=False)
            cache[cache_key] = (now, res)
        return res

    def exact_duplicate_prior(self, expression: str | None) -> dict[str, Any] | None:
        """精确重复检查：同结构指纹且表达式逐字相同的最新**正向**历史条目。

        与 ``advisory_for`` 的 duplicate_prior_result（提醒）不同——本方法供
        evaluate_factor 在评估执行**前**调用：表达式与历史完全一致时，重跑
        评估零信息增量，调用方应直接拦截并回放历史结果（变异不受影响——
        任何变异都会改变指纹或表达式字符串，不落入本方法）。

        返回 None（无精确重复）或 {"factor_name","verdict","ic","icir",
        "metrics_json","updated_at","entry_id"}。
        """
        if not expression or not str(expression).strip():
            return None
        fingerprint = _structure_fingerprint(str(expression).strip())
        if not fingerprint:
            return None
        with self._open() as conn:
            row = conn.execute(
                f"""
                SELECT id, factor_name, verdict, metrics_json, updated_at, expression
                FROM memory_entries
                WHERE structure_fingerprint = ?
                  AND verdict IN ({_POSITIVE_PH})
                ORDER BY updated_at DESC LIMIT 20
                """,
                (fingerprint, *_POSITIVE_VERDICTS_READ),
            ).fetchall()
        canonical = "\n".join(
            line.strip() for line in str(expression).strip().splitlines() if line.strip()
        )
        for row in row or ():
            prior_expr = "\n".join(
                line.strip() for line in str(row["expression"] or "").splitlines() if line.strip()
            )
            if prior_expr == canonical:
                try:
                    metrics = json.loads(row["metrics_json"] or "{}")
                except (json.JSONDecodeError, TypeError):
                    metrics = {}
                return {
                    "entry_id": row["id"],
                    "factor_name": str(row["factor_name"]),
                    "verdict": str(row["verdict"]),
                    "ic": metrics.get("ic"),
                    "icir": metrics.get("icir"),
                    "updated_at": row["updated_at"],
                    "metrics_json": row["metrics_json"],
                }
        return None

    def _edit_veto_findings(
        self,
        conn: sqlite3.Connection,
        family: str,
        motif: str,
        findings: list[dict[str, Any]],
    ) -> None:
        """意向编辑 APV：同 (family, motif) 各桶加权成败 + 残差置信 → 双门否决。"""
        rows = conn.execute(
            "SELECT * FROM memory_cells WHERE family = ? AND motif = ?",
            (family, motif),
        ).fetchall()
        if not rows:
            return
        s_w_total = 0.0
        f_w_total = 0.0
        residuals_all: list[float] = []
        for row in rows:
            s_w, f_w = self._weighted_counts(row)
            s_w_total += s_w
            f_w_total += f_w
            residuals_all.extend(json.loads(row["residuals_json"] or "[]"))
        if f_w_total <= 0:
            return
        conf = _eq7_confidence(residuals_all) if residuals_all else 0.0
        vetoed, severity, _ = _apv_gate(
            s_w_total, f_w_total, conf,
            tau_c=self.apv_tau_c,
            tau_v=self.apv_tau_v,
        )
        if vetoed:
            findings.append({
                "kind": "edit_veto",
                "message": (
                    f"编辑类型 {motif} 在该信号族（{family}）历史失败 "
                    f"{f_w_total:.2g} 次（成功 {s_w_total:.2g}），APV 双门否决；请换编辑方向。"
                ),
                "severity": severity,
            })

    # ── 尝试查询 ──

    def query_for_attempts(
        self,
        research_goal: str,
        recent_rows: list[dict[str, Any]],
        *,
        max_recent_attempts: int = 8,
        max_expression_chars: int = 1200,
    ) -> str:
        """构建检索查询：goal + 当前 run 最近工作的因子/表达式/错误证据块。"""
        parts = [str(research_goal or "A股日频因子挖掘")]
        for row in list(recent_rows)[-max(0, int(max_recent_attempts)):]:
            args = _parse_args(row.get("arguments_raw"))
            factor_name = str(args.get("factor_name") or "").strip() or str(row.get("factor_name") or "").strip()
            expression = str(args.get("multi_line_expr") or "").strip() or str(row.get("expression") or "").strip()
            error = str(row.get("error") or "").strip()
            if factor_name:
                parts.append(factor_name)
            if expression:
                parts.append(expression[:max_expression_chars])
            if error:
                parts.append(error[:300])
            interaction = args.get("interaction")
            if isinstance(interaction, dict):
                parts.append(str(interaction.get("interaction_type") or ""))
                parts.append(str(interaction.get("base_signal") or ""))
                parts.append(str(interaction.get("condition_signal") or ""))
                parts.append(str(interaction.get("economic_mechanism") or ""))
        return "\n".join(part for part in parts if part)

    # ── 管理接口（v2 兼容）──

    def recent(self, *, limit: int = 50, offset: int = 0,
               order: str = "recent", verdict: str = "",
               sort: str = "", dir: int = 0,
               stage_not: str = "", verdict_not: str = "") -> tuple[list[dict[str, Any]], int]:
        """分页返回条目，支持服务端 verdict 过滤与按列排序（分页 UI 口径）。

        order="recent"（默认）: updated_at DESC, rowid DESC —— 最新评估在前；
        研究总结页默认口径，新 run 的条目（多为 weak/rejected）不再被
        verdict 优先级压到深部分页不可见。
        order="verdict": 正值 verdict 优先 + 时间倒序（旧口径，正证据一屏可见）。
        sort/dir 覆盖 order：sort 为 _RECENT_SORT_EXPRS 白名单键（含 metrics JSON
        字段，verdict 列按 VERDICT_ORDER 排名），dir=1 升序 / -1 降序；
        NULL 值恒排最后。未知名回落 updated_at。
        verdict 非空（须为合法 verdict）时只返回该档条目，total 为过滤后总数。
        stage_not 非空时排除该 stage（如夜段归档 night_summary 非评估窗口，
        不进研究总结评估台账；不传不过滤，研究记忆库等全景视图不受影响）。
        verdict_not 非空时按逗号分隔的 verdict 清单排除条目（2026-10-26：冷轨
        cold_approved/cold_dead 是评估赛道/模式的档位而非交付阶段，不进研究
        总结台账；不传不过滤）。

        返回 (entries, total)。
        """
        if hasattr(self, "flush_writes"):
            self.flush_writes()
        case_parts = " ".join(
            f"WHEN '{v}' THEN {rank}" for v, rank in VERDICT_ORDER.items()
        )
        sort_expr = _RECENT_SORT_EXPRS.get(sort) if sort else None
        if sort == "verdict":
            sort_expr = f"CASE verdict {case_parts} ELSE 99 END"
        conditions, where_args = [], []
        if verdict and verdict in VERDICT_ORDER:
            conditions.append("verdict = ?")
            where_args.append(verdict)
        if stage_not:
            conditions.append("stage != ?")
            where_args.append(stage_not)
        if verdict_not:
            vn_list = [v.strip() for v in str(verdict_not).split(",") if v.strip()]
            if vn_list:
                conditions.append(
                    f"verdict NOT IN ({','.join('?' for _ in vn_list)})"
                )
                where_args.extend(vn_list)
        where_sql = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        if sort_expr is not None:
            direction = "DESC" if dir == -1 else "ASC"
            order_sql = (f"({sort_expr} IS NULL), {sort_expr} {direction}, "
                         f"rowid {direction}")
        elif order == "verdict":
            order_sql = f"CASE verdict {case_parts} ELSE 99 END, updated_at DESC"
        else:
            # id 是表达式指纹（十六进制串）非时间序，插入顺序用 rowid
            order_sql = "updated_at DESC, rowid DESC"
        with self._open() as conn:
            total = int(conn.execute(
                f"SELECT COUNT(*) FROM memory_entries {where_sql}",
                where_args,
            ).fetchone()[0])
            rows = conn.execute(
                f"""
                SELECT * FROM memory_entries
                {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*where_args, max(0, int(limit)), max(0, int(offset))],
            ).fetchall()
            return self._hydrate_entries(conn, rows), total

    def list_cells(self) -> list[dict[str, Any]]:
        """全部 SSPM 单元（编辑统计层明细），供 UI 门控视图使用。"""
        with self._open() as conn:
            rows = conn.execute("SELECT * FROM memory_cells ORDER BY updated_at DESC").fetchall()
            return [
                {
                    "family": row["family"],
                    "motif": row["motif"],
                    "parent_bucket": row["parent_bucket"],
                    "explicit_s": float(row["explicit_s"] or 0),
                    "explicit_f": float(row["explicit_f"] or 0),
                    "implicit_s": float(row["implicit_s"] or 0),
                    "implicit_f": float(row["implicit_f"] or 0),
                    "residuals": json.loads(row["residuals_json"] or "[]"),
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ]

    def list_experience(self, *, kind: str | None = None) -> list[dict[str, Any]]:
        """经验层条目（success_pattern / forbidden / insight）。"""
        with self._open() as conn:
            if kind:
                rows = conn.execute(
                    "SELECT * FROM memory_experience WHERE kind = ? ORDER BY updated_at DESC",
                    (kind,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM memory_experience ORDER BY updated_at DESC").fetchall()
            return [
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "name": row["name"],
                    "content": row["content"],
                    "template": row["template"],
                    "example_factors": json.loads(row["example_factors_json"] or "[]"),
                    "correlated": json.loads(row["correlated_json"] or "[]"),
                    "typical_correlation": row["typical_correlation"],
                    "occurrence_count": int(row["occurrence_count"] or 1),
                    "run_id": row["run_id"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ]

    def statistics(self, *, stage_not: str = "", verdict_not: str = "") -> dict[str, Any]:
        """研究记忆统计。stage_not/verdict_not 非空时 entries 与 verdict_counts
        同步排除（与研究总结评估台账口径一致；不传为全量口径）。"""
        with self._open() as conn:
            vn_list = [v.strip() for v in str(verdict_not).split(",") if v.strip()] if verdict_not else []
            stage_args: tuple = (stage_not,) if stage_not else ()
            stage_where_entries = "WHERE stage != ?" if stage_not else ""
            if stage_not and vn_list:
                stage_where_entries += f" AND verdict NOT IN ({','.join('?' for _ in vn_list)})"
                stage_args = (stage_not, *vn_list)
            elif vn_list:
                stage_where_entries = f"WHERE verdict NOT IN ({','.join('?' for _ in vn_list)})"
                stage_args = tuple(vn_list)
            entry_count = int(conn.execute(
                f"SELECT COUNT(*) FROM memory_entries {stage_where_entries}",
                stage_args,
            ).fetchone()[0])
            obs_where = []
            obs_args: list = []
            if stage_not:
                obs_where.append("e.stage != ?")
                obs_args.append(stage_not)
            if vn_list:
                obs_where.append(f"e.verdict NOT IN ({','.join('?' for _ in vn_list)})")
                obs_args.extend(vn_list)
            obs_clause = ("WHERE " + " AND ".join(obs_where)) if obs_where else ""
            obs_rows = conn.execute(
                f"""
                SELECT e.verdict AS verdict, COUNT(*) AS n
                FROM memory_observations o
                JOIN memory_entries e ON e.id = o.entry_id
                {obs_clause}
                GROUP BY e.verdict
                """,
                tuple(obs_args),
            ).fetchall()
            cells = int(conn.execute("SELECT COUNT(*) FROM memory_cells").fetchone()[0])
            experience = int(conn.execute("SELECT COUNT(*) FROM memory_experience").fetchone()[0])
        counts = {str(row["verdict"] or "unknown"): int(row["n"]) for row in obs_rows}
        attempts = sum(counts.values())
        return {
            "entries": entry_count,
            "observations": attempts,
            "verdict_counts": counts,
            "cells": cells,
            "experience": experience,
            "train_to_validated_rate": round(counts.get("validated", 0) / attempts, 4) if attempts else None,
            "production_rate": round(counts.get("production_approved", 0) / attempts, 4) if attempts else None,
        }

    def delete_entry(self, entry_id: str) -> bool:
        """删除单条记忆（级联清理 observations/FTS/cells 关联）。"""
        with self._open() as conn:
            cursor = conn.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            return cursor.rowcount > 0

    def purge_factor(
        self,
        *,
        factor_names: list[str] | tuple[str, ...] = (),
        expressions: list[str] | tuple[str, ...] = (),
        factor_uids: list[str] | tuple[str, ...] = (),
    ) -> int:
        """删除与指定因子相关的全部记忆条目（含 FTS 与观察记录，经级联/触发器）。

        factor_uids 是首选口径（中台 ID，精确无歧义）；factor_names/expressions
        为兼容路径（存量未回填行兜底）。结束后清理 memory_factors 中的孤儿维表行。
        """
        ids = {self.entry_signature(e) for e in expressions if e}
        names = [n for n in factor_names if n]
        uids = [u for u in factor_uids if u]
        if not ids and not names and not uids:
            return 0
        deleted = 0
        with self._open() as conn:
            for uid in uids:
                cursor = conn.execute("DELETE FROM memory_entries WHERE factor_uid = ?", (uid,))
                deleted += cursor.rowcount
            for eid in ids:
                cursor = conn.execute("DELETE FROM memory_entries WHERE id = ?", (eid,))
                deleted += cursor.rowcount
            for name in names:
                cursor = conn.execute("DELETE FROM memory_entries WHERE factor_name = ?", (name,))
                deleted += cursor.rowcount
            conn.execute(
                "DELETE FROM memory_factors WHERE uid NOT IN "
                "(SELECT DISTINCT factor_uid FROM memory_entries WHERE factor_uid IS NOT NULL)"
            )
        return deleted