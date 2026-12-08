# -*- coding: utf-8 -*-
"""历史 JSONL 轨迹回填与 v3 幂等迁移。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .calibration import _parent_bucket
from ..toolresults import resolve_tool_result_rows
from .constants import (
    BASELINE_HALF_LIFE_DAYS,
    LEGACY_DAILY_TURNOVER_CEILING,
    LEGACY_TURNOVER_BACKFILL_KEY,
    POSITIVE_VERDICTS_READ,
)
from .diagnostics import _SUCCESS_SIGNATURES, _extract_fail_detail, _match_signature, _now, _parse_args, _rebuild_conclusion, _safe_float
from .expressions import (
    _structure_fingerprint,
    _tokens,
    classify_family,
    expression_features,
    expression_ops,
    expression_windows,
    extract_edit_motif,
)


_LOGGER = logging.getLogger(__name__)


class BackfillMixin:
    """历史回填：UI JSONL 轨迹重放 + v1/v2→v3 幂等迁移。"""

    # ── JSONL 回填 ──

    def backfill_from_logs(self, log_root: Path) -> int:
        """从 UI JSONL 轨迹回放建库（backfill_done 防重复回放）。

        只要标记存在（无论库内是否还有条目），就不再回放历史日志。
        """
        with self._open() as conn:
            existing = conn.execute("SELECT 1 FROM memory_entries LIMIT 1").fetchone()
            done = conn.execute("SELECT v FROM store_meta WHERE k = 'backfill_done'").fetchone()
            if existing or done:
                if not done:
                    conn.execute(
                        "INSERT OR REPLACE INTO store_meta(k, v) VALUES ('backfill_done', '1')"
                    )
                return 0
        count = 0
        for log_path in sorted(Path(log_root).glob("*/run_*.jsonl")):
            try:
                lines = log_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict) or event.get("event") != "tool_results":
                    continue
                # 外置结果必须从 .gz 工件读回（缺陷 LY / 纪律 227），否则大 payload
                # 在这里是 `result=None`，回填会静默漏掉这些行。
                rows, _ref_source = resolve_tool_result_rows(event, log_path.parent)
                for row in rows:
                    if isinstance(row, dict) and self.record_tool_result(run_id=log_path.parent.name, row=row):
                        count += 1
        with self._open() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO store_meta(k, v) VALUES ('backfill_done', '1')"
            )
        return count

    # ── 调仓频率回填 ──

    def backfill_freq_from_run_specs(self, log_root: Path) -> dict[str, int]:
        """按 last_run_id 关联 run 目录的 research_spec.json 快照，回填调仓频率/档位。

        只补 metrics 里没有 rebalance_freq 的条目（幂等，不覆盖真实记录）；
        写入 freq_source="derived_run_spec" 与 recorded 口径区分。
        run 目录缺失/无 spec/无 freq 的条目保持不动。
        """
        summary = {"scanned": 0, "updated": 0, "skipped_present": 0, "unresolvable": 0}
        root = Path(log_root)
        with self._open() as conn:
            rows = conn.execute("SELECT id, last_run_id, metrics_json FROM memory_entries").fetchall()
            for row in rows:
                summary["scanned"] += 1
                metrics = json.loads(row["metrics_json"] or "{}")
                # 幂等：已带真实记录（run_spec 落库）或已回填过的条目跳过
                if metrics.get("rebalance_freq") or metrics.get("freq_source") in {"run_spec", "derived_run_spec"}:
                    summary["skipped_present"] += 1
                    continue
                rid = str(row["last_run_id"] or "")
                freq: str | None = None
                mode: str | None = None
                spec_path = root / rid / "research_spec.json" if rid else None
                if spec_path and spec_path.is_file():
                    try:
                        spec = json.loads(spec_path.read_text(encoding="utf-8"))
                        gate = ((spec.get("delivery_policy") or {}).get("production") or {}).get("engine_gate") or {}
                        freq = str(gate.get("freq") or "") or None
                        mode = str(spec.get("research_mode") or "") or None
                    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
                        freq = mode = None
                if freq is None and mode is None:
                    summary["unresolvable"] += 1
                    continue
                if freq is not None:
                    metrics["rebalance_freq"] = freq
                if mode is not None:
                    metrics["research_mode"] = mode
                metrics["freq_source"] = "derived_run_spec"
                conn.execute(
                    "UPDATE memory_entries SET metrics_json = ? WHERE id = ?",
                    (json.dumps(metrics, ensure_ascii=False), row["id"]),
                )
                summary["updated"] += 1
        return summary

    # ── 分窗口 IC 回填 ──

    def backfill_stage_ics_from_logs(self, log_root: Path) -> dict[str, int]:
        """从 last_run_id 对应 run 的 JSONL 轨迹回填分窗口 IC（train/val/test）。

        - signature 精确匹配表达式（与 record_tool_result 同源）；同 run 内后发生的
          工具结果覆盖先发生的，与 entry.metrics 取最新记录的语义一致
        - setdefault 只补 metrics_json 缺失的键，幂等可重跑；新代码入库时已由
          ingestion 的分窗口限定携带，本回填只服务存量条目
        - 按 run 目录分组解析（每目录一次），避免逐条目重复读同一批文件
        """
        summary = {"scanned": 0, "updated": 0, "run_missing": 0, "no_evidence": 0}
        root = Path(log_root)
        with self._open() as conn:
            rows = conn.execute(
                "SELECT id, expression, metrics_json, last_run_id FROM memory_entries"
            ).fetchall()
            summary["scanned"] = len(rows)
            by_run: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
            for row in rows:
                rid = str(row["last_run_id"] or "")
                sig = self.entry_signature(str(row["expression"] or ""))
                if not rid or not sig or not (root / rid).is_dir():
                    summary["run_missing"] += 1
                    continue
                metrics = json.loads(row["metrics_json"] or "{}")
                by_run.setdefault(rid, []).append((row["id"], sig, metrics))
            updates: list[tuple[str, str]] = []
            for rid, items in by_run.items():
                sig_set = {sig for _, sig, _ in items}
                evidence_by_sig: dict[str, dict[str, Any]] = {}
                for log_path in sorted((root / rid).glob("run_*.jsonl")):
                    try:
                        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        continue
                    for line in lines:
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict) or event.get("event") != "tool_results":
                            continue
                        rows, _ref_source = resolve_tool_result_rows(event, log_path.parent)
                        for row in rows:
                            if not isinstance(row, dict):
                                continue
                            name = str(row.get("name") or "")
                            if name not in ("evaluate_factor", "eval_on_train_set", "eval_on_val_set", "submit_factor"):
                                continue
                            args = _parse_args(row.get("arguments_raw"))
                            expr = str(args.get("multi_line_expr") or "").strip()
                            if not expr:
                                continue
                            sig = self.entry_signature(expr)
                            if sig not in sig_set:
                                continue
                            result = row.get("result") if isinstance(row.get("result"), dict) else {}
                            found = self._stage_ic_from_result(name, result)
                            if found:
                                evidence_by_sig.setdefault(sig, {}).update(found)
                for eid, sig, metrics in items:
                    evidence = evidence_by_sig.get(sig)
                    if not evidence:
                        summary["no_evidence"] += 1
                        continue
                    changed = False
                    for key, value in evidence.items():
                        if _safe_float(metrics.get(key)) is None:
                            metrics[key] = value
                            changed = True
                    if changed:
                        updates.append((json.dumps(metrics, ensure_ascii=False), eid))
                        summary["updated"] += 1
            if updates:
                conn.executemany(
                    "UPDATE memory_entries SET metrics_json = ? WHERE id = ?",
                    updates,
                )
        return summary

    # ── 换手口径一次性回填（缺陷 KZ） ──

    def _ensure_turnover_caliber_backfill(self, conn: sqlite3.Connection) -> None:
        """一次性给存量 `annual_turnover` 补 `legacy_daily` 口径标签（缺陷 KZ）。

        只在 `store_meta` 没标记时扫一次全表，写完标记就再也不会进这里（每次开库
        只多一条 SELECT）。GQ（§70.119）把「日频旧值」标出来这件事只对**新写入**
        生效，存量 1,817 条（2026-12-09 实测：带 `annual_turnover` 的记录里带
        `annual_turnover_source` 的 0 条）一个标签都没有，于是读侧两处同时失真：

        1. 研究总结「组合年换手」列拿不到 source ⇒ 不显示「日频旧」角标，
           `0.33` 被当年值读，实际约 16 倍/年（weekly 口径差 244/5 ≈ 49 倍）；
        2. `advisory._RECENT_SORT_EXPRS["annual_turnover"]` 的 CASE 要求
           `annual_turnover_source IS NOT NULL` ⇒ 按换手排序时存量全部当缺值沉底。

        判据是**可判的**、不是猜：GQ 之前唯一的写入路径是
        `flat.setdefault("annual_turnover", qp.get("avg_daily_side_turnover"))`
        ⇒ 这些值一律是「每次调仓单边换手」（= 日频单边换手），与 `daily_side_turnover`
        同一个量。补的是标签 + 同值落到 `daily_side_turnover`（与 GQ 的 `_flatten`
        逐键一致），**值一个字节都不改**。超过 `LEGACY_DAILY_TURNOVER_CEILING`
        的记录跳过并计数——宁可留空标签，也不要给错标签。
        """
        fresh = conn.execute(
            "SELECT 1 FROM store_meta WHERE k = ?", (LEGACY_TURNOVER_BACKFILL_KEY,)
        ).fetchone()
        if fresh is not None:
            return
        summary = self.backfill_turnover_caliber(conn=conn)
        conn.execute(
            "INSERT OR REPLACE INTO store_meta(k, v) VALUES (?, '1')",
            (LEGACY_TURNOVER_BACKFILL_KEY,),
        )
        if summary["applied"] or summary["skipped_looks_annual"]:
            _LOGGER.info(
                "存量换手口径回填（缺陷 KZ）：扫描 %d 条，补标签 %d 条，疑似年化跳过 %d 条",
                summary["scanned"], summary["applied"], summary["skipped_looks_annual"],
            )

    def backfill_turnover_caliber(
        self, conn: sqlite3.Connection | None = None, *, apply: bool = True
    ) -> dict[str, Any]:
        """给 GQ 之前落库的 `annual_turnover` 补口径标签（幂等，可 dry-run）。

        `apply=False` 只统计不写库（预演），返回同一个 dict。判据与安全阀见
        :meth:`_ensure_turnover_caliber_backfill` 的文档。
        """
        summary: dict[str, Any] = {
            "scanned": 0,
            "candidates": 0,
            "applied": 0,
            "skipped_labeled": 0,
            "skipped_non_numeric": 0,
            "skipped_looks_annual": 0,
            "sample_ids": [],
        }

        def _run(conn_: sqlite3.Connection) -> None:
            rows = conn_.execute(
                "SELECT id, metrics_json FROM memory_entries WHERE metrics_json IS NOT NULL"
            ).fetchall()
            summary["scanned"] = len(rows)
            updates: list[tuple[str, str]] = []
            for row in rows:
                try:
                    metrics = json.loads(row["metrics_json"] or "{}")
                except (TypeError, ValueError):
                    continue
                if not isinstance(metrics, dict) or "annual_turnover" not in metrics:
                    continue
                if metrics.get("annual_turnover_source"):
                    summary["skipped_labeled"] += 1
                    continue
                value = metrics.get("annual_turnover")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    summary["skipped_non_numeric"] += 1
                    continue
                if not math.isfinite(float(value)):
                    summary["skipped_non_numeric"] += 1
                    continue
                if abs(float(value)) > LEGACY_DAILY_TURNOVER_CEILING:
                    summary["skipped_looks_annual"] += 1
                    continue
                summary["candidates"] += 1
                if len(summary["sample_ids"]) < 5:
                    summary["sample_ids"].append(row["id"])
                # 与 GQ 的 _flatten 逐键一致：只在缺键时补，不覆盖已有值（纪律 90）。
                metrics.setdefault("annual_turnover_source", "legacy_daily")
                metrics.setdefault("annual_turnover_flag", "daily_caliber")
                if metrics.get("daily_side_turnover") in (None, ""):
                    metrics["daily_side_turnover"] = value
                updates.append((json.dumps(metrics, ensure_ascii=False), row["id"]))
            if apply and updates:
                conn_.executemany(
                    "UPDATE memory_entries SET metrics_json = ? WHERE id = ?", updates
                )
                summary["applied"] = len(updates)

        if conn is not None:
            _run(conn)
        elif apply:
            with self._open() as own:
                _run(own)
        else:
            # 预演走**只读**连接：`_open()` 会顺带触发 `_ensure_turnover_caliber_backfill`
            # 的一次性迁移 ⇒ 「dry-run 结果却是已回填」，读数与写库顺序自相矛盾。
            ro = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=30)
            ro.row_factory = sqlite3.Row
            try:
                _run(ro)
            finally:
                ro.close()
        return summary

    @staticmethod
    def _stage_ic_from_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
        """单条工具结果 → 分窗口 IC（口径与 ingestion.record_tool_result 一致）。"""
        summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
        metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
        out: dict[str, Any] = {}
        split = str(result.get("split") or "")
        if name == "eval_on_val_set" or split == "val":
            out["val_ic"] = summary.get("ic")
            out["val_icir"] = summary.get("icir")
        elif name in ("evaluate_factor", "eval_on_train_set") or split == "train":
            out["train_ic"] = summary.get("ic")
            out["train_icir"] = summary.get("icir")
        elif name == "submit_factor":
            for key in ("train_ic", "train_icir", "train_rank_ic", "val_ic", "val_icir",
                        "val_rank_ic", "val_ic_retention", "val_long_excess",
                        "test_ic", "test_icir", "test_rank_ic", "test_ic_retention"):
                out[key] = metrics.get(key)
            holdout = result.get("test_holdout") if isinstance(result.get("test_holdout"), dict) else {}
            if _safe_float(out.get("test_ic")) is None:
                out["test_ic"] = holdout.get("ic")
                out["test_icir"] = holdout.get("icir")
                out["test_rank_ic"] = holdout.get("rank_ic")
                out["test_ic_retention"] = holdout.get("ic_retention")
            if _safe_float(out.get("train_ic")) is None:
                out["train_ic"] = metrics.get("ic")
                out["train_icir"] = metrics.get("icir")
        return {k: v for k, v in out.items() if _safe_float(v) is not None}

    # ── v1/v2 → v3 幂等迁移 ──

    def _backfill_v3_conn(self, conn: sqlite3.Connection) -> None:
        """存量库重放：链接父本 family/指纹/fail_detail/tokens/parent_origin，重建 cells。

        - legacy 条目无显式父本协议 → 一律 implicit（检索时 0.5 加权）
        - 重放依据：live 路径同源 → 算子相似 0.4 + 窗口相似 0.3 + 结构指纹 0.3，阈值 0.5，同 stage
        - 同桶基线缺失时按父本 IC 回退，残差 = child IC − 基线
        - 幂等：data_version==3 时不重复迁移
        """
        version_row = conn.execute(
            "SELECT v FROM store_meta WHERE k = 'data_version'"
        ).fetchone()
        if version_row and str(version_row["v"]) == "3":
            return
        rows = conn.execute("SELECT * FROM memory_entries ORDER BY updated_at ASC").fetchall()
        summary = {"entries": 0, "cells": 0, "experience": 0}
        seen: set[str] = set()
        bucket_state: dict[tuple[str, str], dict[str, float]] = {}
        updated = 0
        for row in rows:
            eid = str(row["id"])
            if eid in seen:
                continue
            seen.add(eid)
            expression = str(row["expression"] or "")
            factor_name = str(row["factor_name"] or "")
            if not expression:
                continue
            # family 兜底
            family = str(row["family"] or "") or classify_family(factor_name, expression)
            # 结构指纹兜底
            struct = expression_features(expression)
            fingerprint = str(row["structure_fingerprint"] or "") or struct.get("fingerprint") or ""
            op_list_json = json.dumps(struct.get("operators", []), ensure_ascii=False)
            win_params_json = json.dumps(struct.get("window_params", {}), ensure_ascii=False)
            if row["structure_fingerprint"] != fingerprint or row["operator_list_json"] is None or row["window_params_json"] is None:
                conn.execute(
                    "UPDATE memory_entries SET structure_fingerprint = ?, family = ?, operator_list_json = ?, window_params_json = ? WHERE id = ?",
                    (fingerprint, family, op_list_json, win_params_json, eid),
                )
                updated += 1

            # 隐式父本链接（排除自身）
            parent_id = row["parent_id"]
            parent_origin = row["parent_origin"]
            if not parent_id:
                parent_id = self._find_implicit_parent_conn(
                    conn, struct, exclude_id=eid, limit=50
                )
                if parent_id:
                    parent_origin = "implicit"
                    parent_row = conn.execute(
                        "SELECT expression FROM memory_entries WHERE id = ?", (parent_id,)
                    ).fetchone()
                    parent_expr = parent_row["expression"] if parent_row else ""
                    motif = extract_edit_motif(parent_expr, expression)
                    conn.execute(
                        """
                        UPDATE memory_entries
                        SET parent_id = ?, parent_origin = ?, intended_motif = ?
                        WHERE id = ?
                        """,
                        (parent_id, parent_origin, motif, eid),
                    )
                    updated += 1

            # 重建 cells：桶 + origin 分列（legacy 全 implicit 加权 0.5）
            if parent_id and parent_origin:
                parent_row = conn.execute(
                    "SELECT metrics_json FROM memory_entries WHERE id = ?", (parent_id,)
                ).fetchone()
                parent_metrics = json.loads(parent_row["metrics_json"] or "{}") if parent_row else {}
                parent_ic = _safe_float(parent_metrics.get("ic"))
                bucket = _parent_bucket(parent_ic)
                # 从 DB 重新读取 intended_motif（隐式链接刚写入的值不在 row 快照里）
                motif_row = conn.execute(
                    "SELECT intended_motif FROM memory_entries WHERE id = ?", (eid,)
                ).fetchone()
                motif = str(motif_row["intended_motif"] or "") if motif_row else ""
                if not motif:
                    motif = "other"
                metrics = json.loads(row["metrics_json"] or "{}")
                child_ic = _safe_float(metrics.get("ic"))
                verdict = str(row["verdict"] or "")
                error = str(row["error"] or "")
                is_positive = verdict in POSITIVE_VERDICTS_READ
                invalid = bool(error) or child_ic is None

                # 同桶基线（迁移时按历史顺序累积）
                state_key = (family, bucket)
                state = bucket_state.get(state_key)
                baseline = None
                if state and state["n"] >= 1:
                    baseline = state["sw"] / state["n"]
                if baseline is None and parent_ic is not None:
                    baseline = parent_ic
                residual = (child_ic - baseline) if (child_ic is not None and baseline is not None) else None

                if parent_origin == "explicit":
                    s_col, f_col = "explicit_s", "explicit_f"
                else:
                    s_col, f_col = "implicit_s", "implicit_f"
                if invalid:
                    delta = 0.5
                    is_valid = False
                else:
                    delta = 1.0 if parent_origin == "explicit" else 0.5
                    is_valid = is_positive
                col = s_col if is_valid else f_col

                cell_row = conn.execute(
                    "SELECT residuals_json FROM memory_cells WHERE family = ? AND motif = ? AND parent_bucket = ?",
                    (family, motif, bucket),
                ).fetchone()
                old_res = json.loads(cell_row["residuals_json"] or "[]") if cell_row else []
                new_res = old_res + [residual] if residual is not None else old_res
                conn.execute(
                    f"""
                    INSERT INTO memory_cells (family, motif, parent_bucket, {col}, residuals_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(family, motif, parent_bucket) DO UPDATE SET
                        {col} = {col} + excluded.{col},
                        residuals_json = excluded.residuals_json,
                        updated_at = excluded.updated_at
                    """,
                    (family, motif, bucket, delta, json.dumps(new_res, ensure_ascii=False), _now()),
                )
                summary["cells"] += 1
                # 更新同桶基线状态
                if child_ic is not None:
                    st = bucket_state.get(state_key, {"n": 0.0, "sw": 0.0})
                    st["n"] += 1
                    st["sw"] += child_ic
                    bucket_state[state_key] = st

            summary["entries"] += 1

        if updated:
            conn.execute(
                "INSERT OR REPLACE INTO store_meta(k, v) VALUES ('backfill_done_v3', '1')"
            )