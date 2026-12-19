# -*- coding: utf-8 -*-
"""研究证据入库与父子关系解析。"""

from __future__ import annotations

import atexit
import copy
import hashlib
import json
import queue
import sqlite3
import threading
from typing import Any

from .calibration import _parent_bucket
from .constants import INVALID_WEIGHT, PARENT_ORIGIN_WEIGHT
from .diagnostics import _extract_fail_detail, _failure_code, _now, _parse_args, _rebuild_conclusion, _safe_float
from ..runlog import log_step
from .expressions import (
    _structure_fingerprint,
    _tokens,
    classify_family_ex,
    expression_features,
    expression_ops,
    expression_windows,
    extract_edit_motif,
    motif_from_note,
)


class IngestionMixin:
    """研究证据入库：显式/隐式父本解析、cells 更新和编辑观测入账。"""

    # ── 异步批量落盘工作池 ──
    # 进程级注册表：按 db 规范路径记录所有活跃 writer 队列，使跨实例的
    # flush_writes/_open 能等待同库的待写队列落盘（修复 fresh 实例读不到
    # 原实例异步写入的竞态——test_persist_roundtrip）。
    _ACTIVE_WRITERS: dict[str, set["IngestionMixin"]] = {}
    _WRITERS_LOCK = threading.Lock()

    @classmethod
    def _register_writer(cls, store: "IngestionMixin") -> None:
        key = str(store.path)
        with cls._WRITERS_LOCK:
            cls._ACTIVE_WRITERS.setdefault(key, set()).add(store)

    @classmethod
    def _unregister_writer(cls, store: "IngestionMixin") -> None:
        key = str(store.path)
        with cls._WRITERS_LOCK:
            bucket = cls._ACTIVE_WRITERS.get(key)
            if bucket and store in bucket:
                bucket.discard(store)
                if not bucket:
                    cls._ACTIVE_WRITERS.pop(key, None)

    def _ensure_async_writer(self) -> None:
        if getattr(self, "_write_queue", None) is not None:
            return
        self._write_queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._writer_stop = threading.Event()
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="ResearchMemoryWriter",
            daemon=True,
        )
        self._writer_thread.start()
        atexit.register(self.flush_writes)
        self._register_writer(self)

    def _writer_loop(self) -> None:
        while not self._writer_stop.is_set():
            try:
                item = self._write_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            batch = [item]
            while len(batch) < 8:
                try:
                    batch.append(self._write_queue.get_nowait())
                except queue.Empty:
                    break

            try:
                self._flush_batch_to_db(batch)
            except Exception:
                pass
            finally:
                for _ in batch:
                    self._write_queue.task_done()

    def _flush_batch_to_db(self, batch: list[tuple[Any, ...]]) -> None:
        if not batch:
            return
        try:
            with self._open() as conn:
                for fn, args, kwargs in batch:
                    fn(conn, *args, **kwargs)
        except Exception as batch_exc:
            log_step("memory.async_write_batch_error", f"batch_size={len(batch)} err={batch_exc}")
            # 批量事务失败时回退为逐条独立重试，避免好条目因单个坏条目被整批丢弃
            for fn, args, kwargs in batch:
                try:
                    with self._open() as conn:
                        fn(conn, *args, **kwargs)
                except Exception as item_exc:
                    log_step("memory.async_write_item_error", f"err={item_exc}")

    def flush_writes(self, timeout: float = 5.0) -> None:
        """等待后台写入队列全部落盘。

        跨实例：flush 同库（按 path）所有活跃 writer 队列，确保新建的
        只读实例也能读到原实例的异步写入。
        """
        key = str(self.path)
        with self._WRITERS_LOCK:
            peers = list(self._ACTIVE_WRITERS.get(key, ()))
        for peer in peers:
            q = getattr(peer, "_write_queue", None)
            if q is not None:
                try:
                    q.join()
                except Exception:
                    pass

    def close(self) -> None:
        """关闭存储并刷新所有待处理写入。"""
        self.flush_writes()
        self._unregister_writer(self)
        stop = getattr(self, "_writer_stop", None)
        if stop is not None:
            stop.set()
        thread = getattr(self, "_writer_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    # ── 入库主流程 ──

    def record_tool_result(
        self,
        *,
        run_id: str,
        row: dict[str, Any],
        run_freq_context: dict[str, Any] | None = None,
        enable_sspm_write: bool = True,
    ) -> dict[str, Any] | None:
        name = str(row.get("name") or "")
        if name not in {"evaluate_factor", "eval_on_train_set", "eval_on_val_set", "submit_factor"}:
            return None
        args = _parse_args(row.get("arguments_raw"))
        result = row.get("result") if isinstance(row.get("result"), dict) else {}
        expression = str(args.get("multi_line_expr") or "").strip()
        factor_name = str(args.get("factor_name") or result.get("factor_name") or "expr").strip()
        if not expression:
            return None

        profile_metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
        summary = result.get("summary") if isinstance(result.get("summary"), dict) else profile_metrics.get("cross_sectional_core", {})
        metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else summary
        if name == "evaluate_factor":
            metrics = summary
        # 提取嵌套回测指标到扁平 metrics，供 _compact_metrics 捕获
        metrics = self._flatten_backtest_metrics(metrics, profile_metrics)
        # 冷门赛道短路结果（_dispatch._cold_track_shortcut 直接返回 base，证据指标在
        # result 顶层而非 metrics/summary）：并入 metrics 供 _compact_metrics 捕获。
        # harness 导入路径（_build_cold_tool_row）已把字段放 result["metrics"]，
        # setdefault 保证两路径幂等、不互相覆盖；字符串元数据被 _safe_float 过滤。
        if result.get("cold_track"):
            from .cold_track import COLD_TRACK_METRIC_KEYS  # noqa: PLC0415 - cold-track evidence keys single source
            for _k in COLD_TRACK_METRIC_KEYS:
                _v = result.get(_k)
                if _v is not None:
                    metrics.setdefault(_k, _v)
        # 分窗口 IC 限定（研究总结按阶段展示）：评估类的 summary.ic 即该 split
        # 的窗口 IC；submit 盲测失败 payload 的 test IC 在嵌套 test_holdout 里、
        # 其 metrics.ic 即 train 窗口 IC（stage_one 之后的 payload ic 是全窗口，
        # 但 train_ic/val_ic/test_ic 已显式存在，setdefault 不会覆盖）。
        split = str(result.get("split") or "")
        if name == "eval_on_val_set" or split == "val":
            metrics.setdefault("val_ic", metrics.get("ic"))
            metrics.setdefault("val_icir", metrics.get("icir"))
        elif name in ("evaluate_factor", "eval_on_train_set") or split == "train":
            metrics.setdefault("train_ic", metrics.get("ic"))
            metrics.setdefault("train_icir", metrics.get("icir"))
        elif name == "submit_factor":
            holdout = result.get("test_holdout") if isinstance(result.get("test_holdout"), dict) else {}
            if "test_ic" not in metrics:
                metrics.setdefault("test_ic", holdout.get("ic"))
                metrics.setdefault("test_icir", holdout.get("icir"))
                metrics.setdefault("test_rank_ic", holdout.get("rank_ic"))
                metrics.setdefault("test_ic_retention", holdout.get("ic_retention"))
            metrics.setdefault("train_ic", metrics.get("ic"))
            metrics.setdefault("train_icir", metrics.get("icir"))
        # 档位随评估进入 verdict 判定（2026-10-07，2026-10-08 统一）：各档海选线不同
        # （technical 0.02 / technical_weekly 0.03 / technical_monthly & fundamental 0.053），
        # 门槛只由 label 决定、数据面不改变门槛，_classify
        # 必须先拿到本 run 档位才能正确判 train_passed / near_miss；run 档位在启动时即确定
        # （run_freq_context），此前只在落库阶段（下方 metrics_compact）合入，判定阶段拿不到。
        if run_freq_context:
            for _meta_key in ("research_mode", "rebalance_freq", "freq_source"):
                _meta_val = run_freq_context.get(_meta_key)
                if _meta_val:
                    metrics.setdefault(_meta_key, _meta_val)
        error = str(result.get("error") or result.get("skipped_reason") or "")
        verdict, conclusion = self._classify(name, result, metrics, error)
        # A) 预测-对账：被证伪的预测追加进 conclusion（FTS 可检索），
        #    对账摘要随 observation.metrics 持久化。
        prediction_check = result.get("prediction_check") if isinstance(result.get("prediction_check"), dict) else None
        if prediction_check and str(prediction_check.get("verdict")) == "contradicted":
            reconcile_msg = str(prediction_check.get("message") or "")[:180]
            if reconcile_msg:
                conclusion = f"{conclusion}；预测对账:{reconcile_msg}"
        canonical_expression = "\n".join(line.strip() for line in expression.splitlines() if line.strip())
        signature = self.entry_signature(canonical_expression)
        failure_code = _failure_code(name, result, error, verdict)

        # Phase 1: 解析表达式结构
        struct = expression_features(expression)
        family, entry_facets = classify_family_ex(factor_name, expression)

        # v3-lite: 显式父本协议（edit_note / parent_factor）
        parent_factor = str(args.get("parent_factor") or "").strip() or None
        edit_note = str(args.get("edit_note") or "").strip() or None
        parent_origin: str | None = None
        intended_motif: str | None = None
        parent_id: str | None = None

        with self._open() as conn:
            previous_row = conn.execute(
                "SELECT attempts, created_at FROM memory_entries WHERE id = ?",
                (signature,),
            ).fetchone()
            parent_id = self._resolve_parent_conn(
                conn, expression, struct,
                parent_factor=parent_factor,
                exclude_id=signature,
            )
            if parent_id:
                parent_origin = "explicit" if parent_factor else "implicit"
                if edit_note:
                    intended_motif = motif_from_note(edit_note) or "other"
                elif not parent_factor:
                    # 隐式兜底：用结构编辑识别（10→20 窗口扩展）
                    parent_expr_row = conn.execute(
                        "SELECT expression FROM memory_entries WHERE id = ?", (parent_id,)
                    ).fetchone()
                    parent_expr = parent_expr_row["expression"] if parent_expr_row else ""
                    intended_motif = extract_edit_motif(parent_expr, expression)
                # 记录 edit_note 原文（可追溯）
                _set_edit_note(conn, signature, edit_note)

        previous_attempts = int(previous_row["attempts"]) if previous_row else 0
        metrics_compact = self._compact_metrics(metrics)
        # 调仓频率/研究档位随评估落库（run 启动即确定的门禁口径），使研究总结
        # 的频率列不依赖入库关联；与 prediction_check 同为 metrics 携带的元数据。
        if run_freq_context:
            freq_meta = {
                key: run_freq_context.get(key)
                for key in ("rebalance_freq", "research_mode", "freq_source", "universe")
                if run_freq_context.get(key)
            }
            if freq_meta:
                metrics_compact = {**metrics_compact, **freq_meta}
        if prediction_check:
            # 对账摘要入 observations（verdict + 预期/实际核心字段），全量 check 在评估结果里
            metrics_compact = {
                **metrics_compact,
                "prediction_check": {
                    "verdict": prediction_check.get("verdict"),
                    "expected": prediction_check.get("expected") or {},
                    "actual": prediction_check.get("actual") or {},
                },
            }
        observation = {
            "run_id": run_id,
            "at": _now(),
            "stage": result.get("split") or name.removeprefix("eval_on_").removesuffix("_set"),
            "verdict": verdict,
            "failure_code": failure_code,
            "metrics": metrics_compact,
            "interaction": _parse_args(args.get("interaction")),
        }
        entry = {
            "id": signature,
            "factor_name": factor_name,
            "expression": expression,
            "tokens": _tokens(factor_name, expression, conclusion),
            "verdict": verdict,
            "conclusion": conclusion,
            "stage": result.get("split") or name.removeprefix("eval_on_").removesuffix("_set"),
            "profile_id": result.get("profile", {}).get("profile_id") if isinstance(result.get("profile"), dict) else None,
            "profile_hash": result.get("profile_hash"),
            "candidate_id": result.get("candidate", {}).get("candidate_id") if isinstance(result.get("candidate"), dict) else None,
            "metrics": metrics_compact,
            "error": error[:500],
            "failure_code": failure_code,
            "fail_detail": _extract_fail_detail(name, result, error),
            "mechanism": (args.get("interaction") or {}).get("economic_mechanism") if isinstance(args.get("interaction"), dict) else None,
            "family": family,
            "facets_json": json.dumps(sorted(entry_facets), ensure_ascii=False) if entry_facets else None,
            "stage_metrics": {},
            "last_run_id": run_id,
            "attempts": previous_attempts + 1,
            "updated_at": _now(),
            "observations": [observation],
            "structure_fingerprint": struct.get("fingerprint"),
            "operator_list_json": json.dumps(struct.get("operators", []), ensure_ascii=False),
            "window_params_json": json.dumps(struct.get("window_params", {}), ensure_ascii=False),
            "parent_id": parent_id,
            "parent_origin": parent_origin,
            "intended_motif": intended_motif,
            "edit_note": edit_note,
        }

        if previous_row:
            entry["created_at"] = previous_row["created_at"] or entry["updated_at"]
            with self._open() as conn:
                old_rows = conn.execute(
                    """
                    SELECT * FROM memory_observations
                    WHERE entry_id = ?
                    ORDER BY observed_at
                    """,
                    (signature,),
                ).fetchall()
            old_observations = [
                {
                    "run_id": row["run_id"],
                    "at": row["observed_at"],
                    "stage": row["stage"],
                    "verdict": row["verdict"],
                    "failure_code": row["failure_code"],
                    "metrics": json.loads(row["metrics_json"] or "{}"),
                }
                for row in old_rows
            ]
            entry["observations"] = [*old_observations[-98:], observation]
        else:
            entry["created_at"] = entry["updated_at"]

        # 线程安全防护：深拷贝 entry 防止外部修改与后台落盘线程发生竞争
        entry_snapshot = copy.deepcopy(entry)

        def _write_task(conn: sqlite3.Connection) -> None:
            self._write_entry(conn, entry_snapshot)
            # v3-lite: 入账 cells（显式/隐式加权 + 同桶残差）
            # 组件消融 M10（enable_sspm_write=False）：只写条目不更新编辑统计，
            # 验证 SSPM 编辑统计是否真实驱动了编辑先验/APV 的质量。
            if enable_sspm_write:
                self._update_cell(
                    conn, entry_snapshot, struct,
                    parent_id=parent_id,
                    parent_origin=parent_origin,
                    intended_motif=intended_motif,
                    verdict=verdict,
                    error=error,
                )
                # Phase 2/4: 记录编辑模式（历史兼容）
                if parent_id and struct.get("fingerprint"):
                    try:
                        self._record_edit_pattern_from_parent(
                            parent_id=parent_id,
                            child_id=signature,
                            child_expression=expression,
                            child_struct=struct,
                            child_metrics=entry_snapshot["metrics"],
                        )
                    except Exception:
                        pass

        self._ensure_async_writer()
        self._write_queue.put((_write_task, (), {}))
        if hasattr(self, "clear_advisory_cache"):
            self.clear_advisory_cache()

        log_step(
            "memory.record",
            f"{factor_name} verdict={verdict}",
            family=family,
            motif=intended_motif,
            parent=parent_factor,
            fail_code=failure_code,
            # 2026-10-03：eval_error 行必须带**错误摘要**——此前只写 fail_code=eval_failed，
            # 导致"eval_error 占比 70%"无法归因（实测只能去 console.log 里挖真因
            # `MultiLineFactorEvalError: TS_ZSCORE() missing 1 required positional argument`）。
            err=(str(error).replace("\n", " ")[:160] if error else None),
            attempts=entry["attempts"],
        )

        return entry

    # ── 父本解析 ──

    def _resolve_parent_conn(
        self,
        conn: sqlite3.Connection,
        expression: str,
        struct: dict[str, Any],
        *,
        parent_factor: str | None = None,
        exclude_id: str | None = None,
    ) -> str | None:
        """显式父本优先；无声明时用结构相似隐式兜底（v3 子串/双父检测）。"""
        if parent_factor:
            row = conn.execute(
                "SELECT id FROM memory_entries WHERE factor_name = ? ORDER BY updated_at DESC LIMIT 1",
                (parent_factor,),
            ).fetchone()
            if row and row["id"] != exclude_id:
                return row["id"]
        return self._find_implicit_parent_conn(conn, struct, exclude_id=exclude_id)

    @staticmethod
    def _find_implicit_parent_conn(
        conn: sqlite3.Connection,
        child_struct: dict[str, Any],
        *,
        exclude_id: str | None = None,
        limit: int = 100,
    ) -> str | None:
        """结构相似度隐式父本匹配（v3：算子 Jaccard + 窗口相似，>0.5 建链）。"""
        child_fp = child_struct.get("fingerprint")
        child_ops = set(child_struct.get("operators", []))
        child_wins = child_struct.get("window_params", {})
        params: list[Any] = []
        # 注意：结构指纹会把数字归一化为 N（窗口 10→20 指纹相同），
        # 因此不能用「指纹 != child_fp」排除候选——靠 exclude_id 排除自身即可。
        where_parts = ["structure_fingerprint IS NOT NULL"]
        if exclude_id:
            where_parts.append("id != ?")
            params.append(exclude_id)
        if exclude_id:
            where_parts.append("id != ?")
            params.append(exclude_id)
        where = " AND ".join(where_parts)
        rows = conn.execute(
            f"""
            SELECT id, structure_fingerprint, operator_list_json, window_params_json
            FROM memory_entries
            WHERE {where}
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (*params, int(limit)),
        ).fetchall()
        if not rows:
            return None
        best_id: str | None = None
        best_score: float = 0.0
        for r in rows:
            parent_ops = set(json.loads(r["operator_list_json"] or "[]"))
            parent_wins = json.loads(r["window_params_json"] or "{}")
            ops_union = child_ops | parent_ops
            ops_sim = len(child_ops & parent_ops) / len(ops_union) if ops_union else 0.0
            common_ops = set(child_wins.keys()) & set(parent_wins.keys())
            if common_ops:
                win_diffs = []
                for op in common_ops:
                    cv = child_wins.get(op, [])
                    pv = parent_wins.get(op, [])
                    if cv and pv:
                        for i in range(min(len(cv), len(pv))):
                            if pv[i] != cv[i]:
                                try:
                                    max_val = max(float(pv[i]), float(cv[i]))
                                    if max_val > 0:
                                        win_diffs.append(abs(float(cv[i]) - float(pv[i])) / max_val)
                                except (TypeError, ValueError):
                                    pass
                win_sim = 1.0 - (sum(win_diffs) / len(win_diffs)) if win_diffs else 1.0
            else:
                win_sim = 0.5
            score = 0.5 * ops_sim + 0.5 * win_sim
            if score > best_score:
                best_score = score
                best_id = r["id"]
        return best_id if best_score > 0.5 else None

    def _find_implicit_parent(
        self,
        conn: sqlite3.Connection,
        child_struct: dict[str, Any],
        *,
        exclude_id: str | None = None,
        limit: int = 100,
    ) -> str | None:
        """v2 兼容别名：同 _find_implicit_parent_conn。"""
        return self._find_implicit_parent_conn(conn, child_struct, exclude_id=exclude_id, limit=limit)

    # ── cells 更新 ──
    # 注意：`_update_cell` / `_same_bucket_baseline` 的唯一生效实现在 ExperienceMixin
    # （experience.py，MRO 中更靠前）。此处历史上曾有第二份带时间衰减的实现，
    # 因从未被调用已于 2026-08-30 删除——改 cells 入账逻辑只改 experience.py。

    @staticmethod
    def _weighted_counts(row: sqlite3.Row) -> tuple[float, float]:
        """从 cells 行计算加权成功/失败（列存加权值，直接相加）。

        各列已按起源权重入账（explicit 记 1.0、implicit/invalid 记 0.5），
        因此统计口径是 direct sum，不再二次加权。
        """
        s = float(row["explicit_s"] or 0) + float(row["implicit_s"] or 0)
        f = float(row["explicit_f"] or 0) + float(row["implicit_f"] or 0)
        return s, f

    # ── 编辑模式记录（v2 兼容） ──

    def _record_edit_pattern_from_parent(
        self,
        *,
        parent_id: str,
        child_id: str,
        child_expression: str,
        child_struct: dict[str, Any],
        child_metrics: dict[str, float],
    ) -> str | None:
        from .expressions import _identify_edit_type, _parse_expression_structure, classify_family
        with self._open() as conn:
            parent_row = conn.execute(
                "SELECT expression, structure_fingerprint, operator_list_json, window_params_json, metrics_json FROM memory_entries WHERE id = ?",
                (parent_id,),
            ).fetchone()
            if not parent_row:
                return None
            parent_expression = parent_row["expression"]
            parent_struct = _parse_expression_structure(parent_expression)
            parent_metrics = json.loads(parent_row["metrics_json"] or "{}")
        edit = _identify_edit_type(parent_struct, child_struct)
        if edit is None:
            return None
        edit_type = edit["edit_type"]
        edit_detail = edit["detail"]
        parent_ic = _safe_float(parent_metrics.get("ic"))
        child_ic = _safe_float(child_metrics.get("ic"))
        parent_icir = _safe_float(parent_metrics.get("icir"))
        child_icir = _safe_float(child_metrics.get("icir"))
        delta_ic = child_ic - parent_ic if (parent_ic is not None and child_ic is not None) else None
        delta_icir = child_icir - parent_icir if (parent_icir is not None and child_icir is not None) else None
        from .constants import EDIT_DELTA_IC_SUCCESS_THRESHOLD as IC_SUCCESS_THRESHOLD
        if delta_ic is not None:
            verdict = "success" if delta_ic > IC_SUCCESS_THRESHOLD else ("failure" if delta_ic < -IC_SUCCESS_THRESHOLD else "neutral")
        else:
            verdict = "neutral"
        family = classify_family(str(child_struct.get("variables", [""])), child_expression)
        pattern_id = hashlib.sha256(
            f"{edit_type}|{parent_struct.get('fingerprint', '')}|{child_struct.get('fingerprint', '')}".encode("utf-8")
        ).hexdigest()[:20]
        now = _now()
        edit_detail_json = json.dumps(edit_detail, ensure_ascii=False, separators=(",", ":"))
        with self._open() as conn:
            existing = conn.execute(
                "SELECT total_uses, success_count, confidence, vetoed FROM edit_patterns WHERE id = ?",
                (pattern_id,),
            ).fetchone()
            if existing:
                total = int(existing["total_uses"]) + 1
                succ = int(existing["success_count"]) + (1 if verdict == "success" else 0)
                if verdict == "success":
                    confidence = min(0.95, succ / (total ** 0.8)) if total else 0.5
                else:
                    failures = total - succ
                    confidence = min(0.98, failures / (total ** 0.5)) if total else 0.5
                vetoed = 1 if (verdict != "success" and confidence > 0.85) else int(existing["vetoed"])
                conn.execute(
                    """
                    UPDATE edit_patterns
                    SET total_uses = ?, success_count = ?, confidence = ?, vetoed = ?,
                        child_ic = ?, delta_ic = ?, child_icir = ?, delta_icir = ?,
                        verdict = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (total, succ, round(confidence, 4), vetoed,
                     child_ic, delta_ic, child_icir, delta_icir,
                     verdict, now, pattern_id),
                )
            else:
                confidence = 0.5
                vetoed = 0
                total = 1
                succ = 1 if verdict == "success" else 0
                conn.execute(
                    """
                    INSERT INTO edit_patterns
                        (id, parent_expression, child_expression, parent_fingerprint, child_fingerprint,
                         edit_type, edit_detail_json,
                         parent_ic, child_ic, delta_ic, parent_icir, child_icir, delta_icir,
                         verdict, confidence, total_uses, success_count, vetoed, family,
                         parent_entry_id, child_entry_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pattern_id, parent_expression, child_expression,
                     parent_struct.get("fingerprint"), child_struct.get("fingerprint"),
                     edit_type, edit_detail_json,
                     parent_ic, child_ic, delta_ic, parent_icir, child_icir, delta_icir,
                     verdict, round(confidence, 4), total, succ, vetoed, family,
                     parent_id, child_id, now, now),
                )
        return pattern_id

    def query_edit_patterns(
        self,
        *,
        edit_type: str | None = None,
        verdict: str | None = None,
        family: str | None = None,
        min_confidence: float = 0.3,
        exclude_vetoed: bool = False,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """检索编辑模式，按置信度降序。"""
        clauses = ["confidence >= ?"]
        params: list[Any] = [min_confidence]
        if edit_type:
            clauses.append("edit_type = ?")
            params.append(edit_type)
        if verdict:
            clauses.append("verdict = ?")
            params.append(verdict)
        if family:
            clauses.append("family = ?")
            params.append(family)
        if exclude_vetoed:
            clauses.append("vetoed = 0")
        where = " AND ".join(clauses)
        with self._open() as conn:
            rows = conn.execute(
                f"SELECT * FROM edit_patterns WHERE {where} "
                f"ORDER BY confidence DESC, total_uses DESC LIMIT ?",
                (*params, int(limit)),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "edit_type": r["edit_type"],
                "edit_detail": json.loads(r["edit_detail_json"] or "{}"),
                "parent_fingerprint": r["parent_fingerprint"],
                "child_fingerprint": r["child_fingerprint"],
                "parent_ic": r["parent_ic"],
                "child_ic": r["child_ic"],
                "delta_ic": r["delta_ic"],
                "parent_icir": r["parent_icir"],
                "child_icir": r["child_icir"],
                "delta_icir": r["delta_icir"],
                "verdict": r["verdict"],
                "confidence": r["confidence"],
                "total_uses": r["total_uses"],
                "success_count": r["success_count"],
                "vetoed": r["vetoed"],
                "family": r["family"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]


# ── 模块内小工具 ──

def _parse_condition_structure(expression: str) -> dict[str, Any]:
    """完整结构解析（含窗口），供编辑模式记录。"""
    from .expressions import expression_features
    return expression_features(expression)


def _parse_condition_structure_full(expression: str) -> dict[str, Any]:
    return _parse_condition_structure(expression)


def _set_edit_note(conn: sqlite3.Connection, entry_id: str, edit_note: str | None) -> None:
    if edit_note is None:
        return
    conn.execute(
        "UPDATE memory_entries SET edit_note = ? WHERE id = ?",
        (edit_note, entry_id),
    )


def _extract_motif_from_exprs(conn: sqlite3.Connection, child_expr: str, parent_expr: str | None = None) -> str:
    """从表达式对推导 motif（无 edit_note 时）。"""
    if parent_expr:
        return extract_edit_motif(parent_expr, child_expr)
    return "other"