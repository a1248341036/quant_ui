# -*- coding: utf-8 -*-
"""SQLite schema、连接管理和基础指标规范化。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .calibration import APV_TAU_C_DEFAULT, APV_TAU_V_DEFAULT, EQ7_KAPPA_DEFAULT, _parent_bucket
from alphaagent.factor.mining.submit_verdict import (
    SUBMIT_STAGE_BLIND_TEST,
    SUBMIT_STAGE_ENGINE_GATE,
    SUBMIT_STAGE_INGEST,
    SUBMIT_STAGE_ORTHOGONALITY,
    SUBMIT_STAGE_REVIEW,
    SUBMIT_STAGE_STAGE_ONE,
    SUBMIT_STAGE_STAGE_TWO,
    SUBMIT_VERDICT_CANDIDATE,
    SUBMIT_VERDICT_PRODUCTION,
    SUBMIT_VERDICT_REJECTED,
    SUBMIT_VERDICT_REVISE,
    derive_submit_verdict as _derive_submit_verdict,
)
from .constants import (
    CALIBER_PAYLOAD_LABEL,
    CANONICAL_DIRECTION_IC_KEY,
    CANONICAL_DIRECTION_SOURCE_KEY,
    DAILY_TURNOVER_CALIBERS,
    DAILY_TURNOVER_SOURCE_KEY,
    DATA_VERSION,
    DIRECTION_CALIBERS,
    ENGINE_TURNOVER_CALIBERS,
    EDIT_PRIOR_HARD_CONF_DEFAULT,
    EDIT_PRIOR_RECOMMEND_CONF_DEFAULT,
    EDIT_PRIOR_VETO_CONF_DEFAULT,
    EXCESS_CALIBERS,
    METRIC_SANITY_ABS_MAX,
    RETURN_CALIBERS,
    RETURN_DIRECTION_IC_KEY,
    RETURN_DIRECTION_SOURCE_KEY,
    TRADING_DAYS_PER_YEAR,
    TURNOVER_CALIBERS,
    TURNOVER_LEGACY_DAILY_FLAG,
)
from .diagnostics import _failure_code, _now, _safe_float
from .expressions import (
    _structure_fingerprint,
    classify_family,
    expr_facets,
    extract_edit_motif,
    is_cross_group_fusion,
)

logger = logging.getLogger(__name__)

_LOGGED_OUTLIERS: set[str] = set()

# 缺陷 GQ：旧口径 `annual_turnover`（其实是日频值）每个进程只喊一次，避免回放刷屏。
_LOGGED_TURNOVER_LEGACY: set[str] = set()

# 缺陷 MM（§70.223）：submit 终局 → 记忆层结论文本。键先按 (verdict, stage)，再按 verdict 回落。
# 阶段词表与 submit.py 的 skipped_reason 前缀一一对应，见 submit_verdict.SUBMIT_STAGE_*。
_SUBMIT_VERDICT_CONCLUSIONS: dict[Any, str] = {
    SUBMIT_VERDICT_PRODUCTION: "已通过精筛并正式入库，应保留其经济机制并避免重复。",
    SUBMIT_VERDICT_CANDIDATE: "通过海选进入候选池，尚未满足精筛条件，应针对失败项改进。",
    SUBMIT_VERDICT_REVISE: "因子结构需先改造（Reviewer/规则层要求 revise），改造后再评估。",
    SUBMIT_VERDICT_REJECTED: "提交未通过，避免在未改变机制或拒绝原因的情况下重复提交。",
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_STAGE_ONE): (
        "提交未过初筛（stage_one：train IC / ICIR / 覆盖率未达线），机制本身尚未证实，"
        "应改变经济机制或强度后再提交。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_BLIND_TEST): (
        "提交未过盲测（blind_test）：盲测段是唯一诚实样本外，同构表达式重提无意义。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_ORTHOGONALITY): (
        "提交因与正式库截面正交性超标（|corr| 超上限）被拦：属冗余而非无效，需换机制方向。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_REVIEW): (
        "Reviewer 拒收该结构（review_rejected），不得重复同构表达式。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_STAGE_TWO): (
        "已进候选池但未过精筛（stage_two：val 保留比 / 截面相关），应按失败项改进后重放。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_ENGINE_GATE): (
        "已进候选池但未过回测门（engine_gate），组合层净值未证实，勿据此加仓。"
    ),
    (SUBMIT_VERDICT_REJECTED, SUBMIT_STAGE_INGEST): (
        "交付检查通过但生产入库失败（production_ingest_failed），属工程问题，修链路后可重放。"
    ),
}


def _compute_motif(parent_expr: str, child_expr: str) -> str:
    """从父本→子本表达式对提取 motif（迁移用）。"""
    try:
        return extract_edit_motif(parent_expr or "", child_expr or "")
    except Exception:
        return "other"


def _is_missing(value: Any) -> bool:
    """「这个来源没给」的判据：`None` **或非有限浮点**（NaN / ±inf）。

    缺陷 GV（docs §70.123）：缺陷 DH 把「没给」定义成 `is None`，但本仓第三态是
    **NaN**——`plugins.quantile_portfolio` 之类的腿在失败时显式写 `float("nan")`
    占位（`_unavailable()`），交付/评估链路里也到处是 pandas 的 NaN。`is None`
    会把 NaN 当「有值」，于是它既能在 `_pick` 里压掉后面的真读数，又会原样 dumped
    进 `metrics_json` 变成**非法 JSON**（`json.dumps` 默认 `allow_nan=True`，
    `json.loads` 严格模式与 JS `JSON.parse` 都会整条记录解析失败）。

    `0.0` / `False` / `""` **不是**缺值（AGENTS 红线 2），这里只判 `None` 与非有限数。
    """
    if value is None:
        return True
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


def _json_safe(value: Any) -> Any:
    """递归把非有限浮点（NaN / ±inf）换成 `None`，其余原样返回。

    缺陷 GV（docs §70.123）的序列化侧：JSON 没有 NaN，`json.dumps` 默认把它写成
    字面量 `NaN` —— 那不是合法 JSON，严格解析器（`json.loads(parse_constant=...)`、
    JS `JSON.parse`、`pandas.read_json`）会整条记录失败。落成 `null` 与
    `_is_missing` 保持同一语义：**缺失，不是 0**（AGENTS 红线 2）。
    `0.0` / `False` / `""` 原样保留。
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _pick(*values: Any) -> Any:
    """返回第一个「真给了」的值（判缺见 `_is_missing`）。

    缺陷 DH 的落库侧工具：三个来源都可能给 0.0（超额正好为 0 是合法读数），
    只有缺值才代表「这个来源没给」——所以只能用 `is None` 判缺，**不用 `or`**
    （`or` 会把 0.0 当缺值吃掉，AGENTS 红线 2）。缺陷 GV 起判据扩成
    `_is_missing`（None / NaN / ±inf），否则 NaN 会冒充有值挡掉后面的来源。
    """
    for value in values:
        if not _is_missing(value):
            return value
    return None


def _pick_labelled(legs: tuple[tuple[str, Any], ...]) -> tuple[Any, str | None]:
    """按顺序挑第一个「真给了」的腿，并把**它的来源标签**一起返回。

    缺陷 KW（docs §70.194）：`sharpe` / `excess_sharpe` / `max_drawdown` 三列一直
    混着三个口径（十分位组内 / topN 组合 / 引擎净值）而没有任何标签——相邻的
    `annualized_excess_return` 有 `*_source`，这三列没有，于是「夏普 1.9」既可能是
    Q10 组内毛口径、也可能是可交易净值口径，跨记录一比就错。
    这里只多返回一个标签，**不改挑选顺序**（纪律 90：先让读数带来源，不擅改读数）。
    全缺时返回 `(None, None)`；`0.0` 是合法读数（走 `_is_missing` 判缺，AGENTS 红线 2）。
    """
    for label, value in legs:
        if not _is_missing(value):
            return value, label
    return None, None


def _dig_path(payload: dict[str, Any] | None, path: str) -> Any:
    """按点号路径取值：`"engine_gate_ruler.direction_source"`。

    缺陷 KU（docs §70.192）用：方向来源散在四个形状里（顶层扁平键 / 嵌套 dict /
    再嵌一层 ruler），登记表 `DIRECTION_CALIBERS` 只记路径字符串，取值统一走这里。
    中间层不是 dict（None / 字符串 / 列表）就返回 None —— **不抛异常**：口径标签缺
    不该让整条落库链挂掉，缺就是缺，`None` 才代表该来源没给。
    """
    if not isinstance(payload, dict) or not path:
        return None
    node: Any = payload
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _annual_turnover_from_rebalance(rebalance_side: Any, holding_days: Any) -> float | None:
    """把「每次调仓的单边换手」折算成年化单边换手（缺陷 GQ）。

    `quantile_portfolio` 同时给两个换手量：
      - `avg_daily_side_turnover`：**日频**单边换手（stage_one 换手门的输入）
      - `avg_rebalance_side_turnover`：**每次调仓**的单边换手（成本口径）
    年化单边换手 = 后者 × (244 / holding_days)。缺 `holding_days` 或不是正数时
    返回 None（宁可留空，也不拿日频值冒充年值——这正是缺陷 GQ 本身）。
    负的 side 与 inf 的 holding_days 也算不可用：前者会把「换手倍数」写成负数
    （做空成本的口径问题，不是换手），后者给出 0.0 这种「看起来有值」的假读数。
    """
    try:
        side = float(rebalance_side)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(side) or side < 0:
        return None
    try:
        hold = float(holding_days)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(hold) or not hold > 0:
        return None
    return round(side * (TRADING_DAYS_PER_YEAR / hold), 4)


def annotate_metric_calibers(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """读侧补齐「年化超额 / 年化收益 / 两个换手」的规范键与来源标签（缺陷 GO/LB，§70.116/§70.199）。

    写侧从缺陷 DH 起就给规范键补 `*_source`，但**存量记录没有**：实测
    `artifacts/alphaagent/research_memory.db` 68,584 行里规范键 1,817 条、
    `long_group_annual_excess_return`（毛值十分组，最乐观那一档）861 条、
    带 `*_source` 的 **0 条**；其中 **486 条只有显式键、规范键为空**。

    这条缺口原来被前端用一条手写回落链补上（研究总结的单元格 + CSV 导出各一份），
    于是「毛值十分组」和「引擎组合净值」在同一列里长得一模一样，且没有任何标签；
    服务端排序链却按登记表把它们混在一把尺子上排。用户按这一列排序/导出，
    读到的就是混合口径。

    这里在**返回给前端/导出的那份 dict 上**按登记表顺序（与写侧同一张
    `EXCESS_CALIBERS` / `RETURN_CALIBERS`）补齐：走的还是「显式键里有值」这条
    可追溯通路，不反推、不猜、不改库。`None` 才代表该来源没给，`0.0` 是合法读数
    （AGENTS 红线 2）。超出 `METRIC_SANITY_ABS_MAX` 的退化读数只补 `_flag`
    标记，不裁剪。
    """
    if not isinstance(metrics, dict):
        return {}
    out = metrics
    for canonical, table in (
        ("annualized_excess_return", EXCESS_CALIBERS),
        ("annualized_return", RETURN_CALIBERS),
    ):
        if out.get(canonical) is None:
            for key, label, _note in table:
                value = out.get(key)
                if value is not None:
                    out[canonical] = value
                    out[f"{canonical}_source"] = label
                    break
        elif not out.get(f"{canonical}_source"):
            # 规范键已有值但没标签：写侧会给 "payload"，存量行只能标「未登记来源」，
            # 至少让前端知道「这一格不是按登记表落点的」，而不是假装它也是 engine_gate。
            out[f"{canonical}_source"] = "unknown"
        value = out.get(canonical)
        if value is not None and abs(float(value)) > METRIC_SANITY_ABS_MAX:
            out.setdefault(f"{canonical}_flag", "outlier")
    # 缺陷 LB（§70.199）：换手两张登记表此前**一张都没接**。服务的排序表达式
    # （`advisory._RECENT_SORT_EXPRS`）按 `TURNOVER_CALIBERS` / `DAILY_TURNOVER_CALIBERS`
    # 逐键 COALESCE，而研究总结的单元格只读规范键 `annual_turnover` / `daily_side_turnover`
    # ⇒ 只要某条记录带显式键而规范键为空（`_flatten` 之外的写入路径、或将来新增的腿），
    # 就会出现「按这一列排序把它排上去了，格子里却是空的」。这里按登记表补齐，
    # 与排序同一张表、同一行序。
    # 日频那一列**必须带标记守卫**：`DAILY_TURNOVER_CALIBERS` 的第 2 行是存量键
    # `annual_turnover`（名字叫年、值是日），只有写了 `daily_caliber` 标记才说明它真是日频值；
    # 无标记的年化值回落到日频列 = 单位错 244/holding_days 倍（约 49 倍），这是 GQ 的反面。
    turnover_legacy = out.get("annual_turnover_flag") == TURNOVER_LEGACY_DAILY_FLAG
    for canonical, table in (
        ("annual_turnover", TURNOVER_CALIBERS),
        ("daily_side_turnover", DAILY_TURNOVER_CALIBERS),
    ):
        if out.get(canonical) is not None:
            continue
        for key, label, _note in table:
            if canonical == "daily_side_turnover" and key == "annual_turnover" and not turnover_legacy:
                continue
            value = out.get(key)
            if value is None:
                continue
            out[canonical] = value
            out[f"{canonical}_source"] = label
            break
    return out


class SchemaMixin:
    """SQLite 存储底座：v3 schema、连接生命周期和指标扁平化。"""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS memory_entries (
        id TEXT PRIMARY KEY,
        factor_name TEXT NOT NULL,
        expression TEXT NOT NULL,
        conclusion TEXT,
        verdict TEXT NOT NULL,
        stage TEXT,
        profile_id TEXT,
        profile_hash TEXT,
        candidate_id TEXT,
        metrics_json TEXT NOT NULL DEFAULT '{}',
        interaction_json TEXT,
        error TEXT,
        failure_code TEXT,
        fail_detail TEXT,
        mechanism TEXT,
        family TEXT,
        stage_metrics_json TEXT NOT NULL DEFAULT '{}',
        last_run_id TEXT,
        attempts INTEGER NOT NULL DEFAULT 1,
        tokens_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT,
        updated_at TEXT,
        structure_fingerprint TEXT,
        operator_list_json TEXT,
        window_params_json TEXT,
        parent_id TEXT,
        parent_origin TEXT,
        intended_motif TEXT,
        edit_note TEXT
    );

    CREATE TABLE IF NOT EXISTS store_meta (
        k TEXT PRIMARY KEY,
        v TEXT
    );

    CREATE TABLE IF NOT EXISTS memory_factors (
        uid TEXT PRIMARY KEY,
        factor_name TEXT NOT NULL,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE TABLE IF NOT EXISTS memory_observations (
        entry_id TEXT NOT NULL,
        run_id TEXT,
        observed_at TEXT,
        stage TEXT,
        verdict TEXT,
        failure_code TEXT,
        metrics_json TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (entry_id, observed_at, run_id),
        FOREIGN KEY (entry_id) REFERENCES memory_entries(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS memory_patterns (
        id TEXT PRIMARY KEY,
        layer TEXT NOT NULL,
        category TEXT,
        content TEXT NOT NULL,
        evidence_json TEXT,
        success_rate REAL,
        total_attempts INTEGER NOT NULL DEFAULT 1,
        success_count INTEGER NOT NULL DEFAULT 0,
        saturation_score REAL NOT NULL DEFAULT 0,
        confidence REAL NOT NULL DEFAULT 0.5,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE TABLE IF NOT EXISTS edit_patterns (
        id TEXT PRIMARY KEY,
        parent_expression TEXT,
        child_expression TEXT NOT NULL,
        parent_fingerprint TEXT,
        child_fingerprint TEXT NOT NULL,
        edit_type TEXT NOT NULL,
        edit_detail_json TEXT,
        parent_ic REAL,
        child_ic REAL,
        delta_ic REAL,
        parent_icir REAL,
        child_icir REAL,
        delta_icir REAL,
        verdict TEXT,
        confidence REAL NOT NULL DEFAULT 0.5,
        total_uses INTEGER NOT NULL DEFAULT 0,
        success_count INTEGER NOT NULL DEFAULT 0,
        vetoed INTEGER NOT NULL DEFAULT 0,
        family TEXT,
        parent_entry_id TEXT,
        child_entry_id TEXT,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
        entry_id UNINDEXED,
        factor_name,
        expression,
        conclusion,
        failure_code,
        search_tokens,
        tokenize='unicode61'
    );

    CREATE TABLE IF NOT EXISTS memory_experience (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        content TEXT NOT NULL,
        template TEXT,
        evidence_json TEXT,
        example_factors_json TEXT NOT NULL DEFAULT '[]',
        correlated_json TEXT NOT NULL DEFAULT '[]',
        typical_correlation REAL,
        occurrence_count INTEGER NOT NULL DEFAULT 1,
        run_id TEXT,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE TRIGGER IF NOT EXISTS memory_entries_after_delete
    AFTER DELETE ON memory_entries
    BEGIN
        DELETE FROM memory_fts WHERE entry_id = old.id;
    END;

    CREATE INDEX IF NOT EXISTS idx_memory_entries_factor_uid ON memory_entries(factor_uid);
    """

    def __init__(
        self,
        path: Path,
        *,
        apv_tau_c: float = APV_TAU_C_DEFAULT,
        apv_tau_v: float = APV_TAU_V_DEFAULT,
        eq7_kappa: float = EQ7_KAPPA_DEFAULT,
        max_inject_chars: int = 2400,
        hard_block_duplicates: bool = False,
        dead_end_min_attempts: int = 3,
        edit_prior_hard_conf: float = EDIT_PRIOR_HARD_CONF_DEFAULT,
        edit_prior_recommend_conf: float = EDIT_PRIOR_RECOMMEND_CONF_DEFAULT,
        edit_prior_veto_conf: float = EDIT_PRIOR_VETO_CONF_DEFAULT,
        suggest_slots: int = 2,
        enable_advisory_cache: bool = True,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if self.path.suffix.lower() == ".json":
            # 存储已迁至 SQLite；容忍调用方传旧 JSON 路径（迁移逻辑仍读该 JSON）。
            self.path = self.path.with_suffix(".db")
        self.apv_tau_c = apv_tau_c
        self.apv_tau_v = apv_tau_v
        self.eq7_kappa = eq7_kappa
        self.max_inject_chars = int(max_inject_chars or 2400)
        self.hard_block_duplicates = bool(hard_block_duplicates)
        self.dead_end_min_attempts = max(1, int(dead_end_min_attempts))
        self.edit_prior_hard_conf = float(edit_prior_hard_conf)
        self.edit_prior_recommend_conf = float(edit_prior_recommend_conf)
        self.edit_prior_veto_conf = float(edit_prior_veto_conf)
        self.suggest_slots = max(0, int(suggest_slots))
        self.enable_advisory_cache = bool(enable_advisory_cache)
        self._schema_ready = False

    @contextmanager
    def _open(self):
        writer_thread = getattr(self, "_writer_thread", None)
        if writer_thread is not None and threading.current_thread() != writer_thread:
            if hasattr(self, "flush_writes"):
                self.flush_writes()
        conn = sqlite3.connect(str(self.path), timeout=30)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._ensure_schema(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        if self._schema_ready:
            return

        # v1 存量库（遗留结构）先建表，再补列，最后建索引——避免 executescript
        # 中"先建 idx 索引、后补列"导致 "no such column"。
        # 先执行"仅建表"的 DDL：逐条执行以 CREATE TABLE 开头的完整语句，
        # 触发器/VIRTUAL TABLE 内部的分号会产生碎片，单独在后面处理。
        for stmt in self._SCHEMA.split(";"):
            s = stmt.strip()
            if s.upper().startswith("CREATE TABLE"):
                conn.execute(s)

        # memory_entries 列迁移（v1→v3 逐列补齐）
        entry_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(memory_entries)").fetchall()
        }
        _ENTRY_COLUMNS = {
            "interaction_json": "TEXT",
            "structure_fingerprint": "TEXT",
            "operator_list_json": "TEXT",
            "window_params_json": "TEXT",
            "parent_id": "TEXT",
            "fail_detail": "TEXT",
            "mechanism": "TEXT",
            "family": "TEXT",
            "stage_metrics_json": "TEXT NOT NULL DEFAULT '{}'",
            "parent_origin": "TEXT",
            "intended_motif": "TEXT",
            "edit_note": "TEXT",
            "facets_json": "TEXT",
            "factor_uid": "TEXT",
        }
        for col, ddl in _ENTRY_COLUMNS.items():
            if col not in entry_columns:
                conn.execute(f"ALTER TABLE memory_entries ADD COLUMN {col} {ddl}")

        # memory_patterns 列（v1 兼容）
        pattern_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(memory_patterns)").fetchall()
        }
        _PATTERN_COLUMNS = {
            "structure_fingerprint": "TEXT",
            "edit_types_json": "TEXT",
            "operator_combo_json": "TEXT",
            "parent_context_json": "TEXT",
        }
        for col, ddl in _PATTERN_COLUMNS.items():
            if col not in pattern_columns:
                conn.execute(f"ALTER TABLE memory_patterns ADD COLUMN {col} {ddl}")

        # memory_cells：v2 结构（cell_key 主键）→ v3 结构（family/motif/parent_bucket 主键 + 四列计数）
        self._ensure_cells_schema(conn)

        # 补索引（v1 建表时无索引；此处再建）
        for stmt in self._SCHEMA.split(";"):
            s = stmt.strip()
            if s.upper().startswith("CREATE INDEX"):
                conn.execute(s)

        # FTS 表与触发器（v1 库缺）
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                entry_id UNINDEXED,
                factor_name,
                expression,
                conclusion,
                failure_code,
                search_tokens,
                tokenize='unicode61'
            )
            """
        )
        # memory_experience（v1/v2 存量库可能缺；CREATE TABLE IF NOT EXISTS 兜底）
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_experience (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                content TEXT NOT NULL,
                template TEXT,
                evidence_json TEXT,
                example_factors_json TEXT NOT NULL DEFAULT '[]',
                correlated_json TEXT NOT NULL DEFAULT '[]',
                typical_correlation REAL,
                occurrence_count INTEGER NOT NULL DEFAULT 1,
                run_id TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memory_entries_after_delete
            AFTER DELETE ON memory_entries
            BEGIN
                DELETE FROM memory_fts WHERE entry_id = old.id;
            END;
            """
        )

        self._migrate_legacy_json(conn)
        self._ensure_data_version(conn)
        # 缺陷 KZ：存量 `annual_turnover` 的口径标签一次性回填（`store_meta` 标记守卫，
        # 写过就不再扫全表；`data_version` 不动，避免重放其它迁移）。
        self._ensure_turnover_caliber_backfill(conn)
        conn.commit()
        self._schema_ready = True

    def _ensure_cells_schema(self, conn: sqlite3.Connection) -> None:
        """memory_cells 表升级到 v3 结构。

        v3 cells 键 = (family, motif, parent_bucket)，列含四类加权计数与残差。
        v1/v2 旧表为 cell_key 主键 + successes/failures 列 → 重建为 v3 结构。
        """
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_cells'"
        ).fetchall()
        if not rows:
            conn.execute(
                """
                CREATE TABLE memory_cells (
                    family TEXT NOT NULL,
                    motif TEXT NOT NULL,
                    parent_bucket TEXT NOT NULL,
                    explicit_s REAL NOT NULL DEFAULT 0,
                    explicit_f REAL NOT NULL DEFAULT 0,
                    implicit_s REAL NOT NULL DEFAULT 0,
                    implicit_f REAL NOT NULL DEFAULT 0,
                    residuals_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT,
                    PRIMARY KEY (family, motif, parent_bucket)
                )
                """
            )
            return
        # 旧表存在：确认列；若缺 v3 列则重建（保留数据会由 _backfill_v3_conn 重放）
        cols = {r[1] for r in conn.execute("PRAGMA table_info(memory_cells)").fetchall()}
        needs = {"family", "motif", "parent_bucket", "explicit_s", "explicit_f", "implicit_s", "implicit_f", "residuals_json"}
        if needs <= cols:
            # 确保主键为 v3 组合键（旧 v2 表主键是 cell_key）——不强制重建，但补齐缺失列
            return
        conn.execute("DROP TABLE IF EXISTS memory_cells")
        conn.execute(
            """
            CREATE TABLE memory_cells (
                family TEXT NOT NULL,
                motif TEXT NOT NULL,
                parent_bucket TEXT NOT NULL,
                explicit_s REAL NOT NULL DEFAULT 0,
                explicit_f REAL NOT NULL DEFAULT 0,
                implicit_s REAL NOT NULL DEFAULT 0,
                implicit_f REAL NOT NULL DEFAULT 0,
                residuals_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT,
                PRIMARY KEY (family, motif, parent_bucket)
            )
            """
        )

    def _ensure_data_version(self, conn: sqlite3.Connection) -> None:
        """幂等升级 data_version 到当前版（在索引建好后执行，避免 v1 库炸）。

        v3→v4 仅加列（facets_json，见 _ensure_schema 的逐列补齐），无需重放
        cells：family 新口径只影响新写入，存量行由读取侧现算兜底。
        v5：因子中台 ID——memory_factors 维表 + memory_entries.factor_uid 回填
        （uid 由 factor_name 确定性派生，见 identity.factor_uid；幂等可重跑）。
        v6：verdict 语义修正——rejected 中带 error 的条目（评估未产出：面板缺列/
        超时/参数错）重分类为 eval_error，"没算出来 ≠ 被否定"；幂等可重跑。
        """
        row = conn.execute("SELECT v FROM store_meta WHERE k='data_version'").fetchone()
        if row is None:
            # v1 存量库（无 store_meta 行）：同样重放 cells 并补 parent_origin
            self._backfill_v3_conn(conn)
            self._backfill_factor_uid(conn)
            self._backfill_eval_error(conn)
            conn.execute("INSERT OR REPLACE INTO store_meta(k, v) VALUES ('data_version', ?)", (DATA_VERSION,))
            return
        if str(row["v"]) == DATA_VERSION:
            return
        # v2/v3 → 当前版：重放 cells 并补 parent_origin（v4 的 facets_json
        # 已在 _ensure_schema 逐列补齐，这里不重复处理）
        self._backfill_v3_conn(conn)
        self._backfill_factor_uid(conn)
        self._backfill_eval_error(conn)
        self._migrate_cells_coarse(conn)
        conn.execute("INSERT OR REPLACE INTO store_meta(k, v) VALUES ('data_version', ?)", (DATA_VERSION,))

    def _migrate_cells_coarse(self, conn: sqlite3.Connection) -> None:
        """v7 迁移：将存量 memory_cells 表按 9 大粗族重新聚合合并，加权累加成功/失败数并合并残差序列。

        幂等：data_version 已为 7 时跳过（粗族键如 momentum_reversal 再过一遍
        classify_family_coarse 会因字典未命中而回落 other，破坏已正确的数据）。
        """
        from .constants import DATA_VERSION as CURRENT_VERSION
        row = conn.execute(
            "SELECT v FROM store_meta WHERE k = 'data_version'"
        ).fetchone()
        if row and row["v"] == CURRENT_VERSION:
            return

        from alphaagent.dsl.core.ast import classify_family_coarse

        rows = conn.execute(
            "SELECT family, motif, parent_bucket, explicit_s, explicit_f, implicit_s, implicit_f, residuals_json, updated_at "
            "FROM memory_cells"
        ).fetchall()
        if not rows:
            return

        aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in rows:
            fam = classify_family_coarse(str(r["family"] or ""))
            motif = str(r["motif"] or "other")
            bucket = str(r["parent_bucket"] or "medium")
            key = (fam, motif, bucket)
            
            try:
                res_list = json.loads(r["residuals_json"] or "[]")
                if not isinstance(res_list, list):
                    res_list = []
            except Exception:
                res_list = []

            if key not in aggregated:
                aggregated[key] = {
                    "explicit_s": float(r["explicit_s"] or 0.0),
                    "explicit_f": float(r["explicit_f"] or 0.0),
                    "implicit_s": float(r["implicit_s"] or 0.0),
                    "implicit_f": float(r["implicit_f"] or 0.0),
                    "residuals": list(res_list),
                    "updated_at": r["updated_at"],
                }
            else:
                agg = aggregated[key]
                agg["explicit_s"] += float(r["explicit_s"] or 0.0)
                agg["explicit_f"] += float(r["explicit_f"] or 0.0)
                agg["implicit_s"] += float(r["implicit_s"] or 0.0)
                agg["implicit_f"] += float(r["implicit_f"] or 0.0)
                agg["residuals"].extend(res_list)
                if r["updated_at"] and (not agg["updated_at"] or r["updated_at"] > agg["updated_at"]):
                    agg["updated_at"] = r["updated_at"]

        # 重建 cells 表内容
        conn.execute("DELETE FROM memory_cells")
        for (fam, motif, bucket), data in aggregated.items():
            conn.execute(
                """
                INSERT INTO memory_cells (
                    family, motif, parent_bucket,
                    explicit_s, explicit_f, implicit_s, implicit_f,
                    residuals_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fam, motif, bucket,
                    data["explicit_s"], data["explicit_f"], data["implicit_s"], data["implicit_f"],
                    json.dumps(data["residuals"][-100:], ensure_ascii=False),
                    data["updated_at"] or _now(),
                ),
            )

    def _backfill_eval_error(self, conn: sqlite3.Connection) -> None:
        """v6 回填：rejected 且带 error 的条目重分类为 eval_error（评估未产出）。

        判据 = _classify 的旧 error 分支产物：error 非空即"没算出来"；
        Reviewer 硬拒 / 提交门槛全败（无 error 文本）保持 rejected 不动。
        幂等：eval_error 行再次执行不匹配 WHERE 条件。
        """
        conn.execute(
            "UPDATE memory_entries SET verdict = 'eval_error' "
            "WHERE verdict = 'rejected' AND error IS NOT NULL AND error != ''"
        )

    def _backfill_factor_uid(self, conn: sqlite3.Connection) -> None:
        """v5 回填：按 factor_name 聚类签发 uid，填 memory_factors + entries.factor_uid。

        幂等：uid = identity.factor_uid(factor_name)，重跑结果一致；
        已有 factor_uid 的条目不覆盖（新写入路径同源派生，值必然相同）。
        """
        from alphaagent.factor.identity import factor_uid

        rows = conn.execute(
            "SELECT factor_name, MIN(created_at) AS c, MAX(updated_at) AS u "
            "FROM memory_entries GROUP BY factor_name"
        ).fetchall()
        for name, created, updated in rows:
            conn.execute(
                "INSERT OR IGNORE INTO memory_factors (uid, factor_name, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (factor_uid(name), name, created, updated),
            )
        conn.execute(
            "UPDATE memory_entries SET factor_uid = "
            "(SELECT uid FROM memory_factors WHERE memory_factors.factor_name = memory_entries.factor_name) "
            "WHERE factor_uid IS NULL"
        )

    def _migrate_legacy_json(self, conn: sqlite3.Connection) -> None:
        """One-time import from the original JSON store when switching to SQLite."""
        legacy_path = self.path.with_suffix(".json")
        if legacy_path == self.path or not legacy_path.is_file():
            return
        try:
            raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            entries = raw.get("entries", []) if isinstance(raw, dict) else []
        except (OSError, json.JSONDecodeError):
            return
        if not any(isinstance(item, dict) and item.get("id") for item in entries):
            return
        count = conn.execute("SELECT COUNT(*) FROM memory_entries").fetchone()[0]
        if count:
            return
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id"):
                self._write_entry(conn, self._normalize_entry(entry))

    @staticmethod
    def _normalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(entry)
        observations = normalized.get("observations", [])
        if isinstance(observations, int):
            normalized["observations"] = [{
                "at": normalized.get("updated_at"),
                "verdict": normalized.get("verdict"),
            }]
        elif not isinstance(observations, list):
            normalized["observations"] = []
        return normalized

    @staticmethod
    def _metrics_json(metrics: dict[str, Any]) -> str:
        """metrics 落库的唯一序列化口（缺陷 GV，docs §70.123）。

        修前是裸 `json.dumps(...)`（默认 `allow_nan=True`）⇒ NaN/±inf 原样写成
        **字面量 `NaN` / `Infinity`**，那不是合法 JSON：`json.loads` 严格模式、
        JS `JSON.parse`、`pandas.read_json` 全部整条记录解析失败（存量 5 条
        `ct_*` 冷门赛道记录已带 `"resid_ic": NaN`）。这里统一把非有限数落成
        `null`（= 「这个来源没给」，与 `_is_missing` 同语义），并 `allow_nan=False`
        兜底：以后任何路径再漏进非有限数都会显式报错而不是静默写出坏 JSON。
        """
        return json.dumps(
            _json_safe(metrics), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )

    def _write_entry(self, conn: sqlite3.Connection, entry: dict[str, Any]) -> None:
        from alphaagent.factor.identity import factor_uid

        entry_uid = entry.get("factor_uid") or factor_uid(str(entry.get("factor_name") or ""))
        conn.execute(
            """
            INSERT INTO memory_entries (
                id, factor_name, expression, conclusion, verdict, stage,
                profile_id, profile_hash, candidate_id, metrics_json, interaction_json, error,
                failure_code, fail_detail, mechanism, family, stage_metrics_json,
                last_run_id, attempts, tokens_json,
                created_at, updated_at,
                structure_fingerprint, operator_list_json, window_params_json, parent_id,
                parent_origin, intended_motif, edit_note, facets_json, factor_uid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                factor_name=excluded.factor_name,
                expression=excluded.expression,
                conclusion=excluded.conclusion,
                verdict=excluded.verdict,
                stage=excluded.stage,
                profile_id=excluded.profile_id,
                profile_hash=excluded.profile_hash,
                candidate_id=excluded.candidate_id,
                metrics_json=excluded.metrics_json,
                interaction_json=excluded.interaction_json,
                error=excluded.error,
                failure_code=excluded.failure_code,
                fail_detail=excluded.fail_detail,
                mechanism=excluded.mechanism,
                family=excluded.family,
                stage_metrics_json=excluded.stage_metrics_json,
                last_run_id=excluded.last_run_id,
                attempts=excluded.attempts,
                tokens_json=excluded.tokens_json,
                created_at=excluded.created_at,
                updated_at=excluded.updated_at,
                structure_fingerprint=excluded.structure_fingerprint,
                operator_list_json=excluded.operator_list_json,
                window_params_json=excluded.window_params_json,
                parent_id=excluded.parent_id,
                parent_origin=excluded.parent_origin,
                intended_motif=excluded.intended_motif,
                edit_note=excluded.edit_note,
                facets_json=excluded.facets_json,
                factor_uid=excluded.factor_uid
            """,
            (
                entry["id"], entry.get("factor_name"), entry.get("expression"),
                entry.get("conclusion"), entry.get("verdict"), entry.get("stage"),
                entry.get("profile_id"), entry.get("profile_hash"),
                entry.get("candidate_id"), self._metrics_json(entry.get("metrics", {})),
                json.dumps(entry.get("interaction"), ensure_ascii=False) if entry.get("interaction") is not None else None,
                entry.get("error"), entry.get("failure_code"),
                entry.get("fail_detail"), entry.get("mechanism"), entry.get("family"),
                self._metrics_json(entry.get("stage_metrics", {})),
                entry.get("last_run_id"), int(entry.get("attempts", 1)),
                json.dumps(entry.get("tokens", []), ensure_ascii=False),
                entry.get("created_at"), entry.get("updated_at"),
                entry.get("structure_fingerprint"),
                entry.get("operator_list_json"),
                entry.get("window_params_json"),
                entry.get("parent_id"),
                entry.get("parent_origin"),
                entry.get("intended_motif"),
                entry.get("edit_note"),
                entry.get("facets_json"),
                entry_uid,
            ),
        )
        conn.execute(
            "INSERT OR IGNORE INTO memory_factors (uid, factor_name, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (entry_uid, entry.get("factor_name"), entry.get("created_at"), entry.get("updated_at")),
        )
        conn.execute("DELETE FROM memory_observations WHERE entry_id = ?", (entry["id"],))
        conn.executemany(
            """
            INSERT OR IGNORE INTO memory_observations (
                entry_id, run_id, observed_at, stage, verdict, failure_code, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    entry["id"], obs.get("run_id"), obs.get("at"), obs.get("stage"),
                    obs.get("verdict"), obs.get("failure_code"),
                    self._metrics_json(obs.get("metrics", {})),
                )
                for obs in entry.get("observations", [])
                if isinstance(obs, dict)
            ],
        )
        conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (entry["id"],))
        conn.execute(
            """
            INSERT INTO memory_fts (
                entry_id, factor_name, expression, conclusion, failure_code, search_tokens
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                entry["id"], entry.get("factor_name") or "", entry.get("expression") or "",
                entry.get("conclusion") or "", entry.get("failure_code") or "",
                " ".join(entry.get("tokens", [])),
            ),
        )

    def _hydrate_entries(
        self,
        conn: sqlite3.Connection,
        rows: list[sqlite3.Row],
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        ids = [row["id"] for row in rows]
        placeholders = ",".join("?" for _ in ids)
        obs_rows = conn.execute(
            f"""
            SELECT * FROM memory_observations
            WHERE entry_id IN ({placeholders})
            ORDER BY observed_at
            """,
            ids,
        ).fetchall()
        observations: dict[str, list[dict[str, Any]]] = {row["id"]: [] for row in rows}
        for row in obs_rows:
            observations.setdefault(row["entry_id"], []).append({
                "run_id": row["run_id"],
                "at": row["observed_at"],
                "stage": row["stage"],
                "verdict": row["verdict"],
                "failure_code": row["failure_code"],
                "metrics": annotate_metric_calibers(json.loads(row["metrics_json"] or "{}")),
            })
        output: list[dict[str, Any]] = []
        for row in rows:
            item = {
                "id": row["id"],
                "factor_name": row["factor_name"],
                "factor_uid": row["factor_uid"] if "factor_uid" in row.keys() else None,
                "expression": row["expression"],
                "conclusion": row["conclusion"],
                "verdict": row["verdict"],
                "stage": row["stage"],
                "profile_id": row["profile_id"],
                "profile_hash": row["profile_hash"],
                "candidate_id": row["candidate_id"],
                "metrics": annotate_metric_calibers(json.loads(row["metrics_json"] or "{}")),
                "error": row["error"],
                "failure_code": row["failure_code"],
                "fail_detail": row["fail_detail"],
                "mechanism": row["mechanism"],
                "family": row["family"],
                "stage_metrics": json.loads(row["stage_metrics_json"] or "{}"),
                "last_run_id": row["last_run_id"],
                "attempts": row["attempts"],
                "tokens": json.loads(row["tokens_json"] or "[]"),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "observations": observations.get(row["id"], []),
                "parent_origin": row["parent_origin"],
                "intended_motif": row["intended_motif"],
                "edit_note": row["edit_note"],
            }
            # 数据面标签（2026-09-03）：读 facets_json，老行为空时按表达式现算兜底
            facets: set[str] = set()
            row_keys = row.keys()
            if "facets_json" in row_keys and row["facets_json"]:
                try:
                    facets = set(json.loads(row["facets_json"]))
                except (TypeError, ValueError, json.JSONDecodeError):
                    facets = set()
            if not facets:
                facets = expr_facets(str(row["expression"] or ""))
            item["facets"] = sorted(facets)
            item["is_fusion"] = is_cross_group_fusion(facets)
            output.append(item)
        return output

    @staticmethod
    def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
        from .cold_track import COLD_TRACK_METRIC_KEYS  # noqa: PLC0415 - cold-track evidence keys single source
        keys = (
            "ic", "icir", "rank_ic", "factor_coverage", "coverage",
            "cs_pearson_autocorr",
            "long_group_annual_excess_return", "winsorized_abs_ic_decay",
            "annualized_return", "annualized_excess_return", "sharpe",
            "max_drawdown", "annual_turnover", "daily_overlap",
            "excess_sharpe", "monotonicity",
            # 缺陷 DH：年化收益/超额的分源显式键（口径互不相同，规范键只保留优先级最高的那个）
            *(key for key, _label, _note in EXCESS_CALIBERS),
            *(key for key, _label, _note in RETURN_CALIBERS),
            # 缺陷 GQ：换手的两套单位（年 / 日）都要留住——只留 `annual_turnover`
            # 会让「日频旧值」与「年化新值」在同一列长得一模一样。
            *(key for key, _label, _note in TURNOVER_CALIBERS),
            *(key for key, _label, _note in DAILY_TURNOVER_CALIBERS),
            # 分窗口 IC（submit reported 指标）：供研究总结按阶段展示
            "train_ic", "train_icir", "train_rank_ic",
            "val_ic", "val_icir", "val_rank_ic", "val_ic_retention",
            "test_ic", "test_icir", "test_rank_ic", "test_ic_retention",
            # 缺陷 KS：十分位口径的「方向是怎么定的」（in-sample RankIC 自适应 / 显式覆盖）
            "excess_annual_quantile_direction_ric",
            "excess_annual_quantile_direction_days",
            # 缺陷 KT：毛值十分组多头超额的「方向 + 定号用的 IC」（来源是字符串，见下）
            "long_group_annual_excess_direction",
            "long_group_annual_excess_direction_ic",
            # 缺陷 KU：规范键那条「年化超额」的定号统计量（来源同 KS/KT，见下）
            CANONICAL_DIRECTION_IC_KEY,
            # 缺陷 KV：绝对年化那一列的方向调整量（来源同 KS/KT/KU，见下）
            RETURN_DIRECTION_IC_KEY,
        ) + tuple(COLD_TRACK_METRIC_KEYS)
        out: dict[str, Any] = {key: value for key in keys if (value := _safe_float(metrics.get(key))) is not None}
        # 缺陷 DH：来源标签/可疑标记是字符串，`_safe_float` 会把它们全过滤掉 ⇒ 单独透传，
        # 否则「这一格的年化超额量的是什么」永远读不回来（与 freq 元数据同一条通路）。
        for canonical in (
            "annualized_excess_return", "annualized_return", "annual_turnover", "daily_side_turnover",
        ):
            for suffix in ("_source", "_flag"):
                text = metrics.get(f"{canonical}{suffix}")
                if isinstance(text, str) and text:
                    out[f"{canonical}{suffix}"] = text
        # 缺陷 KW（docs §70.194）：派生三列（夏普 / 超额夏普 / 回撤）与持仓重叠的来源标签
        # 同样是字符串——`_flatten` 造了键不算完，这里不过一道就是「代码绿、库里 0 条」
        # （纪律 195/198 的两道门）。
        for key in ("sharpe_source", "excess_sharpe_source", "max_drawdown_source", "daily_overlap_source"):
            text = metrics.get(key)
            if isinstance(text, str) and text:
                out[key] = text
        # 缺陷 KS：方向来源也是字符串，且必须与读数同行——否则「+4.5% 的十分位超额」
        # 到底是 Q10 多头还是 Q1 反向，落库后无从分辨（存量 1,755 条记录 0 条带方向）。
        for key in (
            "excess_annual_quantile_direction_source",
            "annualized_excess_return_direction_source",
            "long_group_annual_excess_direction_source",
            # 缺陷 KV：绝对年化那一列的方向来源（字符串，必须与读数同行）
            RETURN_DIRECTION_SOURCE_KEY,
        ):
            text = metrics.get(key)
            if isinstance(text, str) and text:
                out[key] = text
        return out

    @staticmethod
    def _flatten_backtest_metrics(metrics: dict[str, Any], profile_metrics: dict[str, Any]) -> dict[str, Any]:
        """把 quantile_portfolio / topn_portfolio / engine_backtest 的嵌套回测指标
        提取到扁平 metrics，供 _compact_metrics 统一捕获。

        缺陷 DH（2026-12-09）：年化收益/年化超额来自三个**口径互不相同**的插件，
        此前用 `setdefault` 让「第一个出现的胜出」——quantile（十分位组内）排第一，
        engine_backtest / topn 永远轮不到；且来源给 None 时也会占位把后来源挡掉。
        后果是研究总结同一列混着「十分位组内超额」「组合净值超额」「毛值十分组超额」
        三个量、零来源标记，跨记录比较与按它排序都没有含义。
        现在：① 每个来源各写显式键（EXCESS_CALIBERS / RETURN_CALIBERS，单一真源）；
        ② 规范键按「可交易组合净值优先」落一次，并用 `*_source` 记来源；
        ③ 其余派生指标（sharpe/回撤/换手…）保持原优先级，只修 None 占位 bug。
        ④ 换手另有一层单位问题（缺陷 GQ）：`annual_turnover` 曾直接落日频单边换手，
           现按 TURNOVER_CALIBERS 落年化值并标来源，旧值打 `daily_caliber` 标记。
        """
        flat = dict(metrics)
        qp = profile_metrics.get("quantile_portfolio") if isinstance(profile_metrics, dict) else None
        tp = profile_metrics.get("topn_portfolio") if isinstance(profile_metrics, dict) else None
        # 引擎那一档的真名是 `engine_gate`（缺陷 KW，docs §70.194）：
        #   - 提交路径 `submit.py` 把门禁指标写成 `metrics["engine_gate"]`
        #     （`_eg_metrics_patch` / `enriched_metrics["engine_gate"] = eb["metrics"]`），
        #     `engine_backtest` 只作为 **payload 顶层** 存在（`payload["engine_backtest"]`），
        #     而 ingestion 交给这里的是 `result["metrics"]` ⇒ 抓不到那个顶层键；
        #   - 全仓没有任何 `@metric("engine_backtest")` 插件，profile_metrics 里这个键
        #     **从来没有生产者**。
        #   于是修前 `eb` 恒为空：`excess_annual_engine_gate` / `annualized_return_engine_gate`
        #   永远缺，`EXCESS_CALIBERS` 的第一优先级形同虚设，规范键只能落到 topn/quantile。
        #   保留 `engine_backtest` 作为后备（历史 payload / 单测的旧形状仍然认）。
        eb = None
        for _src in (profile_metrics, metrics):
            if not isinstance(_src, dict):
                continue
            for _key in ("engine_gate", "engine_backtest"):
                _cand = _src.get(_key)
                if isinstance(_cand, dict) and _cand:
                    eb = _cand
                    break
            if eb is not None:
                break
        qp = qp if isinstance(qp, dict) else {}
        tp = tp if isinstance(tp, dict) else {}
        eb = eb if isinstance(eb, dict) else {}
        eb_m = eb.get("metrics") if isinstance(eb.get("metrics"), dict) else eb

        # ① 各来源各写显式键（None = 该来源没给，允许后面来源补；0.0 是真值）
        explicit = {
            # 只认引擎腿：修前这里还有 `flat.get("excess_annual")` 兜底，那是**门禁之前**
            # （stage_one 合并窗口）的读数，却挂着 `engine_gate` 标签 ⇒ 同名量不同源
            # （纪律 89）。库内实测 `excess_annual` 扁平键 0 条，去掉它不减任何覆盖。
            "excess_annual_engine_gate": _pick(
                eb_m.get("excess_annual"), eb_m.get("annualized_excess_return")
            ),
            "annualized_return_engine_gate": _pick(eb_m.get("annual_return"), eb_m.get("annualized_return")),
            "excess_annual_topn_portfolio": tp.get("annualized_excess_return"),
            "annualized_return_topn_portfolio": tp.get("annualized_return"),
            "excess_annual_quantile_top_group": qp.get("top_group_annualized_excess_return"),
            "annualized_return_quantile_top_group": qp.get("top_group_annualized_return"),
            "long_group_annual_excess_return": flat.get("long_group_annual_excess_return"),
        }
        for key, value in explicit.items():
            if not _is_missing(value) and _is_missing(flat.get(key)):
                flat[key] = value

        # ② 规范键：按登记表顺序落一次，并标注来源（payload 自带的不覆盖，只补标签）
        for canonical, table in (
            ("annualized_excess_return", EXCESS_CALIBERS),
            ("annualized_return", RETURN_CALIBERS),
        ):
            if _is_missing(flat.get(canonical)):
                for key, label, _note in table:
                    if not _is_missing(flat.get(key)):
                        flat[canonical] = flat[key]
                        flat[f"{canonical}_source"] = label
                        break
            elif not flat.get(f"{canonical}_source"):
                flat[f"{canonical}_source"] = "payload"
            # 口径可疑的退化读数（短窗口年化把几天涨幅放大）：只标记、不裁剪、不排序屏蔽
            value = flat.get(canonical)
            if not _is_missing(value) and abs(float(value)) > METRIC_SANITY_ABS_MAX:
                flat[f"{canonical}_flag"] = "outlier"
                if canonical not in _LOGGED_OUTLIERS:  # 每个进程只喊一次，避免回放刷屏
                    _LOGGED_OUTLIERS.add(canonical)
                    logger.warning(
                        "缺陷 DH：%s=%s 超出 ±%.1f（口径可疑，多半是短窗口年化放大），"
                        "已标记 `%s_flag=outlier` 并照常落库；研究总结里这类格子不能当超额读。",
                        canonical, value, METRIC_SANITY_ABS_MAX, canonical,
                    )

        # ③ 其余派生指标：**保持原优先级**（qp → tp → eb，纪律 90：不擅改读数），
        #    仅把 setdefault 换成「缺值或 None 才填」——原写法会被 None 占位挡住后面的来源。
        #    缺陷 KW（docs §70.194）两处修正：
        #      a) `excess_sharpe` 修前只有 qp / tp 两条腿，兄弟键 `sharpe` 与
        #         `max_drawdown` 都带引擎腿 ⇒ 同一个循环里三列口径不一致（漏一列，
        #         正是「手挑白名单必漏第 N+1 个」的又一次复现）；
        #      b) 三列一律补 `*_source`（标签与 `EXCESS_CALIBERS` 同一个词表），
        #         否则「夏普 1.9」说不清是十分位组内毛口径还是可交易净值口径。
        _DERIVED_LEGS: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = (
            ("sharpe", (
                ("quantile_top_group", qp.get("top_group_sharpe")),
                ("topn_portfolio", tp.get("sharpe")),
                ("engine_gate", eb_m.get("sharpe")),
            )),
            ("excess_sharpe", (
                ("quantile_top_group", qp.get("top_group_excess_sharpe")),
                ("topn_portfolio", tp.get("excess_sharpe")),
                ("engine_gate", eb_m.get("excess_sharpe")),
            )),
            ("max_drawdown", (
                ("quantile_top_group", qp.get("top_group_max_drawdown")),
                ("topn_portfolio", tp.get("max_drawdown")),
                ("engine_gate", eb_m.get("max_drawdown")),
            )),
            ("daily_overlap", (
                ("topn_portfolio", tp.get("daily_overlap")),
                ("engine_gate", eb_m.get("daily_overlap")),
            )),
        )
        for key, legs in _DERIVED_LEGS:
            value, label = _pick_labelled(legs)
            if label is None:  # 三条腿全缺：这个来源没给，不留假标签
                continue
            if _is_missing(flat.get(key)):
                flat[key] = value
                flat[f"{key}_source"] = label
            elif not flat.get(f"{key}_source"):
                flat[f"{key}_source"] = "payload"
        if _is_missing(flat.get("monotonicity")) and not _is_missing(qp.get("monotonicity")):
            flat["monotonicity"] = qp.get("monotonicity")

        # ⑤ 方向来源跟着读数走（缺陷 KS，docs §70.190）。quantile 的 top_group 方向
        #    默认是**本次评估窗口自己的**全样本 RankIC 符号（in-sample 选择：抽两边更好
        #    的那一边），而 engine gate 那条腿（KR）用的是 train 段符号 ⇒ 同一列里两个
        #    「年化超额」不仅量不同，**符号约定也可能相反**。方向不落库 = 读者无法判断
        #    「+4.5%」是 Q10 多头还是 Q1 反向，也无法复核。存量 1,755 条带 rank_ic 的记录
        #    里 0 条带方向字段，其中 467 条（26.6%）的 top_group 实为最低组。
        qp_dir_source = qp.get("direction_source")
        qp_dir_keys = {
            "excess_annual_quantile_direction_source": qp_dir_source,
            "excess_annual_quantile_direction_ric": qp.get("direction_ric"),
            "excess_annual_quantile_direction_days": qp.get("direction_ric_days"),
        }
        for key, value in qp_dir_keys.items():
            if not _is_missing(value) and _is_missing(flat.get(key)):
                flat[key] = value
        quantile_label = next(
            (label for key, label, _note in EXCESS_CALIBERS
             if key == "excess_annual_quantile_top_group"),
            None,
        )
        # 规范键这一格若正是十分位口径，方向来源也一并挂到规范键上（与 `_source` 同行）
        if (
            isinstance(qp_dir_source, str)
            and qp_dir_source
            and flat.get("annualized_excess_return_source") == quantile_label
        ):
            flat.setdefault("annualized_excess_return_direction_source", qp_dir_source)

        # ⑥ 毛值十分组多头超额的建仓方向也随读数走（缺陷 KT，docs §70.191）。
        #    `compute_ingest_metrics` 定方向的默认来源是**被评估窗口自己的 IC**
        #    （`IngestPolicy.eval_start/eval_end` = train_start~val_end，即 in-sample），
        #    与十分位口径（KS）同族；engine gate 那条腿用 train 段符号（KR）⇒ 同一列里
        #    三档「年化超额」的方向约定可能互不相同。这个键此前完全不落库：存量 861 条
        #    带 `long_group_annual_excess_return` 的记录里，带方向标记的是 0 条。
        lg_dir_source = flat.get("long_group_annual_excess_direction_source")
        long_group_label = next(
            (label for key, label, _note in EXCESS_CALIBERS
             if key == "long_group_annual_excess_return"),
            None,
        )
        if (
            isinstance(lg_dir_source, str)
            and lg_dir_source
            and flat.get("annualized_excess_return_source") == long_group_label
        ):
            flat.setdefault("annualized_excess_return_direction_source", lg_dir_source)

        # ⑥b 方向来源按**登记表**补齐（缺陷 KU，docs §70.192）。
        #     ⑤/⑥ 只覆盖 quantile 与 long_group 两档，而 `EXCESS_CALIBERS` 的第一优先级
        #     `engine_gate`（交付门禁 / 实盘名单那一把尺子）和 `topn_portfolio` 的方向
        #     来源**从来没进过规范键**：`engine_gate` 的 source 落在
        #     `ruler_extra["direction_source"]` ⇒ 摊平后在 `engine_gate_ruler.direction_source`，
        #     `topn_portfolio` 落在嵌套 dict 里，两处都不是 `_flatten` 原先看的地方。
        #     ⇒ 规范键 `annualized_excess_return` 有值、`..._source` 说明了是哪把尺子，
        #     但「那个方向是谁定的」在**最常用的那一档上恒为空**。
        #     这里按 `DIRECTION_CALIBERS` 逐行清点（纪律 196），只在该标签正是规范键来源
        #     时落规范键（纪律 89：同一份 payload 里同名量必须同源）；已由 ⑤/⑥ 写过的
        #     保持原值（`setdefault` 语义），存量读数不受影响。
        #     ⑥c（缺陷 KV，docs §70.193）：**绝对年化那一列同样是方向调整量**，KU 只接了超额
        #     一侧 ⇒ 「年化」这格永远说不清是哪一侧（`direction=-1` 时是最低分组/Q1）。
        #     两列共用同一份方向素材，但各自跟着**自己选中的来源标签**走（纪律 89/91）。
        for _canonical, _src_key, _ic_key in (
            ("annualized_excess_return", CANONICAL_DIRECTION_SOURCE_KEY, CANONICAL_DIRECTION_IC_KEY),
            ("annualized_return", RETURN_DIRECTION_SOURCE_KEY, RETURN_DIRECTION_IC_KEY),
        ):
            winning_label = flat.get(f"{_canonical}_source")
            if not (isinstance(winning_label, str) and winning_label):
                continue
            for _label, _src_path, _stat_path, _note in DIRECTION_CALIBERS:
                if _label != winning_label:
                    continue
                _dir_src = _dig_path(metrics, _src_path)
                _dir_stat = _dig_path(metrics, _stat_path) if _stat_path else None
                if isinstance(_dir_src, str) and _dir_src:
                    flat.setdefault(_src_key, _dir_src)
                if not _is_missing(_dir_stat):
                    flat.setdefault(_ic_key, _dir_stat)
                break

        # ④ 换手：日频事实与年化口径分开落（缺陷 GQ，docs §70.118）。
        #    修前这里写的是 `("annual_turnover", qp.get("avg_daily_side_turnover"))`
        #    ——键名说「年」，值是「日」，差着「每年调仓次数」一整个量级
        #    （日频 0.20 ≈ 年 48 倍/年），而研究总结列 / 服务端排序 / CSV 导出全按年读。
        #    缺陷 LC（§70.200）：这一格此前**只写值、不写来源**，于是读侧
        #    `_turnover_readout` 的 `daily_side_turnover_source` 永远是空——
        #    「日单边换手 0.20」到底是十分位腿的 per_trading_day、还是存量日频旧值，
        #    页面/导出都看不出来（库里 68,584 行实测标签 0 条）。挑选顺序一字不改
        #    （纪律 90），只补标签：qp 的 `avg_daily_side_turnover` 与
        #    `ENGINE_TURNOVER_CALIBERS` 第一行是同一个量，标签必须同源（纪律 89）。
        _qp_daily_side = qp.get("avg_daily_side_turnover")
        _per_day_label = next(
            (label for key, label, _note in ENGINE_TURNOVER_CALIBERS if key == "avg_daily_side_turnover"),
            "per_trading_day",
        )
        _daily_side = _pick(_qp_daily_side, flat.get("daily_side_turnover"))
        if _daily_side is not None:
            _from_leg = not _is_missing(_qp_daily_side)
            flat["daily_side_turnover"] = _daily_side
            if not flat.get(DAILY_TURNOVER_SOURCE_KEY):
                flat[DAILY_TURNOVER_SOURCE_KEY] = (
                    _per_day_label if _from_leg else CALIBER_PAYLOAD_LABEL
                )
        annual_explicit = _annual_turnover_from_rebalance(
            _pick(qp.get("avg_rebalance_side_turnover_buffered_banded"),
                  qp.get("avg_rebalance_side_turnover"),
                  flat.get("annual_turnover_topn_portfolio")),
            _pick(qp.get("holding_days"), flat.get("annual_turnover_holding_days")),
        )
        if not _is_missing(annual_explicit):
            flat["annual_turnover_quantile_top_group"] = annual_explicit
        annual_hit = next(
            ((flat.get(key), label) for key, label, _note in TURNOVER_CALIBERS
         if not _is_missing(flat.get(key))),
            None,
        )
        legacy_label = next(
            (label for key, label, _note in DAILY_TURNOVER_CALIBERS if key == "annual_turnover"),
            "legacy_daily",
        )
        if annual_hit is not None:
            flat["annual_turnover"] = annual_hit[0]
            flat["annual_turnover_source"] = annual_hit[1]
            flat.pop("annual_turnover_flag", None)
        elif not _is_missing(flat.get("annual_turnover")):
            # payload 自带的 `annual_turnover`：修前所有写入路径存的都是日频值
            # ⇒ 保留原值（不抠数据），但标明「这是日频」，并留一条日频事实键供排序/展示用。
            source = flat.get("annual_turnover_source")
            if not source:
                source = legacy_label
                flat["annual_turnover_source"] = source
            if source == legacy_label:
                flat["annual_turnover_flag"] = TURNOVER_LEGACY_DAILY_FLAG
                if _is_missing(flat.get("daily_side_turnover")):
                    flat["daily_side_turnover"] = flat["annual_turnover"]
                    # 缺陷 LC（§70.200）：这条复制路径同样要留来源——被标记为日频的
                    # `annual_turnover` 就是日频事实，标签是 `legacy_daily`（GQ 的键语义）。
                    flat[DAILY_TURNOVER_SOURCE_KEY] = legacy_label
                if "annual_turnover" not in _LOGGED_TURNOVER_LEGACY:
                    _LOGGED_TURNOVER_LEGACY.add("annual_turnover")
                    logger.warning(
                        "缺陷 GQ：记录里的 annual_turnover=%s 其实是**日频单边换手**"
                        "（键名说年、值说日，差约 %d 倍）——已标记 daily_caliber，"
                        "研究总结的「组合年换手」按日频显示；要真年换手需重跑落库。",
                        flat["annual_turnover"], TRADING_DAYS_PER_YEAR,
                    )
        return flat

    @staticmethod
    def entry_signature(expr: str) -> str:
        """与 record_tool_result 一致的表达式签名（规范换行后 sha256 前 20 位）。"""
        canonical = "\n".join(line.strip() for line in (expr or "").splitlines() if line.strip())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _classify(name: str, result: dict[str, Any], metrics: dict[str, Any], error: str) -> tuple[str, str]:
        """从工具结果重建 verdict 与 conclusion（纯规则，确定性）。

        入库事实优先于 Reviewer 意见：revise 不阻断提交（候选池照常收纳），
        已入库的 submit 即使携带 revise/gate 错误码也按 production_approved /
        candidate_approved 记账，Reviewer 意见并入结论文本——避免「进了候选池
        却记负证据」的口径错位（cells / 检索极性 / 父本质量排序都受影响）。
        """
        review = result.get("factor_review") if isinstance(result.get("factor_review"), dict) else {}
        if not review and isinstance(result.get("review"), dict):
            # submit payload 的审查意见存于 "review" 键（evaluate 工具用 "factor_review"）
            review = result.get("review")
        review_verdict = review.get("verdict")
        canonical = str(review.get("canonical_form") or "因子结构审核")
        reasons = review.get("reasons") if isinstance(review.get("reasons"), list) else []
        review_note = ""
        if review_verdict == "revise":
            first_reason = str(reasons[0]) if reasons else canonical
            review_note = f" Reviewer 意见：{canonical}（{first_reason}）。"
        if review_verdict == "reject":
            return "rejected", f"{canonical}：Reviewer 拒绝；{str(reasons[0]) if reasons else '不得重复同构表达式。'}"
        # 冷门赛道（spec §3.3 第 6 点）：evaluation 层残差化结果独立于 Reviewer 意见。
        # cold_track_passed=True 由 dispatch 短路直返（不落 submit），此处仅处理
        # cold_dead 负证据；verdict 带 fail_detail 三标签（no_alpha/data_gap/underpowered）。
        if result.get("cold_track"):
            from .constants import COLD_TRACK_VERDICT_APPROVED, COLD_TRACK_VERDICT_DEAD
            from alphaagent.factor.mining.memory.cold_track import FAIL_DETAILS

            if not result.get("cold_track_passed"):
                fd = str(result.get("fail_detail") or "no_alpha")
                if fd not in FAIL_DETAILS:
                    fd = "no_alpha"
                _fd_note = {
                    "no_alpha": "残差化后样本外无独立信息（train/val 同向不显著）。",
                    "data_gap": "原料缺失（骨架/候选覆盖不足），待数据回填后定向重放。",
                    "underpowered": "train/val 方向不一致或样本不足，不落永久负证据。",
                }.get(fd, "")
                _tail = (
                    "不要在同一冷门机制上继续同根变异。"
                    if fd == "no_alpha"
                    else "待数据回填/样本充足后可沿同方向重放（勿永久判死）。"
                )
                return COLD_TRACK_VERDICT_DEAD, (
                    f"冷门赛道 cold_dead（fail_detail={fd}）：{_fd_note} "
                    f"{_tail}"
                )
            return COLD_TRACK_VERDICT_APPROVED, (
                "冷门赛道样本外残差 IC 达标且与拥挤族代表相关 < 上限（未过任何综合门槛），"
                "独立信息面成立，"
                "应 submit_factor 走 stage_two/正交/换手/engine_gate 全链路。"
            )
        if name == "submit_factor":
            # 缺陷 MM（§70.223）：submit 的终局裁决只认 submit_verdict.derive_submit_verdict
            # 一个真源，不再从这里从 error 文本反推——旧逻辑把「确定性拒收」（stage_one /
            # blind_test / 正交 等，submit 每条拒收都同时写 error 与 skipped_reason）一律
            # 记成 eval_error「评估未产出」，实测 178/193 = 92.2%。
            _submit_verdict, _submit_stage = _derive_submit_verdict(result)
            if _submit_verdict is not None:
                if _submit_verdict == "eval_error":
                    snippet = error if len(error) <= 500 else error[:497] + "..."
                    return _submit_verdict, f"{name} 评估未产出：{snippet}"
                return _submit_verdict, (
                    _SUBMIT_VERDICT_CONCLUSIONS.get(
                        (_submit_verdict, _submit_stage),
                        _SUBMIT_VERDICT_CONCLUSIONS.get(_submit_verdict, "提交未通过。"),
                    )
                    + review_note
                )
        if review_verdict == "revise":
            return "revise_required", f"{canonical}：Reviewer 要求结构性改造后再评估。"
        if error:
            # 评估未产出（面板缺列/超时/参数错）≠ 被否定：独立 eval_error，
            # 不与机制性 reject 混记（2026-09-07 语义修正）
            snippet = error if len(error) <= 500 else error[:497] + "..."
            return "eval_error", f"{name} 评估未产出：{snippet}"
        if name == "submit_factor":
            return "rejected", "提交未通过，避免在未改变机制或拒绝原因的情况下重复提交。"
        ic = _safe_float(metrics.get("ic"))
        icir = _safe_float(metrics.get("icir"))
        coverage = _safe_float(metrics.get("factor_coverage", metrics.get("coverage")))
        is_val = name == "eval_on_val_set" or result.get("split") == "val"
        ic_str = f"IC={ic:+.4f}" if ic is not None else "IC=N/A"
        icir_str = f"ICIR={icir:+.3f}" if icir is not None else "ICIR=N/A"
        cov_str = f"Coverage={coverage:.2f}" if coverage is not None else ""
        from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
        _ep = DEFAULT_RESEARCH_SPEC["evaluation_policy"]
        _th = float(_ep["min_train_abs_ic"])
        # 档位感知（2026-10-07，2026-10-08 统一）：各档海选线不同（technical 0.02 / technical_weekly 0.03 /
        # technical_monthly & fundamental 0.053，门槛只由 label 决定、数据面不改变门槛），
        # verdict 必须按本 run 档位判定，
        # 否则慢档的 train_passed / near_miss 会被错标（此前只读全局默认线，与
        # tools/_dispatch._candidate_ic_bar 的档位感知口径漂移）。取 mode 的
        # evaluation_overrides（与 _dispatch 同一真源写法：registry 覆盖 → 全局默认回落）。
        _mode = str((metrics or {}).get("research_mode") or "").strip()
        if _mode:
            try:
                from core.research_modes import RESEARCH_MODES

                _mode_bar = (getattr(RESEARCH_MODES.get(_mode), "evaluation_overrides", {}) or {}).get(
                    "min_train_abs_ic"
                )
                if _mode_bar is not None:
                    _th = float(_mode_bar)
            except Exception:  # noqa: BLE001 — 未知档位/导入异常时回落全局默认线
                pass
        _icir_soft = float(_ep.get("min_train_icir_soft", 0.2))
        _cov = float(_ep["min_train_coverage"])
        _val_abs_ic = float(_ep["min_val_abs_ic"])
        if is_val and (result.get("sign_check", {}).get("matches_expected_sign") is not False) and abs(ic or 0) >= _val_abs_ic:
            return "validated", f"训练外验证通过：{ic_str} {icir_str} {cov_str}。方向一致且有可用相关性，可在相邻但不重复的机制上扩展。"
        # 海选线从真源 evaluation_policy 继承
        th = _th
        # 强度口径：IC / ICIR 一律 abs（与正式门槛 evaluation/profile.py abs_gte 同源；
        # 负值只表示方向相反，不应因方向被降级为 weak）
        if abs(ic or 0) >= th and abs(icir or 0) > _icir_soft and (coverage or 0) > _cov:
            return "train_passed", (
                f"训练样本海选过线（train_passed，非质量结论）：{ic_str} {icir_str} {cov_str}。"
                "必须 eval_on_val_set 做样本外验证；val 不过则结构不成立，禁止继续同根变异或提交。"
            )
        # P0-2 near_miss（2026-09-05）：IC 达门槛 80%、ICIR/coverage 达标但未过线——
        # 不再直接记 weak 死档，给"窗口微调/推 val"的二次机会（记忆分析：technical
        # 档 239 个 near-miss 无一获得二次评估）。阈值单一真源在 constants.py。
        from .constants import NEAR_MISS_COVERAGE, NEAR_MISS_ICIR_SOFT, NEAR_MISS_IC_RATIO

        # 强度口径同上游：IC / ICIR 一律 abs（负值只是方向相反；见 :850 注释）
        if abs(ic or 0) >= NEAR_MISS_IC_RATIO * th and abs(icir or 0) > NEAR_MISS_ICIR_SOFT and (coverage or 0) > NEAR_MISS_COVERAGE:
            return "near_miss", (
                f"接近海选线：{ic_str} {icir_str} {cov_str}（IC 距 {th} 门槛 <20%）。"
                "建议窗口微调后重评（传 parent_factor/edit_note），或机制置信度高时直接 eval_on_val_set。"
            )
        return "weak", f"指标不足：{ic_str} {icir_str} {cov_str}。除非改变变量、经济机制或处理方式，否则不要机械重试。"

    @classmethod
    def _classify_family(cls, factor_name: str, expression: str) -> str:
        """根据因子名和表达式启发式分类到信号族（规则式）。"""
        from .expressions import classify_family as _cf
        return _cf(factor_name, expression)
