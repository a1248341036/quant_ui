"""mining_delivered_registry.json 读写（submit / repair 共用）。"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaagent.factor.identity import factor_uid
from alphaagent.factor.types import IngestPolicy
from alphaagent.factor.zoo import FactorZoo
from alphaagent.factor.zoo.similarity import SimilarityMatrix

_LABEL_HORIZON_RE = re.compile(r"label_(\d+)d")

# ── review_status 词表唯一真源（2026-12-09，缺陷 MA）─────────────────────
# 同一件事曾经有两套写法：registry 侧 `set_candidate_review` 写 verdict 原值
# （approve/revise/reject），而 submit payload 写 {"approve": "approved",
# "reject": "rejected"}。读侧 `reviewer_calibration` 只认 `approve`，于是
# 「approve 桶」能不能出现取决于当事人走的是哪条写入路径——同一条链路上
# 的两个读者会数出两个不同的母体。这里收口成一套，读侧再对旧值做别名兼容。
REVIEW_STATUS_APPROVE = "approve"
REVIEW_STATUS_REVISE = "revise"
REVIEW_STATUS_REJECT = "reject"
REVIEW_STATUS_PENDING = "pending_review"
REVIEW_STATUS_CANONICAL = (
    REVIEW_STATUS_APPROVE,
    REVIEW_STATUS_REVISE,
    REVIEW_STATUS_REJECT,
    REVIEW_STATUS_PENDING,
)
REVIEW_STATUS_ALIASES = {
    "approved": REVIEW_STATUS_APPROVE,
    "pass": REVIEW_STATUS_APPROVE,
    "ok": REVIEW_STATUS_APPROVE,
    "revised": REVIEW_STATUS_REVISE,
    "rejected": REVIEW_STATUS_REJECT,
    "pending": REVIEW_STATUS_PENDING,
    "": REVIEW_STATUS_PENDING,
    "none": REVIEW_STATUS_PENDING,
}


def normalize_review_status(value: Any) -> str:
    """把 review 结论收敛到 `REVIEW_STATUS_CANONICAL` 之一（未知值按 pending）。"""
    raw = str(value or "").strip().lower()
    raw = REVIEW_STATUS_ALIASES.get(raw, raw)
    return raw if raw in REVIEW_STATUS_CANONICAL else REVIEW_STATUS_PENDING


# ── review_stage 归属（2026-12-09，缺陷 MC）──────────────────────────────
# reviewer 在一次 run 里会被调用多次，**不同阶段问的不是同一件事**：
#   - `validation`（eval_on_val_set 之后）：给研究者建议，不阻断提交，只写 candidate_state；
#   - `pre_submit`（submit_factor 里）：这一条裁决才随 submit 回执进 registry。
# 此前 verdict dict 里**没有 stage 字段**，stage 只出现在 steps.log 的日志文本里
# （`... verdict=revise stage=validation`）⇒ registry 侧的 `review_status` 归属不可判，
# 读侧把「run 轨迹里 820 条 revise」与「registry 里 32 条 revise」当成同一批数。
REVIEW_STAGE_VALIDATION = "validation"
REVIEW_STAGE_PRE_SUBMIT = "pre_submit"
REVIEW_STAGE_CANONICAL = (REVIEW_STAGE_VALIDATION, REVIEW_STAGE_PRE_SUBMIT)


def normalize_review_stage(value: Any) -> str | None:
    """把 review 阶段收敛到 `REVIEW_STAGE_CANONICAL`；未知/缺失返回 None（不猜）。"""
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    if raw in REVIEW_STAGE_CANONICAL:
        return raw
    # 旧轨迹/旧 payload 的常见别名（写侧此前只有 stage 参数名，没有落库词表）
    return {"val": REVIEW_STAGE_VALIDATION, "submit": REVIEW_STAGE_PRE_SUBMIT,
            "pre-submit": REVIEW_STAGE_PRE_SUBMIT}.get(raw)


def _index_upsert(**kwargs: Any) -> None:
    """双写因子中台索引（派生物，失败不阻断入库主流程；rebuild 可自愈）。"""
    try:
        from alphaagent.factor.index import get_factor_index

        get_factor_index().upsert_factor(**kwargs)
    except Exception:
        pass


def derive_freq_from_label_col(label_col: str | None) -> tuple[str | None, str | None]:
    """从 label_col 推导 (research_mode, 档位默认门禁调仓频率)。

    长持有期（≥10d）→ fundamental/monthly；短持有期 → technical/weekly。
    **只作老条目兜底展示**：新条目入库时已记录真实 rebalance_freq（含用户覆盖），
    读取方仅在 entry 缺字段时才调用本函数。

    ⚠ 本函数保留**历史口径**：2026-10-04 之前主档（technical/report）是 label_1d +
    weekly 交付的"刻意解耦"，所以老条目按 1d→weekly 展示才是**如实**的。该解耦已于
    2026-10-04 被用户定调推翻（label 与调仓频率强制一致：daily↔1d/weekly↔5d/monthly↔20d，
    见 `research_spec.label_freq_consistency`）→ **新条目不会再出现 1d+weekly**，本函数
    对它们的返回值也就自然正确；**不要**用它给新条目补口径。
    """
    m = _LABEL_HORIZON_RE.search(str(label_col or ""))
    if not m:
        return None, None
    return ("fundamental", "monthly") if int(m.group(1)) >= 10 else ("technical", "weekly")


def derive_label_from_freq(freq: str) -> str:
    """调仓频率 → 对齐 label（**三对齐子档**的映射，不是主档运行口径）。

    只用于 technical_daily / technical_weekly / technical_monthly 三个子档
    （label 持有期 == 调仓持有期：1d↔daily、5d↔weekly、20d↔monthly）：

    - derive_freq_from_label_col("label_5d_close_to_close") → ("technical", "weekly")
    - derive_label_from_freq("weekly") → "label_5d_close_to_close"

    ⚠ 主档（如 technical）**刻意**用 label_1d + weekly（研究口径与交付口径解耦，
    见 core/research_modes.py 顶部区块）。所以"weekly 映射到 5d"与主档"weekly + 1d"
    并存是**预期**状态：不要拿本函数去改主档的 recommended_label_col——那会换掉研究
    口径，而 min_abs_ic 等门槛是按 label 尺度标定的，会一并失真。
    """
    return {
        "daily": "label_1d_open_to_open",
        "weekly": "label_5d_close_to_close",
        "monthly": "label_20d_close_to_close",
    }.get(str(freq).lower(), "label_1d_open_to_open")


def load_mining_registry(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_mining_registry(path: Path, registry: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _trim_similarity(sim: dict[str, Any] | None, top_k: int = 3) -> dict[str, Any] | None:
    if not isinstance(sim, dict) or not sim:
        return None
    out = dict(sim)
    nb = out.get("top_neighbors")
    if isinstance(nb, list) and top_k > 0:
        out["top_neighbors"] = nb[:top_k]
    return out


def upsert_mining_registry(
    registry_path: Path,
    *,
    factor_id: str,
    name: str,
    expr: str,
    expr_dir: Path,
    repo_root: Path,
    policy: IngestPolicy,
    metrics: dict[str, Any] | None,
    similarity: dict[str, Any] | None,
    comment: str = "",
    ingest_status: str = "stored",
    source: str = "submit",
    merge: bool = True,
    interaction: dict[str, Any] | None = None,
    facets: list[str] | None = None,
    eval_label: str | None = None,
    rebalance_freq: str | None = None,
    research_mode: str | None = None,
    gate_scope: str | None = None,
    review_status: str | None = None,
    review: dict[str, Any] | None = None,
    reviewed_at: str | None = None,
) -> tuple[str, str]:
    """写入或合并一条 registry 记录；返回 (registry_path, dsl_path)。"""
    registry_path = Path(registry_path).expanduser().resolve()
    expr_dir = Path(expr_dir).expanduser().resolve()
    repo_root = Path(repo_root).resolve()
    expr_dir.mkdir(parents=True, exist_ok=True)

    dsl_path = expr_dir / f"{factor_id}.dsl"
    dsl_path.write_text(expr.strip() + "\n", encoding="utf-8")
    # junction/挂载点容错（2026-09-11）：worktree 部署下 artifacts 经 junction
    # 指向主仓库，resolve 后的真实路径脱离 worktree repo_root —— relative_to
    # 抛 ValueError 导致 submit 整体中断、stage_one 过线因子全部丢失。
    # 相对化失败时回退绝对路径：删除链路/UI 消费方用 Path(...) 均可打开。
    try:
        rel_expr = dsl_path.relative_to(repo_root).as_posix()
    except ValueError:
        rel_expr = dsl_path.as_posix()

    registry = load_mining_registry(registry_path) if merge else {}
    prev = registry.get(factor_id, {}) if merge else {}

    entry: dict[str, Any] = {
        "name": name,
        "comment": comment or prev.get("comment") or name,
        "expression_file": rel_expr,
        "ingest_config": policy.ingest_config_dict(),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "ingest_metrics": metrics,
        "ingest_status": ingest_status,
    }
    # 数据面元数据（2026-09-03）：facets/is_fusion/family/eval_label；
    # 未显式传 facets（zoo_sync 等路径）时按表达式现算，老条目自然补齐。
    from alphaagent.factor.mining.memory.expressions import (
        classify_family_ex,
        expr_facets,
    )

    facet_list = sorted(facets) if facets else sorted(expr_facets(expr))
    entry["facets"] = facet_list
    entry["is_fusion"] = len(facet_list) >= 2
    entry["family"] = classify_family_ex(name, expr)[0]
    entry["eval_label"] = eval_label or prev.get("eval_label")
    # 调仓频率/研究档位溯源（2026-09-03）：submit 路径记录真实 chosen_freq
    #（用户覆盖 > 档位默认）；zoo_sync/lab 等未传路径沿用旧值或留空由视图层推导。
    entry["rebalance_freq"] = rebalance_freq or prev.get("rebalance_freq")
    entry["research_mode"] = research_mode or prev.get("research_mode")
    # 入库口径标记（2026-10-26）：记录该因子是在什么门槛口径下写入的。
    # 候选池/正式库同字段；启用宽松统计门（cov/autocorr/retention/blind 全关，
    # 仅按 IC/ICIR 判定）的模式下由 submit 传 "ic_icir_only"，前端据此打标。
    entry["gate_scope"] = gate_scope or prev.get("gate_scope") or "standard"
    sim = _trim_similarity(similarity)
    if sim:
        entry["similarity"] = sim
    elif prev.get("similarity"):
        entry["similarity"] = prev["similarity"]
    if source == "submit" and "source_runs" not in prev:
        entry["source"] = "submit"
    if interaction is not None:
        entry["interaction"] = interaction
    # Reviewer 结论随因子一起进正式库（缺陷 MA，2026-12-09）：此前正式库条目只带
    # name/expr/metrics，`review_status` 在晋升那一刻被丢掉 ⇒ `reviewer_calibration`
    # 读正式库只能拿到 `"?"`，而「approve 存活率」的分子母体恰好是**晋升成功的那些**
    # ⇒ 指标结构上恒为 None（不是样本少，是分母/分子在成功路径上被删除）。
    # 显式传入优先；未传则沿用正式库自己的旧值；都没有才算 pending（可读、可审计）。
    entry["review_status"] = normalize_review_status(
        review_status or prev.get("review_status")
    )
    _reviewed_at = reviewed_at or prev.get("reviewed_at")
    if _reviewed_at:
        entry["reviewed_at"] = _reviewed_at
    if review is not None:
        entry["review"] = review
    elif prev.get("review"):
        entry["review"] = prev["review"]
    # 阶段归属（缺陷 MC）：`review_status` 说「结论是什么」，`review_stage` 说
    # 「哪一次审查的结论」——validation 与 pre_submit 的裁决不可混读。
    _review_stage = normalize_review_stage((review or {}).get("stage")) or prev.get("review_stage")
    if _review_stage:
        entry["review_stage"] = _review_stage
    for key in ("source_runs", "mining_metrics"):
        if key in prev:
            entry[key] = prev[key]
    if prev.get("source") == "submit" and source != "submit":
        entry["comment"] = prev.get("comment") or entry["comment"]
        if "source" in prev:
            entry["source"] = prev["source"]
    entry["factor_uid"] = prev.get("factor_uid") or factor_uid(name)

    registry[factor_id] = entry
    save_mining_registry(registry_path, registry)
    _index_upsert(
        uid=entry["factor_uid"], name=name, expr=expr, family=entry.get("family"),
        facets=facet_list, status="production", promotion_status=entry.get("promotion_status"),
        production_registry=str(registry_path), dsl_path=str(dsl_path),
    )
    return str(registry_path), str(dsl_path)


def _rel_or_abs(path: Path, root: Path) -> str:
    """relative_to 的 junction 容错版：失败时回退绝对路径（见 write_candidate_registry）。"""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def write_candidate_registry(
    registry_path: Path,
    *,
    factor_id: str,
    name: str,
    expr: str,
    expr_dir: Path,
    repo_root: Path,
    policy: IngestPolicy,
    metrics: dict[str, Any] | None,
    similarity: dict[str, Any] | None,
    comment: str = "",
    source: str = "submit_stage_one",
    evaluation_evidence: dict[str, Any] | None = None,
    data_fingerprint: dict[str, Any] | None = None,
    interaction: dict[str, Any] | None = None,
    facets: list[str] | None = None,
    eval_label: str | None = None,
    rebalance_freq: str | None = None,
    research_mode: str | None = None,
    gate_scope: str | None = None,
) -> tuple[str, str]:
    """Registry-only candidate storage: evidence and DSL, never dense values."""
    registry_path = Path(registry_path).expanduser().resolve()
    expr_dir = Path(expr_dir).expanduser().resolve()
    repo_root = Path(repo_root).resolve()
    expr_dir.mkdir(parents=True, exist_ok=True)

    dsl_path = expr_dir / f"{factor_id}.dsl"
    dsl_path.write_text(expr.strip() + "\n", encoding="utf-8")

    registry = load_mining_registry(registry_path)
    prev = registry.get(factor_id, {})
    # 数据面元数据（2026-09-03）：与 upsert_mining_registry 同口径
    from alphaagent.factor.mining.memory.expressions import (
        classify_family_ex,
        expr_facets,
    )

    facet_list = sorted(facets) if facets else sorted(expr_facets(expr))
    entry: dict[str, Any] = {
        "schema_version": 2,
        "name": name,
        "comment": comment or prev.get("comment") or name,
        "expr": expr.strip(),
        "expression_file": _rel_or_abs(dsl_path, repo_root),
        "ingest_config": policy.ingest_config_dict(),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics or {},
        "similarity": _trim_similarity(similarity),
        "evaluation_evidence": evaluation_evidence or prev.get("evaluation_evidence"),
        "interaction": interaction or prev.get("interaction"),
        "data_fingerprint": data_fingerprint or prev.get("data_fingerprint"),
        "review_status": str(prev.get("review_status") or "pending_review"),
        "promotion_status": "pending",
        "ingest_status": "candidate",
        "source": source,
        "facets": facet_list,
        "is_fusion": len(facet_list) >= 2,
        "family": classify_family_ex(name, expr)[0],
        "eval_label": eval_label or prev.get("eval_label"),
        "rebalance_freq": rebalance_freq or prev.get("rebalance_freq"),
        "research_mode": research_mode or prev.get("research_mode"),
        # 入库口径标记（2026-10-26）：与 upsert_mining_registry 同语义。
        "gate_scope": gate_scope or prev.get("gate_scope") or "standard",
    }
    for key in ("source_runs", "mining_metrics", "review", "reviewed_at"):
        if key in prev:
            entry[key] = prev[key]
    entry["factor_uid"] = prev.get("factor_uid") or factor_uid(name)
    registry[factor_id] = entry
    save_mining_registry(registry_path, registry)
    _index_upsert(
        uid=entry["factor_uid"], name=name, expr=expr, family=entry.get("family"),
        facets=facet_list, status="candidate", promotion_status=entry.get("promotion_status"),
        candidate_registry=str(registry_path), dsl_path=str(dsl_path),
    )
    return str(registry_path), str(dsl_path)


def set_candidate_review(
    registry_path: Path,
    *,
    factor_id: str,
    review: dict[str, Any],
    promotion_status: str,
) -> dict[str, Any] | None:
    """Attach reviewer output and update candidate lifecycle state."""
    registry = load_mining_registry(registry_path)
    entry = registry.get(factor_id)
    if not isinstance(entry, dict):
        return None
    verdict = str(review.get("verdict") or "pending").lower()
    entry["review"] = review
    entry["review_status"] = normalize_review_status(verdict)
    _stage = normalize_review_stage(review.get("stage"))
    if _stage:
        entry["review_stage"] = _stage
    entry["reviewed_at"] = datetime.now(timezone.utc).isoformat()
    entry["promotion_status"] = promotion_status
    save_mining_registry(registry_path, registry)
    return entry


def set_candidate_promotion(
    registry_path: Path,
    *,
    factor_id: str,
    promotion_status: str,
    fail_reasons: list[str] | None = None,
    metrics_patch: dict[str, Any] | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Update lifecycle state when no reviewer is attached to the submit call.

    ``fail_reasons``（2026-12-03，docs 12.18 缺陷 P）：门禁拒绝的具体原因。
    此前只写 ``promotion_status``、不写原因，导致 128 个 ``stage_two_failed``
    与 22 个 ``engine_gate_failed`` 的死因在 registry 侧完全不可审计——只能靠
    翻 443 个 JSONL 日志反推（实测那句 ``train_ic 948 / train_icir 762`` 就是
    这么挖出来的）。数据本来就在 submit payload 与日志里，只是没进 registry。

    写入独立键 ``promotion_fail_reasons``，不改既有字段语义：
    - ``None`` = 调用方未提供（旧行为，键不落盘）；
    - 空列表 = 明确记录了「无原因」，与 None 区分；
    - 非空列表 = 门禁原因，供审计/漏斗归因直接读取。

    ``metrics_patch``（2026-12-03，docs 12.19 缺陷 R）：把本次评估算出的结构化
    指标浅合并进 ``entry["metrics"]``。此前 ``engine_gate`` 的真值只在
    ``ingest_factor`` **成功**路径上被写进 ``enriched_metrics``（submit.py:1302），
    而全池只有 2 个候选走到那里——128 个 ``stage_two_failed`` 与 22 个
    ``engine_gate_failed`` 在 L1293 之前就 return 了。后果：registry 里
    ``engine_gate.metrics.excess_annual`` 覆盖 **0/152**，§11.3 的
    AUC 0.739 / ρ=+0.470 全靠当年现算、无法复核。
    现在任何一条退出路径都能带上真值，评估结果与生命周期状态一起落盘。
    ``None`` = 不写（旧行为）。
    """
    registry = load_mining_registry(registry_path)
    entry = registry.get(factor_id)
    if not isinstance(entry, dict):
        return None
    entry["promotion_status"] = promotion_status
    if fail_reasons is not None:
        entry["promotion_fail_reasons"] = [str(r) for r in fail_reasons]
    if metrics_patch:
        _cur = entry.get("metrics")
        if not isinstance(_cur, dict):
            _cur = {}
        _cur.update(metrics_patch)
        entry["metrics"] = _cur
    if extra_fields:
        entry.update(extra_fields)
    if promotion_status == "promoted":
        entry["promoted_at"] = datetime.now(timezone.utc).isoformat()
    save_mining_registry(registry_path, registry)
    _index_upsert(
        uid=entry.get("factor_uid") or factor_uid(str(entry.get("name") or factor_id)),
        name=str(entry.get("name") or factor_id),
        status="candidate",
        promotion_status=promotion_status,
    )
    return entry


def patch_candidate_entry(
    registry_path: Path,
    *,
    factor_id: str,
    fields: dict[str, Any],
) -> dict[str, Any] | None:
    """只补充条目字段（不改 promotion_status 等生命周期状态）；条目不存在返回 None。"""
    registry = load_mining_registry(registry_path)
    entry = registry.get(factor_id)
    if not isinstance(entry, dict):
        return None
    entry.update(fields)
    save_mining_registry(Path(registry_path), registry)
    return entry


def sync_registry_from_zoo(
    registry_path: Path,
    zoo: FactorZoo,
    *,
    expr_dir: Path,
    repo_root: Path,
    policy: IngestPolicy,
) -> dict[str, Any]:
    """将 zoo 中已有因子同步进 registry（补缺 + 刷新 ingest_metrics / similarity）。"""
    registry = load_mining_registry(registry_path)
    zoo_ids = set(zoo.catalog.list_factor_ids())
    added: list[str] = []
    refreshed: list[str] = []
    sim_mat = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors) if zoo_ids else None
    for fid in sorted(zoo_ids):
        meta = zoo.catalog.get(fid)
        if meta is None:
            continue
        prev = registry.get(fid, {})
        metrics = (meta.extra or {}).get("metrics")
        if fid not in registry:
            added.append(fid)
        elif metrics and prev.get("ingest_metrics") != metrics:
            refreshed.append(fid)
        sim_info = None
        if sim_mat is not None:
            values = zoo.read_factor(fid)
            report = sim_mat.cross_sectional_neighbor_report(
                zoo,
                values,
                exclude_factor_id=fid,
                top_k=policy.similar_top_k,
            )
            sim_info = {
                "col_idx": meta.col_idx,
                "n_factors": zoo.n_factors,
                "kind": report.get("kind"),
                "max_abs_corr": report.get("max_abs_corr"),
                "top_neighbors": report.get("top_neighbors"),
            }
        upsert_mining_registry(
            registry_path,
            factor_id=fid,
            name=meta.name,
            expr=meta.expr,
            expr_dir=expr_dir,
            repo_root=repo_root,
            policy=policy,
            metrics=metrics,
            similarity=sim_info,
            comment=str(prev.get("comment") or meta.name),
            ingest_status=str(prev.get("ingest_status") or "stored"),
            source=str(prev.get("source") or "zoo_sync"),
            merge=True,
        )
    registry_after = load_mining_registry(registry_path)
    orphan = sorted(set(registry_after.keys()) - zoo_ids)
    return {
        "added": added,
        "refreshed": refreshed,
        "orphan_in_registry": orphan,
        "n_registry": len(registry_after),
        "n_zoo": len(zoo_ids),
    }
