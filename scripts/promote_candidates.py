#!/usr/bin/env python3
"""Replay candidate-pool factors through the (fixed) two-stage promotion pipeline.

背景：submit.py 历史上把 FactorReviewer 的 `revise` 判定当作硬门槛阻断 stage_two，
同时 stage_two 的相似度检查混入候选池内部冗余（max_abs_corr 取 zoo+candidate 合并
最大值），导致统计达标的候选堆积候选池、正式库长期为空。本脚本把这些已入库的
候选重新走一遍修复后的 submit 链路（revise 不再阻断、stage_two 只看正式库），
统计达标者晋升进正式库。

用法：
  .venv\\Scripts\\python.exe scripts\\promote_candidates.py
  .venv\\Scripts\\python.exe scripts\\promote_candidates.py --mode technical
  .venv\\Scripts\\python.exe scripts\\promote_candidates.py --dry-run

说明：
- 批量重放**不调用 LLM reviewer**（submit 的 review_hook 传 None），
  stage_two 统计门槛 + engine_gate 完整回测才是正式库准入的最终裁决，省成本且无副作用。
- 幂等：仅处理 promotion_status 不是 promoted 的候选；重复运行不会重复晋升已入库因子。
- 候选的 ingest_config（panel/train/val/label）决定会话构建口径，与挖掘时一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.factor.mining.config import MiningConfig  # noqa: E402
from alphaagent.factor.mining.context import StockEvalContext  # noqa: E402
from alphaagent.factor.mining.registry_io import load_mining_registry  # noqa: E402
from alphaagent.factor.mining.research_spec import effective_research_spec  # noqa: E402
from alphaagent.factor.mining.schemas import SessionCreateRequest  # noqa: E402
from alphaagent.factor.mining.service import StockEvalService  # noqa: E402
from alphaagent.factor.mining.submit import FactorSubmitService  # noqa: E402
from alphaagent.data.adapters.cnequity import CNE_SOURCE  # noqa: E402
from alphaagent.factor.types import (  # noqa: E402
    DEFAULT_LABEL_COL,
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
)
from core import factor_categories  # noqa: E402

PROMOTED = {"promoted"}
# 正式库已存在（跳过）或本轮明确不该重放的状态
SKIP_STATES: set[str] = set()


def _mode_config(mode: str, include_fundamentals: bool | None = None) -> MiningConfig:
    spec = effective_research_spec(mode)
    label_col = str(spec.get("recommended_label_col") or DEFAULT_LABEL_COL)
    funda = _resolve_funda(mode, include_fundamentals)
    ctx = StockEvalContext(
        panel_path=CNE_SOURCE,
        train_start=DEFAULT_TRAIN_START,
        train_end=DEFAULT_TRAIN_END,
        val_start=DEFAULT_VAL_START,
        val_end=DEFAULT_VAL_END,
        label_col=label_col,
        include_fundamentals=funda,
    )
    return MiningConfig(eval=ctx, research_spec=spec, max_tokens=4096)


def _resolve_funda(mode: str, include_fundamentals: bool | None) -> bool:
    """决定 panel 是否带基本面列。

    默认按数据面语义（fundamental* 模式 True，其余 False）。**但 technical 模式
    默认 False 会命中不了任何缓存** —— 2026-12-05 实测：`funda=False` 的缓存只有
    3 个，最早从 2024-12-13 起；而候选 ingest_config 普遍要求 2020-01-01 起，
    于是必然触发 `B-01 全量重建`（峰值 ≥14.2GB，整机卡死）。
    现有 `panel_v11_d0ce05c81aad...all`（2019-10-01~2026-11-30）是 funda=True。
    因此提供 `--include-fundamentals` 强制走 funda=True 以命中该缓存；
    多出来的 funda_* 列对 technical 表达式无害（不引用即不参与计算）。
    """
    if include_fundamentals is not None:
        return bool(include_fundamentals)
    return mode.startswith("fundamental")  # 数据面语义（含 fundamental_daily/weekly）


def _candidate_dates(entry: dict) -> dict[str, str]:
    """从候选 ingest_config 推断 train/val 切分（缺省回落挖掘默认）。"""
    ic = entry.get("ingest_config") or {}
    train_start = str(ic.get("train_start") or DEFAULT_TRAIN_START)
    val_start = str(ic.get("val_start") or DEFAULT_VAL_START)
    train_end = str(ic.get("train_end") or DEFAULT_TRAIN_END)
    val_end = str(ic.get("val_end") or DEFAULT_VAL_END)
    label = str(ic.get("label_col") or DEFAULT_LABEL_COL)
    return {"train_start": train_start, "train_end": train_end,
            "val_start": val_start, "val_end": val_end, "label_col": label}


def _entry_rebalance_freq(entry: dict) -> str | None:
    """取因子自己记录的 `rebalance_freq`，非法/缺失返回 ``None``（沿用 spec 回落）。

    docs §33.3 缺陷 AG：本脚本重放时必须把因子自身频率传给 `submit`，否则
    `submit.py:586` 回落到 spec 的 `freq`（= weekly），monthly/daily 因子会被按
    周频回测。实测 `m_comb_skew_std_kurt120_volg` monthly→weekly 差 15.18pp 超额。
    """
    raw = str(entry.get("rebalance_freq") or "").strip().lower()
    return raw if raw in ("daily", "weekly", "monthly") else None


def _promote_one(
    service: StockEvalService,
    cfg: MiningConfig,
    mode: str,
    factor_id: str,
    entry: dict,
    *,
    dry_run: bool,
    include_fundamentals: bool | None = None,
) -> dict:
    # 模式一致性硬保护（2026-12-05）：重放**必须**用因子自己记录的 research_mode。
    # --mode 只用于挑候选池，不能拿来改写因子的运行口径。
    #
    # 实测事故：a10_turnf5_ds_w50_5d 原本 research_mode=technical_weekly /
    # rebalance_freq=weekly，被 `--mode technical` 重放后写成 research_mode=technical /
    # rebalance_freq=daily，连带 n_days 240→203、ic 0.0303→0.0286、max_abs_corr
    # 0.2668→0.4509、facets 丢掉「基本面」、gate_scope 被填成 ic_icir_only。
    # 只跑一条就把口径全改了 —— 152 条全量重放会把整个候选池的口径洗成 CLI 参数。
    # 已从备份整份回滚。此处显式拒绝，宁可不跑也不能改口径。
    orig_mode = str(entry.get("research_mode") or "").strip()
    if orig_mode and orig_mode != str(mode):
        return {
            "factor_id": factor_id,
            "action": "skipped_mode_mismatch",
            "ok": True,
            "stored": False,
            "candidate_stored": False,
            "promotion_status": entry.get("promotion_status"),
            "skipped_reason": (
                f"research_mode_mismatch: 因子记录为 {orig_mode}，"
                f"重放模式为 {mode}；改口径会污染 n_days/ic/max_abs_corr/facets，拒绝执行"
            ),
            "expr_head": str(entry.get("expr") or "")[:120],
        }

    dates = _candidate_dates(entry)
    ctx = StockEvalContext(
        panel_path=CNE_SOURCE,
        train_start=dates["train_start"],
        train_end=dates["train_end"],
        val_start=dates["val_start"],
        val_end=dates["val_end"],
        label_col=dates["label_col"],
        include_fundamentals=_resolve_funda(mode, include_fundamentals),
    )
    cfg.eval = ctx
    root = ROOT
    submit_service = FactorSubmitService(
        service,
        factorlib_path=factor_categories.production_dir(mode),
        registry_path=factor_categories.production_registry_path(mode),
        expr_dir=factor_categories.production_expr_dir(mode),
        repo_root=root,
        research_mode=mode,
        delivery_policy=(cfg.research_spec or {}).get("delivery_policy"),
    )

    if dry_run:
        return {
            "factor_id": factor_id,
            "action": "dry_run",
            "expr_head": str(entry.get("expr") or "")[:120],
            "note": "dry-run：不执行晋升",
        }

    session_resp = service.create_session(
        SessionCreateRequest(
            panel_path=str(ctx.panel_path),
            train_start=ctx.train_start,
            train_end=ctx.train_end,
            val_start=ctx.val_start,
            val_end=ctx.val_end,
            label_col=ctx.label_col,
            include_fundamentals=ctx.include_fundamentals,
        )
    )
    # 调仓频率必须跟随因子自身的 `rebalance_freq`（2026-12-05，docs §33.3 缺陷 AG）。
    #
    # 实测事故：`m_comb_skew_std_kurt120_volg` 记录为 `research_mode=technical_monthly` /
    # `rebalance_freq=monthly`，但本函数此前不传 `rebalance_freq`，于是
    # `submit.py:586` 的 `chosen_freq = str(rebalance_freq or engine_cfg.get("freq"))`
    # 回落到 spec 的 `"weekly"` —— 该因子被按周频回测。
    #
    # 只切 freq、其他参数全同的实测（`artifacts/_tmp/_r33_freq_probe.json`）：
    #   monthly: excess_annual 0.5276 / max_dd −0.2298 / excess_sharpe 1.3024
    #   weekly : excess_annual 0.3758 / max_dd −0.2667 / excess_sharpe 1.0167
    # ⇒ 15.18pp 超额、0.286 夏普被调仓频率吞掉。
    #
    # 影响面：候选池 152 个里 **92 个（60.5%）** 的 `rebalance_freq` 不是 weekly
    # （monthly 89 / daily 3）；38 个 `pending_recheck` 里 37 个是 monthly。
    # `promotion_status` 的判定因此系统性偏严，是"效果太差"的度量层成因之一。
    #
    # `allowed_freqs` 校验在 submit 侧（`submit.py:587`），活跃 spec 为三档全开，
    # 传 monthly/daily 均能通过；缺失时不传，保持旧回落行为。
    try:
        result = submit_service.submit(
            session_resp.session_id,
            multi_line_expr=str(entry.get("expr") or ""),
            factor_name=str(entry.get("name") or factor_id),
            comment=str(entry.get("comment") or ""),
            evaluation_evidence=entry.get("evaluation_evidence"),
            interaction=entry.get("interaction"),
            rebalance_freq=_entry_rebalance_freq(entry),
        )
    finally:
        service.release_session(session_resp.session_id)

    return {
        "factor_id": factor_id,
        "action": "submit",
        "ok": bool(result.get("ok")),
        "stored": bool(result.get("stored")),
        "candidate_stored": bool(result.get("candidate_stored")),
        "promotion_status": result.get("promotion_status"),
        "stage_one": result.get("delivery_check", {}).get("stage_one"),
        "stage_two": result.get("delivery_check", {}).get("stage_two"),
        "skipped_reason": result.get("skipped_reason"),
        "error_type": result.get("error_type"),
        "error": result.get("error"),
        "max_abs_corr": (result.get("similarity") or {}).get("max_abs_corr"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay candidate factors through promotion")
    ap.add_argument("--mode", choices=list(factor_categories.all_categories()), default=None)
    ap.add_argument("--dry-run", action="store_true", help="只列出待晋升候选，不执行")
    ap.add_argument("--all", action="store_true", help="也重放已 stage_two_failed/engine_gate_failed 的候选")
    ap.add_argument(
        "--include-fundamentals", action="store_true", default=None,
        help=(
            "强制 panel 带基本面列（走 funda=True）。technical 模式默认 funda=False，"
            "但现有 funda=False 缓存最早只到 2024-12-13，候选要 2020-01-01 起时"
            "必然触发 B-01 全量重建（峰值 ≥14GB）。加此开关可命中 "
            "panel_v11_d0ce05c81aeb1493_all（2019-10-01~2026-11-30）。"
        ),
    )
    args = ap.parse_args()

    # 2026-09-03 统一大库：两模式指向同一 candidate_main registry，
    # 按 (registry路径) 去重，避免同一候选池被两个模式重复重放。
    modes = [args.mode] if args.mode else ["technical", "fundamental"]
    seen_registries: set[str] = set()
    for mode in modes:
        cand_path = factor_categories.candidate_registry_path(mode)
        if str(cand_path) in seen_registries:
            print(f"[{mode}] 与前一模式共享统一候选池，跳过（{cand_path}）")
            continue
        seen_registries.add(str(cand_path))
        registry = load_mining_registry(cand_path)
        if not registry:
            print(f"[{mode}] 候选池为空（{cand_path}）")
            continue

        pending = {
            fid: entry for fid, entry in registry.items()
            if isinstance(entry, dict)
            and str(entry.get("promotion_status") or "pending") not in PROMOTED
            and (args.all or str(entry.get("promotion_status") or "pending") != "stage_two_failed")
        }
        if not pending:
            print(f"[{mode}] 无待晋升候选")
            continue

        cfg = _mode_config(mode, args.include_fundamentals)
        service = StockEvalService(max_parallel_eval=1)
        print(f"[{mode}] 待晋升候选 {len(pending)} 个（include_fundamentals={cfg.eval.include_fundamentals}）")
        for fid in sorted(pending):
            entry = pending[fid]
            prev = str(entry.get("promotion_status") or "pending")
            print(f"  - {fid} (prev={prev})")
            result = _promote_one(
                service, cfg, mode, fid, entry,
                dry_run=args.dry_run, include_fundamentals=args.include_fundamentals,
            )
            if args.dry_run:
                if result.get("action") == "skipped_mode_mismatch":
                    print(f"      ⚠ 跳过（口径不一致）：{result['skipped_reason']}")
                else:
                    print(f"      → dry-run：{result['expr_head'][:80]}")
                continue
            status = result.get("promotion_status")
            stored = result.get("stored")
            st2 = result.get("stage_two") or {}
            print(
                f"      → stored={stored} status={status} "
                f"stage_two_passed={st2.get('passed')} "
                f"reasons={st2.get('fail_reasons')} "
                f"skip={result.get('skipped_reason')}"
            )
            if result.get("error_type"):
                print(f"      ! error={result.get('error_type')}: {result.get('error')}")
        service = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
