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

退出码：0 = 全部跑完无报错；1 = 部分因子报错；2 = 一个都没跑成（或无任何结果）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.factor.mining.config import MiningConfig  # noqa: E402
from alphaagent.factor.mining.context import StockEvalContext  # noqa: E402
from alphaagent.factor.mining.registry_io import load_mining_registry  # noqa: E402
from alphaagent.factor.mining.research_spec import effective_research_spec  # noqa: E402
from alphaagent.factor.mining.schemas import SessionCreateRequest  # noqa: E402
from alphaagent.factor.mining.service import StockEvalService  # noqa: E402
from alphaagent.factor.mining.submit import FactorSubmitService  # noqa: E402
from alphaagent.data.adapters.cnequity import (  # noqa: E402
    CNE_SOURCE,
    _CACHE_MAX_STALE_DAYS,
    _CACHE_ROOT,
    _board_filter_flag,
    _cache_actual_range,
)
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

    2026-12-05 实测：`funda=False` 的缓存只有 3 个，最早从 2024-12-13 起；而候选
    ingest_config 普遍要求 2020-01-01 起，于是**必然**触发 `B-01 全量重建`
    （峰值 ≥14.2GB，整机卡死）。现役大缓存 `panel_v11_d0ce05c81aeb1493_all`
    （2019-10-01~2026-11-30）是 funda=True。

    2026-12-05（docs §70.18）改为**默认 True**，两个理由：
    ① 只有 funda=True 能命中现役大缓存，funda=False 等于必然重建；
    ② `_resolve_funda` 原先按模式猜面板成分（fundamental* → True，technical* → False），
       但**表达式可以跨数据面**——实测 `sml_fsirev_atc3`（research_mode=technical_monthly）
       的表达式里就有 `$fsi_revenue`/`$float_cap`/`$amount`，`conclvl_unstarted_diverge`
       用 `$holder_count`。按模式猜 ⇒ 要么缓存未命中，要么缺列。
       panel 是**超集**：表达式不引用的列不参与计算，多带无副作用。

    `--no-include-fundamentals` 强制 False（仅在确认要付重建代价时用）。
    """
    if include_fundamentals is not None:
        return bool(include_fundamentals)
    return True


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


_FUNDA_FALSE_RANGES: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None


def _funda_false_cache_ranges(
    cache_dir: Path | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """盘上 ``include_fundamentals=False`` 面板缓存的**实际**覆盖区间（按进程记忆）。

    为什么不能用 meta 的 ``start``/``end``（缺陷 KQ，docs §70.188）：

    - meta 里写的是**构建时请求的区间**，不是数据事实——缺陷 KP（§70.186）已经证明
      ``start``/``end`` 会把真实数据边高估 1~10 个自然日；
    - 更关键的是**形状错**：旧实现把这些缓存的 ``start`` 取一个最小值当作「地板」，
      于是把「起点最早的那份」和「右端最远的那份」拼成了一个**盘上并不存在的缓存**。
      loader 的命中判据是**单份缓存同时包含请求区间**（``_panel_coverage`` 后
      `start >= idx_min` 且 `end <= idx_max + 容忍`），一维地板与二维包含不是一回事。

    因此这里读**实际**区间，区间来自 `cnequity._cache_actual_range`（按 (路径, mtime)
    记忆，只读 datetime 列）——不另写第三份「读 datetime 取 min/max」的实现。

    一致性过滤与 loader 对齐：只看 ``include_fundamentals=False`` 且
    ``board_filter`` 与当前开关状态相同的缓存（板块开关不同的缓存 loader 直接跳过，
    把它算进闸门会让闸门比 loader 乐观）。``signature`` / ``keep_columns`` 仍由 loader
    判，本闸不猜。
    """
    global _FUNDA_FALSE_RANGES
    if cache_dir is None and _FUNDA_FALSE_RANGES is not None:
        return _FUNDA_FALSE_RANGES

    root = Path(cache_dir) if cache_dir is not None else Path(_CACHE_ROOT)
    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if not root.is_dir():
        if cache_dir is None:
            _FUNDA_FALSE_RANGES = ranges
        return ranges
    want_board = _board_filter_flag()
    for meta in sorted(root.glob("*_all.meta.json")):
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("include_fundamentals"):
            continue
        if str(m.get("board_filter") or "") != want_board:
            continue
        parquet = meta.with_name(meta.name.replace("_all.meta.json", "_all.parquet"))
        cov = _cache_actual_range(parquet)
        if cov is None:
            continue  # 读不出实际区间 ⇒ loader 也不可能命中，按不覆盖处理
        ranges.append((pd.Timestamp(cov[0]), pd.Timestamp(cov[1])))
    if cache_dir is None:
        _FUNDA_FALSE_RANGES = ranges
    return ranges


def _funda_cache_would_hit(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: Path | None = None,
) -> tuple[bool, str]:
    """``include_fundamentals=False`` 的一次请求会不会命中盘上缓存。

    判据与 loader **逐条对齐**（`cnequity._get_cached_panel`，缺陷 KQ / §70.188）：

    1. 必须存在**同一份**缓存同时覆盖请求的两端——不是「起点有地板、右端另说」；
    2. 起点容差：请求起点早于缓存首日但**同属一个自然月**时算命中
       （缓存首日是交易日，请求起点常写成月初自然日）；
    3. 右端容差：缓存比请求旧 ``_CACHE_MAX_STALE_DAYS``（默认 3）天以内算命中，
       超过即视为需要重建。

    返回 ``(hit, reason)``；``hit=False`` 时 ``reason`` 是给人看的一句话（含盘上现有区间）。
    盘上一份 funda=False 缓存都没有 ⇒ **必拦**（失败关闭：没有缓存时任何 funda=False
    重放都会付一次全量重建，正是本闸要防的场景）。
    """
    ranges = _funda_false_cache_ranges(cache_dir)
    if not ranges:
        return False, "盘上没有任何 include_fundamentals=False 面板缓存（需重建 ≥14GB）"

    req_start = pd.Timestamp(start)
    req_end = pd.Timestamp(end)
    for cov_min, cov_max in ranges:
        if req_start < cov_min and req_start.to_period("M") != cov_min.to_period("M"):
            continue
        if req_end > cov_max:
            if (req_end - cov_max).days > _CACHE_MAX_STALE_DAYS:
                continue
        return True, ""

    shown = "、".join(
        f"[{cmin.date()}~{cmax.date()}]" for cmin, cmax in sorted(ranges)[:5]
    )
    more = "" if len(ranges) <= 5 else f" 等 {len(ranges)} 份"
    return False, (
        f"没有任何一份 funda=False 缓存同时覆盖请求区间 "
        f"[{req_start.date()}~{req_end.date()}]（现有{more}：{shown}；"
        f"右端容忍 {_CACHE_MAX_STALE_DAYS} 天）"
    )


def _promote_one(
    service: StockEvalService,
    cfg: MiningConfig,
    mode: str,
    factor_id: str,
    entry: dict,
    *,
    dry_run: bool,
    include_fundamentals: bool | None = None,
    allow_rebuild: bool = False,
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

    # 全量重建阀门（2026-12-05，docs §70.18；2026-12-09 按缺陷 KQ / §70.188 重写）。
    # technical* 模式解析成 funda=False，而盘上 funda=False 缓存最早 2024-12-13；
    # 候选 ingest_start 普遍 2020-01-01 ⇒ 不加此闸就会静默触发 14GB 重建。
    #
    # 判据必须是「会话真正要加载的那一段区间」（`coverage_range()` = train ∪ val ∪ test），
    # 不是只有 `train_start`：右端由 `resolved_test_end()` 动态推到最后交易日，是**每天都
    # 在移动的那一端**；旧实现只看起点，于是「起点够早、右端不够远」的请求会被放行，
    # 随后照样付一次全量重建（缺陷 KQ）。
    if not ctx.include_fundamentals and not allow_rebuild and not dry_run:
        req_start, req_end = ctx.coverage_range()
        would_hit, why = _funda_cache_would_hit(req_start, req_end)
        if not would_hit:
            return {
                "factor_id": factor_id,
                "action": "skipped_panel_rebuild",
                "ok": False,
                "stored": False,
                "candidate_stored": False,
                "promotion_status": entry.get("promotion_status"),
                "skipped_reason": (
                    f"panel 缓存会未命中：include_fundamentals=False 且 {why}"
                    "；加 --include-fundamentals 命中 2019-10-01 起的 funda=True 大缓存，"
                    "或确认要付重建代价时加 --allow-rebuild"
                ),
                "expr_head": str(entry.get("expr") or "")[:120],
            }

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


def _load_factor_filter(raw: str | None) -> set[str] | None:
    """把 ``--factors`` 解析成因子名集合（支持逗号分隔或文件路径）。

    2026-12-05 新增（docs §70.18）：本脚本此前只能"全量重放 152 条"或"不跑"，
    单条验证一条口径改动平均 30 分钟且会顺带改写他人不相干记录。定向重放是
    验证口径变更的最低成本路径（22 条 ≈ 4 分钟）。
    文件格式：每行一个因子名，``#`` 开头为注释，空行忽略。
    """
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    p = Path(text)
    if p.exists() and p.is_file():
        names = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.split("#", 1)[0].strip()
            if s:
                names.add(s)
        return names or None
    return {s.strip() for s in text.split(",") if s.strip()} or None


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay candidate factors through promotion")
    ap.add_argument("--mode", choices=list(factor_categories.all_categories()), default=None)
    ap.add_argument("--dry-run", action="store_true", help="只列出待晋升候选，不执行")
    ap.add_argument("--all", action="store_true", help="也重放已 stage_two_failed/engine_gate_failed 的候选")
    ap.add_argument(
        "--factors", default=None,
        help=(
            "只重放指定因子（逗号分隔的 factor_id，或每行一个 id 的文件路径）。"
            "用于定向验证口径改动，避免全量重放改写无关记录。"
        ),
    )
    ap.add_argument("--limit", type=int, default=None, help="最多重放 N 条（按 factor_id 排序后取前 N）")
    ap.add_argument(
        "--allow-rebuild", action="store_true",
        help=(
            "允许触发 CNE panel 全量重建（峰值 ≥14GB）。缺省情况下若 funda=False 缓存"
            "覆盖不到该候选的 train_start 就直接跳过并提示（见 docs §70.18）"
        ),
    )
    ap.add_argument(
        "--out", default=None,
        help="把逐条结果写成 JSON（定向重放若不落盘，事后无法复核）",
    )
    ap.add_argument(
        "--include-fundamentals", action="store_true", default=None,
        help=(
            "（兼容旧命令行，现在已是缺省行为）强制 panel 带基本面列。"
            "panel 是超集，表达式不引用的列不参与计算。"
        ),
    )
    ap.add_argument(
        "--no-include-fundamentals", dest="exclude_fundamentals", action="store_true",
        help=(
            "强制 funda=False。注意盘上 funda=False 缓存最早只到 2024-12-13，"
            "候选要 2020-01-01 起时会触发 B-01 全量重建（配合 --allow-rebuild）"
        ),
    )
    args = ap.parse_args()

    if args.include_fundamentals and args.exclude_fundamentals:
        print("--include-fundamentals 与 --no-include-fundamentals 互斥")
        return 2
    funda_opt: bool | None = None
    if args.exclude_fundamentals:
        funda_opt = False
    elif args.include_fundamentals:
        funda_opt = True  # 与缺省一致，保留开关只为兼容旧命令行

    want = _load_factor_filter(args.factors)
    if want is not None:
        print(f"定向重放：--factors 指定 {len(want)} 个因子")
    if args.limit is not None and args.limit <= 0:
        print("--limit 必须为正整数")
        return 2
    results: list[dict] = []

    # 定向重放时按**因子自己的 research_mode** 分组（2026-12-05，docs §70.18）。
    #
    # 为什么必须这样：`_promote_one` 里有一道硬保护——`--mode` 与因子记录的
    # `research_mode` 不一致就拒绝重放（改了会污染 n_days/ic/max_abs_corr/facets）。
    # 而候选池里 152 条分布在 7 个模式（technical_monthly 80 / technical 25 /
    # fundamental_weekly 17 / technical_weekly 12 / fundamental 10 / report 6 /
    # 无记录 2）。因此「--factors 一批混合模式的因子」如果只给一个 --mode，
    # 60% 以上会被跳过——**看起来跑了，实际一条没动**。这里先按各自的模式分组，
    # 每组用本组模式的 spec 重放，既不改口径，也不静默跳过。
    want_by_mode: dict[str, set[str]] = {}
    modes = [args.mode] if args.mode else ["technical", "fundamental"]
    if args.mode is None and want is not None:
        _cats = list(factor_categories.all_categories())
        seen_files: set[str] = set()
        for m in _cats:
            rp = factor_categories.candidate_registry_path(m)
            if str(rp) in seen_files:
                continue
            seen_files.add(str(rp))
            _reg = load_mining_registry(rp) or {}
            for fid, entry in _reg.items():
                if fid not in want:
                    continue
                rm = str((entry or {}).get("research_mode") or "").strip()
                if rm not in _cats:
                    print(f"⚠ {fid} 的 research_mode={rm or '缺失'} 不在合法模式内，跳过（需人工确认口径）")
                    continue
                want_by_mode.setdefault(rm, set()).add(fid)
        modes = sorted(want_by_mode) or modes
        for m in modes:
            print(f"[{m}] 本组 {len(want_by_mode.get(m, ()))} 个：{sorted(want_by_mode.get(m, ()))[:6]}…"
                  if len(want_by_mode.get(m, ())) > 6 else
                  f"[{m}] 本组 {len(want_by_mode.get(m, ()))} 个：{sorted(want_by_mode.get(m, ()))}")

    # 2026-09-03 统一大库：两模式指向同一 candidate_main registry，
    # 按 (registry路径) 去重，避免同一候选池被两个模式重复重放。
    # 例外（2026-12-05）：按因子自身 research_mode 分组时，**每个分组都必须跑**
    # ——同一个 registry 文件里混着 7 个模式的因子，去重会把后续分组整组跳过
    # （实测：--factors 3 个跨模式因子只跑了第 1 个，另 2 个被"共享候选池"吞掉）。
    dedupe_registries = not want_by_mode
    seen_registries: set[str] = set()
    executed = 0  # `--limit` 的跨模式全局计数（见下方 ordered 截断处）
    for mode in modes:
        cand_path = factor_categories.candidate_registry_path(mode)
        if dedupe_registries and str(cand_path) in seen_registries:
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
        if want is not None:
            allowed = want_by_mode.get(mode, want) if want_by_mode else want
            missing = sorted(allowed - set(registry))
            if missing:
                print(f"[{mode}] ⚠ 本组里 {len(missing)} 个不在候选池（拼写错？）：{missing[:8]}")
            pending = {fid: e for fid, e in pending.items() if fid in allowed}
            dropped = sorted(set(allowed) - set(pending) - set(missing))
            if dropped:
                print(f"[{mode}] 本组 {len(dropped)} 个不在本轮范围（已 promoted 或被 --all 过滤）：{dropped[:8]}")
        if not pending:
            print(f"[{mode}] 无待晋升候选")
            continue
        ordered = sorted(pending)
        if args.limit is not None:
            # `--limit` 是**跨模式全局**上限（OCR 复审 low，2026-12-05）：它是按
            # research_mode 分组重放的多轮循环，写在循环内会变成「每组各取 N 条」，
            # 与 `--limit 3` 的字面意思差一个模式数。
            remaining = int(args.limit) - executed
            if remaining <= 0:
                print(f"[{mode}] 已达 --limit {args.limit}，跳过本组")
                continue
            ordered = ordered[:remaining]

        cfg = _mode_config(mode, funda_opt)
        service = StockEvalService(max_parallel_eval=1)
        print(
            f"[{mode}] 待晋升候选 {len(pending)} 个，本轮执行 {len(ordered)} 个"
            f"（include_fundamentals={cfg.eval.include_fundamentals}）"
        )
        for fid in ordered:
            entry = pending[fid]
            prev = str(entry.get("promotion_status") or "pending")
            print(f"  - {fid} (prev={prev})")
            executed += 1
            result = _promote_one(
                service, cfg, mode, fid, entry,
                dry_run=args.dry_run, include_fundamentals=funda_opt,
                allow_rebuild=args.allow_rebuild,
            )
            results.append({"mode": mode, **result})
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

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"results": results}, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8", newline="\n",
        )
        print(f"结果已写入 {out_p}（{len(results)} 条）")
    return _exit_code(results)


# ---------- 退出码契约（缺陷 OV 之二：入口脚本无条件 return 0） ----------
#
# 修前本脚本无论如何都返回 0——桌面快捷方式/cron 只能 grep stdout 才看得出这一轮有没有
# 因子报错。约定：0 = 全部跑完无报错；1 = 部分因子报错；2 = 一个都没跑成（或一条结果都没有）。
EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_ALL_FAILED = 2


def _exit_code(results: list[dict]) -> int:
    """`results` 里带 `error_type` 的算失败；dry-run/skip 不算失败。"""
    if not results:
        return EXIT_ALL_FAILED
    n_err = sum(1 for r in results if r.get("error_type"))
    if n_err == 0:
        return EXIT_OK
    return EXIT_ALL_FAILED if n_err == len(results) else EXIT_PARTIAL


if __name__ == "__main__":
    raise SystemExit(main())
