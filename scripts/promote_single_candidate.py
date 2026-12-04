#!/usr/bin/env python3
"""把**单个**候选因子走完整提交链推入正式库（2026-12-05，docs §32）。

背景（§30.6）：撤销 2 个不合格成员后正式库为空；按当前完整门槛
（9 条统计 + 净值裁决）筛全池 152 个，只有 1 个同时满足：

    m_comb_skew_std_kurt120_volg
      train_ic 0.0534 / icir 0.7253 / val_ic 0.0464 / retention 0.868
      rho 0.3239 / k20 +0.0359 / decay 0.0000 / max_abs_corr 0.3939(<0.4)
      IS engine_gate: excess_annual +0.2332 / excess_sharpe 0.7308 / DD -0.2484
      OOS: +26.40% / DD -0.245

它此前被误标 stage_two_failed（§29 已改 pending_recheck），engine_gate 从没在
正式提交链上跑过。这个脚本让它单独走一遍 `FactorSubmitService.submit`。

## 为什么不直接用 promote_candidates.py

那个脚本没有单因子开关，会重放**全部** 41 个非 promoted 条目（39 个
pending_recheck + 2 个 revoked_from_delivery）。批量重放有两个已知风险：

1. R26 事故：`--mode` 会按 CLI 参数改写因子的 research_mode/rebalance_freq，
   连带洗掉 n_days/ic/max_abs_corr/facets。现在有 `skipped_mode_mismatch`
   硬保护，但仍是"宁可不跑也不改口径"；
2. 每个条目都要跑一次 engine_gate 回测，41 个约 7~15 分钟，且任一条目
   半途出错会让排查变难。

所以这里只推 1 个，显式传它自己记录的 research_mode。

## 用法

    # 预检（不写任何文件，只打印将要做什么）
    .venv\\Scripts\\python.exe scripts\\promote_single_candidate.py ^
        --factor-id m_comb_skew_std_kurt120_volg --dry-run

    # 实跑（含 --include-fundamentals，必须：候选要 2020-01-01 起，
    # funda=False 缓存最早只到 2024-12-13，不加会触发 B-01 全量重建）
    .venv\\Scripts\\python.exe scripts\\promote_single_candidate.py ^
        --factor-id m_comb_skew_std_kurt120_volg --include-fundamentals
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from alphaagent.factor.mining.infra.registry_io import load_mining_registry  # noqa: E402
from core import factor_categories  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="把单个候选因子走完整提交链推入正式库")
    ap.add_argument("--factor-id", required=True, help="候选 registry 里的 factor_id")
    ap.add_argument("--dry-run", action="store_true", help="只预检，不写任何文件")
    ap.add_argument(
        "--include-fundamentals", action="store_true", default=None,
        help="强制 panel 带基本面列（funda=True）。候选要 2020-01-01 起时**必须**加，"
             "否则 funda=False 缓存最早只到 2024-12-13 → B-01 全量重建（峰值 ≥14GB）",
    )
    ap.add_argument("--mode", default=None,
                    help="候选池归属模式；缺省自动从因子的 research_mode 推断")
    args = ap.parse_args()

    fid = args.factor_id
    # 候选池是统一大库，先从任一模式目录找到该因子
    entry = None
    cand_path = None
    for mode in (["technical", "fundamental"] if not args.mode else [args.mode]):
        p = factor_categories.candidate_registry_path(mode)
        if not Path(p).exists():
            continue
        reg = load_mining_registry(p)
        if fid in reg:
            entry = reg[fid]
            cand_path = p
            break
    if entry is None:
        print(f"[ERR] 候选池里找不到 {fid}")
        return 2

    orig_mode = str(entry.get("research_mode") or "").strip()
    if not orig_mode:
        print(f"[ERR] {fid} 没有 research_mode 记录，无法确定运行口径，拒绝执行")
        return 2
    if orig_mode not in factor_categories.all_categories():
        print(f"[ERR] research_mode={orig_mode} 不是合法类别 {factor_categories.all_categories()}")
        return 2

    print(f"候选池: {cand_path}")
    print(f"因子:   {fid}")
    print(f"research_mode: {orig_mode}（用它自己记录的，不按 CLI 改写）")
    for k in ("promotion_status", "ingest_status", "eval_label", "gate_scope", "family"):
        print(f"  {k:<18} = {entry.get(k)}")
    m = entry.get("metrics") or {}
    sim = entry.get("similarity") or {}
    eg = m.get("engine_gate") or {}
    print("  关键指标:")
    for k in ("train_ic", "train_icir", "val_ic", "val_ic_retention",
              "val_long_excess", "winsorized_abs_ic_decay", "n_days", "coverage"):
        print(f"    {k:<28} = {m.get(k)}")
    print(f"    {'mls_fmb.mean_rho':<28} = {(m.get('mls_fmb') or {}).get('mean_rho')}")
    print(f"    {'qp.k20':<28} = {((m.get('quantile_portfolio') or {}).get('tradable_depth_excess') or {}).get('k20')}")
    print(f"    {'similarity.max_abs_corr':<28} = {sim.get('max_abs_corr')}")
    if eg:
        print("  已有 engine_gate（历史上算过）:")
        for k in ("excess_annual", "excess_sharpe", "max_drawdown", "daily_overlap"):
            print(f"    {k:<28} = {eg.get(k)}")
    else:
        print("  已有 engine_gate: 无（本次提交链会重算）")

    # 复用 promote_candidates 的口径保护与提交构造，避免两套逻辑漂移
    import promote_candidates as pc  # noqa: PLC0415

    cfg = pc._mode_config(orig_mode, args.include_fundamentals)
    service = pc.StockEvalService(max_parallel_eval=1)
    print(f"\npanel include_fundamentals = {cfg.eval.include_fundamentals}")
    print("（候选要 2020-01-01 起；funda=False 缓存最早 2024-12-13，本地必须为 True）")

    result = pc._promote_one(
        service, cfg, orig_mode, fid, entry,
        dry_run=args.dry_run, include_fundamentals=args.include_fundamentals,
    )

    print("\n" + "=" * 88)
    if args.dry_run:
        print(f"[dry-run] action={result.get('action')}  expr={str(result.get('expr_head'))[:80]}")
        return 0

    print(f"promotion_status = {result.get('promotion_status')}")
    print(f"stored           = {result.get('stored')}")
    st2 = result.get("stage_two") or {}
    print(f"stage_two.passed = {st2.get('passed')}  reasons={st2.get('fail_reasons')}")
    print(f"skipped_reason   = {result.get('skipped_reason')}")
    if result.get("error_type"):
        print(f"error            = {result.get('error_type')}: {result.get('error')}")

    # 复查：正式库是否真的收进去了
    dpath = factor_categories.production_registry_path(orig_mode)
    if Path(dpath).exists():
        deliv = json.loads(Path(dpath).read_text(encoding="utf-8"))
        print(f"\n正式库 {dpath}")
        print(f"  成员 {len(deliv)}: {list(deliv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
