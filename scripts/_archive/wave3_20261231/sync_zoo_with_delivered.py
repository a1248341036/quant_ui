#!/usr/bin/env python3
"""让正式库 zoo 的成员与 `mining_delivered_registry.json` 严格一致
（2026-12-05，docs §32.3 —— 缺陷 AB「撤销不回灌 zoo」）。

## 问题

`mining_delivered_registry.json` 是**权威成员表**，`production_main/zoo` 是它的
**索引 + 采样向量 + 相似度矩阵**。两者由不同代码路径维护，撤销时只改 registry，
不动 zoo，于是 zoo 里留下「幽灵因子」：

- 它们的 `factor_samples.f32` 列仍有值、`factor_id_to_col` 仍登记；
- 新因子算 `max_abs_corr` 时仍与它们比 → 被一个**已经不存在的成员**挡住。

实测（§32.3）：`m_comb_skew_std_kurt120_volg` 的 `max_abs_corr`

    0.40996  ← 对 funda_ocfps_x_price_blend3p_cd5_ema3（2026-12-05 已撤销）
    0.35697  ← 对 s4_turn8_short_w（同日已撤销）

门槛 0.40，它因为一个幽灵邻居被拒 0.00996。清理后两者都不在，`max_abs_corr`
回落 0.0（无邻居时相似度的定义值）。

## 为什么这不是「为了让因子过门槛而删数据」

zoo 是索引、registry 是成员表。团体成员被撤了，索引不清 ⇒ 索引错了，不是数据错了。
删除完全可逆：因子仍在候选池 `mining_candidate_registry.json` 里，DSL 在
`expressions/`，值随时可重算重入。

## 用法

    # 预检
    .venv\\Scripts\\python.exe scripts\\sync_zoo_with_delivered.py --mode technical_monthly

    # 执行
    .venv\\Scripts\\python.exe scripts\\sync_zoo_with_delivered.py --mode technical_monthly --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import factor_categories  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="清理正式库 zoo 里不在 delivered registry 的幽灵因子")
    ap.add_argument("--mode", default=None, help="不传则遍历 technical/fundamental 两路")
    ap.add_argument("--apply", action="store_true", help="真的执行删除（缺省 dry-run）")
    args = ap.parse_args()

    from alphaagent.factor.zoo.zoo import FactorZoo  # noqa: PLC0415

    modes = [args.mode] if args.mode else ["technical", "fundamental"]
    seen: set[str] = set()
    total_deleted = 0

    for mode in modes:
        prod_dir = Path(factor_categories.production_dir(mode))
        reg_path = Path(factor_categories.production_registry_path(mode))
        if str(prod_dir) in seen or not prod_dir.exists():
            continue
        seen.add(str(prod_dir))

        delivered = {}
        if reg_path.exists():
            delivered = json.loads(reg_path.read_text(encoding="utf-8"))

        zoo = FactorZoo.open(prod_dir, verify_hash=False)
        in_zoo = list(zoo.catalog.list_factor_ids())
        ghost = [fid for fid in in_zoo if fid not in delivered]
        keep = [fid for fid in in_zoo if fid in delivered]

        print("=" * 88)
        print(f"zoo:            {prod_dir}")
        print(f"delivered 成员: {len(delivered)}  {list(delivered)}")
        print(f"zoo 内因子:     {len(in_zoo)}   {in_zoo}")
        print(f"  一致（保留）: {len(keep)}  {keep}")
        print(f"  幽灵（应删）: {len(ghost)}  {ghost}")
        # 反向：registry 有但 zoo 没有 —— 这是另一种不一致，本脚本不处理（需重建索引）
        missing_in_zoo = [fid for fid in delivered if fid not in in_zoo]
        if missing_in_zoo:
            print(f"  ⚠ registry 有但 zoo 没有: {missing_in_zoo}（需重建索引，本脚本不动）")

        if not ghost:
            print("  无需清理。")
            continue
        if not args.apply:
            print("  [dry-run] 加 --apply 执行删除。")
            continue

        n = zoo.delete_factors(ghost)
        total_deleted += n
        print(f"  已删除 {n} 个幽灵因子。")
        # 复查
        zoo2 = FactorZoo.open(prod_dir, verify_hash=False)
        after = list(zoo2.catalog.list_factor_ids())
        print(f"  清理后 zoo 因子: {after}")

    if args.apply:
        print(f"\n合计删除 {total_deleted} 个幽灵因子。")
        print("下一步：重跑 scripts/audit_delivered_library.py 复核相似度墙。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
