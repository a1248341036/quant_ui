#!/usr/bin/env python3
"""重算正式库成员的 `similarity` 并写回（2026-12-05，docs §32.3）。

## 为什么需要

`similarity.max_abs_corr` 是 stage_two 的第 9 条门槛（>= `max_abs_corr` 拒）。
它在两个时点被计算，而**两次的邻居集合不同**：

| 时点 | 邻居集合 | `m_comb_...` 的 max_abs_corr |
|---|---|---|
| stage_one 裁决（候选池） | 液压池 152 个 | 0.39610（历史快照，zoo 已无法复现） |
| ingest 落库（正式库） | production_main zoo 的 3 个成员 | **0.40996** |

3 个成员里有 2 个（`funda_ocfps_x_price_blend3p_cd5_ema3`、`s4_turn8_short_w`）
已于 2026-12-05 从正式库撤销，但撤销只改 registry、不清 zoo，于是它们仍作为
邻居参与相关计算 —— 「幽灵邻居」。清理 zoo 后必须重算，否则记录里的
`max_abs_corr` 仍指向不存在的因子。

## 口径

用与 ingest 完全相同的入口 `SimilarityMatrix.cross_sectional_neighbor_report`
（`basis=sample_row_ids`、抽样行 `index/sample_row_ids.parquet`、`seed=42`），
排除因子自身。库内无其他成员时该函数返回
`{"max_abs_corr": 0.0, "top_neighbors": []}` —— 这是「无可比对象」的定义值，
不是「算失败」。

## 用法

    .venv\\Scripts\\python.exe scripts\\recompute_delivered_similarity.py --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import factor_categories  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="重算正式库成员的 similarity")
    ap.add_argument("--mode", default=None, help="不传则遍历 technical/fundamental")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    import numpy as np  # noqa: PLC0415

    from alphaagent.factor.zoo.similarity import SimilarityMatrix  # noqa: PLC0415
    from alphaagent.factor.zoo.zoo import FactorZoo  # noqa: PLC0415

    modes = [args.mode] if args.mode else ["technical", "fundamental"]
    seen: set[str] = set()

    for mode in modes:
        prod_dir = Path(factor_categories.production_dir(mode))
        reg_path = Path(factor_categories.production_registry_path(mode))
        if str(prod_dir) in seen or not prod_dir.exists() or not reg_path.exists():
            continue
        seen.add(str(prod_dir))

        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        if not reg:
            print(f"{prod_dir}: registry 为空，跳过")
            continue

        zoo = FactorZoo.open(prod_dir, verify_hash=False)
        sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
        summaries, all_order = zoo.read_sample_summaries()
        pos = {fid: i for i, fid in enumerate(all_order)}

        print("=" * 88)
        print(f"zoo: {prod_dir}")
        print(f"成员: {list(reg)}")

        changed = 0
        for fid, entry in reg.items():
            if fid not in pos:
                print(f"  ⚠ {fid}: 不在 zoo 抽样摘要里，无法重算，跳过")
                continue
            cand_sample = np.asarray(summaries[pos[fid]], dtype=np.float32)
            report = sim.cross_sectional_neighbor_report(
                zoo, candidate_values=None, exclude_factor_id=fid,
                candidate_sample=cand_sample,
            )
            old = (entry.get("similarity") or {}).get("max_abs_corr")
            new = report.get("max_abs_corr")
            print(f"\n  {fid}")
            print(f"    旧 max_abs_corr = {old}")
            print(f"    新 max_abs_corr = {new}")
            print(f"    新 top_neighbors = {report.get('top_neighbors')}")
            if old == new:
                print("    无变化。")
                continue
            if args.apply:
                entry["similarity"] = report
                entry["similarity_recomputed_at"] = datetime.now(timezone.utc).isoformat()
                changed += 1
                print("    已更新（待落盘）")
            else:
                print("    [dry-run] 加 --apply 写入")

        if args.apply and changed:
            bak = reg_path.with_name(reg_path.name + ".bak-simrecalc-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
            bak.write_bytes(reg_path.read_bytes())
            reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n  已写入 {changed} 条 -> {reg_path}")
            print(f"  备份 -> {bak.name}")
        elif not args.apply:
            print("\n  [dry-run] 未动文件。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
