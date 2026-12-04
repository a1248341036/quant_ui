#!/usr/bin/env python
"""动作①：把 `depth_curve_tradable` 摊平成 `tradable_depth_excess`（缺陷 Q，零重算）。

## 问题

`profile.py:172-177` 的深度门规则读的是：

    quantile_portfolio.tradable_depth_excess.k5   op=gte  value=0.0  on_missing=skip

而 `plugins.py:455-542` 输出的原始结构是 `quantile_portfolio.depth_curve_tradable`
——一个 `[{k: 5, net_excess_ann: ...}, ...]` 的列表。`rules.metric_at` 只会
按 `.` 逐级走 dict，**不支持 list 下标**，所以两者必须有一个扁平镜像：
`plugins.py:515-526` 就是在做这件事（`f8d3704` 加的）。

## 实测覆盖

| 项 | 覆盖 |
|---|---|
| `depth_curve_tradable`（list） | **136/152**，k5~k100 全有值 |
| `tradable_depth_excess`（扁平 dict） | **0/152** |

原因不是代码错，而是**时序**：136 个记录里有 117 个是 2026-10 之后写入的，
但 `f8d3704` 是本轮才加的，所有存量记录都在它之前落盘。深度门因此对
**全部 136 个**都走了 `on_missing="skip"` —— 静默判通过。

## 修法

纯数据变换，**不重算任何指标**：把已有的 `depth_curve_tradable` 摊平成
`{"k5": v, "k10": v, ...}` 写进 `metrics.quantile_portfolio.tradable_depth_excess`。
136 个候选立刻获得深度门判读能力，16 个缺曲线的仍走 skip（那是动作②）。

## 用法

    .venv\\Scripts\\python.exe scripts\\backfill_tradable_depth.py            # dry-run
    .venv\\Scripts\\python.exe scripts\\backfill_tradable_depth.py --apply    # 写盘（先自动备份）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"


def _as_dict(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:  # noqa: BLE001
            return {}
    return v if isinstance(v, dict) else {}


def flatten_curve(curve) -> dict[str, float]:
    """`[{k:5, net_excess_ann:-0.043}, ...]` → `{"k5": -0.043, ...}`。"""
    out: dict[str, float] = {}
    if not isinstance(curve, list):
        return out
    for row in curve:
        if not isinstance(row, dict):
            continue
        k = row.get("k")
        v = row.get("net_excess_ann")
        if isinstance(k, int) and v is not None:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(f):
                out[f"k{int(k)}"] = f
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="深度门阈值（与 DEFAULT_EVALUATION_POLICY.min_tradable_depth5_excess 一致）")
    args = ap.parse_args()

    from alphaagent.factor.mining.infra.registry_io import (
        load_mining_registry, save_mining_registry,
    )

    reg = load_mining_registry(REGISTRY)
    n_total = len(reg)
    will_write: dict[str, dict[str, float]] = {}
    already: list[str] = []
    no_curve: list[str] = []

    for uid, entry in reg.items():
        if not isinstance(entry, dict):
            continue
        qp = _as_dict(_as_dict(entry.get("metrics")).get("quantile_portfolio"))
        if isinstance(qp.get("tradable_depth_excess"), dict) and qp["tradable_depth_excess"]:
            already.append(uid)
            continue
        flat = flatten_curve(qp.get("depth_curve_tradable"))
        if flat:
            will_write[uid] = flat
        else:
            no_curve.append(uid)

    print("=" * 72)
    print("registry 候选总数: %d" % n_total)
    print("  已有扁平键（跳过）: %d" % len(already))
    print("  可回填（有曲线无扁平）: %d" % len(will_write))
    print("  仍缺曲线（走动作②）: %d" % len(no_curve))
    print("=" * 72)

    if will_write:
        k5 = np.array([v.get("k5", np.nan) for v in will_write.values()], dtype=float)
        k5 = k5[np.isfinite(k5)]
        if k5.size:
            fail = int((k5 < args.threshold).sum())
            print("回填后 k5 分布（n=%d）:" % k5.size)
            print("  中位 %+.4f  均值 %+.4f  p25 %+.4f  p75 %+.4f  最小 %+.4f  最大 %+.4f"
                  % (np.median(k5), k5.mean(), np.percentile(k5, 25), np.percentile(k5, 75),
                     k5.min(), k5.max()))
            print("  过门 (k5 >= %.3f): %d  被拒: %d (%.0f%%)"
                  % (args.threshold, k5.size - fail, fail, 100.0 * fail / k5.size))
            print()
            print("⚠ 注意口径：这些曲线的 budget_per_name 来自 capital=100_000 / k=5，")
            print("  不是现行 5 万实盘资本。回填只恢复「判读能力」，不代表 5 万口径结论。")
    print()

    if not args.apply:
        print("[dry-run] 未写盘。加 --apply 执行。")
        print("示例（前 5 个将写入的内容）:")
        for uid in sorted(will_write)[:5]:
            print("  %-42s %s" % (uid, json.dumps(will_write[uid], ensure_ascii=False)))
        return 0

    if not will_write:
        print("没有需要回填的条目。")
        return 0

    ts = time.strftime("%Y%m%d-%H%M%S")
    backup = REGISTRY.with_name(REGISTRY.name + ".bak-depthbackfill-" + ts)
    shutil.copy2(REGISTRY, backup)
    print("已备份 -> %s" % backup.name)

    written = 0
    for uid, flat in will_write.items():
        entry = reg[uid]
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        qp = metrics.get("quantile_portfolio")
        if not isinstance(qp, dict):
            qp = {}
        qp["tradable_depth_excess"] = flat
        metrics["quantile_portfolio"] = qp
        entry["metrics"] = metrics
        written += 1
    save_mining_registry(REGISTRY, reg)
    print("已写入 %d 个候选的 tradable_depth_excess" % written)

    # 写后自检
    reg2 = load_mining_registry(REGISTRY)
    ok = sum(1 for e in reg2.values()
             if isinstance(e, dict)
             and isinstance(_as_dict(_as_dict(e.get("metrics")).get("quantile_portfolio"))
                            .get("tradable_depth_excess"), dict)
             and _as_dict(_as_dict(e.get("metrics")).get("quantile_portfolio"))["tradable_depth_excess"])
    print("自检：扁平键覆盖 %d/%d" % (ok, len(reg2)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
