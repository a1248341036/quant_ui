#!/usr/bin/env python3
"""候选池 promotion_status 一致性审计（2026-12-05，docs §29）。

问题：registry 里存在「按当前 stage_two 门槛全部通过、却被标 stage_two_failed」
的条目，且 ``promotion_fail_reasons`` 在 128 个 stage_two_failed 里 **0/128** 有记录
—— 误判完全不可追溯。后果是 §29.1 观察到的倒挂：

    promoted            2 个 → OOS 中位 −11.36%
    stage_two_failed  128 个 → OOS 中位  +7.59%
    engine_gate_failed 21 个 → OOS 中位  +8.68%

即「当前晋升的 2 个是历史遗留误判，而真正好的因子被错判在 failed 里」。

做法：按 ``ProductionCriteria`` 的 8 条门槛，用 registry 里已 flatten 的
``metrics`` 逐条复核，输出「当前状态 vs 应得状态」差异表。

安全边界（**故意保守**）：
- 只处理 ``promotion_status == "stage_two_failed"`` 的条目 —— 已经失败的不可能
  因为修正而变差（它们本来就不在交付链上）；
- 只在 **8 条门槛全部通过** 时才建议改成 ``pending_recheck``（不是直接
  ``promoted``！engine_gate 尚未在新口径下重跑，直接 promoted 是造假）；
- ``promoted`` / ``engine_gate_failed`` 一律不动（这两类的 status 由
  stage_two **之后**的门槛决定，本脚本没有资格改）；
- 缺字段 = 不改（``None`` 不等于失败，可能是 profile 没算该项）。

用法：
  .venv\\Scripts\\python.exe scripts\\audit_promotion_consistency.py
  .venv\\Scripts\\python.exe scripts\\audit_promotion_consistency.py --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria  # noqa: E402
from alphaagent.factor.mining.infra.registry_io import (  # noqa: E402
    load_mining_registry,
    set_candidate_promotion,
)

# (门槛名, metrics 中的取值路径, 比较方式)
# 比较方式：abs_ge = |v| >= thr；ge = v >= thr；abs_le = |v| <= thr
_SPEC = [
    ("min_train_abs_ic", ("train_ic",), "abs_ge"),
    ("min_train_icir", ("train_icir",), "abs_ge"),
    ("min_val_abs_ic", ("val_ic",), "abs_ge"),
    ("min_val_ic_retention", ("val_ic_retention",), "ge"),
    ("min_val_long_excess", ("val_long_excess",), "ge"),
    ("max_winsorized_abs_ic_decay", ("winsorized_abs_ic_decay",), "abs_le"),
    ("min_mean_rho", ("mls_fmb", "mean_rho"), "ge"),
    ("min_k20", ("quantile_portfolio", "tradable_depth_excess", "k20"), "ge"),
]

# 第 9 条：similarity.max_abs_corr，**不**在 metrics 下，单独取。
# delivery_checker.py:288-294 的实现是 `similarity.get("max_abs_corr", 0.0)`
# —— 缺失时默认 0.0 即通过（不是拒绝），比较用 `>=`（不是 `>`）。
_CORR_KEY = "max_abs_corr"


def _dig(d: object, path: tuple[str, ...]) -> float | None:
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    if d is None:
        return None
    try:
        v = float(d)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None  # 去掉 NaN/inf


def _check(v: float, thr: float, kind: str) -> bool:
    if kind == "abs_ge":
        return abs(v) >= thr
    if kind == "ge":
        return v >= thr
    return abs(v) <= thr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--library", default="candidate_main")
    ap.add_argument("--apply", action="store_true", help="写回（缺省 dry-run）")
    args = ap.parse_args()

    reg_path = (Path(args.data_root) / "artifacts" / "alphaagent" / "factorzoo"
                / args.library / "mining_candidate_registry.json")
    if not reg_path.exists():
        print(f"[ERR] registry 不存在: {reg_path}")
        return 2

    criteria = DeliveryCriteria.defaults()
    prod = criteria.production
    thr = {name: float(getattr(prod, name)) for name, _, _ in _SPEC}

    reg = load_mining_registry(reg_path)
    print(f"registry: {reg_path}")
    print(f"条目: {len(reg)}   门槛: " + " ".join(f"{k}={v}" for k, v in thr.items()))
    print()

    mismatch: list[dict] = []
    incomplete = 0
    by_status: dict[str, int] = {}

    for fid, entry in reg.items():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("promotion_status") or "")
        by_status[status] = by_status.get(status, 0) + 1
        if status != "stage_two_failed":
            continue
        m = entry.get("metrics") or {}
        vals: dict[str, float | None] = {}
        fails: list[str] = []
        missing: list[str] = []
        for name, path, kind in _SPEC:
            v = _dig(m, path)
            vals[name] = v
            if v is None:
                missing.append(name)
                continue
            if not _check(v, thr[name], kind):
                fails.append(f"{name}={v:.4f}(thr {thr[name]})")
        # 第 9 条 max_abs_corr：缺失 = 0.0 = 通过（对齐 delivery_checker.py:288）
        sim = entry.get("similarity") or {}
        corr = _dig(sim, (_CORR_KEY,))
        vals[_CORR_KEY] = corr
        if corr is not None and corr >= float(prod.max_abs_corr):
            fails.append(f"{_CORR_KEY}={corr:.4f}(thr <{prod.max_abs_corr})")
        if missing:
            # 缺字段 = profile 没算该项，不是失败；不动，单独计数
            incomplete += 1
            continue
        if not fails:
            mismatch.append({"fid": fid, "name": entry.get("name"), "vals": vals,
                             "had_reasons": entry.get("promotion_fail_reasons")})

    print("=" * 100)
    print("现状分布")
    print("=" * 100)
    for k, v in sorted(by_status.items(), key=lambda kv: -kv[1]):
        print(f"  {k or '(空)':<24} {v:>4}")

    print("\n" + "=" * 100)
    print(f"按当前 8 条门槛复核 stage_two_failed：全过 {len(mismatch)} 个，"
          f"字段不全跳过 {incomplete} 个")
    print("=" * 100)
    if not mismatch:
        print("  无一致性问题。")
    else:
        print(f"{'factor':<40}{'train_ic':>10}{'icir':>8}{'rho':>8}{'k20':>9}{'decay':>8}  原 fail_reasons")
        for d in mismatch:
            v = d["vals"]
            print(f"{str(d['fid'])[:38]:<40}{v['min_train_abs_ic']:>10.4f}"
                  f"{v['min_train_icir']:>8.3f}{v['min_mean_rho']:>8.4f}"
                  f"{v['min_k20']:>9.4f}{v['max_winsorized_abs_ic_decay']:>8.4f}"
                  f"  {d['had_reasons']}")

    if not args.apply:
        print("\n[dry-run] 未写回。加 --apply 执行。")
        print(f"将执行：{len(mismatch)} 个条目 promotion_status "
              f"stage_two_failed → pending_recheck（附 fail_reasons=[] 与审计说明）")
        return 0

    if not mismatch:
        return 0

    stamp = datetime.now(timezone.utc).isoformat()
    for d in mismatch:
        set_candidate_promotion(
            reg_path,
            factor_id=d["fid"],
            promotion_status="pending_recheck",
            fail_reasons=[],
            metrics_patch={
                "promotion_audit": {
                    "at": stamp,
                    "rule": "scripts/audit_promotion_consistency.py",
                    "from_status": "stage_two_failed",
                    "reason": "按当前 ProductionCriteria 8 条门槛全部通过，"
                              "原 stage_two_failed 判定无法复现（promotion_fail_reasons 为空）",
                    "values": d["vals"],
                }
            },
        )
        print(f"  [OK] {d['fid']}  stage_two_failed → pending_recheck")
    print(f"\n完成：{len(mismatch)} 个条目已改为 pending_recheck。"
          f"\n注意：pending_recheck **不等于** promoted —— engine_gate 需在新口径下重跑后裁决。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
