#!/usr/bin/env python3
"""候选池 promotion_status 一致性审计（2026-12-05，docs §29）。

问题：registry 里存在「按当前 stage_two 门槛全部通过、却被标 stage_two_failed」
的条目，且 ``promotion_fail_reasons`` 在 128 个 stage_two_failed 里 **0/128** 有记录
—— 误判完全不可追溯。后果是 §29.1 观察到的倒挂：

    promoted            2 个 → OOS 中位 −11.36%
    stage_two_failed  128 个 → OOS 中位  +7.59%
    engine_gate_failed 21 个 → OOS 中位  +8.68%

即「当前晋升的 2 个是历史遗留误判，而真正好的因子被错判在 failed 里」。

做法：按 ``ProductionCriteria`` 的判据（名清单唯一真源是
``delivery_checker.STAGE_TWO_CRITERIA``），用 registry 里已 flatten 的
``metrics`` 逐条复核，输出「当前状态 vs 应得状态」差异表。

安全边界（**故意保守**）：
- 只处理 ``promotion_status == "stage_two_failed"`` 的条目 —— 已经失败的不可能
  因为修正而变差（它们本来就不在交付链上）；
- 只在 **全部判据通过** 时才建议改成 ``pending_recheck``（不是直接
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
from alphaagent.factor.mining.delivery.delivery_checker import (  # noqa: E402
    STAGE_TWO_CRITERIA,
)
from alphaagent.factor.mining.infra.registry_io import (  # noqa: E402
    load_mining_registry,
    set_candidate_promotion,
)

# (门槛名, metrics 中的取值路径, 比较方式)
# 比较方式：abs_ge = |v| >= thr；ge = v >= thr；abs_le = |v| <= thr
#
# 这张表是 `StageTwoStats` 判据的**第二份实现**（本脚本要能离线复核存量记录，
# 不跑评估链）。缺陷 OT（docs §70.284）之前它少了三条判据、有一条读错了被比较的
# 那个量，而没有任何东西会因此报错。现在两侧靠 `STAGE_TWO_CRITERIA` +
# `_CRITERION_SOURCE` 对齐：判据名清单只有一份（`delivery_checker`），
# 本脚本必须逐个声明自己怎么复现，漏一个 `main()` 就拒绝执行（退出码 2）。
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

# 每一条「第二份实现」怎么复现它（键集合必须与 `STAGE_TWO_CRITERIA` 逐字相等）：
#   spec        —— 直接按 `_SPEC` 行读 metrics
#   derived     —— 由原始读数**重算**（不读存档的派生值，纪律 384）
#   special     —— 数据在 `entry["similarity"]` 下，不在 `metrics` 下
#   conditional —— 只在 `production.min_eval_days` 不为 None 时启用
_CRITERION_SOURCE: dict[str, str] = {
    "train_ic": "spec",
    "train_icir": "spec",
    "val_ic": "spec",
    "val_retention": "derived",
    "val_long_excess": "spec",
    "winsorized_abs_ic_decay": "spec",
    "max_cs_corr": "special",
    "mean_rho": "spec",
    "k20": "spec",
    "n_days": "conditional",
}

# 第 9 条：similarity.max_abs_corr，**不**在 metrics 下，单独取。
# 缺键当「没测到」= 本脚本不复算拒绝（与 `delivery_checker.corr_readout` 同结论：
# 只有非数值/非法分母才 fail-closed），但绝不再把缺失写成「相关 0.0 通过」。
_CORR_KEY = "max_abs_corr"


def _criteria_gap() -> list[str]:
    """`STAGE_TWO_CRITERIA` 有、本脚本没声明怎么复现的判据名。

    缺陷 OT 的直接教训：**第二份实现少写一行的代价是零**——`n_days` 与
    `val_sign_flip` 少了一年多没人发现，因为它们只以「少了点什么」的形式存在。
    """
    return sorted(set(STAGE_TWO_CRITERIA) - set(_CRITERION_SOURCE))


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

    gap = _criteria_gap()
    if gap:
        print(f"[ERR] 本脚本没有复现这些 stage_two 判据: {', '.join(gap)}")
        print("      它们的阈值在 StageTwoStats 里生效、在这里却不判 ⇒ 结论会系统性偏松。")
        print("      先补 _CRITERION_SOURCE 与对应判定，再运行（--apply 一律拒绝）。")
        return 2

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
            if name == "min_val_ic_retention":
                # 存档的 `val_ic_retention` 是派生值；门比的是 |val_ic|/|train_ic|
                # （`val_retention_ratio`）⇒ 这里必须重算，不能读存档（纪律 384）。
                continue
            v = _dig(m, path)
            vals[name] = v
            if v is None:
                missing.append(name)
                continue
            if not _check(v, thr[name], kind):
                fails.append(f"{name}={v:.4f}(thr {thr[name]})")
        # 保留比 + 方向反转（StageOneValRetention 的三条判据）
        t_ic = _dig(m, ("train_ic",))
        v_ic = _dig(m, ("val_ic",))
        ratio = None
        if t_ic is not None and v_ic is not None:
            if t_ic * v_ic < 0:
                fails.append(f"val_sign_flip={t_ic:.4f}/{v_ic:.4f}")
            if abs(t_ic) > 1e-12:
                ratio = abs(v_ic) / abs(t_ic)
        if ratio is None:
            ratio = _dig(m, ("val_ic_retention",))
            vals["min_val_ic_retention_src"] = "stored"
        else:
            vals["min_val_ic_retention_src"] = "recomputed"
        vals["min_val_ic_retention"] = ratio
        if ratio is None:
            missing.append("min_val_ic_retention")
        elif ratio < thr["min_val_ic_retention"]:
            fails.append(f"min_val_ic_retention={ratio:.4f}(thr {thr['min_val_ic_retention']})")
        # 样本量下限：`production.min_eval_days` 为 None 时该判据未启用（跳过而非放行）
        if prod.min_eval_days is not None:
            nd = _dig(m, ("n_days",))
            vals["min_eval_days"] = nd
            if nd is None:
                missing.append("min_eval_days")
            elif nd < float(prod.min_eval_days):
                fails.append(f"n_days={int(nd)} < {int(prod.min_eval_days)}")
        # 第 9 条 max_abs_corr：缺失 = 没测到（不是 0.0 = 通过，纪律 381/383）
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
    print(f"按当前 {len(STAGE_TWO_CRITERIA)} 条判据复核 stage_two_failed："
          f"全过 {len(mismatch)} 个，字段不全跳过 {incomplete} 个")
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
                    "reason": f"按当前 ProductionCriteria {len(STAGE_TWO_CRITERIA)} 条判据全部通过，"
                              "原 stage_two_failed 判定无法复现（promotion_fail_reasons 为空）",
                    # 尺子也要落盘（纪律 384）：这条 reason 是「今天的门槛复算」的产物，
                    # 不是当时的裁决——两者在同一个字段里必须能分辨。
                    "ruler": "current_production_criteria",
                    "criteria": list(STAGE_TWO_CRITERIA),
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
