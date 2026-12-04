"""用真实 registry 真值验证：双尺子接入 stage_two 后，新增拒绝是否拦对了。

背景（docs §22.4）
------------------
`StageTwoStats` 新增 `min_mean_rho` / `min_k20` 两条判据。本脚本回答三个问题：

1. **新增拒绝的因子，样本外是否确实更差？** —— 用 `_engine_gate_full152_oos.json`
   （2025-01-01~2026-11-30，从未参与门槛选择）做外部检验。
2. **方向处理是否正确？** —— `mls_fmb.mean_rho` 是**有向**的十分组秩相关，
   而 `quantile_portfolio.tradable_depth_excess.k20` 是**方向自适应**的（引擎按
   `direction_from_ic` 选多空端）。若因子本身是反向的（`direction=-1`），
   有向比较会把好因子误杀。本脚本量化这个风险。
3. **门槛会不会把池子削太狠？** —— 统计通过数量，对照 §19 的 16 个幸存者。

运行：
    .venv\\Scripts\\python.exe scripts\\verify_dual_ruler_gate.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaagent.factor.mining.delivery_checker import DeliveryChecker  # noqa: E402
from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria  # noqa: E402

REG = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
OOS = ROOT / "_engine_gate_full152_oos.json"

# stage_two 只看相关性是否过高；registry 未持久化相似度，用 0 表示"无冲突"。
NO_CORR = {"max_abs_corr": 0.0}


def load() -> list[dict]:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    oos_rows = {
        r["factor"]: r
        for r in json.loads(OOS.read_text(encoding="utf-8"))["rows"]
        if r.get("ok")
    }
    out: list[dict] = []
    for uid, entry in reg.items():
        m = entry.get("metrics") or {}
        oos = oos_rows.get(uid)
        if not oos:
            continue
        rho = (m.get("mls_fmb") or {}).get("mean_rho")
        k20 = ((m.get("quantile_portfolio") or {}).get("tradable_depth_excess") or {}).get("k20")
        if not isinstance(rho, (int, float)) or not math.isfinite(float(rho)):
            continue
        if not isinstance(k20, (int, float)) or not math.isfinite(float(k20)):
            continue
        out.append(
            {
                "factor": uid,
                "direction": entry.get("direction"),
                "rho": float(rho),
                "k20": float(k20),
                # stage_two 的输入：train 段统计 + 双尺子（与 submit 链路同口径）
                "metrics_train": {
                    "ic": m.get("train_ic"),
                    "icir": m.get("train_icir"),
                    "winsorized_abs_ic_decay": m.get("winsorized_abs_ic_decay"),
                    "mls_fmb": {"mean_rho": float(rho)},
                    "quantile_portfolio": {"tradable_depth_excess": {"k20": float(k20)}},
                },
                "val_metrics": {
                    "ic": m.get("val_ic"),
                    "val_long_excess": m.get("val_long_excess"),
                    "n_days": m.get("n_days"),
                },
                "oos_excess": float(oos.get("excess_annual")),
                "oos_dd": float(oos.get("max_drawdown") or 0.0),
            }
        )
    return out


def _med(vals: list[float]) -> float:
    return median(vals) if vals else float("nan")


def _pos_share(vals: list[float]) -> float:
    return sum(1 for v in vals if v > 0) / len(vals) if vals else float("nan")


def main() -> None:
    rows = load()
    n = len(rows)
    print(f"有效样本 n = {n}")

    base = DeliveryCriteria.defaults()
    old_chk = DeliveryChecker(
        replace(base, production=replace(base.production, min_mean_rho=None, min_k20=None))
    )
    new_chk = DeliveryChecker(base)

    for r in rows:
        r["old_pass"] = old_chk.stage_two(r["metrics_train"], r["val_metrics"], NO_CORR).passed
        res = new_chk.stage_two(r["metrics_train"], r["val_metrics"], NO_CORR)
        r["new_pass"] = res.passed
        r["new_reasons"] = res.fail_reasons

    old_in = [r for r in rows if r["old_pass"]]
    new_in = [r for r in rows if r["new_pass"]]
    newly_rejected = [r for r in rows if r["old_pass"] and not r["new_pass"]]
    rescued = [r for r in rows if not r["old_pass"] and r["new_pass"]]

    print(f"  旧版（无双尺子）通过 {len(old_in)}/{n}")
    print(f"  新版（双尺子 0.20/0.0）通过 {len(new_in)}/{n}")
    print(f"  新增拒绝 {len(newly_rejected)}，反向翻案 {len(rescued)}")

    print("\n== 问题 1：新增拒绝的样本外是否确实更差？==")
    print(f"  {'组':<22}{'n':>5}{'OOS超额中位':>14}{'正收益占比':>12}{'OOS回撤中位':>14}")
    for label, grp in (
        ("旧版通过", old_in),
        ("新版通过", new_in),
        ("新增拒绝（关键）", newly_rejected),
    ):
        if not grp:
            continue
        print(
            f"  {label:<22}{len(grp):>5}"
            f"{_med([r['oos_excess'] for r in grp]):>13.2%}"
            f"{_pos_share([r['oos_excess'] for r in grp]):>12.0%}"
            f"{_med([r['oos_dd'] for r in grp]):>14.2%}"
        )

    print("\n== 问题 2：方向处理 —— 反向因子会不会被误杀？==")
    old_rej = [r for r in rows if not r["old_pass"]]   # 旧版已拒，不在比较范围
    cand = [r for r in old_in]                          # 旧版通过 = 真正被双尺子筛的那批
    by_dir: dict[str, list[dict]] = {}
    for r in cand:
        by_dir.setdefault(str(r["direction"]), []).append(r)
    for d, grp in sorted(by_dir.items()):
        nrej = sum(1 for r in grp if not r["new_pass"])
        print(
            f"  direction={d:<5} 旧版通过 {len(grp):>3}，新增拒绝 {nrej:>3} "
            f"({nrej / len(grp):>5.1%})，被拒组 OOS 中位 "
            f"{_med([r['oos_excess'] for r in grp if not r['new_pass']]):>7.2%}"
        )

    neg_rho = [r for r in cand if r["rho"] < 0]
    if neg_rho:
        print(f"\n  在旧版通过组里，mean_rho < 0 的有 {len(neg_rho)} 个：")
        for r in sorted(neg_rho, key=lambda x: x["oos_excess"])[:10]:
            print(
                f"    {r['factor']:<40} dir={r['direction']} rho={r['rho']:+.3f} "
                f"k20={r['k20']:+.3f} OOS={r['oos_excess']:+.2%}"
            )
        print(
            f"  这 {len(neg_rho)} 个的 OOS 超额中位 = "
            f"{_med([r['oos_excess'] for r in neg_rho]):+.2%}，"
            f"正收益占比 {_pos_share([r['oos_excess'] for r in neg_rho]):.0%}"
        )
        print("  → 若中位数为负，说明有向比较是对的（负 rho 确实是坏因子，不是方向问题）。")

    print("\n== 问题 3：门槛削得多狠？==")
    reasons_cnt: dict[str, int] = {}
    for r in newly_rejected:
        for x in r["new_reasons"]:
            if x in {"mean_rho", "k20"}:
                reasons_cnt[x] = reasons_cnt.get(x, 0) + 1
    for k, v in sorted(reasons_cnt.items(), key=lambda x: -x[1]):
        print(f"  {k:<12} 触发 {v} 次")
    print(f"\n  新版通过 {len(new_in)} 个的 OOS 超额中位 {_med([r['oos_excess'] for r in new_in]):+.2%}")
    print(f"  全池 {n} 个的 OOS 超额中位 {_med([r['oos_excess'] for r in rows]):+.2%}")


if __name__ == "__main__":
    main()
