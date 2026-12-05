#!/usr/bin/env python3
"""正式库（delivered library）逐条体检 + 撤销不合格成员（2026-12-05，docs §30）。

背景（§29.7 遗留）：``production_main/mining_delivered_registry.json`` 只有 2 个
因子，而它们恰好是全池最差的：

    funda_ocfps_x_price_blend3p_cd5_ema3
        engine_gate = None（引擎裁决从未跑过）、n_days = 60、
        k20 = -0.1533、max_abs_corr = 0.0（相似度从未算）
        IS 超额 -50.72% / OOS -29.82% / OOS DD -0.7605
    s4_turn8_short_w
        engine_gate 有真值但全是负数：excess_annual -0.1193、
        max_drawdown -0.4094、sharpe -0.1397
        （2026-11-09 promoted，当时 enforce_nav_gates=False，缺陷 V 时期
         净值门槛整段被跳过 ⇒ 负超额也能 passed=True）

这两条就是用户实际拿到的交付内容 —— 「效果太差」的终端表现。

做法：用**当前** ProductionCriteria 的 9 条 stage_two 检查 + 当前 engine_gate
生效口径（``delivery_policy.production.engine_gate``）逐条复核正式库成员，
输出体检表；``--revoke`` 才把不合格成员移出正式库（归档，可回捞）。

安全边界：
- 缺省 dry-run，``--revoke`` 才动文件；
- 撤销 = 从 delivered registry 移除 + 归档到
  ``mining_delivered_registry.revoked-<ts>.json``（JSON 可整体回捞），
  并同步把 candidate registry 里对应条目降级为 ``revoked_from_delivery``；
- 只按**可证伪的硬事实**判定，不按 OOS 表现判定（OOS 不能拿来选因子）：
    1. ``engine_gate`` 真值缺失 → 引擎裁决从未执行，交付资格不成立；
    2. ``engine_gate.excess_annual < 门槛`` 或 ``max_drawdown < -门槛``；
    3. stage_two 的 9 条里有硬失败。
  OOS 表现只作**事后描述**打印，不参与判定。

用法：
  .venv\\Scripts\\python.exe scripts\\audit_delivered_library.py
  .venv\\Scripts\\python.exe scripts\\audit_delivered_library.py --revoke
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


def _deep_merge(base: dict, overlay: dict) -> dict:
    """把 overlay 补进 base（base 优先，只填 base 缺失的叶子）。

    为什么需要（2026-12-05，docs §32.2）：正式库记录的指标可能分裂在两层
    （``metrics`` / ``ingest_metrics``），而且**同一层内也可能缺键** ——
    实测 ``ingest_metrics.quantile_portfolio`` 有 ``depth_curve_tradable``
    却没有派生的 ``tradable_depth_excess``（backfill 漏补），而候选池那份有。
    用 `a or b` 做整块回落会在 a 非空时短路，永远看不到 b 里的补丁键。
    """
    out = dict(base or {})
    for k, v in (overlay or {}).items():
        if k not in out or out[k] is None:
            out[k] = v
        elif isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
    return out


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
    return v if v == v and abs(v) != float("inf") else None


def _check(v: float, thr: float, kind: str) -> bool:
    if kind == "abs_ge":
        return abs(v) >= thr
    if kind == "ge":
        return v >= thr
    return abs(v) <= thr


def _load_gate_policy() -> dict:
    """当前生效的 engine_gate 口径（唯一真源，不硬编码）。"""
    from alphaagent.factor.mining.research_spec import build_run_research_spec  # noqa: F401

    spec_path = Path(ROOT) / "artifacts" / "alphaagent" / "research_specs"
    cands = sorted(spec_path.glob("*.json")) if spec_path.exists() else []
    if cands:
        raw = json.loads(cands[-1].read_text(encoding="utf-8"))
        eg = ((raw.get("delivery_policy") or {}).get("production") or {}).get("engine_gate") or {}
        if eg:
            return eg
    from core import trading_config as tc
    return {
        "min_excess_annual": tc.GATE_MIN_EXCESS_ANNUAL,
        "max_drawdown": tc.GATE_MAX_DRAWDOWN,
        "min_excess_sharpe": tc.GATE_MIN_EXCESS_SHARPE,
        "enforce_nav_gates": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--delivered", default="production_main")
    ap.add_argument("--candidate", default="candidate_main")
    ap.add_argument("--revoke", action="store_true", help="撤销不合格成员（缺省 dry-run）")
    args = ap.parse_args()

    zoo = Path(args.data_root) / "artifacts" / "alphaagent" / "factorzoo"
    deliv_path = zoo / args.delivered / "mining_delivered_registry.json"
    cand_path = zoo / args.candidate / "mining_candidate_registry.json"
    if not deliv_path.exists():
        print(f"[ERR] 正式库不存在: {deliv_path}")
        return 2

    prod = DeliveryCriteria.defaults().production
    thr = {name: float(getattr(prod, name)) for name, _, _ in _SPEC}
    gate = _load_gate_policy()
    # 2026-12-12（docs §70.14 / §70.21）：回撤与两个超额阈值默认都已降级为记录量
    # （None = 不设门）。这里不能沿用 `0.03` / `0.5` 兜底——那会把审计脚本自己的
    # 默认值伪装成生效口径，报出一堆「超额不达标」而门禁其实根本没判。
    # None 时按不裁决处理。
    def _opt_float(key: str) -> float | None:
        raw = gate.get(key)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return None
        return float(raw)

    g_ea = _opt_float("min_excess_annual")
    g_dd = _opt_float("max_drawdown")
    g_sh = _opt_float("min_excess_sharpe")
    enforce_nav = bool(gate.get("enforce_nav_gates", True))

    deliv = json.loads(deliv_path.read_text(encoding="utf-8"))
    cand = load_mining_registry(cand_path)

    print(f"正式库: {deliv_path}")
    print(f"成员: {len(deliv)}")
    _dd_txt = f">={-g_dd:.4f}" if g_dd is not None else "不设门（仅记录）"
    _ea_txt = f">={g_ea:.4f}" if g_ea is not None else "不设门（仅记录）"
    _sh_txt = f">={g_sh:.2f}" if g_sh is not None else "不设门（仅记录）"
    print(f"engine_gate 生效口径: excess_annual{_ea_txt}  max_drawdown{_dd_txt}  "
          f"excess_sharpe{_sh_txt}  enforce_nav_gates={enforce_nav}")
    print()

    verdicts: list[dict] = []
    for fid, entry in deliv.items():
        # ── 指标读哪一层（2026-12-05 修，docs §32.2）──────────────────────
        # 正式库记录的格式实测**三种并存**：
        #   · 老成员 A：顶层有 metrics（funda_ocfps_...）
        #   · 老成员 B：顶层无 metrics，只在 ingest_metrics（s4_turn8_short_w）
        #   · 新成员 C：顶层无 metrics，只在 ingest_metrics，且 similarity 也重算过
        # 只读 entry["metrics"] 会让 B/C 全部读成 {}，然后每条门槛都判 None=不合格
        # —— 这是**假阳性**，不是真不合格。用 `_deep_merge` 逐路径补，而不是整块 or：
        # 实测 `ingest_metrics.quantile_portfolio` 有 depth_curve_tradable 却缺
        # tradable_depth_excess（backfill 漏补），补丁在候选池那份里；
        # 用 `a or b` 会在 a 非空时短路，永远看不到补丁键。
        cand_entry = cand.get(fid) or {}
        m = _deep_merge(
            _deep_merge(entry.get("metrics") or {}, entry.get("ingest_metrics") or {}),
            cand_entry.get("metrics") or {},
        )
        # 相似度优先用**正式库里的**：它可能在 ingest 时被重算（见 §32.3 的口径断层），
        # 候选池那份是裁决当时用的旧值，复核交付状态应以交付时落盘为准。
        sim = entry.get("similarity") or cand_entry.get("similarity") or {}
        fails: list[str] = []

        # ① 引擎裁决是否真的执行过
        eg = m.get("engine_gate")
        if not isinstance(eg, dict) or not eg:
            fails.append("engine_gate_missing（引擎裁决从未执行，交付资格不成立）")
            eg = {}
        else:
            ea = _dig(eg, ("excess_annual",))
            dd = _dig(eg, ("max_drawdown",))
            sh = _dig(eg, ("excess_sharpe",))
            if enforce_nav:
                # 三个净值阈值默认均已降级为记录量（§70.14 / §70.21）：
                # 为 None 时不判，只在配置了数字时裁决。记录层没数才是真缺陷，
                # 但那是 ① 的 `engine_gate_missing` 负责，不在这里重复报。
                if g_ea is not None and (ea is None or ea < g_ea):
                    fails.append(f"engine_gate.excess_annual={ea} < {g_ea:.4f}")
                if g_dd is not None and (dd is None or dd < -g_dd):
                    fails.append(f"engine_gate.max_drawdown={dd} < {-g_dd:.4f}")
                if g_sh is not None and (sh is None or sh < g_sh):
                    fails.append(f"engine_gate.excess_sharpe={sh} < {g_sh:.2f}")

        # ② stage_two 的 8 条统计 + max_abs_corr
        st2: list[str] = []
        for name, path, kind in _SPEC:
            v = _dig(m, path)
            if v is None:
                st2.append(f"{name}=None")
            elif not _check(v, thr[name], kind):
                st2.append(f"{name}={v:.4f}(thr {thr[name]})")
        corr = _dig(sim, ("max_abs_corr",))
        if corr is not None and corr >= float(prod.max_abs_corr):
            st2.append(f"max_abs_corr={corr:.4f}(>= {prod.max_abs_corr})")
        elif corr is None:
            st2.append("max_abs_corr=None（相似度从未计算）")

        # ③ 样本量 —— **不再按 n_days 拒绝**（2026-12-05 撤回，docs §31.2）
        # `metrics.n_days` 是 cs_ic_summary 按持有期**去重叠后**的有效样本数
        # （label_20d → hold=20，730 个交易日只取到约 37 个点），不是原始交易日数。
        # 全池 152 实测 min 58 / 中位 60 / max 1212，按 240 拒会误杀 60%。
        # 60 个有效点的检验功效 t ≈ |ICIR|×√60 ≈ 5.6，本来就够。
        # 这里只记录，不判定。
        n_days = _dig(m, ("n_days",))

        verdicts.append({"fid": fid, "fails": fails, "st2": st2, "passed": not fails and not st2,
                         "metrics": m, "sim": sim, "n_days": n_days})

    print("=" * 104)
    print("逐条体检")
    print("=" * 104)
    for d in verdicts:
        print(f"\n{'✅ 合格' if d['passed'] else '❌ 不合格'}  {d['fid']}")
        m = d["metrics"]
        print(f"    train_ic={_dig(m,('train_ic',))} icir={_dig(m,('train_icir',))} "
              f"val_ic={_dig(m,('val_ic',))} rho={_dig(m,('mls_fmb','mean_rho'))} "
              f"k20={_dig(m,('quantile_portfolio','tradable_depth_excess','k20'))} "
              f"max_corr={_dig(d['sim'],('max_abs_corr',))} n_days={m.get('n_days')}")
        for r in d["fails"]:
            print(f"    [引擎裁决] {r}")
        for r in d["st2"]:
            print(f"    [统计门槛] {r}")

    bad = [d for d in verdicts if not d["passed"]]
    print("\n" + "=" * 104)
    print(f"结论：合格 {len(verdicts) - len(bad)} 个，不合格 {len(bad)} 个")
    print("=" * 104)
    for d in bad:
        print(f"  撤销: {d['fid']}")

    if not args.revoke:
        print("\n[dry-run] 未动文件。加 --revoke 执行撤销。")
        return 0

    if not bad:
        return 0

    stamp = datetime.now(timezone.utc).isoformat()
    tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = deliv_path.with_name(f"mining_delivered_registry.revoked-{tag}.json")
    archive.write_text(json.dumps({d["fid"]: deliv[d["fid"]] for d in bad},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n归档: {archive}")

    for d in bad:
        deliv.pop(d["fid"], None)
        set_candidate_promotion(
            cand_path,
            factor_id=d["fid"],
            promotion_status="revoked_from_delivery",
            fail_reasons=list(d["fails"]) + list(d["st2"]),
            metrics_patch={"delivery_audit": {
                "at": stamp,
                "rule": "scripts/audit_delivered_library.py",
                "from_status": "promoted",
                "revoked_at": stamp,
            }},
        )
        print(f"  [OK] 移出正式库 + candidate 降级 revoked_from_delivery: {d['fid']}")

    deliv_path.write_text(json.dumps(deliv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n正式库剩余成员: {len(deliv)} {list(deliv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
