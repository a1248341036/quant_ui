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

做法：用**当前** ProductionCriteria 的 stage_two 全部判据 + 当前 engine_gate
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
    3. stage_two 的硬失败。
  OOS 表现只作**事后描述**打印，不参与判定。
- **没测到 ≠ 不合格**（缺陷 OX，docs §70.288）：撤销是不可逆动作（虽然归档可回捞），
  拿「这一格没测到」去撤销等于用缺测当不合格。这类成员一律进「未测到」档，
  **不参与结论、也不进撤销名单**，但必须在表里点名（纪律 378/383）。

修前那个版本有两处硬病（缺陷 OX）：

1. **相关性那一格读的是被证伪的哨兵**。``max_abs_corr`` 的修前产出方在
   「库内没有别的因子 / 采样摘要对不上 / 一个有限相关都没算出来」三种情况下都写
   ``0.0``（§70.282 已修产出侧），而**存量记录**仍是那个形状：真实语料正式库
   2 个成员里就有 1 个是 ``{"max_abs_corr": 0.0, "top_neighbors": []}``
   （``m_comb_skew_std_kurt120_volg``，``similarity_recomputed_at`` = 2026-12-04，
   比 §70.282 早八天），而**真实测量值 0.396096** 就躺在候选池同一因子的记录里
   （离正式门 0.40 只差 0.0039）。旧读法 ``entry.get("similarity") or cand...``
   把哨兵那份排在前面 ⇒ 工具输出的读数是 `0.0`，也就是分布里**最好的一格**。
2. **判据清单只有 8 行，且没有一致性闸门**。§70.284 给
   ``audit_promotion_consistency.py`` 装了 ``STAGE_TWO_CRITERIA`` + ``_criteria_gap()``，
   但这一份（第三处实现）没跟上：``n_days``、``val_sign_flip`` 两条一次都没查过，
   而报告照样印「结论：合格 N 个」。

现在：判据名对着 ``STAGE_TWO_CRITERIA`` 逐条声明（少一条就 ``return 2`` 拒绝
``--revoke``）；相关性走唯一实现 ``corr_readout()``，正式库那份没测到就**去候选池
那份找测到的**并注明来源；``val_ic_retention`` 现算（|val_ic|/|train_ic|），
读不到才回落存档值并标注；``val_sign_flip`` 现算；``n_days`` 只记录
（``min_eval_days`` 默认 ``None``）；结论分三档。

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

from alphaagent.factor.mining.delivery.delivery_checker import (  # noqa: E402
    STAGE_TWO_CRITERIA,
    DeliveryCriteria,
    corr_readout,
    day_count_of,
    val_retention_ratio,
)
from alphaagent.factor.mining.infra.registry_io import (  # noqa: E402
    load_mining_registry,
    set_candidate_promotion,
)

_SPEC: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    # (判据名, ProductionCriteria 字段名, 指标路径, 比较方向)
    ("train_ic", "min_train_abs_ic", ("train_ic",), "abs_ge"),
    ("train_icir", "min_train_icir", ("train_icir",), "abs_ge"),
    ("val_ic", "min_val_abs_ic", ("val_ic",), "abs_ge"),
    ("val_long_excess", "min_val_long_excess", ("val_long_excess",), "ge"),
    ("winsorized_abs_ic_decay", "max_winsorized_abs_ic_decay",
     ("winsorized_abs_ic_decay",), "abs_le"),
    ("mean_rho", "min_mean_rho", ("mls_fmb", "mean_rho"), "ge"),
    ("k20", "min_k20", ("quantile_portfolio", "tradable_depth_excess", "k20"), "ge"),
)

_CRITERION_SOURCE: dict[str, str] = {
    # 本脚本对 STAGE_TWO_CRITERIA 每一条的覆盖方式（缺陷 OX，§70.288）。
    # 少声明一条 ⇒ `_criteria_gap()` 报出来，`--revoke` 直接拒跑。
    "train_ic": "_SPEC 直读",
    "train_icir": "_SPEC 直读",
    "val_ic": "_SPEC 直读",
    "val_retention": "现算 val_retention_ratio()，读不到回落存档值",
    "val_long_excess": "_SPEC 直读",
    "winsorized_abs_ic_decay": "_SPEC 直读",
    "max_cs_corr": "corr_readout() 三态；正式库那份没测到就用候选池那份",
    "mean_rho": "_SPEC 直读",
    "k20": "_SPEC 直读",
    "n_days": "day_count_of() 只记录（min_eval_days 默认 None）",
}

_STAGE_ONE_EXTRA: dict[str, str] = {
    # stage_one 的判据名（不在 STAGE_TWO_CRITERIA 里），同样要有人查。
    "val_sign_flip": "现算符号（train_ic * val_ic <= 0 ⇒ 方向翻了）",
}


def _criteria_gap() -> list[str]:
    """`STAGE_TWO_CRITERIA` 里本脚本**没有**声明覆盖方式的判据名。

    第二份/第三份实现最贵的代价不是分叉，是**不可见**：少写一行也能跑出
    「合格 N 个」。所以缺一条就不许 `--revoke`（§70.284 同一个判据）。
    """
    declared = set(_CRITERION_SOURCE)
    return [name for name in STAGE_TWO_CRITERIA if name not in declared]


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


def _opt_float(gate: dict, key: str) -> float | None:
    """净值门槛读值：`None` / 空串 ⇒ `None`（不设门）。不许拿脚本默认值冒充生效口径。"""
    raw = gate.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _corr_readout_pair(entry: dict, cand_entry: dict) -> tuple[dict, str | None]:
    """相关性读数：正式库那份优先，但它**没测到**而候选池那份测到了就用后者。

    为什么可以跨来源（缺陷 OX，§70.288）：`max_abs_corr` 是**同一个量**的两次
    计算——入库当时算一次（候选池那份），交付时可能重算一次（正式库那份）。
    交付口径「以交付时落盘为准」是给**两个都测到**的情形定的；一边是修前哨兵
    `{0.0, top_neighbors: []}` 时它根本不是读数，此时唯一可用的是另一边。
    来源一定回传（`delivered` / `candidate` / `None`），读数与出处一起进门。
    """
    ro_deliv = corr_readout((entry or {}).get("similarity"))
    ro_cand = corr_readout((cand_entry or {}).get("similarity"))
    if ro_deliv["measured"]:
        return ro_deliv, "delivered"
    if ro_cand["measured"]:
        return ro_cand, "candidate"
    return ro_deliv, None


def audit_member(
    fid: str,
    entry: dict,
    cand_entry: dict | None,
    *,
    prod,
    gate: dict,
) -> dict:
    """单条成员的体检（纯函数，不改文件；`--revoke` 只用它的结论）。"""
    cand_entry = cand_entry or {}
    # ── 指标读哪一层（2026-12-05 修，docs §32.2）──────────────────────
    # 正式库记录的格式实测**三种并存**：
    #   · 老成员 A：顶层有 metrics（funda_ocfps_...）
    #   · 老成员 B：顶层无 metrics，只在 ingest_metrics（s4_turn8_short_w）
    #   · 新成员 C：顶层无 metrics，只在 ingest_metrics，且 similarity 也重算过
    # 只读 entry["metrics"] 会让 B/C 全部读成 {}，然后每条门槛都判 None=不合格
    # —— 这是**假阳性**，不是真不合格。用 `_deep_merge` 逐路径补，而不是整块 or。
    m = _deep_merge(
        _deep_merge(entry.get("metrics") or {}, entry.get("ingest_metrics") or {}),
        cand_entry.get("metrics") or {},
    )
    thr = {name: float(getattr(prod, field)) for name, field, _, _ in _SPEC}
    fails: list[str] = []
    st2: list[str] = []
    notes: list[str] = []

    # ① 引擎裁决是否真的执行过
    eg = m.get("engine_gate")
    if not isinstance(eg, dict) or not eg:
        fails.append("engine_gate_missing（引擎裁决从未执行，交付资格不成立）")
        eg = {}
    else:
        enforce_nav = bool(gate.get("enforce_nav_gates", True))
        if enforce_nav:
            # 三个净值阈值默认均已降级为记录量（§70.14 / §70.21）：
            # 为 None 时不判，只在配置了数字时裁决。记录层没数才是真缺陷，
            # 但那是 ① 的 `engine_gate_missing` 负责，不在这里重复报。
            g_ea = _opt_float(gate, "min_excess_annual")
            g_dd = _opt_float(gate, "max_drawdown")
            g_sh = _opt_float(gate, "min_excess_sharpe")
            ea = _dig(eg, ("excess_annual",))
            dd = _dig(eg, ("max_drawdown",))
            sh = _dig(eg, ("excess_sharpe",))
            if g_ea is not None and (ea is None or ea < g_ea):
                fails.append(f"engine_gate.excess_annual={ea} < {g_ea:.4f}")
            if g_dd is not None and (dd is None or dd < -g_dd):
                fails.append(f"engine_gate.max_drawdown={dd} < {-g_dd:.4f}")
            if g_sh is not None and (sh is None or sh < g_sh):
                fails.append(f"engine_gate.excess_sharpe={sh} < {g_sh:.2f}")

    # ② stage_two 的 spec 判据
    for name, field, path, kind in _SPEC:
        v = _dig(m, path)
        if v is None:
            st2.append(f"{name}=None")
        elif not _check(v, thr[name], kind):
            st2.append(f"{name}={v:.4f}(thr {thr[name]})")

    # ③ val 保留比：**现算**（纪律 384：门比过的数要能从这里复算出来）
    train_ic = _dig(m, ("train_ic",))
    val_ic = _dig(m, ("val_ic",))
    ret = val_retention_ratio(train_ic, val_ic)
    ret_src: str | None = "recomputed" if ret is not None else None
    if ret is None:
        ret = _dig(m, ("val_ic_retention",))
        ret_src = "archived" if ret is not None else None
    thr_ret = float(prod.min_val_ic_retention)
    if ret is None:
        st2.append("val_retention=None（train_ic/val_ic 都读不出，存档值也没有）")
    elif ret < thr_ret:
        st2.append(f"val_retention={ret:.4f}(thr {thr_ret}, 来源 {ret_src})")

    # ④ 方向翻转（stage_one 的 `val_sign_flip`；本脚本修前一次都没查过）
    if train_ic is not None and val_ic is not None and train_ic * val_ic <= 0:
        st2.append(f"val_sign_flip(train_ic={train_ic:.6f} val_ic={val_ic:.6f})")

    # ⑤ 相关性：唯一实现 + 跨来源，没测到只记录不撤销
    ro, corr_src = _corr_readout_pair(entry, cand_entry)
    thr_corr = float(prod.max_abs_corr)
    if ro["measured"]:
        if ro["value"] >= thr_corr:
            st2.append(f"max_cs_corr={ro['value']:.4f}(>= {thr_corr}, 来源 {corr_src})")
    else:
        notes.append(
            "max_cs_corr 未测到"
            f"（{ro['unmeasured_reason']}；正式库那份={corr_readout(entry.get('similarity'))['unmeasured_reason']}"
            f"，候选池那份={corr_readout(cand_entry.get('similarity'))['unmeasured_reason']}）"
        )

    # ⑥ 样本量：只记录不判定（§31.2 撤回了按 n_days 拒绝）
    # `metrics.n_days` 是 cs_ic_summary 按持有期**去重叠后**的有效样本数
    # （label_20d → hold=20，730 个交易日只取到约 37 个点），不是原始交易日数。
    # 全池 152 实测 min 58 / 中位 60 / max 1212，按 240 拒会误杀 60%。
    nd = day_count_of(m)
    min_days = getattr(prod, "min_eval_days", None)
    if min_days is None:
        notes.append(f"n_days={nd}（只记录：min_eval_days=None）")
    elif nd is None:
        notes.append("n_days=未测到（min_eval_days 有门但读数缺失）")
    elif nd < int(min_days):
        st2.append(f"n_days={nd}(< {int(min_days)})")

    passed = not fails and not st2
    return {
        "fid": fid,
        "fails": fails,
        "st2": st2,
        "notes": notes,
        "passed": passed,
        # 通过但有判据没测到 ⇒ 这一条不给「合格」结论（纪律 383：缺测必须可见）
        "judged": passed and not notes_critical(notes),
        "metrics": m,
        "sim": (entry.get("similarity") or cand_entry.get("similarity") or {}),
        "max_cs_corr": ro["value"],
        "max_cs_corr_measured": bool(ro["measured"]),
        "max_cs_corr_src": corr_src,
        "val_retention": ret,
        "val_retention_src": ret_src,
        "n_days": nd,
    }


def notes_critical(notes: list[str]) -> bool:
    """哪些 note 会让「合格」这个结论失效。

    只有**相关性没测到**算：它是交付资格里唯一判断「这个因子别人做过没有」的
    读数，缺了就没有可用结论。`n_days` 那条是「按口径本来就只记录」，不算缺口。
    """
    return any(n.startswith("max_cs_corr 未测到") for n in notes)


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
    gate = _load_gate_policy()

    deliv = json.loads(deliv_path.read_text(encoding="utf-8"))
    cand = load_mining_registry(cand_path)

    print(f"正式库: {deliv_path}")
    print(f"成员: {len(deliv)}")
    g_ea = _opt_float(gate, "min_excess_annual")
    g_dd = _opt_float(gate, "max_drawdown")
    g_sh = _opt_float(gate, "min_excess_sharpe")
    _dd_txt = f">={-g_dd:.4f}" if g_dd is not None else "不设门（仅记录）"
    _ea_txt = f">={g_ea:.4f}" if g_ea is not None else "不设门（仅记录）"
    _sh_txt = f">={g_sh:.2f}" if g_sh is not None else "不设门（仅记录）"
    print(f"engine_gate 生效口径: excess_annual{_ea_txt}  max_drawdown{_dd_txt}  "
          f"excess_sharpe{_sh_txt}  enforce_nav_gates={bool(gate.get('enforce_nav_gates', True))}")
    gap = _criteria_gap()
    print(f"判据覆盖: {len(_CRITERION_SOURCE)}/{len(STAGE_TWO_CRITERIA)}"
          f"（缺口: {gap or '无'}）")
    print()

    verdicts = [
        audit_member(fid, entry, cand.get(fid) or {}, prod=prod, gate=gate)
        for fid, entry in deliv.items()
    ]

    print("=" * 104)
    print("逐条体检")
    print("=" * 104)
    for d in verdicts:
        if not d["passed"]:
            head = "❌ 不合格"
        elif d["judged"]:
            head = "✅ 合格"
        else:
            head = "❔ 未测到"
        print(f"\n{head}  {d['fid']}")
        m = d["metrics"]
        ret_txt = (
            f"{d['val_retention']:.4f}({d['val_retention_src']})"
            if d["val_retention"] is not None
            else "未测到"
        )
        corr_txt = (
            f"{d['max_cs_corr']:.4f}({d['max_cs_corr_src']})"
            if d["max_cs_corr_measured"]
            else "未测到"
        )
        print(f"    train_ic={_dig(m, ('train_ic',))} icir={_dig(m, ('train_icir',))} "
              f"val_ic={_dig(m, ('val_ic',))} rho={_dig(m, ('mls_fmb', 'mean_rho'))} "
              f"k20={_dig(m, ('quantile_portfolio', 'tradable_depth_excess', 'k20'))} "
              f"max_corr={corr_txt} val_retention={ret_txt} n_days={m.get('n_days')}")
        for r in d["fails"]:
            print(f"    [引擎裁决] {r}")
        for r in d["st2"]:
            print(f"    [统计门槛] {r}")
        for r in d["notes"]:
            print(f"    [记录] {r}")

    bad = [d for d in verdicts if not d["passed"]]
    unjudged = [d for d in verdicts if d["passed"] and not d["judged"]]
    print("\n" + "=" * 104)
    print(f"结论：合格 {len(verdicts) - len(bad) - len(unjudged)} 个，"
          f"不合格 {len(bad)} 个，未测到 {len(unjudged)} 个（不作结论）")
    print("=" * 104)
    for d in bad:
        print(f"  撤销: {d['fid']}")
    for d in unjudged:
        print(f"  未测到（不撤销）: {d['fid']}")

    if gap and args.revoke:
        print(f"\n[ERR] 判据覆盖不全（缺 {gap}）：先补齐再 --revoke。")
        return 2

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
                "criteria": sorted(_CRITERION_SOURCE),
                "matched": len(STAGE_TWO_CRITERIA),
            }},
        )
        print(f"  [OK] 移出正式库 + candidate 降级 revoked_from_delivery: {d['fid']}")

    deliv_path.write_text(json.dumps(deliv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n正式库剩余成员: {len(deliv)} {list(deliv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
