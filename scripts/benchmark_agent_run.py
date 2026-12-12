#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AlphaAgent 挖掘质量与效率评分卡（Scorecard）CLI 工具。

用法示例：
    # 1. 查看单个已完成 run 的质量与漏斗评分卡
    python scripts/benchmark_agent_run.py --run <run_id>

    # 2. 横向对比两个 run（改动前 vs 改动后）
    python scripts/benchmark_agent_run.py --compare <run_id_A> <run_id_B>

    # 3. 列出最近 runs 并按过线率/吞吐排序
    python scripts/benchmark_agent_run.py --list 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PROJECT_ROOT / "logs" / "factor_mining" / "ui"

from alphaagent.factor.mining.bench.compare import compare_scorecards as _bench_compare
from alphaagent.factor.mining.run_metrics import generate_scorecard


def _pct_text(value: Any) -> str:
    """率类读数缺值时印 `N/A`，不许印成 `0.0%`（纪律 218）。

    LM/LX 修完后 `gate_survival_pct` 在「实盘门一次都没跑」时是 `None`（分母为 0），
    而这些字段此前一律 `{:.1f}%` 直出 ⇒ 要么崩在 `None` 上，要么把「没读数」印成「零」。
    """
    return f"{float(value):.1f}%" if isinstance(value, (int, float)) else "N/A"


def _pct_of(block: dict[str, Any], key: str, scale: float = 100.0) -> str:
    """比例读数（0~1）渲染成百分比；缺值印 `N/A`（`None * 100` 会直接抛 TypeError）。"""
    val = _metric_num(block, key, scale)
    return f"{val:.1f}%" if val is not None else "N/A"


# 缺陷 ML（§70.222）：`compute_utilization = min(1.0, tool_min/wall_min)` 把「工具耗时是
# 墙钟的 2.5 倍（并行调用）」印成「用满 100%」。写侧已改用 `tool_time_ratio`（不夹取），
# 存量 scorecard 仍只有旧键 ⇒ 读侧按「新键优先、旧键兜底」取，两个名字都缺才印 N/A。
_TOOL_TIME_KEYS: tuple[str, ...] = ("tool_time_ratio", "compute_utilization")


def _first_num(block: dict[str, Any], keys: tuple[str, ...], scale: float = 1.0) -> float | None:
    for k in keys:
        val = _metric_num(block, k, scale)
        if val is not None:
            return val
    return None


def _pct_of_any(block: dict[str, Any], keys: tuple[str, ...], scale: float = 100.0) -> str:
    val = _first_num(block, keys, scale)
    return f"{val:.1f}%" if val is not None else "N/A"


def _load_or_gen_scorecard(run_id: str) -> dict[str, Any] | None:
    run_dir = LOG_ROOT / run_id
    if not run_dir.is_dir():
        print(f"错误: 未找到 run 目录 {run_dir}", file=sys.stderr)
        return None
    sc_file = run_dir / "scorecard.json"
    if sc_file.is_file():
        try:
            return json.loads(sc_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return generate_scorecard(run_id, run_dir)


def print_scorecard(sc: dict[str, Any]) -> None:
    run_id = sc.get("run_id", "?")
    created_at = sc.get("created_at", "")[:19]
    sm = sc.get("summary", {})
    fn = sc.get("funnel", {})
    cg = sc.get("cognition", {})
    gf = sc.get("gate_failure_reasons", {})
    sf = sc.get("stage_one_failure_reasons", {})
    oos = sc.get("oos_retention", {})

    print("=" * 68)
    print(f"【AlphaAgent 挖掘 Run 评分卡】 Run ID: {run_id} ({created_at})")
    print("=" * 68)

    print("\n1. 产出效率 (Efficiency)")
    print(f"  - 评估吞吐:          {_cell(_metric_num(sm, 'eval_throughput'), 'num')} eval/min")
    print(f"  - 墙钟耗时:          {_cell(_metric_num(sm, 'wall_time_minutes'), 'num')} min")
    print(f"  - 工具耗时/墙钟:     {_pct_of_any(sm, _TOOL_TIME_KEYS)} (>100% = 并行工具调用)")
    print(f"  - LLM 缓存命中率:    {_pct_of(sm, 'cache_hit_rate')}")
    print(f"  - Token 转化效率:    {_cell(_metric_num(sm, 'token_factor_yield'), 'num')} 候选因子 / 100k Token（输入+输出，与 bench 的 cost_per_candidate_k_tokens 同源）")
    print(f"  - 语法自愈成功率:    {_pct_of(sm, 'valid_attempt_ratio')}")

    print("\n2. 质量漏斗转化 (Quality Funnel)")
    u_eval = _cell(_metric_num(fn, "unique_train_evaluated"), "int")
    cand = _cell(_metric_num(fn, "candidate_stored"), "int")
    prod = _cell(_metric_num(fn, "production_stored"), "int")
    s1_yield = _metric_num(fn, "stage_one_yield_pct")
    g_surv = _metric_num(fn, "gate_survival_pct")
    print(f"  - 独特尝试训练:      {u_eval} 次")
    print(f"  - 入候选池:          {cand} 个 (海选过线率: {_pct_text(s1_yield)})")
    print(f"  - 晋升正式库:        {prod} 个 (实盘存活率: {_pct_text(g_surv)})")
    print(f"  - 决策断层 (未提交): {fn.get('unsubmitted_promising', 0)} 个训练海选过线的因子没提交"
          f"（口径=train_screen，只到海选线，不等于通过交付门；同一 run 的"
          f"「未交付过线率」用的是评估 passed 那条链，两个数不可混读）")
    print(f"  - 近海选线因子数:    {fn.get('near_miss_count', 0)} 个 (差临门一脚)")
    # 缺陷 PH / §70.298：`fn.get('overfit_suspected')` 修前是布尔量，而它可能根本算不出来
    # （真语料 68/174 个 run 一条 train/val 都配不上，其中 59 个验证窗一次都没评过）。
    # 「没审到」印 `—（未审计到）`，与「审过且干净」分开（纪律 221/243/403）。
    _ofv = fn.get("overfit_suspected")
    if _ofv is None and "overfit_suspected" not in fn:
        # 存量 scorecard.json（§70.298 之前生成）连这个键都没有 —— 不许当成「无嫌疑」。
        _of_txt = "N/A（旧评分卡无此读数，重算 scorecard 即得三态）"
    elif _ofv is None:
        _of_txt = (
            f"—（未审计到：status={fn.get('overfit_status') or 'unknown'}，"
            f"配对 {_cell(_metric_num(fn, 'overfit_audited'), 'int')} / "
            f"训练表达式 {_cell(_metric_num(fn, 'overfit_train_evaluated'), 'int')}，"
            f"val 表达式 {_cell(_metric_num(fn, 'overfit_val_evaluated'), 'int')}）"
        )
    elif _ofv:
        _of_txt = (
            f"是 [!] (存在方向反转或衰减>90%；配对 "
            f"{_cell(_metric_num(fn, 'overfit_audited'), 'int')} 条，"
            f"覆盖率 {_pct_text(_metric_num(fn, 'overfit_coverage_pct'))})"
        )
    else:
        _of_txt = (
            f"否 [OK] (审计了 {_cell(_metric_num(fn, 'overfit_audited'), 'int')} 条配对，"
            f"覆盖率 {_pct_text(_metric_num(fn, 'overfit_coverage_pct'))})"
        )
    print(f"  - 样本外过拟合嫌疑:  {_of_txt}")
    med_ret = oos.get("median_ic_retention")
    ret_str = f"{(med_ret * 100):.1f}%" if med_ret is not None else "N/A"
    print(f"  - OOS 样本外保留比:  {ret_str} (样本数={oos.get('matched_count', 0)})")

    print("\n3. 认知与对账 (Cognition & Prediction)")
    p_conf = cg.get("prediction_confirmed", 0)
    p_contra = cg.get("prediction_contradicted", 0)
    p_ratio = cg.get("confirmed_ratio_pct")
    ratio_str = f"{p_ratio:.1f}%" if p_ratio is not None else "N/A"
    print(f"  - 预测对账证实率:    {ratio_str} ({p_conf} 证实 / {p_contra} 证伪 / {cg.get('prediction_partial', 0)} 部分吻合)")
    # 缺陷 MI / §70.219：`cg.get(..., 0)` 会把「消融一次都没跑过」印成「+0 增益 / 0 损毁」。
    # 缺值印 `未测量`，与「测过且为 0」分开（纪律 221/243）。
    _abl_src = cg.get("ablation_source")
    if cg.get("ablation_added_value") is None:
        print(f"  - 消融复合算子增益:  未测量（source={_abl_src or 'unknown'}）")
    else:
        print(
            f"  - 消融复合算子增益:  +{cg.get('ablation_added_value')} 增益 / "
            f"-{cg.get('ablation_destroyed_value')} 损毁 / {cg.get('ablation_flipped_signal')} 信号反转"
        )

    print(f"  - 撞已知死路率:      {_pct_of(cg, 'dup_dead_end_rate')}")

    if gf:
        print("\n4. 实盘 Engine Gate 拦截归因 (Why Failed)")
        for reason, count in sorted(gf.items(), key=lambda kv: -kv[1]):
            print(f"  - [{reason:<20}] 拦截 {count} 次")
    if sf:
        print("\n5. 海选 Stage One 拦截归因")
        for reason, count in sorted(sf.items(), key=lambda kv: -kv[1]):
            print(f"  - [{reason:<20}] 拦截 {count} 次")
    print("=" * 68)


def _metric_num(block: dict[str, Any], key: str, scale: float = 1.0) -> float | None:
    """取一个数值读数；缺键 / `None` / 非数值一律返回 `None`（不冒充 0，纪律 218）。"""
    if not isinstance(block, dict):
        return None
    raw = block.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw) * scale
    except (TypeError, ValueError):
        return None
    return val if val == val else None  # NaN ⇒ 未知


def _cell(value: float | None, kind: str) -> str:
    """把一个读数渲染成表格单元格；缺值印 `N/A`，绝不印成 0。"""
    if value is None:
        return "N/A"
    if kind == "pct":
        return f"{value:.1f}%"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.2f}"


def _delta_text(delta: float | None, kind: str, lower_is_better: bool) -> str:
    """变动列：**单位必须跟着量走**。

    百分比类读数相减得到的是**百分点**，印成 `+10.8%` 会被读成相对提升（纪律 218 同族：
    单位错比缺值更贵）。`None` ⇒ `N/A`。
    """
    if delta is None:
        return "N/A"
    if round(delta, 4) == 0:
        return "="
    good = (delta < 0) if lower_is_better else (delta > 0)
    tag = "[+]" if good else "[-]"
    body = f"{delta:+.2f}pp" if kind == "pct" else (f"{delta:+.0f}" if kind == "int" else f"{delta:+.2f}")
    return f"{body} {tag}"


def _comparability_line(sc_a: dict[str, Any], sc_b: dict[str, Any]) -> tuple[str, str]:
    """「这两个 run 能不能同表比」——**不再由本脚本自行回答**（纪律 239）。

    同一个问题在 `bench/compare.py::_config_compare` 已有一份判据（缺陷 ME / §70.215），
    本脚本此前**完全不判口径**，直接把两个 run 的读数相减并印 `[+]`/`[-]`——跨口径
    （report vs technical、spec 改版）的对比会被读成「改动有效」。

    返回 `(证据行, 状态)`，状态 ∈ `match`（身份全等）/ `partial`（可比轴相等但有的轴没有
    证据——纪律 240：未知 ≠ 不同，仍允许相减但必须标注）/ `mismatch`（有证据且不同）/
    `unknown`（两侧都没有任何证据）/ `error`（判据故障）。
    """
    try:
        diff = _bench_compare(sc_b, sc_a)
    except Exception as exc:  # noqa: BLE001 — 判据故障不许静默当成"可比"
        return f"配置判据: 不可用（{type(exc).__name__}: {exc}）", "error"
    ident = diff.get("config_identity") or {}
    axes = " | 可比轴={} 不一致轴={} 未知轴={}".format(
        ",".join(ident.get("comparable_axes") or []) or "-",
        ",".join(ident.get("mismatched_axes") or []) or "-",
        ",".join(ident.get("unknown_axes") or []) or "-",
    )
    matched = bool(ident.get("matched"))
    known = bool(ident.get("known"))
    if matched and known:
        state, verdict = "match", "可比"
    elif matched:
        state, verdict = "partial", "可比（部分轴未知）"
    elif known:
        state, verdict = "mismatch", "口径不同"
    else:
        state, verdict = "unknown", "口径未知（两侧都无身份证据）"
    return f"配置判据: {ident.get('reason', 'unknown')}（{verdict}）{axes}", state


def compare_scorecards(sc_a: dict[str, Any], sc_b: dict[str, Any]) -> None:
    id_a = sc_a.get("run_id", "Run-A")[:10]
    id_b = sc_b.get("run_id", "Run-B")[:10]
    sm_a, sm_b = sc_a.get("summary") or {}, sc_b.get("summary") or {}
    fn_a, fn_b = sc_a.get("funnel") or {}, sc_b.get("funnel") or {}
    cg_a, cg_b = sc_a.get("cognition") or {}, sc_b.get("cognition") or {}

    print("=" * 72)
    print(f"【AlphaAgent 性能与质量双 Run 横向对比】 {id_a} vs {id_b}")
    print("=" * 72)
    caliber_line, caliber_state = _comparability_line(sc_a, sc_b)
    print(f"  {caliber_line}")
    delta_allowed = caliber_state in ("match", "partial")
    if caliber_state == "partial":
        print("  [~] 部分轴无证据：变动列照给，但只对有证据的那几轴成立")
    elif not delta_allowed:
        print("  [!] 口径不可比 ⇒ 变动列不给方向（跨口径相减不是「提升」）")
    fmt_row = f"  {'{:<28}':<28} | {'{:<16}':<16} | {'{:<16}':<16} | {'{:<10}'}"

    print(fmt_row.format("度量指标", f"Run-A ({id_a})", f"Run-B ({id_b})", "变动/提升"))
    print("-" * 78)

    metrics_to_comp = [
        ("评估吞吐 (eval/min)", _metric_num(sm_a, "eval_throughput"), _metric_num(sm_b, "eval_throughput"), False, "num"),
        ("墙钟总时长 (min)", _metric_num(sm_a, "wall_time_minutes"), _metric_num(sm_b, "wall_time_minutes"), True, "num"),
        ("工具耗时/墙钟 (%)", _first_num(sm_a, _TOOL_TIME_KEYS, 100.0), _first_num(sm_b, _TOOL_TIME_KEYS, 100.0), False, "pct"),
        ("Token 因子转化率", _metric_num(sm_a, "token_factor_yield"), _metric_num(sm_b, "token_factor_yield"), False, "num"),
        ("语法自愈率 (%)", _metric_num(sm_a, "valid_attempt_ratio", 100.0), _metric_num(sm_b, "valid_attempt_ratio", 100.0), False, "pct"),
        ("海选过线率 (%)", _metric_num(fn_a, "stage_one_yield_pct"), _metric_num(fn_b, "stage_one_yield_pct"), False, "pct"),
        ("实盘 Gate 存活率 (%)", _metric_num(fn_a, "gate_survival_pct"), _metric_num(fn_b, "gate_survival_pct"), False, "pct"),
        ("正式库产出数", _metric_num(fn_a, "production_stored"), _metric_num(fn_b, "production_stored"), False, "int"),
        ("候选池产出数", _metric_num(fn_a, "candidate_stored"), _metric_num(fn_b, "candidate_stored"), False, "int"),
        ("预测证实率 (%)", _metric_num(cg_a, "confirmed_ratio_pct"), _metric_num(cg_b, "confirmed_ratio_pct"), False, "pct"),
        ("撞死路率 (%)", _metric_num(cg_a, "dup_dead_end_rate", 100.0), _metric_num(cg_b, "dup_dead_end_rate", 100.0), True, "pct"),
    ]

    for label, val_a, val_b, lower_is_better, kind in metrics_to_comp:
        val_a_s = _cell(val_a, kind)
        val_b_s = _cell(val_b, kind)
        if not delta_allowed:
            chg = "口径未知" if caliber_state in ("unknown", "error") else "不可比"
        elif val_a is None or val_b is None:
            chg = "N/A"
        else:
            chg = _delta_text(val_b - val_a, kind, lower_is_better)
        print(fmt_row.format(label, val_a_s, val_b_s, chg))
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="AlphaAgent Run Scorecard & Benchmark CLI")
    parser.add_argument("--run", type=str, help="单个 run_id")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="横向对比两个 run_id")
    parser.add_argument("--list", type=int, default=0, help="列出最近 N 个 run 并概要评分")
    args = parser.parse_args()

    if args.compare:
        sc_a = _load_or_gen_scorecard(args.compare[0])
        sc_b = _load_or_gen_scorecard(args.compare[1])
        if not sc_a or not sc_b:
            return 1
        compare_scorecards(sc_a, sc_b)
        return 0

    if args.run:
        sc = _load_or_gen_scorecard(args.run)
        if not sc:
            return 1
        print_scorecard(sc)
        return 0

    if args.list > 0:
        if not LOG_ROOT.is_dir():
            print("未找到日志目录", file=sys.stderr)
            return 1
        run_dirs = sorted([d for d in LOG_ROOT.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)[:args.list]
        header = f"{'Run ID':<14} | {'时间':<16} | {'吞吐':<10} | {'尝试':<6} | {'候选':<6} | {'正式':<6} | {'Gate%':<8}"
        print(header)
        print("-" * len(header))
        for d in run_dirs:
            sc = _load_or_gen_scorecard(d.name)
            if not sc:
                continue
            sm = sc.get("summary") or {}
            fn = sc.get("funnel") or {}
            # 每个格子都过缺值守卫：`.get(k, 0)` / `{:.2f}` 直出遇到 `None` 会崩或印成零（纪律 218）
            throughput = _metric_num(sm, "eval_throughput")
            thr_s = f"{throughput:.2f}/m" if throughput is not None else "N/A"
            print(f"{d.name:<14} | {sc.get('created_at','')[:16]:<16} | {thr_s:<10} | "
                  f"{_cell(_metric_num(fn, 'unique_train_evaluated'), 'int'):<6} | "
                  f"{_cell(_metric_num(fn, 'candidate_stored'), 'int'):<6} | "
                  f"{_cell(_metric_num(fn, 'production_stored'), 'int'):<6} | "
                  f"{_pct_text(fn.get('gate_survival_pct'))}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
