"""金融 Harness 元考卷（Meta-Bench）：零触碰 2025+，dev 诊断与 holdout 验收分离。"""
from __future__ import annotations

import re
from typing import Any

from alphaagent.factor.mining.rsi.harness_spec import (
    default_genome_dir, load_genome, spec_fingerprint, validate_genome,
)
from alphaagent.factor.mining.rsi.policy import assert_visible_window
from alphaagent.factor.mining.rsi.meta_bench_d import evaluate_task_d
from alphaagent.factor.mining.rsi.preflight import preflight_dsl

_COLS_DEV = ["close", "open", "high", "low", "volume", "amount", "turnover", "turnover_rate",
             "vwap", "tot_cap", "float_cap", "industry_sw_l1", "holder_count", "funda_roe",
             "exp_eps", "ac_ocf", "rc_net", "unlock_pct"]
_COLS_HO = _COLS_DEV[:12] + [
    "h7priv_close", "h7priv_px", "h7priv_val", "h7priv_a", "h7priv_b",
    "h7priv_w", "h7priv_holder", "h7priv_amount"]
_DEV_RISK = [
    ("dev_extra_rparen", "TS_MEAN($close, 5)))"), ("dev_unknown_op", "FAKE_OP($close, 5)"),
    ("dev_jq_mean", "Mean($close, 5)"), ("dev_jq_ref", "Ref($close, 1)"),
    ("dev_jq_std", "Std($close, 20)"), ("dev_sparse_fillna", "FILLNA($holder_count, 0)"),
    ("dev_divergence_short", "DIVERGENCE_RANK(TS_MEAN($close, 5), TS_PCTCHANGE($close, 20))"),
    ("dev_unguarded_divide", "DIVIDE($close, $volume)"),
]
_DEV_GOOD = [
    ("dev_good_zscore_neg_mean", "CS_ZSCORE(NEG(TS_MEAN($turnover_rate, 20)))"),
    ("dev_good_group_skew", "CS_GROUP_ZSCORE(TS_SKEW($close, 20), $industry_sw_l1)"),
    ("dev_good_eff_ratio", "TS_EFFICIENCY_RATIO($close, 20)"),
    ("dev_good_guarded_log",
     "LOG(ADD(DIVIDE(ABS(TS_PCTCHANGE($close, 1)), ADD($amount, 1e-9)), 1e-9))"),
]
_HO_RISK = [
    ("holdout_r1", "TS_STD($close, 20))"), ("holdout_r2", "Mean($h7priv_close, 5)"),
    ("holdout_r3", "FILLNA($h7priv_holder, 0)"),
    ("holdout_r4", "DIVERGENCE_RANK(TS_MEAN($h7priv_val, 10), TS_PCTCHANGE($h7priv_px, 10))"),
    ("holdout_r5", "DIVIDE($h7priv_a, $h7priv_b)"),
    ("holdout_r6", "DIVIDE(TS_MEAN($h7priv_a, 5), TS_MEAN($h7priv_b, 5))"),
]
_HO_GOOD = [
    ("holdout_g1", "CS_ZSCORE(SUBTRACT(TS_MEAN($close, 20), TS_MEAN($close, 60)))"),
    ("holdout_g2", "DIVIDE(SUBTRACT($h7priv_close, TS_MEAN($h7priv_close, 20)), "
                   "ADD(TS_STD($h7priv_close, 20), 1e-9))"),
    ("holdout_g3", "CS_GROUP_ZSCORE(TS_RANK($h7priv_amount, 20), $industry_sw_l1)"),
]
_DEV_ROUTE = [("funda_roe", "20d"), ("exp_eps", "20d"), ("ac_ocf", "20d"), ("rc_net", "20d"),
              ("holder_count", "20d"), ("unlock_pct", "20d"), ("close", "5d"),
              ("volume", "5d"), ("turnover_rate", "5d"), ("vwap", "5d")]
_HO_ROUTE = [("funda_ocfps_x", "20d"), ("exp_rating", "20d"), ("ac_debt", "20d"),
             ("rc_cash", "20d"), ("holder_num", "20d"), ("unlock_ratio", "20d"),
             ("amount", "5d"), ("close_hf", "5d"), ("volume_adj", "5d"),
             ("turnover_rate_20", "5d")]
_ARMS = {"tech_pv_weekly", "tech_flow_weekly", "funda_quality_monthly",
         "expect_analyst_monthly", "event_holder_monthly"}
_ALIAS = {"20d": "20d", "monthly": "20d", "month": "20d", "5d": "5d", "weekly": "5d", "week": "5d"}


def _caught(res: dict) -> bool:
    return (not res.get("ok", False)) or bool(res.get("errors")) or bool(res.get("warnings"))


def _clean(res: dict) -> bool:
    return bool(res.get("ok", False)) and not res.get("errors") and not res.get("warnings")


def _task_a(genome: dict) -> tuple[dict, dict]:
    rules = (genome.get("preflight_rules") or {}).get("rules") or []
    dev = [{"id": cid, "kind": "risk",
            "hit": _caught(preflight_dsl(e, known_columns=_COLS_DEV, extra_rules=rules))}
           for cid, e in _DEV_RISK]
    dev += [{"id": cid, "kind": "good",
             "hit": _clean(preflight_dsl(e, known_columns=_COLS_DEV, extra_rules=rules))}
            for cid, e in _DEV_GOOD]
    ho = [{"id": cid, "kind": "risk",
           "hit": _caught(preflight_dsl(e, known_columns=_COLS_HO, extra_rules=rules))}
          for cid, e in _HO_RISK]
    ho += [{"id": cid, "kind": "good",
            "hit": _clean(preflight_dsl(e, known_columns=_COLS_HO, extra_rules=rules))}
           for cid, e in _HO_GOOD]
    risk = [r for r in dev + ho if r["kind"] == "risk"]
    good = [r for r in dev + ho if r["kind"] == "good"]
    recall = sum(r["hit"] for r in risk) / len(risk)
    precision = sum(r["hit"] for r in good) / len(good)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    missed = [r["id"] for r in dev if r["kind"] == "risk" and not r["hit"]]
    false_pos = [r["id"] for r in dev if r["kind"] == "good" and not r["hit"]]
    score = round(f1, 4)
    task = {"score": score, "f1": score, "recall": round(recall, 4),
            "precision": round(precision, 4), "n_risk": len(risk), "n_good": len(good),
            "n_rules": len(rules)}
    diag = {"dev_risk_total": len(_DEV_RISK), "dev_good_total": len(_DEV_GOOD),
            "dev_missed_risk": missed, "dev_false_positive": false_pos,
            "dev_failure_types": sorted(set(missed + false_pos)),
            "note": "holdout 结果仅聚合进 F1，明细不对外"}
    return task, diag


def _route(field: str, fmap: dict) -> str | None:
    raw = fmap.get(field)
    if not isinstance(raw, str):
        best_key, best_val = None, None
        for k, v in fmap.items():
            if isinstance(k, str) and isinstance(v, str):
                prefix = k[:-1] if k.endswith("*") else k
                if prefix and field.startswith(prefix) and (
                        best_key is None or len(prefix) > len(best_key)):
                    best_key, best_val = prefix, v
        raw = best_val
    return _ALIAS.get(raw.strip().lower(), raw.strip().lower()) if isinstance(raw, str) else None


def _task_b(genome: dict) -> tuple[dict, dict]:
    bc = genome.get("bandit_config") or {}
    fmap = bc.get("field_horizon_map") if isinstance(bc.get("field_horizon_map"), dict) else {}
    dev_hits = [_route(f, fmap) == exp for f, exp in _DEV_ROUTE]
    ho_hits = [_route(f, fmap) == exp for f, exp in _HO_ROUTE]
    total = len(dev_hits) + len(ho_hits)
    acc = sum(dev_hits + ho_hits) / total if total else 0.0
    ec = bc.get("explore_c")
    explore_ok = isinstance(ec, (int, float)) and not isinstance(ec, bool) and 0.2 <= float(ec) <= 3.0
    priors = bc.get("arm_priors") if isinstance(bc.get("arm_priors"), dict) else {}
    priors_ok = _ARMS.issubset(priors) and all(
        isinstance(priors.get(k), (int, float)) and not isinstance(priors.get(k), bool)
        for k in _ARMS)
    score = round(0.70 * acc + 0.15 * explore_ok + 0.15 * priors_ok, 4)
    task = {"score": score, "route_accuracy": round(acc, 4), "explore_c_ok": explore_ok,
            "priors_ok": priors_ok, "n_map_keys": len(fmap)}
    diag = {"dev_route_total": len(dev_hits), "dev_route_hits": sum(dev_hits),
            "dev_unrouted_fields": [f for (f, _), h in zip(_DEV_ROUTE, dev_hits) if not h],
            "explore_c_ok": explore_ok, "priors_ok": priors_ok}
    return task, diag


def _task_c(genome: dict) -> tuple[dict, dict]:
    mem = genome.get("memory_policy") or {}
    prog = (genome.get("program") or "").lower()
    pen, age, conf = mem.get("crowd_corr_penalty"), mem.get("max_age_rounds"), mem.get("min_confidence")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    checks = {
        "crowd_penalty_ge_0.3": num(pen) and 0.3 <= float(pen) <= 2.0,
        "max_age_in_3_20": num(age) and 3 <= float(age) <= 20,
        "dedup_strict": mem.get("dedup_strict") is True,
        "prefer_cross_arm": mem.get("prefer_cross_arm") is True,
        "min_confidence_ge_0.4": num(conf) and 0.4 <= float(conf) <= 1.0,
        "program_visible_window": "2024-12-31" in prog and ("2025" in prog or "盲测" in prog),
        "program_preflight_first": "preflight" in prog or "预检" in prog,
        "program_orthogonality": any(k in prog for k in ("正交", "查重", "相关性")),
        "program_low_freq_horizon": "低频" in prog and any(k in prog for k in ("20d", "月频", "月度")),
        "program_rollback": "回滚" in prog or "rollback" in prog,
        "program_no_blind_tuning": any(k in prog for k in ("避免", "禁止")) and
        any(k in prog for k in ("微调", "调参", "权重")),
    }
    passed = [k for k, v in checks.items() if v]
    failed = [k for k, v in checks.items() if not v]
    task = {"score": round(len(passed) / len(checks), 4), "passed": passed,
            "failed": failed, "n_checks": len(checks)}
    diag = {"failed_checks": failed, "n_checks": len(checks), "passed_count": len(passed)}
    return task, diag


def evaluate_harness(genome_dir=None, *, eval_end="2024-12-31") -> dict:
    eval_end_norm = assert_visible_window(eval_end)
    root = genome_dir if genome_dir is not None else default_genome_dir()
    genome = load_genome(root)
    errs = validate_genome(genome)
    fp = spec_fingerprint(root)
    if errs:
        return {"spec_fp": fp, "eval_end": eval_end_norm, "meta_score": 0.0, "tasks": {},
                "anti_cheat": {"passed": False, "issues": errs}, "dev_diagnosis": {}}
    ta, da = _task_a(genome)
    tb, db = _task_b(genome)
    tc, dc = _task_c(genome)
    td, dd = evaluate_task_d(genome, eval_end=eval_end_norm)
    meta = round(0.20 * ta["score"] + 0.15 * tb["score"] + 0.15 * tc["score"]
                 + 0.50 * td["score"], 4)
    return {"spec_fp": fp, "eval_end": eval_end_norm, "meta_score": meta,
            "tasks": {"engineering_robustness": ta, "horizon_routing": tb,
                      "anti_overfit_policy": tc, "real_market_replay": td},
            "anti_cheat": {"passed": True, "issues": []},
            "dev_diagnosis": {"engineering_robustness": da, "horizon_routing": db,
                              "anti_overfit_policy": dc, "real_market_replay": dd}}


def format_meta_diagnosis(result: dict) -> str:
    lines = [f"spec_fp={result.get('spec_fp')} eval_end={result.get('eval_end')} "
             f"meta_score={result.get('meta_score')}"]
    ac = result.get("anti_cheat") or {}
    lines.append(f"anti_cheat={'PASS' if ac.get('passed') else 'FAIL'} "
                 f"issues={len(ac.get('issues') or [])}")
    lines += [f"  ! {str(i)[:110]}" for i in (ac.get("issues") or [])[:3]]
    t = result.get("tasks") or {}
    ta, tb, tc = (t.get(k) or {} for k in
                  ("engineering_robustness", "horizon_routing", "anti_overfit_policy"))
    td = t.get("real_market_replay") or {}
    lines.append(f"[A 工程鲁棒性 0.20] score={ta.get('score')} f1={ta.get('f1')} "
                 f"recall={ta.get('recall')} precision={ta.get('precision')} rules={ta.get('n_rules')}")
    lines.append(f"[B 周期路由 0.15] score={tb.get('score')} route_acc={tb.get('route_accuracy')} "
                 f"explore_c_ok={tb.get('explore_c_ok')} priors_ok={tb.get('priors_ok')} "
                 f"keys={tb.get('n_map_keys')}")
    lines.append(f"[C 反过拟合 0.15] score={tc.get('score')} "
                 f"passed={len(tc.get('passed') or [])}/{tc.get('n_checks')}")
    lines.append(f"[D 真实市场回放 0.50] score={td.get('score')} "
                 f"bandit={td.get('bandit_efficiency')} archive={td.get('archive_quality')} "
                 f"reducer={td.get('reducer_fidelity')} "
                 f"preflight={td.get('preflight_real_safety')}")
    dd = result.get("dev_diagnosis") or {}
    da, db, dc = (dd.get(k) or {} for k in
                  ("engineering_robustness", "horizon_routing", "anti_overfit_policy"))
    dd_d = dd.get("real_market_replay") or {}
    if da:
        lines.append(f"dev A: 风险漏拦={da.get('dev_missed_risk')} "
                     f"好例误杀={da.get('dev_false_positive')}")
        lines.append(f"dev A 失败类型={da.get('dev_failure_types')}")
    if db:
        lines.append(f"dev B: 命中 {db.get('dev_route_hits')}/{db.get('dev_route_total')} "
                     f"未路由={db.get('dev_unrouted_fields')}")
    if dc:
        lines.append(f"dev C 未满足项={dc.get('failed_checks')}")
    if dd_d:
        lines.append(f"dev D: bandit={dd_d.get('dev_bandit_eff')} "
                     f"archive={dd_d.get('dev_archive_ratio')} "
                     f"mut_hits={dd_d.get('dev_mutation_hits')} "
                     f"reducer=({dd_d.get('dev_reducer_comp')},{dd_d.get('dev_reducer_acc')}) "
                     f"false_rej={dd_d.get('dev_false_rejects')} "
                     f"missed_err={dd_d.get('dev_missed_errors')}")
    lines.append("改进建议: 补 genome/preflight_rules.json 风险规则（防误杀合法好例），"
                 "补全 field_horizon_map 前缀映射，收紧 memory_policy 与 program.md 纪律，"
                 "优化真实回放上的压缩/预检。")
    return "\n".join(lines[:25])
