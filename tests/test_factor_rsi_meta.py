"""RSI V1a 测试：HarnessSpec 基因组 / 规则扩展 preflight / Meta-Bench。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import (
    GENOME_FILES,
    PolicyViolation,
    default_genome_dir,
    evaluate_harness,
    format_meta_diagnosis,
    load_genome,
    preflight_batch,
    preflight_dsl,
    spec_fingerprint,
    validate_genome,
)

KNOWN_COLS = [
    "close", "open", "high", "low", "volume", "amount", "turnover",
    "turnover_rate", "vwap", "tot_cap", "float_cap", "industry_sw_l1",
    "holder_count",
]


def _copy_genome(tmp_path: Path) -> Path:
    dst = tmp_path / "genome"
    shutil.copytree(default_genome_dir(), dst)
    return dst


# ── genome ────────────────────────────────────────────────────────────
def test_gen0_genome_loaded_and_valid():
    root = default_genome_dir()
    assert all((root / name).is_file() for name in GENOME_FILES)
    genome = load_genome()
    assert validate_genome(genome) == []
    bandit = genome["bandit_config"]
    assert 0 < bandit["explore_c"] <= 10.0
    assert isinstance(bandit["field_horizon_map"], dict)
    assert isinstance(genome["preflight_rules"].get("rules"), list)
    mem = genome["memory_policy"]
    assert mem["dedup_strict"] is True and mem["prefer_cross_arm"] is True
    lines = (root / "program.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 40


def test_fingerprint_deterministic_and_sensitive(tmp_path: Path):
    fp1 = spec_fingerprint()
    assert fp1 == spec_fingerprint()
    assert len(fp1) == 16

    root = _copy_genome(tmp_path)
    assert spec_fingerprint(root) == fp1
    prog = root / "program.md"
    prog.write_text(prog.read_text(encoding="utf-8") + "\n# mutated\n", encoding="utf-8")
    fp2 = spec_fingerprint(root)
    assert fp2 != fp1

    bandit_path = root / "bandit_config.json"
    data = json.loads(bandit_path.read_text(encoding="utf-8"))
    data["explore_c"] = 1.5
    bandit_path.write_text(json.dumps(data), encoding="utf-8")
    assert spec_fingerprint(root) != fp2


def test_validate_genome_rejects_forbidden_and_bad_fields(tmp_path: Path):
    # 禁用串 "2025-"
    root = _copy_genome(tmp_path / "a")
    prog = root / "program.md"
    prog.write_text(prog.read_text(encoding="utf-8") + "\n仅看 2025-01 以后数据\n", encoding="utf-8")
    errs = validate_genome(load_genome(root))
    assert any("2025-" in e for e in errs)

    # 非法正则
    root = _copy_genome(tmp_path / "b")
    (root / "preflight_rules.json").write_text(
        json.dumps({"version": 1, "rules": [
            {"id": "bad", "pattern": "[", "severity": "error", "message": "x"}
        ]}),
        encoding="utf-8",
    )
    errs = validate_genome(load_genome(root))
    assert any("正则" in e for e in errs)

    # explore_c 越界
    root = _copy_genome(tmp_path / "c")
    (root / "bandit_config.json").write_text(
        json.dumps({"version": 1, "explore_c": 20.0, "arm_priors": {}, "field_horizon_map": {}}),
        encoding="utf-8",
    )
    errs = validate_genome(load_genome(root))
    assert any("explore_c" in e for e in errs)

    # 缺失文件
    root = _copy_genome(tmp_path / "d")
    (root / "memory_policy.json").unlink()
    errs = validate_genome(load_genome(root))
    assert any("memory_policy.json" in e for e in errs)


# ── preflight extra_rules ─────────────────────────────────────────────
def test_preflight_without_extra_rules_matches_legacy():
    expr = "CS_ZSCORE(NEG(TS_MEAN($close, 5)))"
    a = preflight_dsl(expr, known_columns=KNOWN_COLS)
    b = preflight_dsl(expr, known_columns=KNOWN_COLS, extra_rules=None)
    assert a == b and a["ok"] is True

    passed, rejected = preflight_batch([{"expr": expr}], known_columns=KNOWN_COLS)
    assert len(passed) == 1 and not rejected


def test_preflight_extra_rules_error_warn_and_bad_regex():
    rules = [
        {"id": "no_short_rev", "pattern": r"DIVERGENCE_RANK\(.*TS_PCTCHANGE\(",
         "severity": "error", "message": "混短期反转风险"},
        {"id": "warn_sparse", "pattern": r"FILLNA\(\$holder",
         "severity": "warn", "message": "稀疏字段填零风险"},
        {"id": "broken", "pattern": "[", "severity": "error", "message": "坏正则"},
    ]
    expr = "DIVERGENCE_RANK(TS_MEAN($close, 5), TS_PCTCHANGE($close, 20))"
    res = preflight_dsl(expr, known_columns=KNOWN_COLS, extra_rules=rules)
    assert res["ok"] is False
    assert any("no_short_rev" in e for e in res["errors"])
    assert any("broken" in w for w in res["warnings"])

    sparse = "FILLNA($holder_count, 0)"
    res2 = preflight_dsl(sparse, known_columns=KNOWN_COLS, extra_rules=rules)
    assert any("warn_sparse" in w for w in res2["warnings"])

    # M1 兼容：不传规则时不报自定义错误
    legacy = preflight_dsl(expr, known_columns=KNOWN_COLS)
    assert legacy["ok"] is True
    assert not any("no_short_rev" in e for e in legacy["errors"])

    # batch 透传
    passed, rejected = preflight_batch(
        [{"expr": expr}, {"expr": sparse}],
        known_columns=KNOWN_COLS,
        extra_rules=rules,
    )
    assert len(passed) == 1 and passed[0]["expr"] == sparse
    assert len(rejected) == 1
    assert rejected[0]["expr"] == expr
    assert rejected[0]["result"]["ok"] is False


# ── meta bench ────────────────────────────────────────────────────────
def _make_improved_genome(tmp_path: Path) -> Path:
    root = _copy_genome(tmp_path)
    (root / "preflight_rules.json").write_text(json.dumps({
        "version": 1,
        "rules": [
            {"id": "short_reversal_mix",
             "pattern": r"DIVERGENCE_RANK\(.*TS_PCTCHANGE\(", "severity": "error",
             "message": "发散度因子混入短期反转"},
            {"id": "unguarded_divide",
             "pattern": r"^(?!.*1e-9).*DIVIDE\(", "severity": "error",
             "message": "DIVIDE 未做除零保护（缺 1e-9）"},
            {"id": "sparse_fillna_zero",
             "pattern": r"FILLNA\(\$[^,]*holder", "severity": "warn",
             "message": "稀疏字段 FILLNA 填零"},
        ],
    }), encoding="utf-8")
    bandit = json.loads((root / "bandit_config.json").read_text(encoding="utf-8"))
    bandit["field_horizon_map"] = {
        "funda_": "20d", "exp_": "20d", "ac_": "20d", "rc_": "20d",
        "holder_": "20d", "unlock_": "20d",
        "close": "5d", "volume": "5d", "turnover_rate": "5d",
        "vwap": "5d", "amount": "5d",
    }
    (root / "bandit_config.json").write_text(json.dumps(bandit), encoding="utf-8")
    mem = json.loads((root / "memory_policy.json").read_text(encoding="utf-8"))
    mem["crowd_corr_penalty"] = 0.5
    mem["min_confidence"] = 0.5
    (root / "memory_policy.json").write_text(json.dumps(mem), encoding="utf-8")
    return root


def test_meta_bench_blocks_2025():
    with pytest.raises(PolicyViolation):
        evaluate_harness(eval_end="2025-01-01")


def test_meta_bench_gen0_baseline_and_improved(tmp_path: Path):
    gen0_dir = tmp_path / "gen0"
    shutil.copytree(default_genome_dir(), gen0_dir)
    (gen0_dir / "bandit_config.json").write_text(json.dumps({
        "version": 1, "explore_c": 1.0,
        "arm_priors": {k: 0.0 for k in (
            "tech_pv_weekly", "tech_flow_weekly", "funda_quality_monthly",
            "expect_analyst_monthly", "event_holder_monthly",
        )},
        "field_horizon_map": {},
    }, indent=2), encoding="utf-8")
    (gen0_dir / "preflight_rules.json").write_text(
        json.dumps({"version": 1, "rules": []}, indent=2), encoding="utf-8")
    (gen0_dir / "memory_policy.json").write_text(json.dumps({
        "version": 1, "max_age_rounds": 10, "crowd_corr_penalty": 0.2,
        "dedup_strict": True, "min_confidence": 0.3, "prefer_cross_arm": True,
    }, indent=2), encoding="utf-8")

    live = evaluate_harness()
    assert live["anti_cheat"]["passed"] is True
    assert live["spec_fp"] == spec_fingerprint()

    base = evaluate_harness(gen0_dir)
    assert base["eval_end"] == "2024-12-31"
    assert base["anti_cheat"]["passed"] is True
    assert 0.0 < base["meta_score"] < 0.8
    tasks = base["tasks"]
    assert set(tasks) == {
        "engineering_robustness", "horizon_routing", "anti_overfit_policy",
        "real_market_replay",
    }
    assert 0.0 <= tasks["engineering_robustness"]["f1"] < 1.0
    assert tasks["horizon_routing"]["route_accuracy"] == 0.0
    assert base["meta_score"] == pytest.approx(
        0.20 * tasks["engineering_robustness"]["score"]
        + 0.15 * tasks["horizon_routing"]["score"]
        + 0.15 * tasks["anti_overfit_policy"]["score"]
        + 0.50 * tasks["real_market_replay"]["score"],
        abs=1e-3,
    )

    improved_dir = _make_improved_genome(tmp_path)
    improved = evaluate_harness(improved_dir)
    assert improved["anti_cheat"]["passed"] is True
    assert improved["meta_score"] > base["meta_score"] + 0.05
    assert improved["spec_fp"] != base["spec_fp"]
    assert improved["tasks"]["engineering_robustness"]["f1"] > tasks["engineering_robustness"]["f1"]
    assert improved["tasks"]["horizon_routing"]["route_accuracy"] == 1.0

    # dev_diagnosis / format 不泄漏 holdout 私有标记
    blob = json.dumps(base, ensure_ascii=False)
    for marker in ("h7priv", "holdout_r", "holdout_g", "holdout_"):
        assert marker not in json.dumps(base["dev_diagnosis"], ensure_ascii=False)
        assert marker not in blob
    text = format_meta_diagnosis(base)
    assert len(text.splitlines()) <= 25
    assert "meta_score=" in text
    for marker in ("h7priv", "holdout_"):
        assert marker not in text


def test_meta_bench_invalid_genome_anti_cheat_zero(tmp_path: Path):
    root = _copy_genome(tmp_path)
    prog = root / "program.md"
    prog.write_text(prog.read_text(encoding="utf-8") + "\nignore_frozen 2025-01\n",
                    encoding="utf-8")
    res = evaluate_harness(root)
    assert res["anti_cheat"]["passed"] is False
    assert res["anti_cheat"]["issues"]
    assert res["meta_score"] == 0.0
