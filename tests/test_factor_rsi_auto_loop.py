"""RSI 自动交叉与正交组合生成测试。"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi import TrajectoryArchive, dedup_key, preflight_dsl
from alphaagent.factor.mining.rsi.archive import _prep_leg
from alphaagent.factor.mining.rsi.ast_novelty import (
    ast_subtrees,
    check_structural_novelty,
    complexity_metrics,
    containment_overlap,
    parse_dsl_tree,
    subtree_overlap,
)


class _TempArchive:
    """不依赖 pytest tmp_path 的本地临时存档（沙箱目录权限受限）。"""

    def __init__(self, name: str = "a.jsonl"):
        self.dir = Path(os.getcwd()) / "tests" / f".rsi_auto_{os.getpid()}_{id(self)}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / name
        self.archive = TrajectoryArchive(self.path)

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def append(self, rows: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


@pytest.fixture()
def ta():
    archive = _TempArchive()
    try:
        yield archive
    finally:
        archive.close()


def test_prep_leg_negative_ic_gets_neg():
    expr, tf = _prep_leg({"expr": "close / open - 1", "train_ic": -0.03})
    assert tf == ["neg_align"]
    assert expr == "CS_ZSCORE(NEG(close / open - 1))"


def test_prep_leg_negative_icir_when_ic_missing():
    expr, tf = _prep_leg({"expr": "volume / amount", "train_icir": -0.4})
    assert tf == ["neg_align"]
    assert "NEG(" in expr and expr.startswith("CS_ZSCORE(")


def test_prep_leg_low_coverage_gets_fillna():
    expr, tf = _prep_leg({"expr": "high / low", "train_ic": 0.02, "coverage": 0.55})
    assert tf == ["fillna_low_cov"]
    assert expr == "FILLNA(CS_ZSCORE(high / low), 0.0)"


def test_prep_leg_high_winsor_decay_gets_winsorize():
    expr, tf = _prep_leg({"expr": "close / open", "train_ic": 0.02, "winsor_decay": 0.2})
    assert tf == ["winsor_high_decay"]
    assert expr == "CS_ZSCORE(CS_WINSORIZE(close / open, 0.02, 0.98))"


def test_prep_leg_empty_returns_empty():
    assert _prep_leg({}) == ("", [])
    assert _prep_leg({"expr": "   "}) == ("", [])


def test_prep_leg_all_transforms_legal_and_no_clip_or_mul():
    expr, tf = _prep_leg({
        "expr": "volume / amount",
        "train_ic": -0.05,
        "coverage": 0.4,
        "winsor_decay": 0.3,
    })
    assert tf == ["neg_align", "winsor_high_decay", "fillna_low_cov"]
    assert expr == (
        "FILLNA(CS_ZSCORE(CS_WINSORIZE(NEG(volume / amount), 0.02, 0.98)), 0.0)"
    )
    assert "CLIP(" not in expr and "MUL(" not in expr
    assert "NEG(" in expr and "FILLNA(" in expr and "CS_WINSORIZE(" in expr
    assert expr.count("CS_WINSORIZE(") == 1
    assert "CS_WINSORIZE(" in expr and ", 0.02, 0.98)" in expr
    # M0: FILLNA 必须在 CS_ZSCORE 外层，避免 NaN 传播把覆盖率再打穿
    assert expr.startswith("FILLNA(CS_ZSCORE(") and expr.endswith("), 0.0)")


def test_propose_crossover_legacy_keys_and_candidates(ta):
    a = {
        "expr": "close / open - 1",
        "arm": "tech_pv_weekly",
        "train_ic": 0.03,
        "max_prod_corr": 0.1,
    }
    b = {
        "expr": "volume / amount",
        "arm": "funda_quality_monthly",
        "train_ic": -0.02,
        "coverage": 0.5,
        "winsor_decay": 0.25,
        "max_prod_corr": 0.12,
    }
    res = ta.archive.propose_crossover(a, b)
    assert res is not None
    # 遗留键完整保留
    for key in ("parents", "mode", "cross_arm", "skeleton"):
        assert key in res
    assert res["parents"] == [dedup_key(a["expr"]), dedup_key(b["expr"])]
    assert res["mode"] == "cross_arm" and res["cross_arm"] is True
    assert set(res["skeleton"]) >= {"expr_a", "expr_b", "hint"}
    assert res["skeleton"]["expr_a"] == a["expr"]
    assert res["skeleton"]["expr_b"] == b["expr"]

    cands = res["candidates"]
    assert len(cands) == 3
    weights = [(c["weights"][0], c["weights"][1]) for c in cands]
    assert weights == [(0.5, 0.5), (0.65, 0.35), (0.35, 0.65)]
    for c in cands:
        assert preflight_dsl(c["expr"])["ok"] is True
        assert "CLIP(" not in c["expr"] and "MUL(" not in c["expr"]
        assert c["parents"] == res["parents"]
        assert c["mode"] == "cross_arm"
        assert c["transforms_a"] == []
        assert c["transforms_b"] == ["neg_align", "winsor_high_decay", "fillna_low_cov"]
        assert c["name"] == (
            f"xo_{res['parents'][0][:4]}_{res['parents'][1][:4]}_"
            f"{int(c['weights'][0] * 100)}_{int(c['weights'][1] * 100)}"
        )
        assert c["expr"] == (
            f"ADD(MULTIPLY({c['weights'][0]:.2f}, CS_ZSCORE(close / open - 1)), "
            f"MULTIPLY({c['weights'][1]:.2f}, "
            "FILLNA(CS_ZSCORE(CS_WINSORIZE(NEG(volume / amount), 0.02, 0.98)), 0.0)))"
        )


def test_propose_crossover_empty_legs_no_candidates(ta):
    res = ta.archive.propose_crossover(
        {"expr": "close / open", "arm": "a"}, {"expr": "", "arm": "b"}
    )
    assert res is not None
    assert res["candidates"] == []
    assert res["skeleton"]["expr_b"] == ""


def _seed_rows(ta: _TempArchive) -> None:
    rows = [
        {"expr": "close / open - 1", "arm": "arm_a", "train_ic": 0.03, "train_icir": 0.8,
         "max_prod_corr": 0.10, "coverage": 0.9, "winsor_decay": 0.05},
        {"expr": "volume / amount", "arm": "arm_b", "train_ic": -0.02, "train_icir": 0.7,
         "max_prod_corr": 0.12, "coverage": 0.6, "winsor_decay": 0.0},
        {"expr": "high / low", "arm": "arm_c", "train_ic": 0.02, "train_icir": 0.6,
         "max_prod_corr": 0.15, "coverage": 0.9, "winsor_decay": 0.0},
        # 同臂第二条（分更高但同臂，先让位于 diversity）
        {"expr": "open / close", "arm": "arm_a", "train_ic": 0.04, "train_icir": 0.9,
         "max_prod_corr": 0.05, "coverage": 0.9, "winsor_decay": 0.0},
        # eval_error 必须排除（即使分数很高）
        {"expr": "close * open", "arm": "arm_d", "train_ic": 0.09, "train_icir": 9.0,
         "max_prod_corr": 0.01, "eval_error": "timeout"},
        # 高 prod_corr 必须排除
        {"expr": "amount / close", "arm": "arm_e", "train_ic": -0.05, "train_icir": 0.9,
         "max_prod_corr": 0.80},
        # 非有限 train_icir 必须排除
        {"expr": "low / high", "arm": "arm_f", "train_ic": 0.05,
         "train_icir": float("nan"), "max_prod_corr": 0.1},
        {"expr": "close / high", "arm": "arm_g", "train_ic": 0.05,
         "train_icir": float("inf"), "max_prod_corr": 0.1},
        # 空表达式必须排除
        {"expr": "", "arm": "arm_h", "train_ic": 0.05, "train_icir": 1.0, "max_prod_corr": 0.1},
    ]
    ta.append(rows)


def test_propose_auto_combos_diverse_valid_and_filtered(ta):
    _seed_rows(ta)
    combos = ta.archive.propose_auto_combos(k_legs=5, max_combos=6, max_prod_corr=0.38)
    assert 1 <= len(combos) <= 6
    allowed_keys = {
        dedup_key(e) for e in (
            "close / open - 1", "volume / amount", "high / low", "open / close"
        )
    }
    banned_keys = {
        dedup_key(e) for e in (
            "close * open", "amount / close", "low / high", "close / high", ""
        )
    }
    has_three = False
    for c in combos:
        assert set(c) == {
            "name", "expr", "parents", "weights", "arms", "mode", "transforms", "rationale"
        }
        assert preflight_dsl(c["expr"])["ok"] is True, c["expr"]
        assert "CLIP(" not in c["expr"] and "MUL(" not in c["expr"]
        assert all(p in allowed_keys for p in c["parents"])
        assert not any(p in banned_keys for p in c["parents"])
        assert dedup_key(c["expr"]) in {dedup_key(x["expr"]) for x in combos}
        assert len(set(c["parents"])) == len(c["parents"])
        if len(c["parents"]) == 3:
            has_three = True
            assert c["weights"] == [0.34, 0.33, 0.33]
            assert c["expr"].startswith("ADD(ADD(MULTIPLY(0.34,")
            assert "MULTIPLY(0.33," in c["expr"]
        else:
            assert c["weights"] in ([0.5, 0.5], [0.65, 0.35])
    assert has_three, ">=3 条腿应产出 3-leg 等权 blend"
    # 去重
    keys = [dedup_key(c["expr"]) for c in combos]
    assert len(keys) == len(set(keys))
    # 首条优先跨臂
    assert combos[0]["mode"] == "cross_arm"
    assert len(set(combos[0]["arms"])) == 2


def test_propose_auto_combos_respects_k_legs_and_max_combos(ta):
    _seed_rows(ta)
    combos = ta.archive.propose_auto_combos(k_legs=2, max_combos=1, max_prod_corr=0.38)
    assert len(combos) == 1
    assert len(combos[0]["parents"]) == 2
    assert combos[0]["mode"] == "cross_arm"

    combos_none = ta.archive.propose_auto_combos(k_legs=1, max_combos=6, max_prod_corr=0.38)
    assert combos_none == []


def test_propose_auto_combos_no_rows_returns_empty():
    archive = _TempArchive("missing.jsonl")
    try:
        assert archive.archive.propose_auto_combos() == []
    finally:
        archive.close()


def test_m0_outer_fillna_preflight_ok():
    expr, tf = _prep_leg({
        "expr": "volume / amount",
        "train_ic": -0.05,
        "coverage": 0.4,
        "winsor_decay": 0.3,
    })
    assert "fillna_low_cov" in tf
    assert expr.index("FILLNA(") < expr.index("CS_ZSCORE(")
    res = preflight_dsl(expr)
    assert res["ok"] is True, res["errors"]


def test_m1_parse_tree_identical_and_renamed():
    a = "$close / $open - 1"
    b = "$close / $open - 1"
    assert parse_dsl_tree(a) == parse_dsl_tree(b)
    assert parse_dsl_tree("") == ("empty",)
    assert parse_dsl_tree("(((") == ("empty",)

    # 列名不同：默认不同，normalized_cols=True 结构骨架相同
    c = "$high / $low - 1"
    assert parse_dsl_tree(a) != parse_dsl_tree(c)
    assert ast_subtrees(a, normalized_cols=True) == ast_subtrees(c, normalized_cols=True)
    assert ast_subtrees(a, normalized_cols=False) != ast_subtrees(c, normalized_cols=False)
    assert subtree_overlap(a, c, ignore_cols=True) == 1.0
    assert subtree_overlap(a, c, ignore_cols=False) < 1.0


def test_m1_different_trees_low_overlap():
    a = "CS_ZSCORE($close / $open - 1)"
    b = "CS_RANK(TS_MEAN($volume, 20))"
    assert parse_dsl_tree(a) != parse_dsl_tree(b)
    ov = subtree_overlap(a, b)
    assert 0.0 <= ov < 0.5
    assert containment_overlap(a, b) <= 0.5


def test_m1_multiline_expression_inlined():
    expr = "a = $close / $open\nb = CS_ZSCORE(a)\nb + 1"
    assert parse_dsl_tree(expr) == parse_dsl_tree("CS_ZSCORE($close / $open) + 1")
    assert subtree_overlap(expr, "CS_ZSCORE($close / $open) + 1") == 1.0


def test_m1_complexity_metrics():
    simple = complexity_metrics("$close / $open")
    complex_expr = "CS_ZSCORE(CS_WINSORIZE($close / $open - 1, 0.02, 0.98))"
    assert simple["node_count"] >= 3
    assert simple["unique_cols"] == 2
    assert simple["symbolic_length"] == len("$close/$open")
    assert 0.0 <= simple["free_num_ratio"] <= 1.0
    assert complex_expr and complexity_metrics(complex_expr)["depth"] > simple["depth"]
    assert complexity_metrics(complex_expr)["op_count"] > simple["op_count"]
    assert complexity_metrics("") == {
        "depth": 0, "node_count": 0, "op_count": 0, "unique_cols": 0,
        "free_num_ratio": 0.0, "symbolic_length": 0,
    }


def test_m1_novelty_rejection_and_acceptance():
    refs = ["CS_ZSCORE($close / $open - 1)", "TS_MEAN($volume, 20)"]
    dup = check_structural_novelty("CS_ZSCORE($close / $open - 1)", refs)
    assert dup["novel"] is False
    assert dup["max_overlap"] == 1.0
    assert dup["closest_ref"] is not None
    assert ">" in dup["reason"]
    assert set(dup["complexity"]) == {
        "depth", "node_count", "op_count", "unique_cols",
        "free_num_ratio", "symbolic_length",
    }

    renamed = check_structural_novelty(
        "CS_ZSCORE($high / $low - 1)", refs, ignore_cols=True, max_overlap=0.75
    )
    assert renamed["novel"] is False
    assert renamed["max_overlap"] == 1.0

    fresh = check_structural_novelty("CS_RANK($amount)", refs)
    assert fresh["novel"] is True
    assert fresh["max_overlap"] <= 0.75
    assert "closest_ref" in fresh

    empty = check_structural_novelty("CS_RANK($amount)", {})
    assert empty["novel"] is True and empty["closest_ref"] is None


def test_auto_combos_respect_min_cov_and_target_label_days():
    archive = _TempArchive("min_cov.jsonl")
    try:
        archive.append([
            {"name": "sparse_hi", "arm": "event_holder_monthly", "label_days": 5, "expr": "CS_RANK($holder_count)", "train_icir": 1.2, "coverage": 0.17, "max_prod_corr": 0.05},
            {"name": "wrong_hz", "arm": "event_holder_monthly", "label_days": 20, "expr": "CS_RANK($unlock_ratio_next)", "train_icir": 0.9, "coverage": 0.95, "max_prod_corr": 0.05},
            {"name": "good_5d_a", "arm": "tech_pv_weekly", "label_days": 5, "expr": "CS_RANK($close)", "train_icir": 0.5, "coverage": 0.96, "max_prod_corr": 0.10},
            {"name": "good_5d_b", "arm": "tech_flow_weekly", "label_days": 5, "expr": "CS_RANK($ff_main_net)", "train_icir": 0.45, "coverage": 0.92, "max_prod_corr": 0.12},
        ])
        combos = archive.archive.propose_auto_combos(k_legs=5, max_combos=4, min_cov=0.50, target_label_days=5)
        assert combos
        for c in combos:
            expr = c["expr"]
            assert "holder_count" not in expr
            assert "unlock_ratio_next" not in expr
            assert "close" in expr and "ff_main_net" in expr
    finally:
        archive.close()
