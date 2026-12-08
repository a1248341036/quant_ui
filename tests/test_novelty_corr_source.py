"""§70.207 / 缺陷 LL：「库内相关」读侧必须接在有生产者的键上，且 n=0 要可解释。

修前 `extended_metrics` 只从 `submit_factor` 的结果里读 `production_similarity` /
`similarity`，而这两个键**在 submit 结果里从来没有生产者**（`submit.py` 的
`production_similarity` 是局部变量）⇒ 40 个真实 run / 47 次提交实测 0 命中，
`library_novelty.max_corr_median` 长期印成 `—`。真源是评估阶段的
`similar_existing.max_abs_corr`（`_orthogonality_check` 对正式库 + 候选库 +
候选注册表的抽样面板最大 |Spearman|，只在 `ok and passed` 上产出）。
"""
from __future__ import annotations

import math

import pytest

from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics


def _eval_event(*similar_reports, factor_name="f"):
    results = []
    for i, rep in enumerate(similar_reports):
        res = {"ok": True, "passed": True, "verdict": "candidate_approved"}
        if rep is not None:
            res["similar_existing"] = rep
        results.append(
            {
                "tool_call_id": f"call_{i}",
                "name": "evaluate_factor",
                "arguments_raw": (
                    '{"factor_name": "%s_%d", "multi_line_expr": "TS_MEAN($close,5)"}' % (factor_name, i)
                ),
                "result": res,
            }
        )
    return {"event": "tool_results", "turn": 1, "results": results}


def _submit_event(rep):
    res = {"candidate_stored": True}
    if rep is not None:
        res["similarity"] = rep
    return {
        "event": "tool_results",
        "turn": 1,
        "results": [
            {
                "tool_call_id": "call_s",
                "name": "submit_factor",
                "arguments_raw": '{"factor_name": "s", "multi_line_expr": "TS_MEAN($close,5)"}',
                "result": res,
            }
        ],
    }


def _novelty(tmp_path, events):
    out = compute_extended_metrics("run_test", tmp_path, base_metrics={}, events=events)
    return out["quality"]["library_novelty"]


def test_collects_from_eval_similar_existing(tmp_path):
    block = _novelty(tmp_path, [_eval_event({"max_abs_corr": 0.42, "top": [], "compared_factors": 7})])
    assert block["n_samples"] == 1
    assert block["max_corr_median"] == pytest.approx(0.42)
    assert block["n_samples_by_source"]["eval_similar_existing"] == 1
    # 提交侧那个恒空的键不再贡献样本，也不再被当成「读过一次」
    assert "submit_similarity" not in block["n_samples_by_source"]


def test_median_and_p90_on_collected_samples(tmp_path):
    corrs = [0.10, 0.20, 0.30, 0.40, 0.50]
    events = [_eval_event(*[{"max_abs_corr": c} for c in corrs])]
    block = _novelty(tmp_path, events)
    assert block["n_samples"] == 5
    assert block["max_corr_median"] == pytest.approx(0.30)
    # 线性插值 P90（与同表的 median 同一把尺子，缺陷 LJ）：pos=(5-1)*0.9=3.6
    # ⇒ 0.40 + 0.6*(0.50-0.40) = 0.46（旧写法 `sorted(x)[int(5*0.9)]` 会给 max=0.50）
    assert block["max_corr_p90"] == pytest.approx(0.46, abs=1e-9)
    assert block["max_corr_p90"] < max(corrs)
    assert block["pct_above_0_4"] == pytest.approx(0.4)


def test_submit_similarity_is_kept_as_compat_source(tmp_path):
    block = _novelty(tmp_path, [_submit_event({"max_abs_corr": 0.77})])
    assert block["n_samples"] == 1
    assert block["n_samples_by_source"]["submit_similarity"] == 1


def test_missing_report_is_counted_and_not_zero(tmp_path):
    """没通过训练筛的评估不会带 similar_existing ⇒ 记 absent，读数保持 None（纪律 218）。"""
    block = _novelty(tmp_path, [_eval_event(None, None)])
    assert block["n_samples"] == 0
    assert block["max_corr_median"] is None
    assert block["max_corr_p90"] is None
    assert block["pct_above_0_4"] is None
    assert block["n_samples_by_source"]["absent"] == 2


def test_skipped_and_error_are_distinguishable(tmp_path):
    events = [
        _eval_event(
            {"skipped": "empty_factor_libraries"},
            {"error": "CneUnavailable: no data"},
        )
    ]
    block = _novelty(tmp_path, events)
    assert block["n_samples"] == 0
    assert block["n_samples_by_source"]["skipped"] == 1
    assert block["n_samples_by_source"]["error"] == 1


def test_unparsable_and_non_finite_are_rejected(tmp_path):
    events = [
        _eval_event(
            {"max_abs_corr": "not-a-number"},
            {"max_abs_corr": float("nan")},
            {"max_abs_corr": float("inf")},
        )
    ]
    block = _novelty(tmp_path, events)
    assert block["n_samples"] == 0
    assert block["n_samples_by_source"]["unparsable"] == 3
    assert block["max_corr_median"] is None
    assert not math.isnan(block["n_samples"])


def test_source_counts_add_up_to_reports_seen(tmp_path):
    """来源计数的分母 = 见过的相似度报告数：任何报告都必须落进某个分支。"""
    events = [
        _eval_event(
            {"max_abs_corr": 0.55},
            {"max_abs_corr": 0.65},
            {"skipped": "visible_range_unavailable"},
            {"error": "boom"},
            {"max_abs_corr": "x"},
            None,
            None,
        ),
        _submit_event({"max_abs_corr": 0.85}),
    ]
    block = _novelty(tmp_path, events)
    assert block["n_samples"] == 3
    assert sum(block["n_samples_by_source"].values()) == 8
    assert block["max_corr_median"] == pytest.approx(0.65)
