"""缺陷 MR / §70.228：面板 v4 跨 run 聚合不许把「空母体假零」平均进读数。

`backend/routers/alphaagent.py::_v4_series` 是六格聚合的唯一取样口。修前是
`[... for r in rows if r["v4"][块][键] is not None]`——只挡住写侧已经给 `None` 的
新记录，**存量 84 份 `n_eval == 0` 的落盘假零照样进样本**（§70.226 只改写侧，
历史值改不回来）。实测 263 份 `scorecard.json`：`mean_prediction_coverage`
0.6724（含假零）vs 0.9897（只算有母体的 178 份）、`median_family_coverage` 18 vs 24、
`median_effective_novelty_rate` 0.9187 vs 0.9434。
"""
from __future__ import annotations

import re
from pathlib import Path

from backend.routers import alphaagent as AG

REPO = Path(__file__).resolve().parents[1]


def _row(n_eval, **blocks):
    """造一行 `metrics_overview` 风格的 row：`{"n_eval": …, "v4": {块: {键: 值}}}。"""
    return {"n_eval": n_eval, "v4": blocks}


def test_empty_mother_run_is_excluded_and_counted():
    rows = [
        _row(0, headline={"effective_novelty_rate": 0.0}),   # 假零
        _row(0, headline={"effective_novelty_rate": 1.0}),   # 假一
        _row(7, headline={"effective_novelty_rate": 0.5}),
        _row(9, headline={"effective_novelty_rate": 1.0}),
    ]
    vals, skipped, absent = AG._v4_series(rows, "headline", "effective_novelty_rate")
    assert vals == [0.5, 1.0], vals
    assert skipped == 2 and absent == 0


def test_mean_and_median_ignore_the_fake_zeros():
    """84 个假零 + 178 个真读数：聚合值只由真读数决定。"""
    rows = [_row(0, process={"prediction_coverage": 0.0}) for _ in range(84)]
    rows += [_row(5, process={"prediction_coverage": 1.0}) for _ in range(178)]
    vals, skipped, absent = AG._v4_series(rows, "process", "prediction_coverage")
    assert skipped == 84 and absent == 0
    assert sum(vals) / len(vals) == 1.0          # 修前是 178/262 = 0.6794
    # 同一批数据按修前的「只要有值就收」写法复算，确认差异真实存在
    legacy = [r["v4"]["process"]["prediction_coverage"] for r in rows
              if r["v4"]["process"].get("prediction_coverage") is not None]
    assert abs(sum(legacy) / len(legacy) - 0.6794) < 1e-3


def test_absent_value_and_missing_block_are_counted_not_silently_dropped():
    rows = [
        _row(4, quality={}),                       # 有母体、无此键
        _row(4),                                   # 连块都没有
        _row(4, quality={"temporal_stability": None}),
        _row(4, quality={"temporal_stability": True}),   # bool 不算数值
        _row(4, quality={"temporal_stability": "0.7"}),  # 字符串不算数值
        _row(4, quality={"temporal_stability": 0.74}),
    ]
    vals, skipped, absent = AG._v4_series(rows, "quality", "temporal_stability")
    assert vals == [0.74], vals
    assert skipped == 0 and absent == 5


def test_all_runs_empty_mother_yields_no_sample():
    rows = [_row(0, exploration={"facet_coverage": 0.0}) for _ in range(3)]
    vals, skipped, absent = AG._v4_series(rows, "exploration", "facet_coverage")
    assert vals == [] and skipped == 3 and absent == 0


def test_n_eval_missing_or_none_is_treated_as_empty_mother():
    """老记录可能没有 `n_eval`：当成「没测过」，不许当成「测过且有值」。"""
    rows = [
        {"v4": {"exploration": {"family_coverage": 0.0}}},
        {"n_eval": None, "v4": {"exploration": {"family_coverage": 0.0}}},
        {"n_eval": 2, "v4": {"exploration": {"family_coverage": 18}}},
    ]
    vals, skipped, absent = AG._v4_series(rows, "exploration", "family_coverage")
    assert vals == [18.0] and skipped == 2 and absent == 0


def test_series_does_not_mutate_rows():
    rows = [_row(0, headline={"effective_novelty_rate": 0.0})]
    snapshot = str(rows)
    AG._v4_series(rows, "headline", "effective_novelty_rate")
    assert str(rows) == snapshot


def test_aggregate_fields_consume_the_guarded_series():
    """六个聚合值的取样必须全部走 `_v4_series`（源码级锁定，防回退到手写列表推导）。"""
    src = (REPO / "backend" / "routers" / "alphaagent.py").read_text(encoding="utf-8")
    body = src[src.index("def metrics_overview"):src.index('summary["v4_aggregates"] = v4_agg')]
    for want in (
        '_v4_series(rows, "headline", "effective_novelty_rate")',
        '_v4_series(rows, "exploration", "facet_coverage")',
        '_v4_series(rows, "exploration", "family_coverage")',
        '_v4_series(rows, "process", "prediction_coverage")',
        '_v4_series(rows, "quality", "temporal_stability")',
        '_v4_series(rows, "integrity", "unsubmitted_passing_rate")',
    ):
        assert want in body, want
    # 旧写法（手写列表推导 + 裸下标）必须彻底消失
    assert not re.search(r'v4_agg\["median_\w+"\] = round\(float\(statistics\.median\(\[', body)
    assert '[r["v4"]["headline"]["effective_novelty_rate"] for r in rows' not in body
    # 母体随读数走：每个聚合值都要有 n_used / n_skipped_no_eval / n_absent
    assert 'v4_agg["samples"] = {' in body
    for key in ("effective_novelty_rate", "facet_coverage", "family_coverage",
                "prediction_coverage", "temporal_stability", "unsubmitted_passing_rate"):
        assert f'"{key}": {{"n_used"' in body, key


def test_median_fields_still_come_from_statistics_median():
    """§70.214 的老约束不许被本次重写破坏：`median_*` 三格必须仍是 `statistics.median`。"""
    src = (REPO / "backend" / "routers" / "alphaagent.py").read_text(encoding="utf-8")
    for key in ("median_effective_novelty_rate", "median_facet_coverage",
                "median_family_coverage"):
        line = next(ln for ln in src.splitlines() if f'v4_agg["{key}"]' in ln)
        assert "statistics.median" in line, f"{key} 没用 statistics.median: {line}"
