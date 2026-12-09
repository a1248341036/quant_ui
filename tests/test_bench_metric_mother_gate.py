"""母体闸门（缺陷 MS / §70.229，纪律 267）回归。

被锁死的事：读侧（`bench/compare.py` 的 `_extract_metric` 与 `bench/trend.py`）**自己**判母体。
写侧在 §70.226 把「空母体」的率改成 `None`，但那只对新记录生效——263 份
`schema_version == 4` 的历史 scorecard 里 84 份（31.9%）仍把
`effective_novelty_rate 0.0` / `repeat_attempt_rate 1.0` / `prediction_coverage 0.0`
这些**造出来的值**写成合法浮点数，`is not None` 一个都挡不住
（纪律 264：假零有写侧与读侧两个家；纪律 266：跨 run 比较先按母体筛样本）。
"""
from __future__ import annotations

import json

import pytest

import alphaagent.factor.mining.bench.trend as trend
from alphaagent.factor.mining.bench.compare import (
    EVAL_SCOPED_METRICS,
    _extract_metric,
    _lookup_metric,
    compare_scorecards,
    run_eval_mother,
)

KEY = "effective_novelty_rate"


def _sc(value, *, mother=None, ute=None, block="exploration") -> dict:
    """造一份最小 scorecard。

    `mother` 给出 ⇒ 写 `exploration.eval_attempts_n`（§70.226 的声明式母体）；
    `ute` 给出 ⇒ 写 `funnel.unique_train_evaluated`（历史指纹）；都不给 ⇒ 母体未知。
    """
    sc: dict = {block: {KEY: value}}
    if block != "exploration":
        sc["exploration"] = {}
    if mother is not None:
        sc["exploration"]["eval_attempts_n"] = mother
    if ute is not None:
        sc["funnel"] = {"unique_train_evaluated": ute}
    return sc


# ── 母体判据本身 ────────────────────────────────────────────────────────────
def test_mother_declared_zero():
    assert run_eval_mother(_sc(0.0, mother=0)) == (0, "declared")


def test_mother_declared_positive():
    assert run_eval_mother(_sc(0.5, mother=37)) == (37, "declared")


def test_mother_declared_partial_from_prediction_eval():
    sc = {"exploration": {}, "process": {"prediction_eval_n": 12}}
    assert run_eval_mother(sc) == (12, "declared_partial")


def test_mother_prediction_eval_zero_falls_through_to_fingerprint():
    """`prediction_eval_n == 0` 只能说明对账没跑，不能当成母体为空的确证。"""
    sc = {"exploration": {}, "process": {"prediction_eval_n": 0}, "funnel": {"unique_train_evaluated": 1}}
    assert run_eval_mother(sc) == (0, "funnel_fingerprint")


def test_mother_funnel_fingerprint():
    """`unique_train_evaluated == 1` 是 `max(1, n_eval)` 留下的空母体指纹（§70.221 / 缺陷 MK）。"""
    assert run_eval_mother(_sc(0.0, ute=1)) == (0, "funnel_fingerprint")


def test_mother_fingerprint_greater_than_one_is_not_zero():
    assert run_eval_mother(_sc(0.5, ute=2)) == (None, "absent")


def test_mother_absent_is_unknown_not_empty():
    """纪律 240：不知道不等于空——两条来源都没有时不许判 0。"""
    assert run_eval_mother(_sc(0.5)) == (None, "absent")


def test_mother_bool_is_not_an_int():
    sc = {"exploration": {"eval_attempts_n": True}}
    assert run_eval_mother(sc) == (None, "absent")


# ── 读侧闸门 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("key", sorted(EVAL_SCOPED_METRICS))
def test_empty_mother_hides_every_eval_scoped_metric(key):
    sc = {b: {key: 0.0} for b in ("headline", "exploration", "process", "quality", "integrity", "dynamics")}
    sc["exploration"]["eval_attempts_n"] = 0
    assert _extract_metric(sc, key) is None


@pytest.mark.parametrize("value", [0.0, 1.0, 0.42])
def test_non_empty_mother_keeps_the_reading(value):
    """母体非空时取值一字未改——包括 `0.0` 这个**真读数**（纪律 243）。"""
    assert _extract_metric(_sc(value, mother=40), KEY) == pytest.approx(value)


def test_unknown_mother_keeps_the_reading():
    assert _extract_metric(_sc(0.0), KEY) == pytest.approx(0.0)


def test_fingerprint_empty_mother_hides_the_fake_zero():
    assert _extract_metric(_sc(0.0, ute=1), KEY) is None


def test_non_eval_scoped_metrics_are_untouched():
    """漏斗/成本/耗时类不是评估派生（分母是阶段判定、token、墙钟），母体为空照样有读数。"""
    sc = {
        "funnel": {"stage_one_yield_pct": 11.11, "gate_survival_pct": 0.0},
        "summary": {"total_tokens": 1234.0, "wall_time_minutes": 55.0},
        "exploration": {"eval_attempts_n": 0},
    }
    for key, want in (
        ("stage_one_yield_pct", 11.11),
        ("gate_survival_pct", 0.0),
        ("total_tokens", 1234.0),
        ("wall_time_minutes", 55.0),
    ):
        assert _extract_metric(sc, key) == pytest.approx(want)


def test_lookup_metric_still_returns_the_raw_fake_zero():
    """闸门只有一处：`_lookup_metric` 保持纯取值，方便取证与对账。"""
    sc = _sc(0.0, mother=0)
    assert _lookup_metric(sc, KEY) == pytest.approx(0.0)
    assert _extract_metric(sc, KEY) is None


# ── 消费面：对比与趋势 ──────────────────────────────────────────────────────
def test_compare_keeps_the_cell_but_refuses_to_judge_it():
    """基线真值 0.9、本次空母体假 0.0：修前印 `0.9 -> 0.0 [-]` 并投一票「退步」。

    修后这一格仍在（读者要看得出「对面是未测」），但读数是 `None`、判 `-`、零票。
    """
    base = _sc(0.9, mother=40)
    curr = _sc(0.0, mother=0)
    res = compare_scorecards(curr, base)
    item = next(it for it in res["deterministic_metrics"] if it["key"] == KEY)
    assert item["curr_val"] is None
    assert item["delta"] is None
    assert item["verdict"] == "-"
    assert res["regressed_count"] == 0
    assert item["base_val"] == pytest.approx(0.9)   # 对面那个真读数不许被顺手抹掉


def test_compare_refuses_to_award_a_fake_improvement():
    """反向：基线空母体假 1.0、本次真值 0.2 —— 修前会把「从假 1.0 掉下来」算成改善。"""
    base = _sc(1.0, mother=0)
    curr = _sc(0.2, mother=40)
    res = compare_scorecards(curr, base)
    assert res["improved_count"] == 0
    assert res["regressed_count"] == 0


def test_compare_still_compares_two_real_readings():
    base = _sc(0.9, mother=40)
    curr = _sc(0.2, mother=40)
    res = compare_scorecards(curr, base)
    item = next(it for it in res["deterministic_metrics"] if it["key"] == KEY)
    assert item["delta"] == pytest.approx(-0.7)
    assert item["verdict"] == "[-]"


def _mk_run(root, name: str, value, *, created: str, mother=None, ute=None) -> None:
    d = root / name
    d.mkdir()
    sc = {
        "run_id": name,
        "time_meta": {"created_at": created, "config_hash": "cfg"},
        "exploration": {KEY: value},
    }
    if mother is not None:
        sc["exploration"]["eval_attempts_n"] = mother
    if ute is not None:
        sc["funnel"] = {"unique_train_evaluated": ute}
    (d / "scorecard.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
    (d / "run.messages.json.gz").write_bytes(b"")


def test_trend_marks_not_measured_and_keeps_prev_across_it(tmp_path, monkeypatch):
    """趋势表：空母体那一行印「未测」、不投判定；Δ 跳到上一次真实测量（不许拿假零当基线）。"""
    _mk_run(tmp_path, "r1", 0.80, created="2026-10-01T01:00:00", mother=40)
    _mk_run(tmp_path, "r2", 0.0, created="2026-10-01T02:00:00", mother=0)
    _mk_run(tmp_path, "r3", 0.60, created="2026-10-01T03:00:00", mother=40)

    monkeypatch.setattr(trend, "UI_ROOT", tmp_path)

    items = trend.get_metric_trend(KEY, last=10)
    by_id = {r["run_id"]: r for r in items}
    assert by_id["r2"]["value"] is None
    assert by_id["r2"]["not_measured"] is True
    assert by_id["r2"]["mother_source"] == "declared"
    assert by_id["r2"]["delta"] is None
    assert by_id["r3"]["delta"] == pytest.approx(-0.2)   # 对 r1 的 0.80，不是对 r2 的假 0.0

    table = trend.format_trend_table(KEY, items)
    assert "未测" in table
    assert "1 行的母体为空" in table


def test_trend_absent_value_is_not_labelled_not_measured(tmp_path, monkeypatch):
    """「没有这个键」与「母体为空」必须长得不一样。"""
    _mk_run(tmp_path, "r1", None, created="2026-10-01T01:00:00")
    monkeypatch.setattr(trend, "UI_ROOT", tmp_path)

    items = trend.get_metric_trend(KEY, last=10)
    assert items[0]["value"] is None
    assert items[0]["not_measured"] is False
    assert "N/A" in trend.format_trend_table(KEY, items)
    assert "母体为空" not in trend.format_trend_table(KEY, items)
