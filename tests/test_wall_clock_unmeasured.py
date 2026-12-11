"""墙钟「没测到」不许被印成「耗时 0 分钟」（§70.242 / 缺陷 NF）。

三态：分钟数 / `None`=没测到。写侧（`compute_run_metrics`、`extended_metrics._extract_time_meta`）
给 `None`，读侧（`ledger` / `trend` / 两个汇总消费者）必须原样透传或印 `—`，
既不许 `or 0.0` 变回零，也不许让 `sum(...)` / `f"{None:.0f}m"` 直接抛。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining.bench import ledger as ledger_mod
from alphaagent.factor.mining.bench.extended_metrics import _extract_time_meta
from alphaagent.factor.mining.bench.trend import format_trend_table
from alphaagent.factor.mining.run_metrics import (
    compute_run_metrics,
    is_measured,
    wall_totals,
)


def _write_run(tmp_path: Path, events: list[dict], steps: str = "") -> Path:
    d = tmp_path / "run_nf"
    d.mkdir(exist_ok=True)
    (d / "run_20261212_000000.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8"
    )
    if steps:
        (d / "steps.log").write_text(steps, encoding="utf-8")
    return d


# ── 三态守卫 ────────────────────────────────────────────────────────────
def test_is_measured_counts_zero_as_measured() -> None:
    assert is_measured(0.0) is True
    assert is_measured(60.5) is True
    assert is_measured(0) is True


def test_is_measured_rejects_bool_and_none() -> None:
    assert is_measured(None) is False
    assert is_measured(True) is False  # bool 是 int 子类，但 `True` 不是读数
    assert is_measured(False) is False
    assert is_measured("0.0") is False


# ── 写侧：run_metrics ──────────────────────────────────────────────────
def test_single_timestamped_event_gives_none_not_zero(tmp_path) -> None:
    d = _write_run(tmp_path, [
        {"ts": "2026-12-12T00:00:00", "event": "session_start"},
        {"event": "agent_thinking", "content": "没有 ts 的事件不算跨度"},
    ], steps=(
        "2026-12-12 00:01:00 |INFO| turn=0 | submit.stage_one | f1 | passed=True | ms=1\n"
        "2026-12-12 00:02:00 |INFO| turn=0 | submit_result | f2 | skipped=blind_test_failed:blind_ic\n"
    ))
    m = compute_run_metrics("run_nf", d)
    assert m["wall_minutes"] is None
    assert m["minutes_per_delivered"] is None  # 原来 `None / n` 会直接抛


def test_two_events_same_ts_keeps_genuine_zero(tmp_path) -> None:
    d = _write_run(tmp_path, [
        {"ts": "2026-12-12T00:00:00", "event": "session_start"},
        {"ts": "2026-12-12T00:00:00", "event": "tool_results", "results": [
            {"name": "submit_factor", "elapsed_seconds": 0,
             "result": {"ok": True, "candidate_stored": True, "stored": False}},
        ]},
        {"ts": "2026-12-12T00:00:00", "event": "usage_total", "calls": 1,
         "input_tokens": 1000, "output_tokens": 100},
    ], steps=(
        "2026-12-12 00:01:00 |INFO| turn=0 | submit.stage_one | f1 | passed=True | ms=1\n"
    ))
    m = compute_run_metrics("run_nf", d)
    assert m["wall_minutes"] == 0.0  # 可测且为零 ≠ 测不到
    assert m["minutes_per_delivered"] == 0.0  # 0 分钟 / 1 件：真零，不是缺值


# ── 写侧：extended_metrics.time_meta ───────────────────────────────────
def test_time_meta_none_when_span_unmeasurable(tmp_path) -> None:
    d = _write_run(tmp_path, [{"ts": "2026-12-12T00:00:00", "event": "session_start"}])
    tm = _extract_time_meta(d, [{"ts": "2026-12-12T00:00:00", "event": "session_start"}])
    assert tm["wall_minutes"] is None


def test_time_meta_float_when_span_measurable(tmp_path) -> None:
    d = _write_run(tmp_path, [])
    events = [
        {"ts": "2026-12-12T00:00:00", "event": "session_start"},
        {"ts": "2026-12-12T01:30:00", "event": "usage_total"},
    ]
    tm = _extract_time_meta(d, events)
    assert tm["wall_minutes"] == 90.0


def test_time_meta_zero_span_is_real_zero(tmp_path) -> None:
    d = _write_run(tmp_path, [])
    events = [{"ts": "2026-12-12T00:00:00", "event": "a"},
              {"ts": "2026-12-12T00:00:00", "event": "b"}]
    tm = _extract_time_meta(d, events)
    assert tm["wall_minutes"] == 0.0


# ── 读侧：ledger ───────────────────────────────────────────────────────
def test_ledger_keeps_missing_wall_as_blank(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ledger_mod, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(ledger_mod, "LEDGER_CSV", tmp_path / "ledger.csv")
    ledger_mod.record_eval({"run_id": "r1", "time_meta": {"wall_minutes": None}})
    text = (tmp_path / "ledger.csv").read_text(encoding="utf-8")
    assert "0.0" not in text.splitlines()[1].split(",")[2]  # 该格为空，不是 0.0


def test_ledger_passes_measured_value_through(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ledger_mod, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(ledger_mod, "LEDGER_CSV", tmp_path / "ledger.csv")
    ledger_mod.record_eval({"run_id": "r1", "time_meta": {"wall_minutes": 12.5}})
    assert "12.5" in (tmp_path / "ledger.csv").read_text(encoding="utf-8")


# ── 读侧：trend 表格 ───────────────────────────────────────────────────
def _trend_item(wall):
    return {
        "created_at": "2026-12-12T00:00:00",
        "wall_minutes": wall,
        "config_hash": "cfgNF",
        "commit": "abcdef12",
        "note": "",
        "value": 1.0,
        "delta": None,
        "verdict": "OK",
    }


def test_trend_prints_dash_when_unmeasured() -> None:
    out = format_trend_table("wall_time_minutes", [_trend_item(None)])
    assert "—" in out
    assert "0m" not in out


def test_trend_prints_minutes_when_measured() -> None:
    out = format_trend_table("wall_time_minutes", [_trend_item(90.0)])
    assert "90m" in out


# ── 汇总：唯一实现 wall_totals ─────────────────────────────────────────
def test_wall_totals_skips_none_and_keeps_genuine_zero() -> None:
    rows = [
        {"wall_minutes": None, "stored_production": 0, "stored_candidate": 0},
        {"wall_minutes": 10.0, "stored_production": 1, "stored_candidate": 0},
        {"wall_minutes": 0.0, "stored_production": 0, "stored_candidate": 2},
    ]
    t = wall_totals(rows, rows)
    assert t["total_wall_minutes"] == 10.0
    assert t["n_wall_measured"] == 2
    assert t["n_wall_unmeasured"] == 1


def test_wall_totals_all_none_gives_none() -> None:
    rows = [{"wall_minutes": None, "stored_production": 0, "stored_candidate": 0}]
    t = wall_totals(rows, rows)
    assert t["total_wall_minutes"] is None
    assert t["mean_minutes_per_delivered"] is None


def test_wall_totals_mean_uses_same_rows_in_both_terms() -> None:
    rows = [
        {"wall_minutes": 30.0, "stored_production": 1, "stored_candidate": 1},  # 2 件 / 30 min
        {"wall_minutes": None, "stored_production": 5, "stored_candidate": 5},  # 无墙钟 ⇒ 退出
    ]
    t = wall_totals(rows, rows)
    assert t["mean_minutes_per_delivered"] == 15.0  # 30 / 2，不是 30 / 12


def test_wall_totals_without_delivered_list_has_no_mean() -> None:
    t = wall_totals([{"wall_minutes": 5.0}])
    assert t["total_wall_minutes"] == 5.0
    assert t["mean_minutes_per_delivered"] is None


def test_old_style_sum_would_have_crashed() -> None:
    """回归锁：修前的 `sum(m["wall_minutes"] for m in rows)` 遇到 None 必抛（纪律 264）。"""
    rows = [{"wall_minutes": 10.0}, {"wall_minutes": None}]
    with pytest.raises(TypeError):
        sum(m["wall_minutes"] for m in rows)
    assert wall_totals(rows)["total_wall_minutes"] == 10.0
