# -*- coding: utf-8 -*-
"""缺陷 PA（docs §70.291）：`total_turns` 一直是 `llm_calls`。

回归点：
  1. 轮数的唯一实现（`turns_observed` / `resolve_total_turns`）三态真值表；
  2. `run_summary.json` 里 `turns_completed == 0`（量到了、就是零轮）**不许**被调用次数顶替；
  3. 两个量都测不到 ⇒ `total_turns is None`（不印 0），`llm_calls` 另列；
  4. 离线 / 实时同口径（同样 3 轮里的 10 次调用给出 `turns_observed=3`、`llm_calls=10`）；
  5. 源码结构锁：那条 `or m.get("llm_calls")` 的回落链不许回来；
  6. 真语料不变式：轮数不会多于调用次数。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from alphaagent.factor.mining.run_metrics import (
    TURNS_SOURCE_EVENTS,
    TURNS_SOURCE_SUMMARY,
    TURNS_SOURCE_UNMEASURED,
    build_metrics_snapshot,
    compute_run_metrics,
    generate_scorecard,
    new_live_state,
    observe_event,
    resolve_total_turns,
    turns_observed,
)

RUN_METRICS_SRC = (
    Path(__file__).resolve().parents[1] / "alphaagent" / "factor" / "mining" / "run_metrics.py"
)


# ── 1. 真值表 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "summary_turns, observed, expected",
    [
        (5, 3, (5, TURNS_SOURCE_SUMMARY)),
        (5.0, None, (5, TURNS_SOURCE_SUMMARY)),
        # 量到了、就是 0 轮：`or` 会把它换成调用次数，这里必须是 0。
        (0, 7, (0, TURNS_SOURCE_SUMMARY)),
        (0.0, None, (0, TURNS_SOURCE_SUMMARY)),
        # 摘要里没有（这份语料的常态）⇒ 用轨迹自己数。
        (None, 3, (3, TURNS_SOURCE_EVENTS)),
        ("5", 3, (3, TURNS_SOURCE_EVENTS)),  # 字符串不是轮数
        (True, 3, (3, TURNS_SOURCE_EVENTS)),  # bool 不是轮数
        (float("nan"), 3, (3, TURNS_SOURCE_EVENTS)),
        (float("inf"), 3, (3, TURNS_SOURCE_EVENTS)),
        (-3, 3, (3, TURNS_SOURCE_EVENTS)),
        (5.5, None, (None, TURNS_SOURCE_UNMEASURED)),  # 非整数轮数不算读数
        (None, None, (None, TURNS_SOURCE_UNMEASURED)),
        (None, True, (None, TURNS_SOURCE_UNMEASURED)),
        (None, 0, (0, TURNS_SOURCE_EVENTS)),
    ],
)
def test_resolve_total_turns_truth_table(summary_turns, observed, expected):
    assert resolve_total_turns(summary_turns, observed) == expected


@pytest.mark.parametrize(
    "events, expected",
    [
        ([{"turn": 0}, {"turn": 1}, {"turn": 1}, {"turn": 2}], 3),  # 同轮多次调用只算一轮
        ([{"turn": 0}], 1),
        ([], None),
        ([{"event": "usage_total", "calls": 9}], None),
        ([{"turn": True}], None),
        ([{"turn": "3"}], None),
        ([{"turn": -1}], None),
        ([{"turn": None}], None),
    ],
)
def test_turns_observed_truth_table(events, expected):
    assert turns_observed(events) == expected


# ── 2/3/4. 端到端 ─────────────────────────────────────────────────────────
def _write_trace(run_dir: Path, turns: list[int], calls_per_turn: int = 2) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in turns:
        lines.append({"ts": f"2026-01-01T00:0{t}:00", "event": "session_start", "turn": t})
        for _ in range(calls_per_turn):
            lines.append({"ts": f"2026-01-01T00:0{t}:01", "event": "usage", "turn": t,
                          "input_tokens": 100, "output_tokens": 50})
    lines.append({"ts": f"2026-01-01T00:0{max(turns) + 1}:00", "event": "usage_total",
                  "calls": len(turns) * calls_per_turn, "input_tokens": 100 * len(turns) * calls_per_turn,
                  "output_tokens": 50 * len(turns) * calls_per_turn})
    (run_dir / "run_x.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
    )


def test_scorecard_turns_come_from_trace_not_from_llm_calls(tmp_path):
    run_dir = tmp_path / "runA"
    _write_trace(run_dir, [0, 1, 2], calls_per_turn=4)
    m = compute_run_metrics("runA", run_dir)
    assert m["llm_calls"] == 12
    assert m["turns_observed"] == 3
    assert m["turns_source"] == TURNS_SOURCE_EVENTS

    sc = generate_scorecard("runA", run_dir)
    assert sc["summary"]["total_turns"] == 3  # 修前是 12
    assert sc["summary"]["turns_source"] == TURNS_SOURCE_EVENTS
    assert sc["summary"]["llm_calls"] == 12  # 另一个量，单独列


def test_scorecard_measured_zero_turns_survives_the_or(tmp_path):
    """`turns_completed: 0` 是合法读数：修前的 `or` 会把它换成调用次数。"""
    run_dir = tmp_path / "runB"
    _write_trace(run_dir, [0, 1], calls_per_turn=3)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"turns_completed": 0, "usage": {"calls": 6}}), encoding="utf-8"
    )
    sc = generate_scorecard("runB", run_dir)
    assert sc["summary"]["total_turns"] == 0
    assert sc["summary"]["turns_source"] == TURNS_SOURCE_SUMMARY
    assert sc["summary"]["llm_calls"] == 6


def test_scorecard_unmeasured_turns_is_none_not_zero(tmp_path):
    run_dir = tmp_path / "runC"
    (run_dir).mkdir(parents=True)
    sc = generate_scorecard("runC", run_dir)
    assert sc["summary"]["total_turns"] is None
    assert sc["summary"]["turns_source"] == TURNS_SOURCE_UNMEASURED


def test_live_snapshot_counts_turns_like_the_offline_reader():
    from datetime import datetime, timezone

    state = new_live_state(datetime.now(timezone.utc))
    for t in range(3):
        observe_event(state, "session_start", {"turn": t})
        for _ in range(4):
            observe_event(state, "usage", {"turn": t, "input_tokens": 100, "output_tokens": 50})
    snap = build_metrics_snapshot(state)
    assert snap["llm_calls"] == 12
    assert snap["turns_observed"] == 3
    assert snap["turns_source"] == TURNS_SOURCE_EVENTS


def test_live_snapshot_unmeasured_turns_is_none():
    from datetime import datetime, timezone

    snap = build_metrics_snapshot(new_live_state(datetime.now(timezone.utc)))
    assert snap["turns_observed"] is None
    assert snap["turns_source"] == TURNS_SOURCE_UNMEASURED


# ── 5. 源码结构锁 ─────────────────────────────────────────────────────────
def _code_only() -> str:
    """去掉注释行，避免注释里提到旧写法就触发锁。"""
    return "\n".join(
        ln for ln in RUN_METRICS_SRC.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith("#")
    )


def test_no_or_fallback_to_llm_calls_for_turns():
    code = _code_only()
    assert 'turns_completed") or' not in code
    assert 'or m.get("llm_calls")' not in code
    # 轮数必须经过唯一实现，不许第二个地方自己数。
    assert code.count("def turns_observed(") == 1
    assert re.search(r'"total_turns": _total_turns', code) is not None


# ── 6. 真语料不变式 ───────────────────────────────────────────────────────
def test_real_corpus_turns_never_exceed_llm_calls():
    root = Path(r"D:\Quant\quant_ui\logs\factor_mining\ui")
    if not root.exists():
        pytest.skip("真语料不在本机")
    picked = []
    for d in sorted(root.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        files = [f for f in d.glob("run_*.jsonl") if "messages" not in f.name]
        if not files:
            continue
        if sum(f.stat().st_size for f in files) > 400_000:
            continue
        picked.append(d)
        if len(picked) >= 6:
            break
    if not picked:
        pytest.skip("真语料里没有小样本 run")
    for d in picked:
        m = compute_run_metrics(d.name, d)
        if m["turns_observed"] is None or not m["llm_calls"]:
            continue
        assert m["turns_observed"] <= m["llm_calls"], d.name
