"""§70.211 / 缺陷 LZ：`delivery_check` 少了引擎裁决这一档，`promotion_status` 只写在
**没入库**的那条出口上 ⇒ 「进了候选池」被读成「过了实盘门」。

两处结构性缺口，读侧与写侧各一半：

1. **写侧档位缺一档** —— `submit.py` 造 `payload["delivery_check"]` 时只有
   `blind_test` / `stage_one` / `stage_two` 三档。唯一读这个键的离线消费点
   `scripts/ingest_original_arm_factors.py:122` 读的是
   `(result.get("delivery_check") or {}).get("engine_gate")` ⇒ 恒 `None`
   （602 条 submit 回执实测覆盖 **0/602**）。别的读侧只能去啃 `engine_backtest`
   这个自由形状的 payload 顶层键 —— 同一条链路上「四档不同源、不同形状」。
2. **写侧终局状态只写了一条出口** —— `promotion_status` 只在正交性拦截分支上有值
   （实测 602 条回执：`None` 552、`offline_orthogonality_blocked` 50）
   ⇒ 真正**写了 registry 状态**的 112 条提交一条都读不到，而那 50 条有值的
   恰恰是不入库的。于是「候选池里 15 条、生产 0 条」在回执里看不出来。

本文件锁四件事：①三态（executed / disabled / not_evaluated）在同一字段上可分，
`None`（没跑到）不许写成 `False`（判它不过，纪律 226）；②每条终局出口都写
`promotion_status`，且与 registry 同字面量；③`steps.log` 级能数出「存了但没过门」；
④口径一致：历史 payload 仅有 `engine_backtest` 时仍能读出同一件事（不回填、不猜）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
from alphaagent.factor.mining.delivery.submit import (
    _eg_delivery_entry,
    _eg_not_evaluated,
)
from alphaagent.factor.mining.run_metrics import _parse_steps, compute_run_metrics

_SUBMIT_PY = (
    Path(__file__).resolve().parents[1]
    / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py"
)


def _step(step: str, msg: str = "f", **fields) -> str:
    parts = ["2026-09-14 13:50:23", "|INFO|", "turn=1", "|", step, "|", msg]
    for key, value in fields.items():
        if value is None:
            continue
        parts.append(f"| {key}={value}")
    return " ".join(parts)


def _write_run(tmp_path: Path, lines: list[str]) -> Path:
    (tmp_path / "steps.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def _submit_event(result: dict, expr: str = "close/ts_mean(close,5)") -> dict:
    return {
        "event": "tool_results",
        "ts": "2026-09-14 13:50:23",
        "turn": 1,
        "results": [
            {
                "tool_call_id": "c1",
                "name": "submit_factor",
                "arguments": {"expression": expr},
                "result": result,
            }
        ],
    }


# ── ① `_eg_not_evaluated`：没跑到 ≠ 判它不过 ───────────────────────────────
def test_not_evaluated_is_none_not_false():
    entry = _eg_not_evaluated("blocked_at_stage_one_precheck")
    assert entry["passed"] is None, "「这一档没跑」不许印成 False（纪律 226）"
    assert entry["skipped"] is True
    assert entry["status"] == "not_evaluated"
    assert entry["fail_reasons"] == []
    assert entry["reason"] == "blocked_at_stage_one_precheck"


# ── ② `_eg_delivery_entry` 三态 ────────────────────────────────────────────
def test_entry_disabled_when_gate_off():
    entry = _eg_delivery_entry(None, enabled=False)
    assert entry["passed"] is None
    assert entry["status"] == "disabled"
    assert entry["reason"] == "engine_gate_disabled"


def test_entry_not_evaluated_when_gate_never_returned():
    for bad in (None, "x", [], 0):
        entry = _eg_delivery_entry(bad, enabled=True)
        assert entry["passed"] is None
        assert entry["status"] == "not_evaluated"
        assert entry["reason"] == "engine_gate_not_run"


def test_entry_executed_pass_and_fail():
    ok = _eg_delivery_entry({"passed": True, "fail_reasons": []}, enabled=True, freq="weekly")
    assert (ok["passed"], ok["status"], ok["skipped"]) == (True, "executed", False)
    assert ok["freq"] == "weekly"

    bad = _eg_delivery_entry(
        {"passed": False, "fail_reasons": ["max_cs_corr"], "window": {"days": 484}},
        enabled=True,
    )
    assert (bad["passed"], bad["status"]) == (False, "executed")
    assert bad["fail_reasons"] == ["max_cs_corr"]
    assert bad["window"] == {"days": 484}


def test_entry_keeps_error_text():
    entry = _eg_delivery_entry({"passed": False, "fail_reasons": [], "error": "boom"}, enabled=True)
    assert entry["error"] == "boom"


# ── ③ 写侧：四档齐 + 每条终局出口都写 promotion_status ─────────────────────
def test_submit_writes_engine_gate_into_delivery_check():
    src = _SUBMIT_PY.read_text(encoding="utf-8", errors="ignore")
    # 覆盖点必须在候选入库（写 registry）之前算完，否则入库出口读不到
    assert 'payload["delivery_check"]["engine_gate"] = _eg_delivery_entry(' in src
    # 三条早期出口各带自己的「没跑到」原因
    for reason in (
        "blocked_at_stage_one_precheck",
        "blocked_at_blind_test",
        "blocked_before_engine_gate",
    ):
        assert reason in src, reason


def test_submit_writes_promotion_status_on_every_terminal_exit():
    src = _SUBMIT_PY.read_text(encoding="utf-8", errors="ignore")
    for status in (
        "not_stored",            # 三条早期出口（未写任何 registry 状态）
        "pending",               # 入库候选池
        "stage_two_failed",
        "engine_gate_failed",
        "production_ingest_failed",
        "promoted",
    ):
        assert f'"{status}"' in src, f"终局状态 {status} 必须有一个出口写它"


# ── ④ steps.log 级：「存了但没过门」可数 ───────────────────────────────────
def test_parse_steps_counts_gate_fail_after_store(tmp_path):
    run_dir = _write_run(tmp_path, [
        _step("submit.stage_one", passed=True),
        _step("submit.stage_two", passed=True),
        _step("submit.engine_gate", passed=False, fail=["max_cs_corr"]),
        _step("submit.candidate_stored", path="candidate_main/..."),
        _step("submit.engine_gate", passed=True),
        _step("submit.candidate_stored", path="candidate_main/..."),
    ])
    stage, _, _ = _parse_steps(run_dir)
    assert stage["gate_fail"] == 1
    assert stage["gate_pass"] == 1
    assert stage["gate_fail_after_store"] == 1, "门没过却照样入库的那次必须单独计数"


def test_parse_steps_does_not_inherit_previous_verdict(tmp_path):
    # 第一次提交门判失败并入池；第二次提交根本没走到门就退了。
    # 第二次的 candidate_stored 不该被上一次的 False 污染（纪律 226）。
    run_dir = _write_run(tmp_path, [
        _step("submit.start"),
        _step("submit.engine_gate", passed=False, fail=["max_cs_corr"]),
        _step("submit.candidate_stored"),
        _step("submit.start"),
        _step("submit.candidate_stored"),
    ])
    stage, _, _ = _parse_steps(run_dir)
    assert stage["gate_fail_after_store"] == 1


def test_parse_steps_zero_when_gate_never_runs(tmp_path):
    run_dir = _write_run(tmp_path, [
        _step("submit.stage_one", passed=False, fail=["icir"]),
    ])
    stage, _, _ = _parse_steps(run_dir)
    assert stage["gate_fail_after_store"] == 0
    assert compute_run_metrics("r", run_dir)["funnel"]["gate_fail_after_store"] == 0


# ── ⑤ headline：候选池条数与「存了没过门」并排，不让人读成进展 ─────────────
def test_headline_separates_candidate_store_from_gate(tmp_path):
    out = compute_extended_metrics(
        "run_lz", tmp_path,
        base_metrics={},
        events=[
            _submit_event({
                "candidate_stored": True,
                "delivery_check": {
                    "blind_test": {"passed": True},
                    "stage_one": {"passed": True},
                    "stage_two": {"passed": True},
                    "engine_gate": {"passed": False, "status": "executed",
                                    "fail_reasons": ["max_cs_corr"]},
                },
                "promotion_status": "engine_gate_failed",
            }),
            _submit_event({
                "candidate_stored": False,
                "delivery_check": {
                    "stage_one": {"passed": False},
                    "engine_gate": _eg_not_evaluated("blocked_before_engine_gate"),
                },
                "promotion_status": "not_stored",
            }, expr="amount/ts_mean(amount,20)"),
        ],
    )
    hl = out["headline"]
    assert hl["candidate_stored"] == 1
    assert hl["candidate_gate_failed"] == 1, "入池 1 条但门判失败 1 条，必须并排可见"
    assert hl["promotion_status_counts"]["engine_gate_failed"] == 1
    assert hl["promotion_status_counts"]["not_stored"] == 1


def test_headline_gate_failed_after_store_is_false_when_gate_not_run(tmp_path):
    out = compute_extended_metrics(
        "run_lz2", tmp_path,
        base_metrics={},
        events=[
            _submit_event({
                "candidate_stored": True,
                "delivery_check": {
                    "stage_one": {"passed": True},
                    "engine_gate": _eg_not_evaluated("blocked_before_engine_gate"),
                },
            }),
        ],
    )
    hl = out["headline"]
    assert hl["candidate_stored"] == 1
    assert hl["candidate_gate_failed"] == 0, "门没跑到不许算成过门失败"


# ── ⑥ 旧轨迹兼容：只有 engine_backtest 时也能读出同一件事（不回填、不猜）──
def test_legacy_payload_engine_backtest_still_reads(tmp_path):
    out = compute_extended_metrics(
        "run_lz3", tmp_path,
        base_metrics={},
        events=[
            _submit_event({
                "candidate_stored": True,
                "delivery_check": {
                    "blind_test": {"passed": True},
                    "stage_one": {"passed": True},
                    "stage_two": {"passed": True},
                },
                "engine_backtest": {"passed": False},
            }),
        ],
    )
    hl = out["headline"]
    assert hl["candidate_gate_failed"] == 1
    # 旧轨迹没有 promotion_status ⇒ 留 None，不按形状猜（纪律 200）
    assert hl["promotion_status_counts"] == {"None": 1}
