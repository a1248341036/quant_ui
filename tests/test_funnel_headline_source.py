"""§70.208 / §70.209 / 缺陷 LM / LX：漏斗每一档的「率」必须用**该阶段自己**的母体。

两条独立的结构性零叠在一起，把「海选过线率」印成 0.00%：

1. **LM（读侧没人写）** —— `bench/extended_metrics` 的 headline 读
   `funnel["stage_one_yield_pct"]` / `["gate_survival_pct"]`，而生产端
   `run_metrics._parse_steps` 只写 8 个**阶段计数**键 ⇒ 键名不存在，`or 0.0` 兜底
   变成 103/103 run 的 `CONSTANT_ZERO`。
2. **LX（母体错位）** —— 补上写侧后，第一版把分子取成 `candidate_stored`、
   分母取成「评过的表达式数」，而字段名叫「海选过线率」。实测 245 个 run：
   `stage_one` 通过 66 / 失败 426（**13.41%**），同期 `candidate_stored` 合计 0
   ⇒ 旧公式照样印 0.00%。

本文件锁三件事：①口径公式用阶段自己的计数对；②分文分母为 0 时留 `None` 而不是 0.0
（纪律 218）；③漏斗的**漏点**（过线后没走到二阶段）要有计数，不再静默蒸发
（`submit.py` 的正交性分支此前一行日志都不打）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaagent.factor.mining.bench.extended_metrics import (
    _resolve_funnel_pct,
    compute_extended_metrics,
)
from alphaagent.factor.mining.run_metrics import _parse_steps, compute_run_metrics

_SUBMIT_PY = (
    Path(__file__).resolve().parents[1]
    / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py"
)


def _step(step: str, msg: str = "f", **fields) -> str:
    """按 `runlog.log_step` 的真实行形状拼一行 steps.log。"""
    parts = ["2026-09-14 13:50:23", "|INFO|", "turn=1", "|", step, "|", msg]
    for key, value in fields.items():
        if value is None:
            continue
        parts.append(f"| {key}={value}")
    return " ".join(parts)


def _write_run(tmp_path: Path, lines: list[str]) -> Path:
    (tmp_path / "steps.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


# ── ① 计数解析：正交性这一档必须能被数到 ────────────────────────────────
def test_parse_steps_counts_orthogonality(tmp_path):
    run_dir = _write_run(tmp_path, [
        _step("submit.stage_one", passed=True),
        _step("submit.stage_one", passed=True),
        _step("submit.stage_one", passed=False, fail=["icir"]),
        _step("submit.orthogonality", passed=True, hook="configured"),
        _step("submit.orthogonality", passed=False, hook="configured",
              reason="correlation_threshold"),
        _step("submit.stage_two", passed=False),
        _step("submit.engine_gate", passed=False, fail=["max_cs_corr"]),
    ])
    stage, gate_fails, s1_fails = _parse_steps(run_dir)
    assert stage["stage_one_pass"] == 2
    assert stage["stage_one_fail"] == 1
    assert stage["ortho_pass"] == 1
    assert stage["ortho_fail"] == 1
    assert stage["stage_two_fail"] == 1
    assert stage["gate_fail"] == 1
    assert s1_fails == {"icir": 1}
    assert gate_fails == {"max_cs_corr": 1}


# ── ② 海选过线率：分母是海选自己跑过的次数，不是入库数 ──────────────────
def test_stage_one_yield_uses_stage_one_mother(tmp_path):
    # 66 过 / 426 不过；一次都没入库（真实语料就是这样）
    lines = [_step("submit.stage_one", passed=True)] * 66
    lines += [_step("submit.stage_one", passed=False, fail=["icir"])] * 426
    run_dir = _write_run(tmp_path, lines)
    fn = compute_run_metrics("run_x", run_dir)["funnel"]
    assert fn["stage_one_pass"] == 66
    assert fn["stage_one_fail"] == 426
    assert fn["stage_one_yield_pct"] == pytest.approx(13.41, abs=1e-9)
    # 关键回归：分母若退回「评过的表达式数 / 入库数」，这里会是 0.0
    assert fn["stage_one_yield_pct"] != 0.0


# ── ③ 分文分母为 0 ⇒ None，不是 0.0（纪律 218）─────────────────────────
def test_rates_are_none_when_stage_never_ran(tmp_path):
    run_dir = _write_run(tmp_path, [_step("submit.stage_one", passed=True)])
    fn = compute_run_metrics("run_y", run_dir)["funnel"]
    assert fn["gate_survival_pct"] is None
    assert fn["stage_one_yield_pct"] == pytest.approx(100.0)


# ── ④ 漏斗漏点：过线之后有没有走到二阶段 ───────────────────────────────
def test_dropped_before_stage_two_is_counted(tmp_path):
    lines = [_step("submit.stage_one", passed=True)] * 3
    lines += [_step("submit.stage_two", passed=False)] * 1
    run_dir = _write_run(tmp_path, lines)
    fn = compute_run_metrics("run_z", run_dir)["funnel"]
    assert fn["dropped_before_stage_two"] == 2
    assert fn["stage_two_invocation_pct"] == pytest.approx(33.33, abs=1e-9)


# ── ⑤ 旧形状（只有计数）也要解析出正确母体，而不是 0 ────────────────────
_LEGACY = {
    "stage_one_pass": 66, "stage_one_fail": 426,
    "stage_two_pass": 1, "stage_two_fail": 15,
    "gate_pass": 0, "gate_fail": 16,
}


def test_legacy_counts_use_own_mother():
    val, src = _resolve_funnel_pct(
        _LEGACY, "stage_one_yield_pct", ("stage_one_pass",),
        ("stage_one_pass", "stage_one_fail"), 0, 0,
    )
    assert src == "base_counts"
    assert val == pytest.approx(13.41, abs=1e-9)
    # 修前这里拿 stage_two_pass / 评过表达式数 ⇒ 印 0.0
    assert val != 0.0


def test_legacy_gate_survival_counts_attempts():
    val, src = _resolve_funnel_pct(
        _LEGACY, "gate_survival_pct", ("gate_pass",), ("gate_pass", "gate_fail"), 0, 0,
    )
    assert (val, src) == (0.0, "base_counts")   # 门跑过 16 次、0 次通过 = 真零


def test_legacy_stage_two_invocation():
    val, src = _resolve_funnel_pct(
        _LEGACY, "stage_two_invocation_pct", ("stage_two_pass", "stage_two_fail"),
        ("stage_one_pass",), 0, 0,
    )
    assert src == "base_counts"
    assert val == pytest.approx(1.52, abs=1e-9)


def test_prefers_written_pct_then_self_then_none():
    val, src = _resolve_funnel_pct(
        {"stage_one_yield_pct": 7.5, "stage_one_pass": 3, "stage_one_fail": 1},
        "stage_one_yield_pct", ("stage_one_pass",),
        ("stage_one_pass", "stage_one_fail"), 9, 9,
    )
    assert (val, src) == (7.5, "base_pct")

    val, src = _resolve_funnel_pct({}, "stage_one_yield_pct", ("stage_one_pass",),
                                   ("stage_one_pass", "stage_one_fail"), 3, 4)
    assert (val, src) == (75.0, "self_counted")

    val, src = _resolve_funnel_pct({}, "stage_one_yield_pct", ("stage_one_pass",),
                                   ("stage_one_pass", "stage_one_fail"), 3, 0)
    assert (val, src) == (None, "absent")


# ── ⑥ headline 三级解析在同一次调用里必须自洽 ────────────────────────────
def test_headline_reads_legacy_counts(tmp_path):
    out = compute_extended_metrics("run_l", tmp_path, base_metrics={"funnel": _LEGACY},
                                   events=[])
    hl = out["headline"]
    assert hl["stage_one_yield_pct"] == pytest.approx(13.41, abs=1e-9)
    assert hl["gate_survival_pct"] == 0.0
    assert hl["stage_two_invocation_pct"] == pytest.approx(1.52, abs=1e-9)
    assert hl["dropped_before_stage_two"] == 50
    assert hl["funnel_source"]["stage_one_yield_pct"] == "base_counts"


def test_headline_is_null_without_any_funnel(tmp_path):
    out = compute_extended_metrics("run_m", tmp_path, base_metrics={}, events=[])
    hl = out["headline"]
    assert hl["stage_one_yield_pct"] is None
    assert hl["gate_survival_pct"] is None
    assert hl["stage_two_invocation_pct"] is None
    assert set(hl["funnel_source"].values()) == {"absent"}


# ── ⑦ 写侧：正交性分支必须留日志，且不能把「没跑过的二阶段」写成「判它不过」──
def test_submit_logs_orthogonality_before_blocking():
    src = _SUBMIT_PY.read_text(encoding="utf-8", errors="ignore")
    i_log = src.find('"submit.orthogonality"')
    i_block = src.find('"offline_orthogonality_blocked"')
    assert i_log != -1, "正交性分支必须落一行 log_step（否则 50 次过线静默蒸发）"
    assert i_block != -1
    assert i_log < i_block, "日志必须在退回之前落盘，否则走不到"
    # 卡在哪一档写在自己的字段上；stage_two 此时没跑过，不许塞 fail_reasons
    assert 'payload["delivery_check"]["orthogonality"]' in src
