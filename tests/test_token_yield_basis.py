"""缺陷 PE（§70.295）：`token_factor_yield` 的基座必须与 cost 指标同源。

修前同一个「每 100k token 产出几个候选」有两个基座：
`summary.token_factor_yield` 分母是**输出 token**，bench 的可判定指标
`cost_per_candidate_k_tokens` 分母是**输入 + 输出**。真语料 139 个带
`usage_total` 的 run 实测 输入/输出 比 p10 7.10 / p50 13.78 / p90 38.18 /
max 93.74；12 个真有候选的 run 上两种基座差 10.7×~71.8×。

顺带修同族的第三态塌陷：bench 成本段 `float(... or 0.0)` 把「token 没测到」
折成 `0`，除以`候选数`之后印出 `cost_per_candidate_k_tokens = 0.0`
—— 成本指标里最好的一格。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining import run_metrics
from alphaagent.factor.mining.bench import extended_metrics


# ── 夹具：一个最小可跑 run 目录 ────────────────────────────────────────


def _write_run(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in events)
    (run_dir / "run_1.jsonl").write_text(lines + "\n", encoding="utf-8")
    (run_dir / "steps.log").write_text("", encoding="utf-8")


def _usage(ts: str, input_tokens: int, output_tokens: int) -> dict:
    return {
        "ts": ts,
        "event": "usage_total",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "calls": 3,
    }


# ── 1. 唯一实现的真值表 ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "cand, token_k, expected",
    [
        (2, 2000.0, 0.1),     # 2 候选 / (2000k/100 = 20 个 100k) = 0.1
        (1, 4695.6, 0.02),    # 真语料 2601a1d04e3e 的总量基座
        (0, 2000.0, 0.0),     # 测到、真是零产出 ⇒ 0.0（不是 None）
        (2, 0.0, None),       # 分母为 0 ⇒ 没测到可谈的率
        (2, None, None),      # 分母缺测
        (None, 2000.0, None),  # 分子缺测
        (True, 2000.0, None),  # bool 不是读数
        (2, float("nan"), None),
    ],
)
def test_token_yield_per_100k_truth_table(cand, token_k, expected):
    assert run_metrics.token_yield_per_100k(cand, token_k) == expected


# ── 2. scorecard：两个基座各说各的，主键与 bench 同源 ──────────────────


def test_scorecard_yield_uses_total_tokens(tmp_path):
    run_dir = tmp_path / "run_basis"
    _write_run(
        run_dir,
        [_usage("2026-12-11T00:02:00Z", input_tokens=1_900_000, output_tokens=100_000)],
    )
    sc = run_metrics.generate_scorecard(
        "run_basis", run_dir, summary_dict={"candidate_funnel": {"candidate_stored": 2}}
    )
    sm = sc["summary"]
    # 总量 2000k ⇒ 2 / 20 = 0.1；输出基座 100k ⇒ 2 / 1 = 2.0（修前它被当主键）
    assert sm["token_factor_yield"] == 0.1
    assert sm["output_token_factor_yield"] == 2.0
    assert sm["token_factor_yield_basis"] == run_metrics.TOKEN_YIELD_BASIS_TOTAL
    assert sm["token_factor_yield_unmeasured"] is None
    # 主键必须与 bench 的 cost 指标互为倒数（同一条 token 母体）
    assert round(100.0 / sm["token_factor_yield"], 1) == round(2000.0 / 2, 1)


def test_scorecard_yield_none_when_tokens_unmeasured(tmp_path):
    """有 LLM 活动但没有 `usage_total` ⇒ 主键 `None`，且给出具名理由。"""
    run_dir = tmp_path / "run_notok"
    _write_run(
        run_dir,
        [
            {"ts": "2026-12-11T00:00:00Z", "event": "turn_start"},
            {"ts": "2026-12-11T00:00:30Z", "event": "agent_thinking", "content": "thinking"},
        ],
    )
    sm = run_metrics.generate_scorecard(
        "run_notok", run_dir, summary_dict={"candidate_funnel": {"candidate_stored": 1}}
    )["summary"]
    assert sm["token_factor_yield"] is None
    assert sm["token_factor_yield_unmeasured"] == "tokens_unmeasured"
    # 输出基座同样缺测 ⇒ 也是 None（不许拿一个 0 顶上）
    assert sm["output_token_factor_yield"] is None
    # 基座是键的定义，不随这次测没测到而变化
    assert sm["token_factor_yield_basis"] == run_metrics.TOKEN_YIELD_BASIS_TOTAL


def test_scorecard_yield_zero_candidates_is_zero_not_null(tmp_path):
    """测到 token、候选数真为 0 ⇒ 0.0（「一个都没产出」是读数，不是缺测）。"""
    run_dir = tmp_path / "run_zero"
    _write_run(run_dir, [_usage("2026-12-11T00:02:00Z", 900_000, 100_000)])
    sm = run_metrics.generate_scorecard(
        "run_zero", run_dir, summary_dict={"candidate_funnel": {"candidate_stored": 0}}
    )["summary"]
    assert sm["token_factor_yield"] == 0.0
    assert sm["token_factor_yield_unmeasured"] is None


# ── 3. bench 成本段：token 缺测时成本指标是 None，不是 0.0 ─────────────


def _bench_metrics(tmp_path, base_metrics: dict, events: list[dict] | None = None) -> dict:
    run_dir = tmp_path / "bench_run"
    _write_run(run_dir, events or [])
    return extended_metrics.compute_extended_metrics("bench_run", run_dir, base_metrics=base_metrics)


def test_cost_per_candidate_is_none_when_tokens_unmeasured(tmp_path):
    block = _bench_metrics(
        tmp_path,
        {"stored_candidate": 2, "stored_production": 0,
         "output_k_tokens": None, "input_k_tokens": None},
    )["cost"]
    # 修前这里是 0.0（成本指标里最好的一格）
    assert block["cost_per_candidate_k_tokens"] is None
    assert block["cost_per_production_k_tokens"] is None


def test_cost_per_candidate_uses_total_tokens_when_measured(tmp_path):
    block = _bench_metrics(
        tmp_path,
        {"stored_candidate": 2, "stored_production": 1,
         "output_k_tokens": 100.0, "input_k_tokens": 1900.0},
    )["cost"]
    assert block["cost_per_candidate_k_tokens"] == 1000.0  # 2000k / 2
    assert block["cost_per_production_k_tokens"] == 2000.0


def test_cost_of_first_pass_none_without_per_turn_usage(tmp_path):
    """首过轮及之前没有逐轮 token 读数 ⇒ `None`（修前印 0.0「免费过线」）。"""
    run_dir = tmp_path / "fp_run"
    rows = [
        {
            "ts": "2026-12-11T00:00:10Z",
            "event": "turn_start",
            "turn": 0,
        },
        {
            "ts": "2026-12-11T00:00:20Z",
            "event": "tool_results",
            "turn": 0,
            "results": [
                {
                    "name": "evaluate_factor",
                    "arguments_raw": "rank(close)",
                    "result": {"ok": True, "passed": True, "ic": 0.02,
                               "screen_rules": []},
                }
            ],
        },
    ]
    _write_run(run_dir, rows)
    block = extended_metrics.compute_extended_metrics(
        "fp_run", run_dir, base_metrics={"stored_candidate": 0, "stored_production": 0}
    )["cost"]
    assert block["first_pass_turn"] == 0
    assert block["cost_of_first_pass_k_tokens"] is None


def test_cost_of_first_pass_measured_when_usage_present(tmp_path):
    run_dir = tmp_path / "fp_ok"
    _write_run(
        run_dir,
        [
            {"ts": "2026-12-11T00:00:05Z", "event": "turn_start", "turn": 0},
            {"ts": "2026-12-11T00:00:06Z", "event": "usage",
             "turn": 0, "input_tokens": 3000, "output_tokens": 1000},
            {"ts": "2026-12-11T00:00:20Z", "event": "tool_results", "turn": 0,
             "results": [{"name": "evaluate_factor", "arguments_raw": "rank(close)",
                          "result": {"ok": True, "passed": True, "ic": 0.02,
                                     "screen_rules": []}}]},
        ],
    )
    block = extended_metrics.compute_extended_metrics(
        "fp_ok", run_dir, base_metrics={"stored_candidate": 0, "stored_production": 0}
    )["cost"]
    assert block["first_pass_turn"] == 0
    assert block["cost_of_first_pass_k_tokens"] == 4.0  # 4k token


# ── 4. 结构锁：token 派生的率不许出现第二个除法 ─────────────────────────


def test_no_second_division_for_token_yield():
    src = Path(run_metrics.__file__).read_text(encoding="utf-8")
    assert "cand_stored / (output_k / 100.0)" not in src
    assert "token_factor_yield = round(" not in src


def test_cost_block_has_no_or_zero_token_fallback():
    src = Path(extended_metrics.__file__).read_text(encoding="utf-8")
    assert 'bm.get("output_k_tokens") or 0.0' not in src
    assert 'bm.get("input_k_tokens") or 0.0' not in src
