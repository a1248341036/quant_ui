"""缺陷 ML（§70.222）：`scorecard.summary` 四个「率」的母体与夹取。

`§70.221`（缺陷 MK）的处置清单第 5 条写的是「`summary` 三处假兜底改 `None`」，但**代码里
一直没落地**（纪律 255：文档说「已修」必须逐条与代码对撞）。306 份真实 `scorecard.json`
的分布就是证据：四个率 **306/306 全是数字**，`compute_utilization` 里 **176 份 `1.0`**、
`token_factor_yield` 里 **294 份 `0.0`**、`valid_attempt_ratio` 里 **85 份 `1.0`**、
`wall_time_minutes` 有 **33 份恰好 `0.1`**（`or 0.1` 的下限）。抽 80 个 run 活算：

* `compute_utilization` 真值 **42/80 大于 1.0**（1.035 ~ **2.542**）⇒ 夹取掩盖了「工具耗时
  是墙钟的两倍」，`1.0` 是**夹出来的**上限，不是「用满 100%」；
* `n_tool_results == 0` 的 **25/80** ⇒ `valid_attempt_ratio` / `token_factor_yield` 的分母
  为空，旧兜底分别印成 **1.0（最好）** 与 **0.0**；
* `wall_minutes == 0` 的 **7/80** ⇒ 旧兜底印成 `0.1 min` 并喂进 `eval_throughput`。

本文件守五件事：母体为 0 ⇒ `None`；真的 0 仍是 0.0；比值 >1 不许被夹；字段名与量对齐
（`tool_time_ratio` 取代 `compute_utilization`）；母体随读数落盘（纪律 251）。
"""
from __future__ import annotations

import json
from pathlib import Path

from alphaagent.factor.mining.run_metrics import compute_run_metrics, generate_scorecard


def _write_run(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in events)
    (run_dir / "run_1.jsonl").write_text(lines + "\n", encoding="utf-8")
    (run_dir / "steps.log").write_text("", encoding="utf-8")


def _usage(ts: str, *, input_tokens: int, output_tokens: int, cache_input: int = 0) -> dict:
    return {
        "ts": ts,
        "event": "usage_total",
        "calls": 3,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_input_tokens": cache_input,
    }


def _tools(ts: str, rows: list[dict]) -> dict:
    return {"ts": ts, "event": "tool_results", "turn": 1, "results": rows}


def _empty_run(tmp_path: Path) -> dict:
    """一个「什么都没发生」的 run：单个时间戳、没有 usage、没有工具调用。"""
    run_dir = tmp_path / "run_empty"
    _write_run(run_dir, [{"ts": "2026-12-11T00:00:00Z", "event": "turn_start"}])
    return generate_scorecard("run_empty", run_dir)


# ── 1. 母体为 0 ⇒ None（不许印 0、1、0.1）─────────────────────────────────


def test_no_mother_population_means_none_not_zero_or_one(tmp_path):
    """四个率的分母都为空 ⇒ 全 `None`；`wall_time_minutes` 不允许出现 `0.1` 下限。"""
    sm = _empty_run(tmp_path)["summary"]
    assert sm["wall_time_minutes"] is None
    assert sm["eval_throughput"] is None
    assert sm["valid_attempt_ratio"] is None
    assert sm["token_factor_yield"] is None
    assert sm["tool_time_ratio"] is None


def test_old_fabricated_keys_and_values_are_gone(tmp_path):
    """`compute_utilization`（夹过的旧量）不再落盘，`0.1` / `1.0` / `0.0` 三个假读数都不出现。"""
    sm = _empty_run(tmp_path)["summary"]
    assert "compute_utilization" not in sm
    assert "tool_time_ratio" in sm
    for bad in (0.1, 1.0):
        assert sm["wall_time_minutes"] != bad
        assert sm["valid_attempt_ratio"] != bad


def test_mother_population_is_persisted_with_the_rates(tmp_path):
    """母体随读数走（纪律 251）：`tool_minutes` / `output_k_tokens` / `n_tool_results` 落盘。"""
    sm = _empty_run(tmp_path)["summary"]
    assert sm["tool_minutes"] == 0.0
    assert sm["output_k_tokens"] == 0.0
    assert sm["n_tool_results"] == 0


# ── 2. 真的 0 仍然是 0.0（三态：没发生 / 发生了且为零 / 没测到）──────────────


def test_cache_miss_is_a_true_zero_not_none(tmp_path):
    """有 input token、缓存命中 0 ⇒ **真的 0.0**（这是测量值，不是缺值）。"""
    run_dir = tmp_path / "run_miss"
    _write_run(run_dir, [_usage("2026-12-11T00:00:00Z", input_tokens=1000, output_tokens=500, cache_input=0)])
    assert compute_run_metrics("run_miss", run_dir)["cache_hit_rate"] == 0.0
    assert generate_scorecard("run_miss", run_dir)["summary"]["cache_hit_rate"] == 0.0


def test_cache_hit_rate_none_when_no_input_tokens(tmp_path):
    """一个 input token 都没有 ⇒ `None`，不再靠 `or 1` 印成「命中率 0%」。"""
    run_dir = tmp_path / "run_notok"
    _write_run(run_dir, [{"ts": "2026-12-11T00:00:00Z", "event": "turn_start"}])
    assert compute_run_metrics("run_notok", run_dir)["cache_hit_rate"] is None
    assert generate_scorecard("run_notok", run_dir)["summary"]["cache_hit_rate"] is None


# ── 3. 比值可以 >1，不许夹 ──────────────────────────────────────────────


def test_tool_time_ratio_above_one_is_not_clamped(tmp_path):
    """墙钟 1 分钟、工具累计 2 分钟 ⇒ `2.0`（并行/重叠），旧代码在这里印 `1.0`。"""
    run_dir = tmp_path / "run_par"
    _write_run(
        run_dir,
        [
            {"ts": "2026-12-11T00:00:00Z", "event": "turn_start"},
            _tools("2026-12-11T00:00:30Z", [{"name": "evaluate_factor", "elapsed_seconds": 90.0}]),
            _tools("2026-12-11T00:01:00Z", [{"name": "evaluate_factor", "elapsed_seconds": 30.0}]),
        ],
    )
    m = compute_run_metrics("run_par", run_dir)
    assert m["wall_minutes"] == 1.0
    assert m["tool_minutes"] == 2.0
    sm = generate_scorecard("run_par", run_dir)["summary"]
    assert sm["tool_time_ratio"] == 2.0
    assert sm["tool_time_ratio"] > 1.0  # 没有被 min(1.0, ·) 夹掉


def test_normal_case_still_computes_every_rate(tmp_path):
    """正常 run（有耗时、有 token、有工具、有产出）四个率都要给出数字，不能「一律 None」。"""
    run_dir = tmp_path / "run_ok"
    _write_run(
        run_dir,
        [
            {"ts": "2026-12-11T00:00:00Z", "event": "turn_start"},
            _tools("2026-12-11T00:00:30Z", [{"name": "evaluate_factor", "elapsed_seconds": 30.0}]),
            _usage("2026-12-11T00:02:00Z", input_tokens=1000, output_tokens=1000, cache_input=400),
        ],
    )
    sm = generate_scorecard(
        "run_ok", run_dir, summary_dict={"candidate_funnel": {"candidate_stored": 2}}
    )["summary"]
    assert sm["wall_time_minutes"] == 2.0
    assert sm["eval_throughput"] == 0.5  # 1 次评估 / 2 分钟
    assert sm["valid_attempt_ratio"] == 1.0  # 1 次工具调用、0 次错误 ⇒ 真的 1.0
    # 改口径（缺陷 PE / §70.295）：`token_factor_yield` 的分母从**输出 token**
    # 改成**总量（输入+输出）**，与 bench 的 `cost_per_candidate_k_tokens` 同源。
    # 这里 input 1000 + output 1000 = 2k ⇒ 2 / 0.02 = 100.0；旧口径（只算输出
    # 1k）给 200.0，即同一格乐观 2 倍，真语料上这个倍数 p50 是 13.78 倍。
    assert sm["token_factor_yield"] == 100.0
    assert sm["output_token_factor_yield"] == 200.0
    assert sm["token_factor_yield_basis"] == "total_in_out"
    assert sm["tool_time_ratio"] == 0.25
    assert sm["cache_hit_rate"] == 0.4


def test_tool_error_rate_and_summary_agree_on_mother(tmp_path):
    """`valid_attempt_ratio` 的分子分母必须与 `compute_run_metrics.tool_error_rate` 同源。"""
    run_dir = tmp_path / "run_err"
    _write_run(
        run_dir,
        [
            {"ts": "2026-12-11T00:00:00Z", "event": "turn_start"},
            _tools(
                "2026-12-11T00:01:00Z",
                [
                    {"name": "evaluate_factor", "elapsed_seconds": 10.0, "result": {"error": "boom"}},
                    {"name": "evaluate_factor", "elapsed_seconds": 10.0, "result": {}},
                ],
            ),
        ],
    )
    m = compute_run_metrics("run_err", run_dir)
    sm = generate_scorecard("run_err", run_dir)["summary"]
    n_err = sum((m["error_breakdown"] or {}).values())
    assert m["n_tool_results"] == 2
    assert sm["n_tool_results"] == 2
    assert sm["n_tool_errors"] == n_err
    assert sm["valid_attempt_ratio"] == round(1 - (n_err / 2), 3)
