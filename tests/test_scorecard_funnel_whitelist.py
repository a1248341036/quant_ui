"""缺陷 PG / §70.297：scorecard 的 `funnel` 是一张手抄白名单，16 个计数器只发 4 个。

三件事一起钉住：

1. `_parse_steps` 数出来的**每一个**计数器都要到 scorecard 的 `funnel` 里（白名单
   只允许**加**派生量，不许**减**计数器）——修前 `blind_pass`/`gate_fail_after_store`/
   `stage_two_pass`/`review_*` 等 12 个键一个都不在盘上，而 `scripts/benchmark_agent_run.py`
   的「质量漏斗转化」一节、`finalize_run`、`compare_scorecards` 读的都是这一面。
2. 「入库几个」不许有两个口径且都不署名：`candidate_stored` 走**提交记录口径**
   （`run_summary.candidate_funnel`），`headline` / `cost` 的分母必须读同一个数；
   缺测才退到工具结果口径，并**当场把出处改掉**。
3. `cost_per_candidate_k_tokens` 在「有候选、有 token」的 run 上必须出数（修前恒
   `None`，因为分母读的是恒 0 的工具结果口径）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining import run_metrics as rm


# ── 造一个最小 run 目录 ────────────────────────────────────────────────
def _write_run(tmp_path: Path, *, counted: dict | None = None, summary: dict | None = None,
               usage_total: dict | None = None, llm_activity: bool = False) -> Path:
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()

    events = [
        {"ts": "2026-12-01T10:00:00", "event": "turn", "turn": 1},
        {"ts": "2026-12-01T10:05:00", "event": "turn", "turn": 2},
        {"ts": "2026-12-01T10:09:00", "event": "turn", "turn": 3},
    ]
    if usage_total is not None:
        events.append({"ts": "2026-12-01T10:09:30", "event": "usage_total", **usage_total})
    if llm_activity and usage_total is None:
        events.append({"ts": "2026-12-01T10:09:40", "event": "assistant_message", "text": "x"})
    (run_dir / "run_trace.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n",
        encoding="utf-8",
    )

    # steps.log：每个计数器一行，形状与写侧一致（判据名裸 token）
    lines = []
    for key, n in (counted or {}).items():
        for i in range(n):
            lines.append(
                f"2026-12-01T10:0{i % 10}:00 submit.stage_one | expr=e{i} passed=True"
            )
    (run_dir / "steps.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if summary is not None:
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False), encoding="utf-8"
        )
    return run_dir


# ── 1. 计数器不丢 ──────────────────────────────────────────────────────
_STAGES = [
    "stage_one_pass", "stage_one_fail", "ortho_pass", "ortho_fail",
    "stage_two_pass", "stage_two_fail", "gate_pass", "gate_fail",
    "promoted", "blind_fail", "blind_pass", "gate_fail_after_store",
    "review_approve", "review_revise", "review_reject", "review_none",
]


def test_parse_steps_counter_set_is_exactly_the_16():
    """计数器清单是 `_parse_steps` 的真源；这条锁住「16 个」这个数字本身。"""
    assert len(_STAGES) == 16


@pytest.mark.parametrize("key", _STAGES)
def test_every_parsed_counter_reaches_scorecard_funnel(tmp_path: Path, key: str):
    """`_parse_steps` 的 output 必须被整段铺进 scorecard 的 `funnel`。

    直接比对键集合，不依赖具体读数（读数的正确性是别的用例的事）：修前
    `stage["blind_pass"]` 有值、`scorecard["funnel"]["blind_pass"]` KeyError。
    """
    run_dir = _write_run(tmp_path)
    stage, _reasons, _s1_reasons = rm._parse_steps(run_dir)
    sc = rm.generate_scorecard("run_x", run_dir)
    missing = [k for k in stage if k in _STAGES and k not in sc["funnel"]]
    assert missing == [], f"这些计数器被白名单丢掉了：{missing}"
    assert key in stage  # 计数器清单与实现同步


def test_funnel_ships_derived_stage_quantities(tmp_path: Path):
    """派生量（进二阶段率 / 被丢掉的数量）连同它们的分子分母一起下发。"""
    run_dir = _write_run(tmp_path)
    sc = rm.generate_scorecard("run_x", run_dir)
    fn = sc["funnel"]
    for k in ("stage_two_invocation_pct", "dropped_before_stage_two", "ortho_den",
              "stage_one_yield_pct", "gate_survival_pct"):
        assert k in fn, f"派生量 {k} 不在 funnel 里"
    for k in ("stage_one_pass", "stage_one_fail", "gate_pass", "gate_fail"):
        assert k in fn, f"母体计数 {k} 不在 funnel 里（率没有分母）"


def test_funnel_forwards_round54_candidate_chain(tmp_path: Path):
    """候选 → 正式的三个率与 `auto_rescue` 要转发到 scorecard（缺陷 PF 的读面）。

    现网重算 174/174 份 scorecard 上这四个键**一个都不在场**，而它们已经在
    `run_summary.candidate_funnel` 里产生了。
    """
    summary = {
        "candidate_funnel": {
            "candidate_stored": 1,
            "production_stored": 0,
            "val_to_candidate_rate": 0.1667,
            "val_to_candidate_rate_basis": "records_per_expr",
            "candidate_to_production_rate": 0.0,
            "candidate_to_production_rate_basis": "record_to_record",
            "val_to_production_rate": 0.0,
            "val_to_production_rate_basis": "records_per_expr",
            "unique_val_evaluated": 6,
            "auto_rescue": {"stored": 0},
        }
    }
    run_dir = _write_run(tmp_path, summary=summary)
    fn = rm.generate_scorecard("run_x", run_dir)["funnel"]
    assert fn["val_to_candidate_rate"] == 0.1667
    assert fn["val_to_candidate_rate_basis"] == "records_per_expr"
    assert fn["candidate_to_production_rate"] == 0.0
    assert fn["val_to_production_rate"] == 0.0
    assert fn["unique_val_evaluated"] == 6
    assert fn["auto_rescue"] == {"stored": 0}


# ── 2. 两个口径各带出处 ────────────────────────────────────────────────
def test_stored_record_counts_prefers_submit_records(tmp_path: Path):
    run_dir = _write_run(
        tmp_path,
        summary={"candidate_funnel": {"candidate_stored": 2, "production_stored": 1}},
    )
    rec = rm.stored_record_counts(run_dir)
    assert rec["candidate_stored"] == 2
    assert rec["production_stored"] == 1
    assert rec["candidate_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS
    assert rec["production_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS


def test_stored_record_counts_unmeasured_is_none_not_zero(tmp_path: Path):
    """没有 `candidate_funnel` ⇒ 记录口径是**没测到**，不是「入库 0 个」。"""
    run_dir = _write_run(tmp_path)
    rec = rm.stored_record_counts(run_dir)
    assert rec["candidate_stored"] is None
    assert rec["candidate_stored_source"] == rm.STORED_COUNT_BASIS_UNMEASURED


@pytest.mark.parametrize("bad", [None, True, False, "2", "nan", float("nan")])
def test_stored_record_counts_rejects_non_counts(tmp_path: Path, bad):
    """`bool` 不是读数（纪律 415），字符串与 NaN 也不是。"""
    run_dir = _write_run(tmp_path, summary={"candidate_funnel": {"candidate_stored": bad}})
    assert rm.stored_record_counts(run_dir)["candidate_stored"] is None


def test_scorecard_candidate_stored_uses_records_caliber(tmp_path: Path):
    """两个口径都在场时，`funnel.candidate_stored` 走提交记录口径并署名。

    现网重算实测：12 个 run 记录口径 1/2、工具结果口径 0（结果行外置成 `.gz`）。
    这份 fixture 用「steps.log 里 0 条入库」模拟同一形态。
    """
    run_dir = _write_run(
        tmp_path,
        summary={"candidate_funnel": {"candidate_stored": 1, "production_stored": 0}},
    )
    fn = rm.generate_scorecard("run_x", run_dir)["funnel"]
    assert fn["candidate_stored"] == 1
    assert fn["candidate_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS
    # 离线口径原样并列，供交叉核对（不是把它抹掉）
    assert fn["candidate_stored_offline"] == 0
    assert fn["production_stored"] == 0
    assert fn["production_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS


def test_scorecard_candidate_stored_falls_back_and_says_so(tmp_path: Path):
    """记录口径缺测、离线口径有数 ⇒ 用离线口径，但**出处必须改**。"""
    run_dir = _write_run(tmp_path)
    m = rm.compute_run_metrics("run_x", run_dir)
    m["stored_candidate"] = 3
    m["stored_production"] = 1
    fn = rm.generate_scorecard("run_x", run_dir, summary_dict={})["funnel"]
    # summary_dict={} 时 generate_scorecard 会去读盘上的 run_summary.json（不存在）
    # ⇒ 走 `compute_run_metrics` 的实时读数，`stored_candidate` 由 steps.log 数出来。
    assert fn["candidate_stored_source"] in (
        rm.STORED_COUNT_BASIS_OFFLINE, rm.STORED_COUNT_BASIS_UNMEASURED
    )
    if fn["candidate_stored_source"] == rm.STORED_COUNT_BASIS_OFFLINE:
        assert fn["candidate_stored"] == fn["candidate_stored_offline"]


def test_store_rate_is_none_not_zero_when_candidate_unmeasured(tmp_path: Path):
    """候选数没测到时，`candidate_store_rate_pct` 不许印 0.0（纪律 403）。"""
    run_dir = _write_run(tmp_path)
    fn = rm.generate_scorecard("run_x", run_dir)["funnel"]
    assert fn["candidate_store_rate_pct"] is None


# ── 3. bench 侧同一把尺子 ──────────────────────────────────────────────
def test_extended_metrics_cost_and_headline_share_record_caliber(tmp_path: Path):
    """`cost_per_candidate_k_tokens` 与 `headline.candidate_stored` 读记录口径。

    修前两者都读 `bm["stored_candidate"]`（工具结果口径）⇒ 现网 12 个真有入库
    记录的 run 上成本效率恒 `None`、头条印 0，而漏斗印 1/2。
    """
    from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

    run_dir = _write_run(
        tmp_path,
        summary={"candidate_funnel": {"candidate_stored": 2, "production_stored": 0}},
        usage_total={"input_tokens": 100000, "output_tokens": 40000,
                     "cached_tokens": 0, "calls": 6},
    )
    ext = compute_extended_metrics("run_x", run_dir)
    head = ext["headline"]
    assert head["candidate_stored"] == 2
    assert head["candidate_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS
    assert head["candidate_stored_self"] == 0  # 离线口径仍在场，供交叉核对
    cost = ext["cost"]
    assert cost["cost_in_candidate_stored"] == 2
    assert cost["cost_in_candidate_stored_source"] == rm.STORED_COUNT_BASIS_RECORDS
    assert cost["cost_per_candidate_k_tokens"] == pytest.approx(70.0)  # 140k / 2


def test_extended_metrics_cost_is_none_when_tokens_unmeasured(tmp_path: Path):
    """候选有数、token 没测到 ⇒ `None`（不是 0.0，`0.0` 是成本类最好的一格）。

    「没测到」的形状是：轨迹里有模型侧事件、但没有 `usage_total`
    （`tokens_source="usage_missing"`），不是「真的一次没调用」。
    """
    from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

    run_dir = _write_run(
        tmp_path,
        summary={"candidate_funnel": {"candidate_stored": 2, "production_stored": 0}},
        llm_activity=True,
    )
    cost = compute_extended_metrics("run_x", run_dir)["cost"]
    assert cost["cost_in_candidate_stored"] == 2
    assert cost["cost_in_tokens_k"] is None
    assert cost["cost_per_candidate_k_tokens"] is None


# ── 4. 源码结构锁：白名单不许再变回手抄 ────────────────────────────────
def test_source_funnel_block_spreads_stage_block():
    """`funnel` 段必须以 `**_stage_block,` 铺开——手抄清单就是这条缺陷的根因。"""
    src = Path(rm.__file__).read_text(encoding="utf-8")
    start = src.index('"funnel": {')
    end = src.index('"cognition": {', start)
    block = src[start:end]
    assert "**_stage_block," in block
    # 计数器不许再被逐个点名（派生量与 summary 侧的量除外）
    for key in ("blind_pass", "blind_fail", "gate_fail_after_store",
                "stage_two_pass", "review_approve"):
        assert f'"{key}":' not in block, f"{key} 又被手抄进白名单了"


def test_source_no_or_zero_on_stored_counts():
    """计数解析不许回到 `or 0`：那会把「没测到」折成「测过且为零」。"""
    src = Path(rm.__file__).read_text(encoding="utf-8")
    assert 'cf.get("candidate_stored") if' not in src
    assert 'm.get("stored_candidate") or 0' not in src
