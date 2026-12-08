"""§70.210 / 缺陷 LY：写侧把大 payload 外置成 `.gz` 工件，读侧必须有对称的解析器。

`agentscope_run._emit` 在整条 `results` 序列化后超过 12,000 字节时，会把**整行**替换成存根
`{tool_call_id, name, elapsed_seconds, result_ref, result_sha256}` 并把真值写进
`artifacts_<stamp>/tool_results_<turn>_<sha1>.json.gz`（`results_externalized=True`）。
修前 `result_ref` 全仓只有那一个生产者、**零消费者** ⇒ 每个离线读 JSONL 的模块都看到
`result: None`，被 `res.get("result") if isinstance(...) else {}` 静默吃成「工具什么都没返回」。
实测 284 个 run / 59,160 条结果行：外置 461 条，其中 `submit_factor` **193/602 = 32.1%**
（`candidate_stored` 因此长期读成 0、`offline_orthogonality` 只看到 1 条而不是 43 条）。
"""
from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
from alphaagent.factor.mining.toolresults import (
    SOURCE_EXTERNAL,
    SOURCE_HASH,
    SOURCE_INLINE,
    SOURCE_MISSING,
    SOURCE_NO_RUN_DIR,
    SOURCE_UNPARSABLE,
    resolve_tool_result_rows,
)


def _write_ref(run_dir, rows, name="tool_results_3_deadbeef00.json.gz"):
    """按写侧形状落一个 .gz 工件，返回（相对 ref, sha256）。"""
    raw = json.dumps(rows, ensure_ascii=False)
    ref_rel = f"artifacts_20261209_120000/{name}"
    path = run_dir / ref_rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(raw)
    return ref_rel, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stub_event(ref, sha, name="submit_factor"):
    return {
        "event": "tool_results",
        "turn": 3,
        "results_externalized": True,
        "results": [
            {
                "tool_call_id": "call_1",
                "name": name,
                "elapsed_seconds": 1.5,
                "result_ref": ref,
                "result_sha256": sha,
            }
        ],
    }


def test_inline_event_passes_through(tmp_path):
    event = {
        "event": "tool_results",
        "results": [{"tool_call_id": "c", "name": "evaluate_factor", "result": {"ok": True}}],
    }
    rows, source = resolve_tool_result_rows(event, tmp_path)
    assert source == SOURCE_INLINE
    assert rows == event["results"]


def test_external_ref_is_read_back_and_hash_verified(tmp_path):
    inner = [{"tool_call_id": "c", "name": "submit_factor", "result": {"candidate_stored": True}}]
    ref, sha = _write_ref(tmp_path, inner)
    rows, source = resolve_tool_result_rows(_stub_event(ref, sha), tmp_path)
    assert source == SOURCE_EXTERNAL
    assert rows == inner


def test_hash_mismatch_falls_back_to_stub(tmp_path):
    inner = [{"tool_call_id": "c", "name": "submit_factor", "result": {"ok": True}}]
    ref, _sha = _write_ref(tmp_path, inner)
    event = _stub_event(ref, "0" * 64)
    rows, source = resolve_tool_result_rows(event, tmp_path)
    assert source == SOURCE_HASH
    # 工件被改写时宁可报缺，也不把可疑内容当成读数（错标签比空标签贵）
    assert rows == event["results"]
    assert rows[0].get("result") is None


def test_missing_artifact_is_labelled_not_raised(tmp_path):
    event = _stub_event("artifacts_x/tool_results_3_absent0.json.gz", "a" * 64)
    rows, source = resolve_tool_result_rows(event, tmp_path)
    assert source == SOURCE_MISSING
    assert len(rows) == 1


def test_unparsable_artifact_is_labelled(tmp_path):
    ref_rel = "artifacts_x/tool_results_3_bad.json.gz"
    path = tmp_path / ref_rel
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"\x1f\x8b\x08\x00garbage"
    path.write_bytes(payload)
    event = _stub_event(ref_rel, "")
    rows, source = resolve_tool_result_rows(event, tmp_path)
    assert source == SOURCE_UNPARSABLE
    assert len(rows) == 1


def test_relative_ref_without_run_dir_is_labelled(tmp_path):
    inner = [{"tool_call_id": "c", "name": "submit_factor", "result": {"ok": True}}]
    ref, sha = _write_ref(tmp_path, inner)
    rows, source = resolve_tool_result_rows(_stub_event(ref, sha), None)
    assert source == SOURCE_NO_RUN_DIR
    assert rows[0].get("result") is None


def test_absolute_ref_resolves_without_run_dir(tmp_path):
    inner = [{"tool_call_id": "c", "name": "submit_factor", "result": {"ok": True}}]
    ref, sha = _write_ref(tmp_path, inner)
    rows, source = resolve_tool_result_rows(_stub_event(str(tmp_path / ref), sha), None)
    assert source == SOURCE_EXTERNAL
    assert rows == inner


def _eval_event(res):
    return {
        "event": "tool_results",
        "turn": 2,
        "results": [
            {
                "tool_call_id": "call_e",
                "name": "evaluate_factor",
                "arguments_raw": '{"factor_name": "f", "multi_line_expr": "TS_MEAN($close,5)"}',
                "result": res,
            }
        ],
    }


def test_extended_metrics_sees_externalized_submit_and_eval(tmp_path):
    """端到端：外置的 submit / eval payload 必须仍被算进库内相关与来源计数。"""
    submit_inner = [
        {
            "tool_call_id": "call_s",
            "name": "submit_factor",
            "arguments_raw": '{"factor_name": "s", "multi_line_expr": "TS_MEAN($close,5)"}',
            "result": {
                "candidate_stored": True,
                "similarity": {"max_abs_corr": 0.42},
                "offline_orthogonality": {"passed": False, "max_abs_corr": 0.94},
            },
        }
    ]
    ref_s, sha_s = _write_ref(tmp_path, submit_inner, "tool_results_3_submit0001.json.gz")
    eval_inner = _eval_event({"ok": True, "passed": True, "similar_existing": {"max_abs_corr": 0.33}})
    ref_e, sha_e = _write_ref(tmp_path, eval_inner["results"], "tool_results_2_eval000001.json.gz")

    events = [
        _stub_event(ref_s, sha_s),
        {**_stub_event(ref_e, sha_e, name="evaluate_factor"), "turn": 2},
    ]
    out = compute_extended_metrics("run_ly", tmp_path, base_metrics={}, events=events)
    novelty = out["quality"]["library_novelty"]
    assert novelty["n_samples"] == 2
    assert novelty["max_corr_median"] == pytest.approx(0.375)
    # 来源计数把「外置读回来了」与「键没人写」分开（纪律 221）
    assert out["integrity"]["tool_result_source"] == {SOURCE_EXTERNAL: 2}


def test_extended_metrics_counts_unreadable_artifact_as_its_own_source(tmp_path):
    """工件丢了：样本不入账，但必须能在报表里看到「有 1 条读不回来」。"""
    event = _stub_event("artifacts_x/tool_results_3_absent0.json.gz", "a" * 64)
    out = compute_extended_metrics("run_ly2", tmp_path, base_metrics={}, events=[event])
    assert out["quality"]["library_novelty"]["n_samples"] == 0
    assert out["integrity"]["tool_result_source"] == {SOURCE_MISSING: 1}
