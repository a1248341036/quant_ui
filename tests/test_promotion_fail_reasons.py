"""门禁 fail_reasons 落库（2026-12-03，docs 12.18 缺陷 P）。

此前 `set_candidate_promotion` 只写 `promotion_status`、不写拒绝原因，导致
128 个 `stage_two_failed` 与 22 个 `engine_gate_failed` 的死因在 registry 侧
完全不可审计——只能翻 443 个 JSONL 日志反推（实测 `train_ic 948 /
train_icir 762` 就是这么挖出来的）。数据本来就在 submit payload 与日志里。

这里锁四件事：
1. 不传 fail_reasons → 键不落盘（向后兼容旧调用方）；
2. 传非空 list → 原样落盘（且转成 str）；
3. 传空 list → 落空 list（明确记录「无原因」，与 None 区分）；
4. promoted 路径不受影响，仍写 promoted_at。
"""

from __future__ import annotations

import json

import pytest

from alphaagent.factor.mining.infra.registry_io import (
    load_mining_registry,
    set_candidate_promotion,
)


@pytest.fixture()
def registry_path(tmp_path):
    p = tmp_path / "mining_candidate_registry.json"
    p.write_text(
        json.dumps(
            {
                "fac_a": {"name": "fac_a", "promotion_status": "pending"},
                "fac_b": {"name": "fac_b", "promotion_status": "pending"},
                "fac_c": {"name": "fac_c", "promotion_status": "pending"},
                "fac_d": {"name": "fac_d", "promotion_status": "pending"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return p


def _get(path, fid):
    return load_mining_registry(path)[fid]


def test_no_reasons_keeps_backward_compat(registry_path):
    """不传 fail_reasons → 不产生 promotion_fail_reasons 键。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_a", promotion_status="stage_two_failed"
    )
    entry = _get(registry_path, "fac_a")
    assert entry["promotion_status"] == "stage_two_failed"
    assert "promotion_fail_reasons" not in entry


def test_reasons_persisted(registry_path):
    """传 list → 原样落盘，供审计直接读。"""
    set_candidate_promotion(
        registry_path,
        factor_id="fac_b",
        promotion_status="stage_two_failed",
        fail_reasons=["train_ic", "train_icir", "max_cs_corr"],
    )
    entry = _get(registry_path, "fac_b")
    assert entry["promotion_status"] == "stage_two_failed"
    assert entry["promotion_fail_reasons"] == ["train_ic", "train_icir", "max_cs_corr"]


def test_empty_reasons_distinct_from_none(registry_path):
    """空 list = 明确记录「无原因」，与不传（无键）必须可区分。"""
    set_candidate_promotion(
        registry_path,
        factor_id="fac_c",
        promotion_status="engine_gate_failed",
        fail_reasons=[],
    )
    entry = _get(registry_path, "fac_c")
    assert entry["promotion_fail_reasons"] == []


def test_promoted_still_stamps_time(registry_path):
    """promoted 路径不受影响，仍写 promoted_at，且可同时带空原因。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_d", promotion_status="promoted"
    )
    entry = _get(registry_path, "fac_d")
    assert entry["promotion_status"] == "promoted"
    assert entry.get("promoted_at")


def test_reasons_coerced_to_str(registry_path):
    """非字符串原因也要落盘（门禁原因有时是枚举/None 混入）。"""
    set_candidate_promotion(
        registry_path,
        factor_id="fac_a",
        promotion_status="stage_two_failed",
        fail_reasons=["train_ic", 123],  # type: ignore[list-item]
    )
    assert _get(registry_path, "fac_a")["promotion_fail_reasons"] == ["train_ic", "123"]
