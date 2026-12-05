"""门禁真值落库（2026-12-03，docs 12.19 缺陷 R）。

缺陷 R 与已修的缺陷 P 是同一处代码的两个层次：

- **P**：拒绝原因（`fail_reasons`）不落盘 → 只知道「坏了」，不知道「为什么」；
- **R**：**评估真值本身**不落盘 → 只知道「坏了」，连「坏到什么程度」都查不到。

R 的根因在 `submit.py`：`enriched_metrics["engine_gate"] = eb["metrics"]` 只在
`ingest_factor` **成功**那条路上构造（原 L1302，现 L1317 附近），而全池 152 个
候选只有 **2 个**走到那里。其余 128 个 `stage_two_failed` + 22 个
`engine_gate_failed` 在构造 `enriched_metrics` 之前就 `return payload` 了。

实测后果（本轮穷举搜索确认）：
- `registry["<uid>"]["metrics"]["engine_gate"]` 覆盖 **0/152**；
- 全仓 `artifacts/**/*.json` 里含 ≥100 条 `excess_annual` 的结构化结果 **0 个**；
- 于是 §11.3 的 `trad_k5` AUC 0.739、`trad_k20` ρ=+0.470 无法从磁盘复核，
  每次引用都要重算或选择相信。

修复：`set_candidate_promotion` 增加 `metrics_patch`，浅合并进 `entry["metrics"]`；
`submit.py` 三条退出路径（stage_two / engine_gate / production_ingest）统一用
`_eg_metrics_patch(engine_gate_result)` 带上真值。

这里锁六件事：
1. `metrics_patch=None` → 不写 metrics 键（向后兼容）；
2. 传 patch → 浅合并，原有键保留；
3. 原条目没有 metrics → 新建；
4. `_eg_metrics_patch(None)` / 空 dict → 返回 None（不制造空壳）；
5. `_eg_metrics_patch(完整结果)` → 带 engine_gate 真值 + passed + reasons + 口径；
6. patch 与 fail_reasons 可同时传，互不覆盖。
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
                "fac_a": {"name": "fac_a", "promotion_status": "pending",
                          "metrics": {"ic": 0.03, "icir": 0.4}},
                "fac_b": {"name": "fac_b", "promotion_status": "pending"},
                "fac_c": {"name": "fac_c", "promotion_status": "pending",
                          "metrics": {"ic": 0.05}},
                "fac_d": {"name": "fac_d", "promotion_status": "pending",
                          "metrics": {"ic": 0.01}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return p


def _get(path, fid):
    return load_mining_registry(path)[fid]


def test_no_patch_keeps_metrics_untouched(registry_path):
    """不传 metrics_patch → 既有 metrics 原样保留，不新增键。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_a", promotion_status="stage_two_failed",
        fail_reasons=["train_ic"],
    )
    entry = _get(registry_path, "fac_a")
    assert entry["metrics"] == {"ic": 0.03, "icir": 0.4}
    assert "engine_gate" not in entry["metrics"]


def test_patch_shallow_merges(registry_path):
    """patch 浅合并：新键加入，旧键不丢。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_c", promotion_status="engine_gate_failed",
        metrics_patch={"engine_gate": {"excess_annual": -0.152, "max_drawdown": -0.51}},
    )
    entry = _get(registry_path, "fac_c")
    assert entry["metrics"]["ic"] == 0.05          # 旧键保留
    assert entry["metrics"]["engine_gate"]["excess_annual"] == -0.152


def test_patch_creates_metrics_when_absent(registry_path):
    """原条目没有 metrics → 由 patch 建出来。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_b", promotion_status="stage_two_failed",
        metrics_patch={"engine_gate": {"excess_annual": 0.08}},
    )
    assert _get(registry_path, "fac_b")["metrics"]["engine_gate"]["excess_annual"] == 0.08


def test_patch_and_reasons_coexist(registry_path):
    """fail_reasons 与 metrics_patch 同时传，互不覆盖（P 与 R 一起修）。"""
    set_candidate_promotion(
        registry_path, factor_id="fac_d", promotion_status="stage_two_failed",
        fail_reasons=["train_ic", "val_long_excess"],
        metrics_patch={"engine_gate": {"excess_annual": -0.27}},
    )
    entry = _get(registry_path, "fac_d")
    assert entry["promotion_fail_reasons"] == ["train_ic", "val_long_excess"]
    assert entry["metrics"]["engine_gate"]["excess_annual"] == -0.27
    assert entry["metrics"]["ic"] == 0.01


# ── _eg_metrics_patch（submit.py 内的纯函数）──────────────────────────────

def test_eg_patch_none_and_empty():
    """没有 engine_gate 结果时**不再返回 None**，而是写显式状态标记。

    本条原先断言 `... is None`，那是缺陷 AA（docs §31.3）修复前的行为：返回 None
    会让 `metrics.engine_gate` 缺失同时表示三种不同状态（从未执行 / 执行了没产出 /
    执行了判失败），审计无法分辨。现在无论哪条路径都写 `engine_gate_present` +
    `engine_gate_status`，所以断言改为「无真值、但有明确状态」。
    """
    from alphaagent.factor.mining.delivery.submit import _eg_metrics_patch

    for empty in (None, {}, {"metrics": {}}, {"metrics": None}):
        patch = _eg_metrics_patch(empty)
        assert patch is not None, f"{empty!r} 应写出状态标记而不是 None"
        assert patch["engine_gate_present"] is False
        assert patch["engine_gate_status"] in {"missing", "no_metrics"}
        assert "engine_gate" not in patch  # 不制造空壳真值键

    assert _eg_metrics_patch(None)["engine_gate_status"] == "missing"
    assert _eg_metrics_patch({"metrics": {}})["engine_gate_status"] == "no_metrics"


def test_eg_patch_full_payload():
    """完整结果 → 真值 + passed + reasons + 口径全带上。"""
    from alphaagent.factor.mining.delivery.submit import _eg_metrics_patch

    res = {
        "passed": False,
        "fail_reasons": ["max_drawdown", "tail_stability"],
        "metrics": {
            "annual_return": -0.13, "excess_annual": -0.164,
            "excess_sharpe": -0.097, "max_drawdown": -0.617,
        },
        "window": {"start": "2023-01-01", "end": "2024-12-31"},
        "freq": "monthly",
        "selection_mode": "top_pct",
        "selection_pct": 0.001,
        "top_n": 5,
    }
    patch = _eg_metrics_patch(res)
    assert patch is not None
    assert patch["engine_gate"]["excess_annual"] == -0.164
    assert patch["engine_gate_passed"] is False
    assert patch["engine_gate_fail_reasons"] == ["max_drawdown", "tail_stability"]
    assert patch["engine_gate_window"]["start"] == "2023-01-01"
    assert patch["engine_gate_freq"] == "monthly"
    assert patch["engine_gate_selection"] == {"mode": "top_pct", "pct": 0.001, "top_n": 5}


# ── 口径三件套落库（缺陷 DL，docs §68.9 / §70）──────────────────────────────

def test_caliber_patch_carries_ruler_thresholds_diagnostics():
    """`_gate_caliber_patch` 把 ruler / thresholds / diagnostics 全打包成平级键。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    gate = {
        "metrics": {"excess_annual": 0.16},
        "ruler": {"source": "submit", "st_mask": True, "materialize": "full"},
        "thresholds": {"min_excess_annual": 0.03, "max_drawdown": None},
        "diagnostics": {"nav_days": 483},
    }
    out = _gate_caliber_patch(gate)
    assert out["engine_gate_ruler"]["materialize"] == "full"
    # 缺陷 DM：max_drawdown 降级为记录量 ⇒ 恒写 None（"没检查" ≠ "检查通过"）
    assert out["engine_gate_thresholds"]["max_drawdown"] is None
    assert out["engine_gate_diagnostics"]["nav_days"] == 483
    # 不复制真值：真值由调用方单独搬运，避免同一条链路写两遍
    assert "engine_gate" not in out


def test_caliber_patch_carries_eval_params():
    """执行口径（缺陷 CY）：top_n/capital/slippage 不参与裁决但改净值，必须落库。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    gate = {
        "ruler": {"source": "submit"},
        "thresholds": {"max_drawdown": None},
        "eval_params": {"top_n": 5, "capital": 100000.0, "slippage_bps": 0.0,
                        "selection_mode": "top_pct", "window_start": "2023-01-01"},
    }
    out = _gate_caliber_patch(gate)
    assert out["engine_gate_eval_params"]["top_n"] == 5
    assert out["engine_gate_eval_params"]["capital"] == 100000.0
    # test 段同名前缀，键名一致
    test_out = _gate_caliber_patch(gate, prefix="engine_gate_test_")
    assert test_out["engine_gate_test_eval_params"]["top_n"] == 5


def test_caliber_patch_prefix_and_empty_guard():
    """test 段用前缀；空/缺字段不制造空壳键。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    gate = {"ruler": {"segment": "test"}}
    out = _gate_caliber_patch(gate, prefix="engine_gate_test_")
    assert out == {"engine_gate_test_ruler": {"segment": "test"}}
    assert _gate_caliber_patch(None) == {}
    assert _gate_caliber_patch({"ruler": {}}) == {}


def test_eg_patch_includes_caliber_keys():
    """三条退出路径的 patch 必须带口径——133 条记录正是走这条路落库的。

    修复前实测：candidate_main 152 条里 `engine_gate` 覆盖 133、
    `engine_gate_ruler` 覆盖 **0**，这些数字事后无法判断出自哪把尺子。
    """
    from alphaagent.factor.mining.delivery.submit import _eg_metrics_patch

    res = {
        "passed": False,
        "fail_reasons": ["max_drawdown"],
        "metrics": {"excess_annual": -0.164},
        "ruler": {"source": "submit", "st_mask": True, "materialize": "full"},
        "thresholds": {"max_drawdown": 0.30},
        "diagnostics": {"nav_days": 124},
    }
    patch = _eg_metrics_patch(res)
    assert patch["engine_gate_ruler"]["materialize"] == "full"
    assert patch["engine_gate_thresholds"]["max_drawdown"] == 0.30
    assert patch["engine_gate_diagnostics"]["nav_days"] == 124
