"""缺陷 MI / §70.219：门控消融「生产者永不落地」+「没测过印成 0 / 印成 100%」的回归。

三条被测链：
1. 契约规范化（`validate_interaction` / `normalize_interaction`）必须**保留**
   `base_expr` / `condition_expr`——它们是 `_attach_ablation` 的唯一输入，而
   `agentscope_tools` 把规范化结果覆盖回 `args["interaction"]`。
2. `_dispatch._attach_ablation` 拿到 `base_expr` 时写 `ablation_check`（有 verdict），
   拿不到时只写 `ablation_hint`（降级）。修前全语料 6,452 次带 base_expr 的门控评估
   全部走了降级分支。
3. 读侧三态：`cognition.ablation_*` 与 `process.ablation_coverage` 在「一次都没测过」时
   必须是 `None` + 来源标签，不许是 `0`（纪律 221/243/246/248），也不许是 1.0。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaagent.factor.mining.interactions import lint_expression_interaction, validate_interaction
from alphaagent.factor.mining.run_metrics import generate_scorecard

GATED_EXPR = (
    "vol20 = TS_STD($adj_close, 20)\n"
    "vol_group = CS_BUCKET(vol20, 5)\n"
    "grp_rank = CS_GROUP_RANK(NEG(TS_PCTCHANGE($adj_close, 5)), vol_group)"
)
BASE_EXPR = "NEG(TS_PCTCHANGE($adj_close, 5))"


def _contract(**extra):
    spec = {
        "interaction_type": "conditional_group_rank",
        "base_signal": "5 日反转",
        "condition_signal": "波动分组",
        "economic_mechanism": "高波动组里反转更易被情绪推动，分组后反转信号更纯净。",
    }
    spec.update(extra)
    return spec


# ── 1. 契约规范化必须保留消融用的 DSL 字段 ─────────────────────────

def test_validate_interaction_keeps_base_expr():
    normalized, error = validate_interaction(_contract(base_expr=BASE_EXPR, condition_expr="vol20"))
    assert error is None
    assert normalized["base_expr"] == BASE_EXPR
    assert normalized["condition_expr"] == "vol20"


def test_validate_interaction_keeps_long_base_expr_untruncated():
    long_expr = "\n".join(f"v{i} = NEG(TS_PCTCHANGE($adj_close, {i + 2}))" for i in range(40))
    assert len(long_expr) > 500  # 超过旧 `_text` 默认 200/300 那档
    normalized, error = validate_interaction(_contract(base_expr=long_expr))
    assert error is None
    assert normalized["base_expr"] == long_expr


def test_validate_interaction_omits_absent_base_expr():
    normalized, error = validate_interaction(_contract())
    assert error is None
    assert "base_expr" not in normalized
    assert "condition_expr" not in normalized


def test_validate_interaction_still_rejects_missing_required_fields():
    spec = _contract(base_expr=BASE_EXPR)
    spec.pop("condition_signal")
    normalized, error = validate_interaction(spec)
    assert normalized is None
    assert "interaction_missing_fields" in error["error"]


def test_normalize_interaction_passes_base_expr_through_to_dispatch():
    """`agentscope_tools` 用返回值覆盖 args["interaction"]，所以这一层必须带着 base_expr 走。"""
    normalized, _warning, blocked = lint_expression_interaction(GATED_EXPR, _contract(base_expr=BASE_EXPR))
    assert blocked is None
    assert normalized is not None
    assert normalized.get("base_expr") == BASE_EXPR


# ── 2. 生产者：有 base_expr 必须落地 ablation_check ────────────────

def _fake_tool(base_ic: float, full_ic: float):
    """构造最小 dispatch 宿主：`_attach_ablation` 只需要 sessions / session_id / evaluation_engine。"""
    def _evaluate(_session, *, profile_id=None, multi_line_expr="", factor_name="", include_charts=False):
        return {"ok": True, "metrics": {"cross_sectional_core": {"ic": base_ic, "icir": round(base_ic * 5.0, 4)}}}

    engine = SimpleNamespace(evaluate=_evaluate)
    service = SimpleNamespace(sessions=SimpleNamespace(get=lambda _sid: object()), evaluation_engine=engine)
    return SimpleNamespace(service=service, session_id="sid")


def _attach_owner():
    """在 `_dispatch` 模块里按属性定位 `_attach_ablation` 的宿主类（类名随重构变化）。"""
    import alphaagent.factor.mining.tools._dispatch as d

    for name in dir(d):
        obj = getattr(d, name)
        if isinstance(obj, type) and hasattr(obj, "_attach_ablation") and obj.__module__ == d.__name__:
            return obj
    raise AssertionError("找不到 _attach_ablation 的宿主类")


def test_attach_ablation_writes_check_when_base_expr_present():
    pytest.importorskip("alphaagent.factor.mining.tools._dispatch")
    owner = _attach_owner()

    tool = _fake_tool(base_ic=0.05, full_ic=0.09)
    result = {"ok": True, "metrics": {"cross_sectional_core": {"ic": 0.09, "icir": 0.45}}, "summary": {}}
    owner._attach_ablation(
        tool,
        GATED_EXPR,
        {"factor_name": "t", "interaction": {"interaction_type": "conditional_group_rank", "base_expr": BASE_EXPR}},
        profile_id="train_screen",
        result=result,
    )
    assert "ablation_hint" not in result
    check = result["ablation_check"]
    assert check["verdict"] == "conditioning_added_value"
    assert check["base_ic"] == 0.05 and check["full_ic"] == 0.09


def test_attach_ablation_falls_back_to_hint_without_base_expr():
    owner = _attach_owner()

    result = {"ok": True, "metrics": {"cross_sectional_core": {"ic": 0.09}}, "summary": {}}
    owner._attach_ablation(
        _fake_tool(0.05, 0.09),
        GATED_EXPR,
        {"factor_name": "t", "interaction": {"interaction_type": "conditional_group_rank"}},
        profile_id="train_screen",
        result=result,
    )
    assert "ablation_check" not in result
    assert "interaction.base_expr" in result["ablation_hint"]


# ── 2b. 端到端：模型原始契约 → 规范化 → 消融落地 ───────────────────

def test_model_contract_survives_to_ablation_check():
    """模型给的 base_expr 必须一路到 `ablation_check`（修前在规范化处被丢掉 ⇒ 只剩 hint）。"""
    owner = _attach_owner()
    model_contract = _contract(base_expr=BASE_EXPR, condition_expr="vol_group")
    contract, _warn, blocked = lint_expression_interaction(GATED_EXPR, model_contract)
    assert blocked is None and contract is not None

    result = {"ok": True, "metrics": {"cross_sectional_core": {"ic": 0.09}}, "summary": {}}
    owner._attach_ablation(
        _fake_tool(0.05, 0.09),
        GATED_EXPR,
        {"factor_name": "t", "interaction": contract},
        profile_id="train_screen",
        result=result,
    )
    assert "ablation_hint" not in result
    assert result["ablation_check"]["verdict"] == "conditioning_added_value"


# ── 3. 读侧三态：没测过 ≠ 0 ≠ 覆盖率 100% ─────────────────────────

def _write_run(tmp_path: Path, results: list[dict]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    lines = [
        {"ts": "2026-12-10T00:00:00+00:00", "event": "tool_results", "turn": 1, "results": results},
        {"ts": "2026-12-10T00:10:00+00:00", "event": "tool_results", "turn": 2, "results": []},
    ]
    (tmp_path / "run_1.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8"
    )
    return tmp_path


def test_cognition_ablation_is_none_when_never_measured(tmp_path):
    run_dir = _write_run(tmp_path / "run_no_abl", [
        {"name": "evaluate_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": "x = NEG($adj_close)"},
         "result": {"ok": True, "summary": {"ic": 0.01}}},
    ])
    sc = generate_scorecard("run_no_abl", run_dir)
    cg = sc["cognition"]
    for key in ("ablation_added_value", "ablation_destroyed_value", "ablation_flipped_signal",
                "ablation_neutral", "ablation_unverifiable"):
        assert cg[key] is None, key
    assert cg["ablation_source"] == "not_instrumented"


def test_cognition_ablation_counts_survive_when_measured(tmp_path):
    run_dir = _write_run(tmp_path / "run_abl", [
        {"name": "evaluate_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": GATED_EXPR},
         "result": {"ok": True, "summary": {"ic": 0.02},
                    "ablation_check": {"verdict": "conditioning_added_value", "base_ic": 0.01, "full_ic": 0.02}}},
    ])
    sc = generate_scorecard("run_abl", run_dir)
    cg = sc["cognition"]
    assert cg["ablation_source"] == "observed"
    assert cg["ablation_added_value"] == 1
    assert cg["ablation_unverifiable"] == 0  # 测过且该档为 0，与「没测过」区分


def test_ablation_coverage_is_none_without_gated_evals(tmp_path):
    from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

    run_dir = _write_run(tmp_path / "run_plain", [
        {"name": "evaluate_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": "x = NEG($adj_close)"},
         "result": {"ok": True, "summary": {"ic": 0.01}}},
    ])
    ext = compute_extended_metrics("run_plain", run_dir)
    proc = ext["process"]
    assert proc["ablation_coverage"] is None
    assert proc["ablation_required_n"] == 0


def test_ablation_coverage_zero_when_gated_but_unmeasured(tmp_path):
    from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

    run_dir = _write_run(tmp_path / "run_gated_hint", [
        {"name": "evaluate_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": GATED_EXPR},
         "result": {"ok": True, "summary": {"ic": 0.01},
                    "ablation_hint": "门控/条件结构未传 interaction.base_expr，无法自动消融。"}},
    ])
    proc = compute_extended_metrics("run_gated_hint", run_dir)["process"]
    assert proc["ablation_coverage"] == 0.0
    assert proc["ablation_required_n"] == 1
    assert proc["ablation_covered_n"] == 0
    assert proc["ablation_hinted_n"] == 1


def test_ablation_coverage_full_when_measured(tmp_path):
    from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics

    run_dir = _write_run(tmp_path / "run_gated_ok", [
        {"name": "evaluate_factor", "elapsed_seconds": 1.0,
         "arguments_raw": {"multi_line_expr": GATED_EXPR},
         "result": {"ok": True, "summary": {"ic": 0.02},
                    "ablation_check": {"verdict": "neutral", "base_ic": 0.02, "full_ic": 0.02}}},
    ])
    proc = compute_extended_metrics("run_gated_ok", run_dir)["process"]
    assert proc["ablation_coverage"] == 1.0
    assert proc["ablation_covered_n"] == 1
    assert proc["ablation_hinted_n"] == 0
