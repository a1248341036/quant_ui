# -*- coding: utf-8 -*-
"""Task 2C（2026-12-18）：正交参照集 active_only + 候选池优胜替换 + corr band 收口。

覆盖：active_only 跳过 dropped_from_ml / revise / rejected / replaced_by 并计数；
all_registry 旧行为；production_only 只比正式库且不扫 registry；
allow_ortho_replacement 放行更强候选并给老因子打 replaced_by + dropped_from_ml=True；
跨频段 / 正式库 / promoted / 盲测未过 / 不满倍数一律拒绝；corr band 判定。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.mining.agent.agentscope_tools import _orthogonality_check
from alphaagent.factor.mining.delivery.delivery_criteria import CandidateCriteria, DeliveryCriteria
from alphaagent.factor.mining.delivery.submit import FactorSubmitService


def _make_panel(n_days: int = 40, n_inst: int = 30, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    insts = [f"I{i:03d}" for i in range(n_inst)]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    return pd.DataFrame({"close": close, "ret": rng.normal(0, 0.02, len(idx))}, index=idx)


def _make_tools(panel: pd.DataFrame, gate: dict | None = None) -> SimpleNamespace:
    ctx = SimpleNamespace(visible_range=lambda: ("2000-01-01", "2099-12-31"))
    session = SimpleNamespace(panel=panel, ctx=ctx)
    return SimpleNamespace(
        service=SimpleNamespace(sessions={"s1": session}), session_id="s1",
        report_reproduce_gate=gate,
    )


def _patch_factor_dirs(monkeypatch, tmp_path: Path, cand_root: Path, reg_path: Path, prod_root: Path | None = None):
    monkeypatch.setattr("alphaagent.core.paths.FACTORZOO_DIR", cand_root, raising=False)
    import core.factor_categories as fc
    monkeypatch.setattr(fc, "production_dir", lambda mode: prod_root or (tmp_path / "prod_missing"), raising=False)
    monkeypatch.setattr(fc, "candidate_dir", lambda mode: cand_root, raising=False)
    monkeypatch.setattr(fc, "candidate_registry_path", lambda mode: reg_path, raising=False)


def _write_registry(path: Path, registry: dict) -> None:
    path.write_text(json.dumps(registry, ensure_ascii=False), encoding="utf-8")


def _zoo_with_factor(root: Path, panel: pd.DataFrame, factor_id: str, values: np.ndarray):
    from alphaagent.factor.zoo import FactorZoo
    from alphaagent.factor.zoo.index import init_library

    init_library(root, panel=panel, n_sample_rows=1000, max_factors=8)
    zoo = FactorZoo.open(root)
    zoo.append_factor(factor_id=factor_id, name=factor_id, expr="RANK($close)", values=values)
    return zoo


def test_active_only_skips_inactive_registry_and_reports_blocked_source(tmp_path, monkeypatch):
    panel = _make_panel()
    cand = tmp_path / "cand_missing"
    reg = tmp_path / "candidate.json"
    metrics = {"train_ic": 0.021, "val_ic": 0.016, "rank_ic": 0.028, "val_rank_ic": 0.019}
    _write_registry(reg, {
        "dead_dropped": {"expr": "RANK($close)", "dropped_from_ml": True, "review_status": "approve", "metrics": metrics},
        "dead_revise": {"expr": "RANK($close)", "review_status": "revise", "metrics": metrics},
        "dead_rejected": {"expr": "RANK($close)", "review_status": "REJECTED", "metrics": metrics},
        "dead_replaced": {"expr": "RANK($close)", "replaced_by": "newer_factor", "review_status": "approve", "metrics": metrics},
        "active_peer": {"expr": "RANK($close)", "review_status": "approve", "metrics": metrics},
    })
    _patch_factor_dirs(monkeypatch, tmp_path, cand, reg)
    tools = _make_tools(panel, {"orthogonality_max_corr": 0.5, "orthogonality_scope": "active_only"})
    res = _orthogonality_check(tools, "RANK($close)")
    assert res["passed"] is False
    assert res["blocked_factor_id"] == "active_peer"
    assert res["blocked_source"] == "candidate_registry"
    assert res["skipped_inactive_factors"] == 4
    assert res["compared_factors"] == 1
    assert res["blocked_entry_metrics"]["train_ic"] == pytest.approx(0.021)
    assert res["blocked_entry_metrics"]["val_ic"] == pytest.approx(0.016)
    assert res["blocked_entry_metrics"]["rank_ic"] == pytest.approx(0.028)
    assert res["blocked_entry_metrics"]["val_rank_ic"] == pytest.approx(0.019)
    assert res["orthogonality_scope"] == "active_only"

    # 回归旧行为：all_registry 不跳过任何条目（全部 5 条参与且不计数）
    tools_old = _make_tools(panel, {"orthogonality_max_corr": 0.5, "orthogonality_scope": "all_registry"})
    old = _orthogonality_check(tools_old, "RANK($close)")
    assert old["passed"] is False
    assert old["skipped_inactive_factors"] == 0
    assert old["compared_factors"] == 5
    assert old["blocked_factor_id"] in {
        "dead_dropped", "dead_replaced", "dead_rejected", "dead_revise", "active_peer"
    }


def test_production_only_skips_registry_and_only_blocks_on_production_zoo(tmp_path, monkeypatch):
    panel = _make_panel()
    prod = tmp_path / "prod_zoo"
    cand = tmp_path / "cand_missing"
    reg = tmp_path / "candidate.json"
    _write_registry(reg, {"cand_dead": {"expr": "RANK($close)", "dropped_from_ml": True, "metrics": {"train_ic": 0.02, "val_ic": 0.02}}})
    close_rank = panel["close"].groupby(level="datetime").rank(pct=True).to_numpy(dtype=np.float64)
    _zoo_with_factor(prod, panel, "prod_close_rank", close_rank)
    _patch_factor_dirs(monkeypatch, tmp_path, cand, reg, prod_root=prod)
    tools = _make_tools(panel, {"orthogonality_max_corr": 0.5, "orthogonality_scope": "production_only"})
    res = _orthogonality_check(tools, "RANK($close)")
    assert res["passed"] is False
    assert res["blocked_source"] == "production"
    assert res["blocked_factor_id"] == "prod_close_rank"
    assert res["skipped_inactive_factors"] == 0
    assert res["orthogonality_scope"] == "production_only"

    # 只有 registry 高相关、没有 production 库因子时：production_only 直接放过（不扫候选池）
    prod_missing = tmp_path / "prod_empty_missing"
    _patch_factor_dirs(monkeypatch, tmp_path, cand, reg, prod_root=prod_missing)
    res2 = _orthogonality_check(tools, "RANK($close)")
    assert res2["passed"] is True and res2["compared_factors"] == 0


OLD_METRICS = {
    "train_ic": 0.030, "val_ic": 0.024, "train_icir": 0.40, "val_icir": 0.32,
    "train_rank_ic": 0.036, "val_rank_ic": 0.030, "rank_ic": 0.033,
    "train_winsor_label_ic": 0.031, "val_winsor_label_ic": 0.026,
    "label_col": "label_5d_close_to_close",
}


def _old_entry(status="pending", label="label_5d_close_to_close", metrics=None):
    return {
        "name": "old_factor", "expr": "RANK($close)", "promotion_status": status,
        "review_status": "approve", "label_col": label, "metrics": dict(metrics or OLD_METRICS),
    }


def _make_service(tmp_path, monkeypatch, reg, *, ic_metric="pearson", allow=True, ratio=1.15):
    import core.factor_categories as fc
    monkeypatch.setattr(fc, "candidate_registry_path", lambda mode: reg, raising=False)
    policy = {"candidate": {"ic_metric": ic_metric}}
    return FactorSubmitService(
        service=None, repo_root=tmp_path, research_mode="technical",
        delivery_policy=policy,
        evaluation_policy={
            "allow_ortho_replacement": allow,
            "ortho_replacement_min_val_ratio": ratio,
            "orthogonality_scope": "active_only",
        },
    )


def _blocked(source="candidate_registry", old_id="old_factor", metrics=None):
    return {
        "passed": False, "max_abs_corr": 0.82, "blocked_factor_id": old_id,
        "blocked_source": source, "blocked_entry_metrics": dict(metrics or OLD_METRICS),
    }


def test_replacement_accepts_stronger_same_caliber_candidate_and_marks_old(tmp_path, monkeypatch):
    reg = tmp_path / "candidate_registry.json"
    _write_registry(reg, {"old_factor": _old_entry()})
    svc = _make_service(tmp_path, monkeypatch, reg, ic_metric="pearson")
    train_new = {"ic": 0.032, "icir": 0.5, "rank_ic": -0.010, "rank_icir": -0.1}
    val_new = {"ic": 0.028, "icir": 0.4}
    rec = svc._try_candidate_replacement(
        _blocked(), metrics_train=train_new, val_metrics=val_new,
        factor_id="new_factor", factor_name="new_factor", label_col="label_5d_close_to_close",
        blind_passed=True, blind_sign_consistent=True,
    )
    assert rec is not None and rec["executed"] is True
    assert rec["replaced_factor_id"] == "old_factor" and rec["replaced_by"] == "new_factor"
    assert rec["ic_metric"] == "pearson"
    assert rec["before"]["val_abs"] == pytest.approx(0.024)
    assert rec["after"]["val_abs"] == pytest.approx(0.028)
    assert rec["before"]["train_abs"] == pytest.approx(0.030)
    assert rec["after"]["train_abs"] == pytest.approx(0.032)
    saved = json.loads(reg.read_text(encoding="utf-8"))["old_factor"]
    assert saved["dropped_from_ml"] is True
    assert saved["replaced_by"] == "new_factor"
    datetime.fromisoformat(saved["replaced_at"])  # ISO 可解析
    assert saved["promotion_status"] == "pending", "只打替换标记，不篡改旧生命周期状态"


def test_replacement_rank_caliber_compares_rank_metrics_only(tmp_path, monkeypatch):
    reg = tmp_path / "candidate_registry.json"
    _write_registry(reg, {"old_factor": _old_entry()})
    svc = _make_service(tmp_path, monkeypatch, reg, ic_metric="rank")
    # 裸 Pearson 故意反号/更弱；rank 口径下显著更强且 train 不降
    train_new = {"ic": -0.020, "icir": -0.2, "rank_ic": 0.038, "rank_icir": 0.5}
    val_new = {"ic": -0.001, "rank_ic": 0.029}
    metrics = {"train_ic": 0.030, "val_ic": 0.024, "rank_ic": 0.036, "val_rank_ic": 0.024}
    rec = svc._try_candidate_replacement(
        _blocked(metrics=metrics), metrics_train=train_new, val_metrics=val_new,
        factor_id="new_factor", factor_name="new_factor", label_col="label_5d_close_to_close",
        blind_passed=True, blind_sign_consistent=True,
    )
    assert rec is not None and rec["ic_metric"] == "rank"
    assert rec["before"]["val_abs"] == pytest.approx(0.024)
    assert rec["after"]["val_abs"] == pytest.approx(0.029)
    assert rec["before"]["train_abs"] == pytest.approx(0.036)
    assert rec["after"]["train_abs"] == pytest.approx(0.038)


@pytest.mark.parametrize("case", [
    "production_source", "promoted", "cross_label", "missing_label", "weak_val",
    "not_stronger_train", "blind_failed", "sign_inconsistent", "allow_off", "ratio_too_high",
])
def test_replacement_rejects_protected_or_weaker_cases_without_touching_registry(tmp_path, monkeypatch, case):
    reg = tmp_path / "candidate_registry.json"
    entry = _old_entry(status="promoted" if case == "promoted" else "pending")
    if case == "cross_label":
        entry["label_col"] = "label_20d_close_to_close"
        entry["metrics"]["label_col"] = "label_20d_close_to_close"
    if case == "missing_label":
        entry["label_col"] = None
        entry["metrics"].pop("label_col", None)
    _write_registry(reg, {"old_factor": entry})
    allow = case != "allow_off"
    ratio = 2.0 if case == "ratio_too_high" else 1.15
    svc = _make_service(tmp_path, monkeypatch, reg, allow=allow, ratio=ratio)
    blocked = _blocked(source="production" if case == "production_source" else "candidate_registry")
    train_new = {"ic": 0.032}
    val_new = {"ic": 0.028}
    if case == "weak_val":
        val_new = {"ic": 0.027}  # 0.027 < 0.024*1.15=0.0276
    if case == "not_stronger_train":
        train_new = {"ic": 0.0295}  # < 0.030
    rec = svc._try_candidate_replacement(
        blocked, metrics_train=train_new, val_metrics=val_new,
        factor_id="new_factor", factor_name="new_factor", label_col="label_5d_close_to_close",
        blind_passed=case != "blind_failed",
        blind_sign_consistent=case != "sign_inconsistent",
    )
    assert rec is None, f"{case} 不应触发替换"
    saved = json.loads(reg.read_text(encoding="utf-8"))["old_factor"]
    assert "dropped_from_ml" not in saved and "replaced_by" not in saved and "replaced_at" not in saved


def test_corr_band_only_when_sole_reason_and_value_in_half_open_interval(tmp_path, monkeypatch):
    reg = tmp_path / "candidate_registry.json"
    _write_registry(reg, {})
    svc = _make_service(tmp_path, monkeypatch, reg)
    assert svc.criteria.production.max_abs_corr == pytest.approx(0.40)
    assert svc.criteria.candidate.max_abs_corr == pytest.approx(0.50)
    for value, expected in ((0.3999, False), (0.40, True), (0.45, True), (0.4999, True), (0.50, False), (0.60, False)):
        sim = {"max_abs_corr": value, "basis": "unit_measured"}
        assert svc._is_candidate_only_corr_band(["max_cs_corr"], sim) is expected, value
    sim = {"max_abs_corr": 0.45, "basis": "unit_measured"}
    assert svc._is_candidate_only_corr_band(["max_cs_corr", "train_ic"], sim) is False
    assert svc._is_candidate_only_corr_band(["train_ic"], sim) is False
    assert svc._is_candidate_only_corr_band(["max_cs_corr"], {"max_abs_corr": None}) is False

    # registry 侧 ml_eligible 可随 extra_fields 落盘（candidate_only_corr_band 的实际写入口）
    from alphaagent.factor.mining.infra.registry_io import set_candidate_promotion
    _write_registry(reg, {"f1": {"promotion_status": "pending", "metrics": {}}})
    set_candidate_promotion(
        reg, factor_id="f1", promotion_status="candidate_only_corr_band",
        fail_reasons=["max_cs_corr"], metrics_patch={"stage_two_gate": {"max_cs_corr": {"value": 0.45}}},
        extra_fields={"ml_eligible": True},
    )
    saved = json.loads(reg.read_text(encoding="utf-8"))["f1"]
    assert saved["promotion_status"] == "candidate_only_corr_band"
    assert saved["ml_eligible"] is True
    assert saved["promotion_fail_reasons"] == ["max_cs_corr"]


@pytest.mark.parametrize("inactive_patch", [
    {"dropped_from_ml": True, "review_status": "approve"},
    {"replaced_by": "newer_factor", "review_status": "approve"},
    {"review_status": "revise"},
])
def test_active_only_skips_inactive_factor_in_candidate_disk_zoo(tmp_path, monkeypatch, inactive_patch):
    panel = _make_panel()
    cand = tmp_path / "cand_zoo"
    reg = tmp_path / "candidate.json"
    close_rank = panel["close"].groupby(level="datetime").rank(pct=True).to_numpy(dtype=np.float64)
    _zoo_with_factor(cand, panel, "cand_disk_old", close_rank)
    _write_registry(reg, {
        "cand_disk_old": {
            "expr": "RANK($close)",
            "metrics": {"train_ic": 0.021, "val_ic": 0.016},
            **inactive_patch,
        },
    })
    _patch_factor_dirs(monkeypatch, tmp_path, cand, reg)

    tools_active = _make_tools(panel, {"orthogonality_max_corr": 0.5, "orthogonality_scope": "active_only"})
    res = _orthogonality_check(tools_active, "RANK($close)")
    assert res["passed"] is True
    assert res["skipped_inactive_factors"] == 1
    assert res["compared_factors"] == 0
    assert res["blocked_factor_id"] is None

    # 对照：all_registry 不跳过磁盘 zoo 里的失活候选
    tools_all = _make_tools(panel, {"orthogonality_max_corr": 0.5, "orthogonality_scope": "all_registry"})
    res_all = _orthogonality_check(tools_all, "RANK($close)")
    assert res_all["passed"] is False
    assert res_all["blocked_factor_id"] == "cand_disk_old"
    assert res_all["blocked_source"] == "candidate_registry"
    assert res_all["skipped_inactive_factors"] == 0
    assert res_all["compared_factors"] == 1


@pytest.mark.parametrize("review_verdict", ["reject", "approve"])
def test_submit_defers_replacement_commit_until_after_review_and_store(tmp_path, monkeypatch, review_verdict):
    from alphaagent.factor.mining.delivery import submit as submit_module
    import core.factor_categories as fc

    reg = tmp_path / "candidate_registry.json"
    _write_registry(reg, {"old_factor": _old_entry()})
    monkeypatch.setattr(fc, "candidate_registry_path", lambda mode: reg, raising=False)

    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=4), ["A"]],
        names=["datetime", "instrument"],
    )
    panel = pd.DataFrame(
        {
            "close": [1.0, 2.0, 3.0, 4.0],
            "label_5d_close_to_close": [0.01, 0.02, -0.01, 0.03],
            "open": [1.0, 2.0, 3.0, 4.0],
            "high": [1.1, 2.1, 3.1, 4.1],
            "low": [0.9, 1.9, 2.9, 3.9],
            "amount": [1e7, 1e7, 1e7, 1e7],
            "turnover_rate": [1.0, 1.0, 1.0, 1.0],
            "volume": [1e5, 1e5, 1e5, 1e5],
        },
        index=idx,
    )

    class FakeZoo:
        manifest = SimpleNamespace(n_rows=4, index_hash="hash", max_factors=2048)
        n_factors = 1
        index = SimpleNamespace(rows=pd.DataFrame(index=idx[:1]), sample_row_ids=np.array([0]))
        paths = []
        catalog = {}

    fake_service = SimpleNamespace(
        sessions=SimpleNamespace(get=lambda sid: SimpleNamespace(
            ctx=SimpleNamespace(
                train_start="2020-01-01", train_end="2022-12-31",
                val_start="2023-01-01", val_end="2024-12-31",
                test_start="2025-01-01", test_end="2026-08-28",
                resolved_test_end=lambda: "2026-08-28",
                panel_path="cne://", label_col="label_5d_close_to_close",
            ),
            panel=panel,
        ))
    )

    train_m = {
        "ic": 0.045, "icir": 0.65, "rank_ic": 0.050, "rank_icir": 0.70,
        "coverage": 0.99, "cs_pearson_autocorr": 0.6, "winsorized_abs_ic_decay": 0.01,
    }
    val_m = {"ic": 0.032, "icir": 0.55, "rank_ic": 0.035, "rank_icir": 0.60, "coverage": 0.99, "n_days": 10}
    test_m = {"ic": 0.030, "icir": 0.50, "rank_ic": 0.033, "coverage": 0.99, "n_days": 10}

    def _fake_metrics(_vals, _pnl, policy=None, **_kw):
        start = str(getattr(policy, "ingest_start", "") or getattr(policy, "train_start", "") or "")
        if start.startswith("2023"):
            return dict(val_m)
        if start.startswith("2025"):
            return dict(test_m)
        return dict(train_m)

    monkeypatch.setattr(submit_module, "FactorZoo", SimpleNamespace(
        open=lambda root: FakeZoo(), open_cached=lambda root, **kw: FakeZoo()))
    monkeypatch.setattr(submit_module, "SimilarityMatrix", lambda *a, **k: SimpleNamespace(
        cross_sectional_neighbor_report=lambda *aa, **kk: None))
    monkeypatch.setattr(
        submit_module, "materialize_factor",
        lambda expr, pnl, cache=None: SimpleNamespace(values=np.linspace(0.0, 1.0, len(pnl))),
    )
    monkeypatch.setattr(submit_module, "compute_ingest_metrics", _fake_metrics)
    monkeypatch.setattr(submit_module, "_candidate_registry_similarity", lambda *a, **k: None)
    monkeypatch.setattr(submit_module, "annualized_long_group_excess_return", lambda *a, **k: 0.05)
    monkeypatch.setattr(
        "alphaagent.factor.metrics.quantile_portfolio_metrics",
        lambda *a, **k: {"long_annual": 0.05, "group_means": []},
    )
    events: list[str] = []

    def _write_cand(*_a, **kw):
        events.append("write_candidate")
        # 断言写入新候选前，旧候选尚未被标记替换
        before = json.loads(reg.read_text(encoding="utf-8"))["old_factor"]
        assert "dropped_from_ml" not in before and "replaced_by" not in before
        return (str(reg), str(tmp_path / "new.dsl"))

    monkeypatch.setattr(submit_module, "write_candidate_registry", _write_cand)
    monkeypatch.setattr(submit_module, "set_candidate_review", lambda *a, **k: None)
    monkeypatch.setattr(submit_module, "set_candidate_promotion", lambda *a, **k: None)
    monkeypatch.setattr(submit_module, "align_values_to_rows", lambda *a, **k: np.ones(4))

    svc = FactorSubmitService(
        service=fake_service,
        repo_root=tmp_path,
        research_mode="technical",
        delivery_policy={
            "candidate": {"ic_metric": "pearson"},
            "production": {"engine_gate": {"enabled": False, "allowed_freqs": ["daily"], "freq": "daily"}},
            "blind_test": {"enabled": True, "min_ic_retention": 0.5, "min_test_abs_ic": 0.01, "require_sign_consistency": True},
        },
        evaluation_policy={
            "allow_ortho_replacement": True,
            "ortho_replacement_min_val_ratio": 1.15,
            "orthogonality_scope": "active_only",
        },
    )

    def _review_hook(_info):
        events.append("review")
        # review 执行时，旧候选仍必须完好无损
        mid = json.loads(reg.read_text(encoding="utf-8"))["old_factor"]
        assert "dropped_from_ml" not in mid and "replaced_by" not in mid
        return {"verdict": review_verdict, "source": "unit_test"}

    # 避免 stage_two 之后走进真实 ingest
    monkeypatch.setattr(
        submit_module, "ingest_factor",
        lambda *a, **k: SimpleNamespace(stored=False, skipped_reason="unit_stop", metrics=train_m, similarity={"max_abs_corr": 0.1}),
    )

    payload = svc.submit(
        "s1",
        multi_line_expr="RANK($close)",
        factor_name="new_factor",
        comment="unit test replacement atomicity",
        orthogonality_hook=lambda: _blocked(),
        review_hook=_review_hook,
    )
    saved_old = json.loads(reg.read_text(encoding="utf-8"))["old_factor"]
    if review_verdict == "reject":
        assert payload["promotion_status"] == "review_rejected"
        assert events == ["review"]
        assert payload["offline_orthogonality"]["passed"] is False
        assert payload["offline_orthogonality"]["replacement_pending"] is False
        assert payload["offline_orthogonality"]["replacement_executed"] is None
        assert payload["offline_orthogonality"]["replacement_aborted_reason"] == "review_rejected"
        assert "dropped_from_ml" not in saved_old
        assert "replaced_by" not in saved_old
        assert "replaced_at" not in saved_old
    else:
        assert events == ["review", "write_candidate"]
        assert payload["candidate_stored"] is True
        assert payload["offline_orthogonality"]["replacement_pending"] is False
        assert payload["offline_orthogonality"]["replacement_executed"]["executed"] is True
        assert saved_old["dropped_from_ml"] is True
        assert saved_old["replaced_by"] == "new_factor"
        datetime.fromisoformat(saved_old["replaced_at"])
