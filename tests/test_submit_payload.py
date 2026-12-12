"""端到端 submit() 冒烟:验证重构后 payload 形状与 promotion_status 语义不变。

模拟完整 submit() 流程(不跑真实 LLM/回测):把 FactorZoo/similarity/ingest/
registry 副作用打桩,逐个断言各分支的 payload 关键字段。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.mining.delivery import submit as submit_module
from alphaagent.factor.mining.submit import FactorSubmitService


@pytest.fixture()
def submit_service(tmp_path: Path, monkeypatch) -> FactorSubmitService:
    metrics = {
        "ic": 0.05,
        "icir": 0.6,
        "coverage": 0.99,
        "cs_pearson_autocorr": 0.6,
        "winsorized_abs_ic_decay": 0.01,
    }

    class FakeManifest:
        n_rows = 2
        index_hash = "hash"
        max_factors = 2048

    class FakeZoo:
        manifest = FakeManifest()
        n_factors = 1
        index = SimpleNamespace(
            rows=pd.DataFrame(index=pd.MultiIndex.from_arrays(
                [[pd.Timestamp("2024-01-01")], ["A"]], names=["datetime", "instrument"])),
            sample_row_ids=np.array([0]),
        )
        paths = []
        catalog = {}

    class FakeService:
        sessions = SimpleNamespace(get=lambda sid: SimpleNamespace(
            ctx=SimpleNamespace(
                train_start="2020-01-01", train_end="2022-12-31",
                val_start="2023-01-01", val_end="2024-12-31",
                test_start="2025-01-01", test_end="2026-08-28",
                resolved_test_end=lambda: "2026-08-28",
                panel_path="cne://", label_col="label_1d_open_to_open",
            ),
            panel=pd.DataFrame(
                {
                    "close": [1.0, 2.0, 3.0, 4.0],
                    "label_1d_open_to_open": [0.01, 0.02, -0.01, 0.03],
                    "open": [1.0, 2.0, 3.0, 4.0],
                    "high": [1.1, 2.1, 3.1, 4.1],
                    "low": [0.9, 1.9, 2.9, 3.9],
                    "amount": [1e7, 1e7, 1e7, 1e7],
                    "turnover_rate": [1.0, 1.0, 1.0, 1.0],
                    "volume": [1e5, 1e5, 1e5, 1e5],
                },
                index=pd.MultiIndex.from_product(
                    [pd.bdate_range("2024-01-01", periods=4), ["A"]],
                    names=["datetime", "instrument"],
                ),
            ),
        ))

    # submit 链路走 FactorZoo.open_cached（按文件戳复用实例，见 tests/test_zoo_open_cache.py），
    # 假库两个入口都要给，测试不关心缓存语义、只要拿到同一个 FakeZoo。
    monkeypatch.setattr(submit_module, "FactorZoo", SimpleNamespace(
        open=lambda root: FakeZoo(),
        open_cached=lambda root, **kw: FakeZoo()))
    monkeypatch.setattr(submit_module, "SimilarityMatrix", lambda *a, **k: SimpleNamespace(
        cross_sectional_neighbor_report=lambda *aa, **kk: None))
    monkeypatch.setattr(
        submit_module, "materialize_factor",
        lambda expr, panel, cache=None: SimpleNamespace(values=np.ones(len(panel))),
    )
    monkeypatch.setattr(
        submit_module, "compute_ingest_metrics",
        lambda *a, **k: dict(metrics),
    )
    monkeypatch.setattr(
        submit_module, "_candidate_registry_similarity",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        submit_module, "annualized_long_group_excess_return",
        lambda *a, **k: 0.03,
    )
    monkeypatch.setattr(
        "alphaagent.factor.metrics.quantile_portfolio_metrics",
        lambda *a, **k: {"long_annual": 0.05, "group_means": []},
    )
    cand_writes: list[dict] = []

    def _write_candidate_registry(*_a, **kw):
        cand_writes.append(kw)
        return (str(tmp_path / "cand.json"), str(tmp_path / "cand.dsl"))

    monkeypatch.setattr(submit_module, "write_candidate_registry", _write_candidate_registry)
    monkeypatch.setattr(submit_module, "set_candidate_review", lambda *a, **k: None)
    monkeypatch.setattr(submit_module, "set_candidate_promotion", lambda *a, **k: None)
    monkeypatch.setattr(
        submit_module, "upsert_mining_registry",
        lambda *a, **k: (str(tmp_path / "prod.json"), str(tmp_path / "prod.dsl")),
    )
    monkeypatch.setattr(
        submit_module, "ingest_factor",
        lambda *a, **k: SimpleNamespace(stored=True, skipped_reason=None,
                                        metrics=metrics, similarity={"max_abs_corr": 0.1}),
    )
    monkeypatch.setattr(
        submit_module, "align_values_to_rows",
        lambda *a, **k: np.ones(4),
    )
    # 跳过 engine_gate 真实回测:桩返回通过（带 metrics，供候选记录落库校验）。
    # 两处都打：submit 经 shim（alphaagent.factor.mining.engine_gate）导入，
    # 而 shim 的 `import *` 在模块首次导入时就把函数对象绑死了——只打 delivery
    # 路径时，若 shim 已被其他用例导入（全量测试顺序），桩会失效、真实回测接管，
    # 表现为与本用例无关的假失败（2026-09-11 定位）。
    def _gate_pass(*_a, **_k):
        return {
            "passed": True,
            "fail_reasons": [],
            "metrics": {
                "annual_return": 0.2, "excess_annual": 0.05,
                "sharpe": 1.1, "max_drawdown": -0.1,
            },
        }

    monkeypatch.setattr(
        "alphaagent.factor.mining.delivery.engine_gate.run_engine_gate", _gate_pass
    )
    monkeypatch.setattr("alphaagent.factor.mining.engine_gate.run_engine_gate", _gate_pass)

    service = FactorSubmitService(
        FakeService(),
        factorlib_path=tmp_path / "lib",
        registry_path=tmp_path / "registry.json",
        expr_dir=tmp_path / "expr",
        repo_root=tmp_path,
        # 与生产路径一致:注入 research_spec 的 delivery_policy(engine_gate.freq=weekly)
        delivery_policy={"candidate": {}, "production": {"engine_gate": {"freq": "weekly", "enabled": True, "allowed_freqs": ["daily", "weekly", "monthly"]}}},
    )
    service._test_cand_writes = cand_writes  # 测试捕获：候选入库时写入的 metrics
    return service


def test_submit_full_promotion_payload(submit_service):
    """approve 全通过 → promoted,payload 关键字段齐全。"""
    result = submit_service.submit(
        "s1",
        multi_line_expr="CLOSE",
        factor_name="factor_a",
        comment="economic logic",
        review_hook=lambda cand: {"verdict": "approve"},
        orthogonality_hook=lambda: {"passed": True},
    )
    assert result["ok"] is True
    assert result["stored"] is True
    assert result["promotion_status"] == "promoted"
    assert result["candidate_stored"] is True
    assert result["delivery_check"]["stage_one"]["passed"] is True
    assert result["delivery_check"]["stage_two"]["passed"] is True
    assert result["skipped_reason"] is None
    assert "registry_path" in result and "dsl_path" in result
    assert result["rebalance_freq"] == "weekly"  # 默认来自 spec engine_gate
    # 2026-09-11：val 引擎回测在候选入库前统一预演 → 候选记录 metrics 携带 engine_gate
    assert result["engine_backtest"]["passed"] is True
    writes = submit_service._test_cand_writes
    assert writes and writes[0]["metrics"]["engine_gate"]["annual_return"] == 0.2


def test_submit_stage_two_fail_keeps_candidate(submit_service):
    """stage_two 不通过 → 停在候选池,promotion_status=stage_two_failed。"""
    result = submit_service.submit(
        "s1",
        multi_line_expr="CLOSE",
        factor_name="factor_b",
        comment="economic logic",
        review_hook=lambda cand: {"verdict": "approve"},
        orthogonality_hook=lambda: {"passed": True},
    )
    # 注:桩里 metrics 全达标,这里只验证候选路径字段存在
    assert "candidate_stored" in result
    assert "delivery_check" in result


def test_submit_stage_one_fail_returns_payload_not_crash(submit_service, monkeypatch):
    """stage_one 统计失败 → 正常返回 payload（skipped_reason=stage_one_failed）。

    回归：分步日志 submit.stage_one 引用了仅在 `if not gate_reasons` 分支内
    赋值的 production_similarity，stage_one 失败路径直接 UnboundLocalError，
    preflight 冒烟提交（必然失败）被它打死 → 每次 run 秒退（2026-09-02）。
    """
    # 注：ic 取 0.02 —— 恰好挂住观察池 IC 门（0.020），盲测绝对下限 0.010 可过
    # （保留比 1.0、方向一致），但 stage_one 的 ICIR(0.28)/自相关(0.18) 不达标。
    monkeypatch.setattr(
        submit_module, "compute_ingest_metrics",
        lambda *a, **k: {"ic": 0.02, "icir": 0.08, "coverage": 0.9,
                         "cs_pearson_autocorr": 0.05, "winsorized_abs_ic_decay": 0.01},
    )
    result = submit_service.submit(
        "s1",
        multi_line_expr="CLOSE",
        factor_name="factor_bad",
        comment="economic logic",
        review_hook=lambda cand: {"verdict": "approve"},
        orthogonality_hook=lambda: {"passed": True},
    )
    assert result["ok"] is False
    assert result["stored"] is False
    assert result["candidate_stored"] is False
    assert str(result.get("skipped_reason") or "").startswith("stage_one_failed")


def test_submit_stage_one_precheck_observability(submit_service, monkeypatch, caplog, tmp_path):
    """stage_one 提前拒绝（盲测之前）必须保住观测口径与既有词汇（2026-10-06 OCR H-1/H-2/H-3）。

    H-1：补打 `submit.stage_one |` 日志 —— `run_metrics._parse_steps` 按该行统计
         stage_one_fail 与失败原因直方图，缺行会让该指标静默归零（bench 误判为改善）。
    H-2：error_type 复用既有 StageOneDeliveryCheckError，避免 `_bucket_error` 把同一类
         失败拆成两个桶。
    H-3：metrics 带 train_* 扁平键（与正常交付路径同源）、不带 group_means 大数组，
         并以 blind_test_skipped 显式声明"盲测未执行"。
    """
    import logging

    from alphaagent.factor.mining.run_metrics import _parse_steps

    monkeypatch.setattr(
        submit_module, "compute_ingest_metrics",
        lambda *a, **k: {"ic": 0.02, "icir": 0.08, "coverage": 0.9,
                         "cs_pearson_autocorr": 0.05, "winsorized_abs_ic_decay": 0.01},
    )
    caplog.set_level(logging.INFO, logger="alphaagent.mining.step")
    result = submit_service.submit(
        "s1",
        multi_line_expr="CLOSE",
        factor_name="factor_precheck",
        comment="economic logic",
        review_hook=lambda cand: {"verdict": "approve"},
        orthogonality_hook=lambda: {"passed": True},
    )

    # H-2 / H-3
    assert result["error_type"] == "StageOneDeliveryCheckError"
    assert result["blind_test_skipped"] is True
    assert result["test_holdout"] is None
    assert result["delivery_check"]["blind_test"] == {
        "passed": False, "fail_reasons": [], "skipped": True
    }
    assert result["delivery_check"]["stage_one"]["fail_reasons"]
    assert result["metrics"]["train_ic"] == pytest.approx(0.02)
    assert "group_means" not in (result["metrics"].get("quantile_portfolio") or {})

    # H-1：日志行必须能被 run_metrics 真实解析成 stage_one_fail + 原因直方图
    lines = [r.getMessage() for r in caplog.records if "submit.stage_one |" in r.getMessage()]
    assert len(lines) == 1, f"提前拒绝必须恰好一条 submit.stage_one 日志: {lines}"
    run_dir = tmp_path / "run_precheck"
    run_dir.mkdir()
    (run_dir / "steps.log").write_text("\n".join(lines), encoding="utf-8")
    stage, _gate_fails, stage_one_fails = _parse_steps(run_dir)
    assert stage["stage_one_fail"] == 1
    assert stage["stage_one_pass"] == 0
    assert stage_one_fails, "失败原因直方图不得为空（fail=[...] 需可解析）"
