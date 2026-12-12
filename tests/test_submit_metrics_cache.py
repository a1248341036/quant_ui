"""submit 指标缓存门禁。

submit 流水线内 train/val/全窗三次 ``compute_ingest_metrics`` 是 20~30s 级的
重复计算。``_cached_ingest_metrics`` 按 (因子值指纹, 窗口口径指纹) 做会话级
缓存：命中返回拷贝（调用方原地修改不污染缓存）、FIFO 上限防膨胀。
"""
from __future__ import annotations

import dataclasses

from alphaagent.factor.mining.submit import (
    _cached_ingest_metrics,
    _ingest_metrics_fingerprint,
)
from alphaagent.factor.types import IngestPolicy


def test_policy_fingerprint_discriminates_windows():
    base = IngestPolicy(
        train_start="2020-01-01", val_end="2024-12-31",
        label_col="label_10d_close_to_close",
    )
    # submit 的两个窗口口径即用这两个 replace 构造
    train_window = dataclasses.replace(base, val_end=base.train_start)
    val_window = dataclasses.replace(base, train_start="2023-01-01")

    assert _ingest_metrics_fingerprint(base) == _ingest_metrics_fingerprint(
        dataclasses.replace(base)
    )
    assert _ingest_metrics_fingerprint(base) != _ingest_metrics_fingerprint(train_window)
    assert _ingest_metrics_fingerprint(base) != _ingest_metrics_fingerprint(val_window)
    assert _ingest_metrics_fingerprint(base) != _ingest_metrics_fingerprint(
        dataclasses.replace(base, label_col="label_1d_open_to_open")
    )


def test_cached_ingest_metrics_hits_and_isolates():
    cache: dict = {}
    calls = {"n": 0}

    def compute() -> dict:
        calls["n"] += 1
        return {"ic": 0.03, "icir": 0.4}

    key = ("values_fp", "policy_fp")
    first = _cached_ingest_metrics(cache, key, compute)
    second = _cached_ingest_metrics(cache, key, compute)
    assert calls["n"] == 1, "同键第二次调用必须命中缓存"
    assert first == second == {"ic": 0.03, "icir": 0.4}

    # 命中返回拷贝：调用方原地修改（如补 val_long_excess）不得污染缓存
    second["val_long_excess"] = 0.02
    third = _cached_ingest_metrics(cache, key, compute)
    assert "val_long_excess" not in third
    assert calls["n"] == 1

    # 不同键不串
    _cached_ingest_metrics(cache, ("other_fp", "policy_fp"), compute)
    assert calls["n"] == 2


def test_cached_ingest_metrics_fifo_eviction(monkeypatch):
    import alphaagent.factor.mining.delivery.submit as sm

    monkeypatch.setattr(sm, "_INGEST_METRICS_CACHE_MAX", 3)
    cache: dict = {}
    for i in range(5):
        _cached_ingest_metrics(cache, (f"k{i}", "p"), lambda i=i: {"v": i})
    assert len(cache) == 3
    assert ("k0", "p") not in cache and ("k4", "p") in cache  # FIFO：最旧的 k0 被淘汰


def test_stage_one_turnover_gate():
    """stage_one 换手硬门：日单边换手 >0.5 的候选必须被拒（回溯重筛的规则来源）。

    注意：2026-10-26 起 `enforce_turnover_gate` 默认 False（单因子换手交给 ML
    组合层消化），所以本测试必须显式开启——它验证的是「门开着时能拦」，
    不是「门默认开着」。用 `DeliveryCriteria.defaults()` 会拿到关闭态，
    三条断言全部失效（且不报错，只表现为「恶样本也通过」）。

    2026-12-09（缺陷 GT）改口径：缺日频换手读数时**按不可判定保守拒绝**，不再「不误伤」。
    理由是三处消费者（本处 submit 路径 / `harness_mine._flags` / `mcp_server._gate_fails`）
    必须同构，且门的语义是「未验证 ≠ 通过」；同时判定读数固定为日频
    `avg_daily_side_turnover`，只有调仓口径 `avg_rebalance_side_turnover` 时同样不可判定。
    """
    from alphaagent.factor.mining.delivery_checker import DeliveryChecker

    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria
    checker = DeliveryChecker(DeliveryCriteria.from_spec({
        "candidate": {"enforce_turnover_gate": True},
    }))
    base = {"ic": 0.03, "icir": 0.4, "factor_coverage": 0.95, "cs_pearson_autocorr": 0.8}
    ok = checker.stage_one_stats({**base, "quantile_portfolio": {"avg_daily_side_turnover": 0.35}})
    bad = checker.stage_one_stats({**base, "quantile_portfolio": {"avg_daily_side_turnover": 1.2}})
    no_data = checker.stage_one_stats(dict(base))  # 无换手数据 = 不可判定 ⇒ 保守拒绝
    reb_only = checker.stage_one_stats(
        {**base, "quantile_portfolio": {"avg_rebalance_side_turnover": 0.35}}
    )  # 只有调仓口径也判不了（两口径不可互换）

    assert ok.passed
    assert not bad.passed
    # 2026-12-13（缺陷 OZ，§70.290）**改口径**：`fail_reasons` 从此只出**判据名**，
    # 读数/门槛/人读句子挪到 `extra["gate_notes"]`（修前是
    # `avg_daily_side_turnover=1.20 > 0.50 (…)` 一整句话，报表按它做直方图时同一个
    # 判据会被按读数拆成 N 格）。断言的**语义没变**：仍然是「读数与门槛都要在」。
    assert bad.fail_reasons == ["avg_daily_side_turnover"]
    assert any("avg_daily_side_turnover=1.20 > " in n for n in bad.extra["gate_notes"]), bad.extra
    assert not no_data.passed
    assert no_data.fail_reasons == ["turnover_unmeasured"]
    assert any("不可判定" in n for n in no_data.extra["gate_notes"]), no_data.extra
    assert not reb_only.passed
    assert reb_only.fail_reasons == ["turnover_unmeasured"]
    assert any("不可判定" in n for n in reb_only.extra["gate_notes"]), reb_only.extra
