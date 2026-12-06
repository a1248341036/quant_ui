# -*- coding: utf-8 -*-
"""缺陷 GR（§70.119）：`engine_gate` 的换手诊断把「每次调仓」当日均。

病根：`trades` 的行**只出现在调仓日**（`core/engine/simulate.py:241 if t in exec_set`），
免调日写一行 `turnover=0.0` ⇒ `mean(trades.turnover)` 是「每次调仓的单边换手」，
不是日均。修前它被存进 `avg_daily_turnover`，而两个消费者都按日频读：
硬门（阈值真源是日频档位 `turnover_gate_limit`）与 `stacking_service.gate_daily_turnover`。

实测（`artifacts/_tmp/probe_gr_turnover.py`，同一份分数 / 同一 val 窗口 / 300 行）::

    freq    交易日  调仓次  legacy/次  per_day/日  比值
    daily     125     59     0.1615    0.1615     1.00x   ← 默认口径 no-op 守卫
    weekly    125     25     0.5336    0.1110     4.81x   ← 拿 legacy 比 0.5 门票 = 假阳性

本回归锁四件事：①三个口径的算式；②daily 档上 legacy 与 per_day 逐位相同（no-op）；
③登记表是键名唯一真源；④硬门比的是日频、退化时显式留空告警而不拿每次调仓值顶替。
"""
from __future__ import annotations

import pandas as pd
import pytest

from alphaagent.factor.mining.memory.constants import (
    ENGINE_TURNOVER_CALIBERS,
    LEGACY_ENGINE_TURNOVER_KEY,
)

# ── 登记表 ──────────────────────────────────────────────────────────────


def test_registry_keys_are_distinct_and_ordered():
    keys = [k for k, _label, _desc in ENGINE_TURNOVER_CALIBERS]
    labels = [label for _k, label, _desc in ENGINE_TURNOVER_CALIBERS]
    assert len(set(keys)) == len(keys)
    assert len(set(labels)) == len(labels)
    # 顺序即优先级：日均在前（门槛口径），每次调仓在后（成本口径）
    assert keys[0] == "avg_daily_side_turnover"
    assert labels[0] == "per_trading_day"
    assert keys[1] == "avg_rebalance_side_turnover"
    assert labels[1] == "per_rebalance"


def test_legacy_key_is_not_a_registry_member():
    """存量键名说日均、实为每次调仓 —— 必须留在登记表外，否则又会被当日频读。"""
    keys = {k for k, _l, _d in ENGINE_TURNOVER_CALIBERS}
    assert LEGACY_ENGINE_TURNOVER_KEY == "avg_daily_turnover"
    assert LEGACY_ENGINE_TURNOVER_KEY not in keys


def test_every_registry_key_is_emitted_with_source_label():
    """登记表有多个消费者（落库 / 显示 / 门槛），键名只能有一处真源。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    tr = pd.DataFrame({"turnover": [0.4, 0.0, 0.6]})
    out = turnover_caliber_diag(tr, n_days=12)
    for key, label, _desc in ENGINE_TURNOVER_CALIBERS:
        assert key in out, f"登记表键 {key} 没有被诊断产出"
        assert out[f"{key}_source"] == label


# ── 算式 ────────────────────────────────────────────────────────────────


def test_calibers_arithmetic():
    """三行 trades（含一行免调 0）：per_day 按交易日数摊、per_reb 只看真正调仓。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    tr = pd.DataFrame({"turnover": [0.4, 0.0, 0.6]})
    out = turnover_caliber_diag(tr, n_days=10)

    assert out["n_trading_days"] == 10
    assert out["n_rebalances"] == 2
    # legacy = mean(三行) = 0.3333；per_day = 1.0 / 10 = 0.1；per_reb = 0.5
    assert out[LEGACY_ENGINE_TURNOVER_KEY] == pytest.approx(0.3333, abs=1e-4)
    assert out["avg_daily_side_turnover"] == pytest.approx(0.1, abs=1e-4)
    assert out["avg_rebalance_side_turnover"] == pytest.approx(0.5, abs=1e-4)
    assert out[f"{LEGACY_ENGINE_TURNOVER_KEY}_flag"] == "per_rebalance"


def test_daily_frequency_legacy_equals_per_day():
    """默认（日频、每个交易日都调仓）口径下两值逐位相同 ⇒ 修复对默认是 no-op。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    tr = pd.DataFrame({"turnover": [0.12, 0.0, 0.25, 0.08]})
    out = turnover_caliber_diag(tr, n_days=len(tr))
    assert out["avg_daily_side_turnover"] == out[LEGACY_ENGINE_TURNOVER_KEY]


def test_low_frequency_legacy_overstates_daily():
    """低频档：legacy 是 per_day 的「持有期」倍，正是假阳性的来源。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    # weekly：5 个交易日一行调仓（其中一行免调 0），共 10 个交易日
    tr = pd.DataFrame({"turnover": [0.55, 0.0, 0.5]})
    out = turnover_caliber_diag(tr, n_days=10)
    assert out["avg_daily_side_turnover"] < 0.2
    assert out[LEGACY_ENGINE_TURNOVER_KEY] > 3 * out["avg_daily_side_turnover"]


def test_missing_trades_leaves_every_caliber_empty():
    """没有 trades 时三个口径全 None（不塞 0 —— 0 是「几乎不换手」的合法读数）。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    for trades in (None, pd.DataFrame(), pd.DataFrame({"num_hold": [1, 2]})):
        out = turnover_caliber_diag(trades, n_days=10)
        for key, _label, _desc in ENGINE_TURNOVER_CALIBERS:
            assert out[key] is None
        assert out[LEGACY_ENGINE_TURNOVER_KEY] is None
        assert out["n_rebalances"] == 0


def test_nan_turnover_rows_are_dropped():
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    tr = pd.DataFrame({"turnover": [0.2, float("nan"), 0.4]})
    out = turnover_caliber_diag(tr, n_days=10)
    assert out["n_rebalances"] == 2
    assert out["avg_daily_side_turnover"] == pytest.approx(0.06, abs=1e-4)


def test_zero_trading_days_does_not_divide():
    """交易日数缺失时不臆造日频值（纪律 95：缺字段显式留空，不拿相邻口径顶替）。"""
    from alphaagent.factor.mining.delivery.engine_gate import turnover_caliber_diag

    out = turnover_caliber_diag(pd.DataFrame({"turnover": [0.3, 0.4]}), n_days=0)
    assert out["avg_daily_side_turnover"] is None
    assert out["avg_rebalance_side_turnover"] == pytest.approx(0.35, abs=1e-4)
    # 存量键仍然给出（旧 run 的可比性），但带 per_rebalance 标签
    assert out[LEGACY_ENGINE_TURNOVER_KEY] == pytest.approx(0.35, abs=1e-4)


# ── 门槛口径（端到端，走 run_engine_gate） ─────────────────────────────

from conftest import CODES, END, START  # noqa: E402


def _engine_frame(panel):
    """conftest 的 panel → run_engine_gate 要的 MultiIndex 帧 + 因子向量。"""
    import numpy as np

    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    mom20 = mi["close"].groupby(level="instrument").transform(lambda s: s.pct_change(20))
    return mi, mom20.to_numpy(dtype=np.float64)


def _gate(mi, factor_values, thr):
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    return run_engine_gate(
        mi,
        factor_values,
        val_start=START,
        val_end=END,
        direction=1,
        policy={
            "enabled": True,
            "selection_mode": "top_n",
            "top_n": 2,
            "freq": "monthly",
            "capital": 1_000_000,
            "min_excess_annual": -1.0,
            "min_excess_sharpe": -1.0,
            "max_drawdown": 1.0,
            "min_daily_overlap": 0.0,
            "min_invested_ratio": 0.0,
            "enforce_turnover_gate": True,
            "max_avg_daily_turnover": thr,
        },
    )


def test_gate_emits_all_three_calibers_end_to_end(panel):
    """真跑一遍门禁：诊断里三个口径都在，且 thresholds 标明比的是日频。"""
    from alphaagent.factor.mining.memory.constants import (
        ENGINE_TURNOVER_CALIBERS,
        LEGACY_ENGINE_TURNOVER_KEY,
    )

    mi, fv = _engine_frame(panel)
    res = _gate(mi, fv, thr=10.0)
    diag = res["diagnostics"]

    for key, label, _desc in ENGINE_TURNOVER_CALIBERS:
        assert key in diag
        assert diag[key] is not None and diag[key] > 0
        assert diag[f"{key}_source"] == label
    assert diag[LEGACY_ENGINE_TURNOVER_KEY] is not None
    assert diag[f"{LEGACY_ENGINE_TURNOVER_KEY}_flag"] == "per_rebalance"
    assert diag["n_trading_days"] > 0
    assert diag["n_rebalances"] > 0
    assert res["thresholds"]["max_avg_daily_turnover_caliber"] == "per_trading_day"
    # 门槛极宽 ⇒ 不该产生 high_turnover
    assert "high_turnover" not in res.get("fail_reasons", [])


def test_gate_fires_on_daily_caliber_only(panel):
    """门槛落在「日频 < thr < 每次调仓」区间时：日频不算超、legacy 才算超。

    修前判据读 legacy ⇒ 这一格会被误判 high_turnover（低频档的假阳性形态）。
    """
    mi, fv = _engine_frame(panel)
    wide = _gate(mi, fv, thr=10.0)
    per_day = wide["diagnostics"]["avg_daily_side_turnover"]
    legacy = wide["diagnostics"]["avg_daily_turnover"]

    if not (per_day < legacy):
        pytest.skip("本 panel 上 legacy 未高于日频（换手为 0 的退化情形），不构成判别场景")

    mid = (per_day + legacy) / 2.0
    res = _gate(mi, fv, thr=mid)
    assert res["thresholds"]["max_avg_daily_turnover_caliber"] == "per_trading_day"
    assert "high_turnover" not in res.get("fail_reasons", []), (
        "日频换手未超门槛却判 high_turnover ⇒ 判据仍在读每次调仓值")


def test_gate_source_is_grep_able():
    """判据必须读规范键（修前读的是 legacy 键）。源码级守卫，防回退。"""
    import inspect

    from alphaagent.factor.mining.delivery import engine_gate as eg

    src = inspect.getsource(eg.run_engine_gate)
    assert 'diag.get("avg_daily_side_turnover")' in src
    assert 'diag.get("avg_daily_turnover")' not in src
    assert "max_avg_daily_turnover_caliber" in src


# ── stacking 展示列 ─────────────────────────────────────────────────────

def test_stacking_service_prefers_canonical_key():
    """展示列优先规范键；只剩存量键时带 `per_rebalance_legacy` 标签，不冒充日频。"""
    import inspect

    from backend import stacking_service

    src = inspect.getsource(stacking_service)
    assert '"avg_daily_side_turnover"' in src
    assert "LEGACY_ENGINE_TURNOVER_KEY" in src
    assert "per_rebalance_legacy" in src
    assert '"gate_rebalance_turnover"' in src
