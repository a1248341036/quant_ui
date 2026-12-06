"""engine_gate 的基准口径与基准指标必须跟着裁决走（缺陷 GN，docs §70.115）。

背景：超额的分母是基准。修前这条链路有两处缺口，性质与缺陷 BU / DL 相同（「数字留下、
尺子丢了」）：

1. `bench_basis_cash` / `adjust_corporate_actions` 从没传给 `run_backtest`，靠的是引擎
   形参默认（`"close"` / `True`）——与缺陷 GK 同族：读数今天对，只是因为两处**碰巧
   相等**（纪律 85/86）。改配置中心常量时门禁不动 = 页面/门禁再次分家。
2. `run_engine_gate` 早就算好 `bench_metrics` 并返回，但 `submit._gate_caliber_patch`
   一个键都没打包 ⇒ 归档里只剩 `ruler.bench_annual` 一个数，「对面夏普/回撤多少」答不上。

硬保证：
- 两个口径**显式**传进引擎（缺键回落配置中心，改常量立刻生效）；
- `eval_params` / `ruler` 都带生效值 + 来源标签（`policy` / `config_center`）；
- `_gate_caliber_patch` 打包 `bench_metrics`，且 `bench_metrics` 缺失时不写空键。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import END, START
from core import trading_config

BASE_POLICY = {
    "enabled": True,
    "selection_mode": "top_n",
    "top_n": 2,
    "freq": "monthly",
    "capital": 1_000_000,
    "min_daily_overlap": 0.0,
    "min_invested_ratio": 0.0,
    "enforce_nav_gates": False,
}


def _mi_panel(panel: pd.DataFrame) -> pd.DataFrame:
    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    return mi


def _run(mi_panel: pd.DataFrame, policy_extra: dict | None = None) -> dict:
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    values = mom20.to_numpy(dtype=np.float64)
    policy = dict(BASE_POLICY)
    policy.update(policy_extra or {})
    return run_engine_gate(
        mi_panel,
        values,
        val_start=START,
        val_end=END,
        direction=1,
        policy=policy,
        ruler_source="test_gn",
        ruler_extra={"st_mask": False, "materialize": "inherited"},
    )


def _spy(monkeypatch) -> dict:
    """包住真正的 `run_backtest`，记录它实际收到的 kwargs（纪律 59 的验收面）。"""
    import core.engine as engine_mod

    seen: dict = {}
    real = engine_mod.run_backtest

    def wrapper(*args, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_mod, "run_backtest", wrapper)
    return seen


def test_gate_passes_bench_caliber_explicitly(panel, monkeypatch):
    """缺键时两个口径仍要**显式**进引擎，取值 = 配置中心常量。"""
    seen = _spy(monkeypatch)
    res = _run(_mi_panel(panel))
    assert seen["bench_basis_cash"] == trading_config.BACKTEST_BENCH_BASIS_CASH
    assert seen["adjust_corporate_actions"] is trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS
    ep = res["eval_params"]
    assert ep["bench_basis_cash_source"] == "config_center"
    assert ep["adjust_corporate_actions_source"] == "config_center"


def test_config_center_change_reaches_engine(panel, monkeypatch):
    """缺陷 GN 的核心：改配置中心常量，门禁必须跟着动（不是「碰巧一致」）。"""
    monkeypatch.setattr(trading_config, "BACKTEST_BENCH_BASIS_CASH", "open")
    monkeypatch.setattr(trading_config, "BACKTEST_ADJUST_CORPORATE_ACTIONS", False)
    seen = _spy(monkeypatch)
    res = _run(_mi_panel(panel))
    assert seen["bench_basis_cash"] == "open"
    assert seen["adjust_corporate_actions"] is False
    assert res["eval_params"]["bench_basis_cash"] == "open"
    assert res["ruler"]["bench_basis_cash"] == "open"
    assert res["ruler"]["adjust_corporate_actions"] is False


def test_explicit_values_win_and_get_policy_label(panel, monkeypatch):
    """显式传值优先于配置中心，并标注来源 = policy（`"open"` / `False` 是值不是缺键）。"""
    seen = _spy(monkeypatch)
    res = _run(
        _mi_panel(panel),
        {"bench_basis_cash": "open", "adjust_corporate_actions": False},
    )
    assert seen["bench_basis_cash"] == "open"
    assert seen["adjust_corporate_actions"] is False
    ep = res["eval_params"]
    assert ep["bench_basis_cash"] == "open"
    assert ep["adjust_corporate_actions"] is False
    assert ep["bench_basis_cash_source"] == "policy"
    assert ep["adjust_corporate_actions_source"] == "policy"


def test_bench_basis_is_not_a_dead_knob(panel):
    """`"close"` vs `"open"` 必须真的量到不同的基准序列（不是摆设）。"""
    close_basis = _run(_mi_panel(panel), {"bench_basis_cash": "close"})
    open_basis = _run(_mi_panel(panel), {"bench_basis_cash": "open"})
    a = close_basis["bench_metrics"] or {}
    b = open_basis["bench_metrics"] or {}
    assert a and b
    assert a["总收益"] != pytest.approx(b["总收益"], rel=1e-9, abs=1e-9)


def test_ruler_records_bench_caliber_and_annual(panel):
    """ruler 里口径与基准年化必须同框（缺任一半，超额都不可复核）。"""
    res = _run(_mi_panel(panel))
    ruler = res["ruler"]
    assert ruler["bench_basis_cash"] == trading_config.BACKTEST_BENCH_BASIS_CASH
    assert ruler["adjust_corporate_actions"] is trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS
    assert ruler["bench_annual"] == pytest.approx(res["bench_metrics"]["年化收益"])


def test_gate_caliber_patch_packs_bench_metrics():
    """缺陷 GN 的另一半：基准指标必须进 metrics 补丁，否则归档只留一个年化数字。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    gate = {
        "ruler": {"bench_basis_cash": "close"},
        "bench_metrics": {"年化收益": 0.3141, "夏普": 0.87, "最大回撤": -0.2214},
    }
    out = _gate_caliber_patch(gate)
    assert out["engine_gate_bench_metrics"]["年化收益"] == pytest.approx(0.3141)
    assert out["engine_gate_bench_metrics"]["最大回撤"] == pytest.approx(-0.2214)


def test_gate_caliber_patch_omits_missing_bench_metrics():
    """没有基准指标时不写空键（「没量到」必须与「量到 0」可区分）。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    out = _gate_caliber_patch({"ruler": {"bench_basis_cash": "close"}, "bench_metrics": None})
    assert "engine_gate_bench_metrics" not in out
    out2 = _gate_caliber_patch({"bench_metrics": {}})
    assert "engine_gate_bench_metrics" not in out2


def test_gate_caliber_patch_prefix_variant_keeps_bench_metrics():
    """test 段前缀下同样带基准指标（`engine_gate_test_bench_metrics`）。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    out = _gate_caliber_patch(
        {"bench_metrics": {"年化收益": 0.1}}, prefix="engine_gate_test_"
    )
    assert "engine_gate_test_bench_metrics" in out


def test_default_equals_explicit_config_center(panel):
    """口径守卫：缺键臂 == 显式传配置中心默认值（净值与基准逐位相同）。

    这条是「修 GN 不改默认读数」的证据——本节所有对账基线（§70.62）都不需要重跑。
    """
    implicit = _run(_mi_panel(panel))
    explicit = _run(
        _mi_panel(panel),
        {
            "bench_basis_cash": trading_config.BACKTEST_BENCH_BASIS_CASH,
            "adjust_corporate_actions": trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS,
        },
    )
    for key in ("annual_return", "excess_annual", "sharpe", "max_drawdown", "daily_overlap"):
        a, b = implicit["metrics"][key], explicit["metrics"][key]
        if a is None or (isinstance(a, float) and np.isnan(a)):
            assert b is None or (isinstance(b, float) and np.isnan(b))
        else:
            assert a == pytest.approx(b, abs=0.0)
    assert (implicit["bench_metrics"] or {})["总收益"] == pytest.approx(
        (explicit["bench_metrics"] or {})["总收益"], abs=0.0
    )


def test_real_gate_record_answers_bench_question(panel):
    """端到端：一次真跑的裁决记录必须同时答得出「对面年化 / 对面夏普 / 哪个估值边界」。"""
    from alphaagent.factor.mining.delivery.submit import _gate_caliber_patch

    res = _run(_mi_panel(panel))
    rec = {**res["metrics"], **_gate_caliber_patch(res)}
    assert rec["engine_gate_bench_metrics"]["年化收益"] == pytest.approx(
        rec["engine_gate_ruler"]["bench_annual"]
    )
    assert rec["engine_gate_bench_metrics"]["夏普"] is not None
    assert rec["engine_gate_ruler"]["bench_basis_cash"] in ("close", "open")
    assert (
        rec["engine_gate_eval_params"]["bench_basis_cash"]
        == rec["engine_gate_ruler"]["bench_basis_cash"]
    )
