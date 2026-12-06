"""engine_gate 调仓口径回落的真源（缺陷 GK，docs §70.114）。

硬保证：
- `EngineGateCriteria` 的 `buffer_ratio` / `no_trade_band` 与配置中心常量同值（同一真源）；
- policy 缺键时，引擎吃的是**配置中心常量**（改常量立刻生效），不是 criteria 类默认的副本；
- 显式 `0.0` 不被 `or` 吃掉（红线 2），`None` 按「缺」处理；
- `eval_params` / `ruler` 都带生效值 + 来源标签（口径可追溯）；
- 结构守卫：因子评估插件的引擎腿显式传这两个旋钮、submit 不再用「手挑一个键」当合并哨兵。
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from conftest import CODES, END, START
from core import trading_config


def _mi_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """conftest 的扁平 panel → engine_gate 需要的 MultiIndex panel。"""
    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    return mi


def _run(mi_panel: pd.DataFrame, policy_extra: dict | None = None) -> dict:
    from alphaagent.factor.mining.engine_gate import run_engine_gate

    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    values = mom20.to_numpy(dtype=np.float64)
    policy = {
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
        "enforce_nav_gates": False,
    }
    policy.update(policy_extra or {})
    return run_engine_gate(
        mi_panel,
        values,
        val_start=START,
        val_end=END,
        direction=1,
        policy=policy,
        ruler_source="test_gk",
        ruler_extra={"st_mask": False, "materialize": "inherited"},
    )


def test_criteria_default_equals_config_center():
    """spec 渲染用的类默认必须与配置中心同值（两处 0.50/0.25 不许「碰巧相等」）。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria

    eg = EngineGateCriteria()
    assert eg.buffer_ratio == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert eg.no_trade_band == pytest.approx(trading_config.BACKTEST_NO_TRADE_BAND)


def test_omitted_keys_fall_back_to_config_center(panel, monkeypatch):
    """缺陷 GK 的回归：改配置中心常量，缺键路径必须跟着动。"""
    monkeypatch.setattr(trading_config, "BACKTEST_BUFFER_RATIO", 0.10)
    monkeypatch.setattr(trading_config, "BACKTEST_NO_TRADE_BAND", 0.10)
    res = _run(_mi_panel(panel))
    ep = res["eval_params"]
    assert ep["buffer_ratio"] == pytest.approx(0.10)
    assert ep["no_trade_band"] == pytest.approx(0.10)
    assert ep["buffer_ratio_source"] == "config_center"
    assert ep["no_trade_band_source"] == "config_center"


def test_default_caliber_is_production_values(panel):
    """不改常量时缺键路径 = 量产口径 0.50 / 0.25（与 submit 的 criteria 一致）。"""
    res = _run(_mi_panel(panel))
    ep = res["eval_params"]
    assert ep["buffer_ratio"] == pytest.approx(0.50)
    assert ep["no_trade_band"] == pytest.approx(0.25)


def test_explicit_zero_is_a_value_not_missing(panel):
    """显式 0.0 必须逐位生效（AGENTS 红线 2：`or 默认` 吃 0.0）。"""
    res = _run(_mi_panel(panel), {"buffer_ratio": 0.0, "no_trade_band": 0.0})
    ep = res["eval_params"]
    assert ep["buffer_ratio"] == 0.0
    assert ep["no_trade_band"] == 0.0
    assert ep["buffer_ratio_source"] == "policy"


def test_explicit_none_means_missing(panel, monkeypatch):
    """`None` = 未配置（与 exclude_st 同语义），回落配置中心并标来源。"""
    monkeypatch.setattr(trading_config, "BACKTEST_NO_TRADE_BAND", 0.15)
    res = _run(_mi_panel(panel), {"buffer_ratio": None, "no_trade_band": None})
    ep = res["eval_params"]
    assert ep["buffer_ratio"] == pytest.approx(trading_config.BACKTEST_BUFFER_RATIO)
    assert ep["no_trade_band"] == pytest.approx(0.15)
    assert ep["no_trade_band_source"] == "config_center"


def test_ruler_records_rebalance_caliber(panel):
    """ruler 必须同时带调仓口径（否则只凭读数无法反推用的是哪套规则）。"""
    res = _run(_mi_panel(panel), {"buffer_ratio": 0.0, "no_trade_band": 0.20})
    ruler = res["ruler"]
    assert ruler["buffer_ratio"] == 0.0
    assert ruler["no_trade_band"] == pytest.approx(0.20)


def test_eval_plugin_passes_rebalance_knobs_explicitly():
    """结构守卫（纪律 59/85）：评估插件的引擎腿显式传参，不靠对方默认值碰巧相等。"""
    from alphaagent.factor.evaluation import plugins

    src = inspect.getsource(plugins.topn_portfolio)
    assert '"buffer_ratio": trading_config.BACKTEST_BUFFER_RATIO' in src
    assert '"no_trade_band": trading_config.BACKTEST_NO_TRADE_BAND' in src


def test_submit_merges_all_criteria_keys():
    """结构守卫：不再用「某一个键在不在」当整包合并的哨兵（手挑键必漏第 N+1 个）。"""
    from alphaagent.factor.mining.delivery import submit

    src = inspect.getsource(submit)
    code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    code = "\n".join(code_lines)
    assert '"buffer_ratio" not in engine_gate_cfg' not in code
    assert "_eg_defaults" in code
