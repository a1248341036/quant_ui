"""选股池剔除 ST（缺陷 GG / docs §70.109）的回归测试。

背景：引擎此前只用面板 `is_st` 判 ST 的 **5% 涨跌停带**（缺陷 ED），**选股从不排除 ST**；
而实盘推分链路 `scripts/predict_ml_composite.py::_apply_st_mask` 默认把 ST 的
(date, code) 分数置 NaN（`--keep-st` 才关）⇒ 实盘名单永远买不到 ST，页面回测与
交付门禁却会在 ST 上建仓。**这是「读数的主语错了」，不是「参数调优」**：
同分数四窗 A/B（只改可买集合）组合超额 −29.19 / −12.22 / −18.13 / −13.86 pp，
4/4 同号为负，最长 3.07 年窗 HAC t=−2.49。

本测试钉住四条语义：
  1. 引擎 dataclass 默认**不剔** ST（双口径是故意的：探针/回归靠它逐位复现旧读数）；
  2. `exclude_st=True` 真的把 ST 从选股池里剔掉（设 vs 不设 A/B，纪律 63 的守卫）；
  3. 引擎旋钮与「手工把 ST 分数置 NaN」**逐位等价**（旋钮实现的就是那个口径）；
  4. 页面/门禁侧默认 = 生产名单口径（`trading_config.BACKTEST_EXCLUDE_ST=True`），
     spec 校验拒非布尔值，请求模型能透传。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import core.trading_config as trading_config
from core.engine import run_backtest
from core.engine.config import BacktestConfig


def _frame(n: int = 12, st_is_star: bool = True) -> pd.DataFrame:
    """两票面板：AAA 恒涨（+1%/日）、STB 恒跌（−1%/日）。

    `st_is_star=True` 时把 AAA 标成 ST（`is_st=1`）而 STB 非 ST —— 这样
    「剔 ST」与「选最优」会指向**不同的票**，读数才分辨得出旋钮有没有生效
    （纪律 63：设 vs 不设必须给出不同结果，否则是空转）。
    """
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "date": d, "code": "AAA.SH",
            "open": 10.0 * (1.01 ** i), "high": 10.0 * (1.01 ** i),
            "low": 10.0 * (1.01 ** i), "close": 10.0 * (1.01 ** i),
            "turnover": 0.05, "amount": 1e9, "am20": 1e9, "turn20": 0.05,
            "is_st": 1.0 if st_is_star else 0.0,
        })
        rows.append({
            "date": d, "code": "STB.SZ",
            "open": 10.0 * (0.99 ** i), "high": 10.0 * (0.99 ** i),
            "low": 10.0 * (0.99 ** i), "close": 10.0 * (0.99 ** i),
            "turnover": 0.05, "amount": 1e9, "am20": 1e9, "turn20": 0.05,
            "is_st": 0.0 if st_is_star else 1.0,
        })
    return pd.DataFrame(rows)


def _scores(frame: pd.DataFrame) -> pd.DataFrame:
    """AAA 分数高于 STB ⇒ 不剔 ST 时必然买 AAA，剔了才轮到 STB。

    同分会走 tie-break，读数就看不出旋钮效果（第一版测试就栽在这里：
    两臂都买了同一只票，净值逐位相同 ⇒ 假阴性）。
    """
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return pd.DataFrame({"AAA.SH": 2.0, "STB.SZ": 1.0}, index=dates)


def _run(frame: pd.DataFrame, *, exclude_st: bool | None = None,
         mask_scores_st: bool = False) -> pd.Series:
    """`exclude_st=None` 表示**不传该参数**（钉住 dataclass 默认）。"""
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(frame)
    if mask_scores_st:
        st = frame.pivot_table(index="date", columns="code", values="is_st",
                               aggfunc="last").reindex(index=scores.index,
                                                        columns=scores.columns)
        scores = scores.mask((st.fillna(0.0).to_numpy(dtype=float) > 0.5))
    kw = {} if exclude_st is None else {"exclude_st": exclude_st}
    res = run_backtest(
        frame,
        codes=["AAA.SH", "STB.SZ"],
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=1,
        freq="daily",
        warmup_days=0,
        external_scores=scores,
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=0.0,
        min_commission=0.0,
        amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
        **kw,
    )
    nav = res["nav"]
    return nav if isinstance(nav, pd.Series) else pd.Series(np.asarray(nav, dtype=float))


# ── 1. 默认口径 ──────────────────────────────────────────────────────────────

def test_engine_default_keeps_st() -> None:
    """引擎 dataclass 默认 `exclude_st=False`：探针/回归靠它逐位复现旧口径。"""
    from dataclasses import fields

    default = next(f for f in fields(BacktestConfig) if f.name == "exclude_st").default
    assert default is False


def test_engine_default_buys_the_st_stock() -> None:
    """不传参 ⇒ ST 票照样在池里，且因为同分排前面被买入（净值跟着它涨）。"""
    frame = _frame()
    nav = _run(frame)
    ratio = float(nav.iloc[-1] / nav.iloc[1])
    assert ratio > 1.0, ratio  # 买到了恒涨的 AAA（它被标成 ST）


# ── 2. 旋钮真的生效（纪律 63：设 vs 不设必须不同）──────────────────────────

def test_exclude_st_switches_to_the_non_st_stock() -> None:
    frame = _frame()
    kept = _run(frame, exclude_st=False)
    dropped = _run(frame, exclude_st=True)
    assert float(kept.iloc[-1]) != float(dropped.iloc[-1])
    assert float(dropped.iloc[-1] / dropped.iloc[1]) < 1.0  # 只能买到恒跌的 STB


def test_exclude_st_is_not_a_dead_knob() -> None:
    """两个方向都显式传，净值必须不同 —— 这是「参数有值 ≠ 生效」的建筑式守卫。"""
    frame = _frame()
    a = _run(frame, exclude_st=False).to_numpy(dtype=float)
    b = _run(frame, exclude_st=True).to_numpy(dtype=float)
    assert np.nanmax(np.abs(a - b)) > 0.0


# ── 3. 与手工掩分数逐位等价 ─────────────────────────────────────────────────

def test_knob_equals_manual_st_score_mask() -> None:
    """`exclude_st=True` ≡ 调用方自己把 ST 的分数置 NaN（同一份分数、同一窗口）。

    等价性是「旋钮实现的就是那个口径」的证明；只差一个实现层，不该差净值和名数。
    """
    frame = _frame()
    knob = _run(frame, exclude_st=True).to_numpy(dtype=float)
    manual = _run(frame, exclude_st=False, mask_scores_st=True).to_numpy(dtype=float)
    assert np.nanmax(np.abs(knob - manual)) == 0.0


# ── 4. 页面/门禁侧默认 = 生产名单口径 ───────────────────────────────────────

def test_gate_criteria_default_matches_production() -> None:
    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria

    assert trading_config.BACKTEST_EXCLUDE_ST is True
    assert EngineGateCriteria().exclude_st is trading_config.BACKTEST_EXCLUDE_ST


def test_spec_rejects_non_bool_exclude_st() -> None:
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    with pytest.raises(ValueError, match="exclude_st_must_be_boolean"):
        build_run_research_spec({
            "delivery_policy": {"production": {"engine_gate": {"exclude_st": "yes"}}},
        })


def test_spec_passes_explicit_false_through() -> None:
    """`False` 是**有意义的取值**（复现历史口径），不能被 `or 默认` 吃掉（红线 2）。"""
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    spec = build_run_research_spec({
        "delivery_policy": {"production": {"engine_gate": {"exclude_st": False}}},
    })
    assert spec["delivery_policy"]["production"]["engine_gate"]["exclude_st"] is False


def test_backtest_request_models_expose_exclude_st() -> None:
    from backend.routers.backtest import BacktestRequest, CompareRequest, SweepRequest

    kw = {"start": "2024-01-01", "end": "2024-06-30"}
    assert BacktestRequest(**kw, exclude_st=True).exclude_st is True
    assert CompareRequest(**kw, exclude_st=True).exclude_st is True
    assert SweepRequest(**kw, exclude_st=True).exclude_st is True
    assert BacktestRequest(**kw).exclude_st is True  # 页面默认 = 生产名单口径


def test_default_criteria_and_spec_inherit_production_caliber() -> None:
    """默认值真源在代码（`EngineGateCriteria` ← `trading_config`），不物化在 spec 里。"""
    import copy

    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
    from alphaagent.factor.mining.research_spec import default_research_spec

    assert DeliveryCriteria.defaults().engine_gate.exclude_st is True
    assert DeliveryCriteria.defaults().engine_gate_dict()["exclude_st"] is True
    spec = default_research_spec("technical")
    dc = DeliveryCriteria.from_spec(copy.deepcopy(spec))
    assert dc.engine_gate.exclude_st is True


def test_spec_from_spec_keeps_explicit_false() -> None:
    """`from_spec` 的 `_fill` 用 `is not None` 判存在 ⇒ False 不会被默认值顶掉。"""
    import copy

    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
    from alphaagent.factor.mining.research_spec import default_research_spec

    spec = default_research_spec("technical")
    spec["delivery_policy"]["production"]["engine_gate"]["exclude_st"] = False
    dc = DeliveryCriteria.from_spec(copy.deepcopy(spec))
    assert dc.engine_gate.exclude_st is False


def test_engine_gate_forwards_exclude_st_to_engine() -> None:
    """结构守卫（纪律 59）：门禁必须在 `bt_kwargs` 里**带 kwarg**，只改默认值 = 空转。

    同时钉住「不用 `or 默认` 回落」（AGENTS 红线 2）——`False` 是有意义的取值，
    必须走 `is None` 判断。
    """
    import inspect

    from alphaagent.factor.mining.delivery import engine_gate as eg_mod

    src = inspect.getsource(eg_mod.run_engine_gate)
    assert "exclude_st=_exclude_st" in src, "bt_kwargs 未透传 exclude_st（空转）"
    assert "_exclude_st_raw is None" in src, "缺 None 判断 ⇒ `or 默认` 会吃掉 False"
