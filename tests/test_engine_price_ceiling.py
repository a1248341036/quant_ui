"""选股池价格上界（缺陷 HS / docs §70.143）的回归测试。

背景：实盘推分链路 `scripts/predict_ml_composite.py::_apply_low_price_floor` 默认把
**当日 close > 10 元**的 (date, code) 分数置 NaN ⇒ 实盘名单只含 ≤10 元的票；而回测页 /
交付门禁此前**没有任何价格约束**（`core/` 全目录 `min_price|price_floor|低价` 命中 0）。
量级不是边缘差异：raw 分数 top10 里 **97.8% 的行**被这条掩码剔掉，530 个共同交易日
top10 与 pred 名单的重合度**中位 0.000**（0/530 天完全一致）。

本测试钉住五条语义：
  1. 引擎 dataclass 默认**不过滤**价格（双口径是故意的：探针/回归靠它复现 2026-12-12
     之前的全市场读数）；
  2. `price_ceiling>0` 真的把高价票从选股池里剔掉（设 vs 不设 A/B，纪律 63 的守卫）；
  3. 引擎旋钮与「手工把高价票分数置 NaN」**逐位等价**（旋钮实现的就是那个口径）；
  4. 页面/门禁/推分**三处默认值同源**（`trading_config.GATE_PRICE_CEILING`），
     且 spec 校验拒越界、显式 0 不被默认吃掉；
  5. 结构守卫：门禁 `bt_kwargs` 真的带 kwarg（只改默认值 = 空转，纪律 59）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import core.trading_config as trading_config
from core.engine import run_backtest
from core.engine.config import BacktestConfig

CEIL = 10.0


def _frame(n: int = 12) -> pd.DataFrame:
    """两票面板：CHEAP 12 元起恒涨（+1%/日）、PRICY 40 元起恒跌（−1%/日）。

    关键设计：**更贵的票是更差的票**，但分数把它排在前面 —— 这样「价格上界」与
    「选最优」指向**不同的票**，读数才分辨得出旋钮有没有生效（第一版若让两票都在
    10 元以下，两臂会买同一只票、净值逐位相同 ⇒ 假阴性）。
    换成「高价票分数更高」是为了让不设上限时**必然买到它**，与实盘情形同向
    （raw 分数的 top10 几乎全是高价小票）。
    """
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "date": d, "code": "CHEAP.SH",
            "open": CEIL * (1.01 ** i), "high": CEIL * (1.01 ** i),
            "low": CEIL * (1.01 ** i), "close": CEIL * (1.01 ** i),
            "turnover": 0.05, "amount": 1e9, "am20": 1e9, "turn20": 0.05,
            "is_st": 0.0,
        })
        rows.append({
            "date": d, "code": "PRICY.SZ",
            "open": 4 * CEIL * (0.99 ** i), "high": 4 * CEIL * (0.99 ** i),
            "low": 4 * CEIL * (0.99 ** i), "close": 4 * CEIL * (0.99 ** i),
            "turnover": 0.05, "amount": 1e9, "am20": 1e9, "turn20": 0.05,
            "is_st": 0.0,
        })
    return pd.DataFrame(rows)


def _scores(frame: pd.DataFrame) -> pd.DataFrame:
    """PRICY 分数更高 ⇒ 不设上限时买 PRICY（恒跌），设了才轮到 CHEAP（恒涨）。"""
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return pd.DataFrame({"CHEAP.SH": 1.0, "PRICY.SZ": 2.0}, index=dates)


def _run(frame: pd.DataFrame, *, price_ceiling: float | None = None,
         mask_scores_price: bool = False) -> pd.Series:
    """`price_ceiling=None` 表示**不传该参数**（钉住 dataclass 默认）。"""
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(frame)
    if mask_scores_price:
        close = frame.pivot_table(index="date", columns="code", values="close",
                                 aggfunc="last").reindex(index=scores.index,
                                                          columns=scores.columns)
        scores = scores.mask(close.to_numpy(dtype=float) > CEIL)
    kw = {} if price_ceiling is None else {"price_ceiling": price_ceiling}
    res = run_backtest(
        frame,
        codes=["CHEAP.SH", "PRICY.SZ"],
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

def test_engine_default_has_no_price_ceiling() -> None:
    """引擎 dataclass 默认 `price_ceiling=0.0`：探针/回归靠它复现旧口径。"""
    from dataclasses import fields

    default = next(f for f in fields(BacktestConfig) if f.name == "price_ceiling").default
    assert default == 0.0


def test_engine_default_keeps_expensive_stock() -> None:
    """不传参 ⇒ 高价票照样在池里，且因分数更高被买入（净值跟着它跌）。"""
    frame = _frame()
    nav = _run(frame)
    assert float(nav.iloc[-1] / nav.iloc[1]) < 1.0


# ── 2. 旋钮真的生效（纪律 63：设 vs 不设必须不同）──────────────────────────

def test_price_ceiling_switches_to_the_cheap_stock() -> None:
    frame = _frame()
    kept = _run(frame, price_ceiling=0.0)
    capped = _run(frame, price_ceiling=CEIL)
    assert float(kept.iloc[-1]) != float(capped.iloc[-1])
    assert float(capped.iloc[-1] / capped.iloc[1]) > 1.0  # 只能买到恒涨的 CHEAP


def test_price_ceiling_is_not_a_dead_knob() -> None:
    """两个方向都显式传，净值必须不同 —— 「参数有值 ≠ 生效」的建筑式守卫。"""
    frame = _frame()
    a = _run(frame, price_ceiling=0.0).to_numpy(dtype=float)
    b = _run(frame, price_ceiling=CEIL).to_numpy(dtype=float)
    assert np.nanmax(np.abs(a - b)) > 0.0


# ── 3. 与手工掩分数逐位等价 ─────────────────────────────────────────────────

def test_knob_equals_manual_price_score_mask() -> None:
    """`price_ceiling=10` ≡ 调用方自己把 close>10 的分数置 NaN（同分数、同窗口）。

    与 `probe_hu_knob.py` 同一条判据（真实面板 467 天实测偏差 0.000e+00），
    这里用最小面板把它钉进 CI。
    """
    frame = _frame()
    knob = _run(frame, price_ceiling=CEIL).to_numpy(dtype=float)
    manual = _run(frame, price_ceiling=0.0, mask_scores_price=True).to_numpy(dtype=float)
    assert np.nanmax(np.abs(knob - manual)) == 0.0


# ── 4. 三处默认值同源（推分 / 页面 / 门禁）────────────────────────────────

def test_single_source_of_truth_for_the_ceiling() -> None:
    """配置中心常量是唯一真源，三处默认值必须逐位相同（纪律 142）。

    推分脚本用**读源码**而不是 import：`predict_ml_composite` 顶层会拉 lightgbm
    等重依赖，单测不该为一行默认值付这个成本。
    """
    from pathlib import Path

    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria
    from backend.routers.backtest import BacktestRequest

    assert trading_config.GATE_PRICE_CEILING == CEIL
    assert EngineGateCriteria().price_ceiling == CEIL
    kw = {"start": "2024-01-01", "end": "2024-06-30"}
    assert BacktestRequest(**kw).price_ceiling == CEIL
    # 推分侧：argparse 默认必须是 None（= 取常量），不能是写死的字面量 10.0
    src = (Path(__file__).resolve().parents[1]
           / "scripts" / "predict_ml_composite.py").read_text(encoding="utf-8")
    assert '"--low-price-floor", type=float, default=None' in src
    assert "trading_config.GATE_PRICE_CEILING" in src


def test_spec_rejects_out_of_range_ceiling() -> None:
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    with pytest.raises(ValueError, match="engine_gate.price_ceiling"):
        build_run_research_spec({
            "delivery_policy": {"production": {"engine_gate": {"price_ceiling": -1.0}}},
        })
    with pytest.raises(ValueError, match="engine_gate.price_ceiling"):
        build_run_research_spec({
            "delivery_policy": {"production": {"engine_gate": {"price_ceiling": 5000}}},
        })


def test_spec_passes_explicit_zero_through() -> None:
    """`0.0` 是**有意义的取值**（不过滤 = 复现旧读数），不能被默认值顶掉（红线 2）。"""
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    spec = build_run_research_spec({
        "delivery_policy": {"production": {"engine_gate": {"price_ceiling": 0.0}}},
    })
    assert spec["delivery_policy"]["production"]["engine_gate"]["price_ceiling"] == 0.0


def test_gate_criteria_dict_carries_the_ceiling() -> None:
    """`engine_gate_dict()` 由 `fields()` 派生 ⇒ 新字段自动进 policy（纪律 66 的红利）。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria

    d = DeliveryCriteria.defaults().engine_gate_dict()
    assert d["price_ceiling"] == CEIL


def test_engine_gate_forwards_price_ceiling_to_engine() -> None:
    """结构守卫（纪律 59）：门禁必须在 `bt_kwargs` 里**带 kwarg**，只改默认值 = 空转。

    同时钉住「不用 `or 默认` 回落」（AGENTS 红线 2）——`0.0` 是有意义的取值，
    必须走 `is None` 判断；也钉住 `ruler` 里落了口径标签（改可买集合的开关要随读数走）。
    """
    import inspect

    from alphaagent.factor.mining.delivery import engine_gate as eg_mod

    src = inspect.getsource(eg_mod.run_engine_gate)
    assert "price_ceiling=_price_ceiling" in src, "bt_kwargs 未透传 price_ceiling（空转）"
    assert "_price_ceiling_raw is None" in src, "缺 None 判断 ⇒ `or 默认` 会吃掉 0.0"
    assert '_ruler["price_ceiling"]' in src, "口径未随读数落盘"
