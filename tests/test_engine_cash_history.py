"""`cash_history` 在两条支路必须都是**现金**（缺陷 GD，§70.106）。

修前权重向量支路落的是 `capital * nav[t]`，也就是**权益**：

- 现金/整手支路：`_record_holdings` 里 `float(cash_)` ⇒ 真实现金（整手零头 ~2%）
- 权重向量支路（`cash_mode=False` / `long_short=True`）：**权益**

`alphaagent/factor/mining/delivery/engine_gate.py:559-572` 的诊断式是
`invested_ratio = 1 − cash/权益` ⇒ 权重支路恒得 **0.0**、`min_invested_ratio`（默认 0.8）
这条硬门会把它判成 `execution_infeasible`（`engine_gate.py:622-627`）：满仓组合被读成
「资金一天都没打出去」。同族于 GC（一个键两种单位），但方向相反：GC 是「权重当股数」，
这条是「权益当现金」。

修复后：现金 = 权益·(1 − Σw)（剩余权重，未投出部分隐含零收益），
`cash + Σ(持仓×收盘价) = 权益` 在两条支路都成立；多空支路的净口径会让
「仓位利用率」恒为 0（净敞口为零的正确读数），故另下发总敞口 `gross_weight_history`。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = [f"60000{i}.SH" for i in range(8)]
CAPITAL = 1_000_000.0
PX0 = np.array([3.5, 8.2, 15.0, 27.6, 63.0, 158.0, 412.0, 1800.0])
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
RESULT = Path(__file__).resolve().parents[1] / "core" / "engine" / "result.py"


def _frame(levels: np.ndarray, dates) -> pd.DataFrame:
    out = []
    for i, c in enumerate(CODES):
        lv = levels[:, i]
        out.append(pd.DataFrame({
            "date": dates, "code": c,
            "open": lv, "high": lv, "low": lv, "close": lv,
            "turnover": np.full(len(dates), 0.05),
            "amount": np.full(len(dates), 1e9),
            "am20": np.full(len(dates), 1e9),
            "turn20": np.full(len(dates), 0.05),
            "adjfactor": np.ones(len(dates)),
            "is_st": np.zeros(len(dates)),
        }))
    return pd.concat(out, ignore_index=True)


def _scores(dates) -> pd.DataFrame:
    return pd.DataFrame(
        {c: [float(-((j + i) % len(CODES))) for i in range(len(dates))]
         for j, c in enumerate(CODES)},
        index=pd.DatetimeIndex(dates),
    )


def _run(levels, dates, *, cash_mode: bool, long_short: bool = False) -> dict:
    return run_backtest(
        _frame(levels, dates), codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=CAPITAL, top_n=4, freq="daily", warmup_days=0,
        external_scores=_scores(dates),
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0, selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False,
        cash_mode=cash_mode, long_short=long_short, short_n=2,
        limit_flags=False,
        min_commission=0.0, spread_bps=0.0, slippage_bps=0.0,
    )


def _invested_ratios(res: dict) -> np.ndarray:
    """复刻 `engine_gate.py:559-572` 的诊断式（唯一真源在那边，这里逐字对齐）。"""
    nav_vals = np.asarray(res["nav"], dtype=np.float64)[: len(res["cash_history"])]
    out = []
    for i, eq_ratio in enumerate(nav_vals):
        eq_value = float(eq_ratio) * CAPITAL
        if eq_value > 0:
            out.append(1.0 - float(res["cash_history"][i]) / eq_value)
    return np.asarray(out, dtype=np.float64)


def _residuals(res: dict, px_wide: pd.DataFrame) -> np.ndarray:
    """现金 + Σ(持仓×收盘价) − 权益：派生状态必须能反查净值（纪律 51）。"""
    nav = res["nav"]
    out = []
    for i, d in enumerate(nav.index):
        eq = float(nav.iloc[i]) * CAPITAL
        cash = float(res["cash_history"][i])
        book = res["positions_history"][i]
        mv = 0.0
        if d in px_wide.index:
            px = px_wide.loc[d]
            for code, sh in book.items():
                if code in px.index and np.isfinite(px[code]):
                    mv += float(sh) * float(px[code])
        out.append(cash + mv - eq)
    return np.asarray(out, dtype=np.float64)


@pytest.fixture(scope="module")
def dates():
    return pd.bdate_range("2024-01-02", periods=30)


@pytest.fixture(scope="module")
def levels(dates):
    rng = np.random.default_rng(11)
    return PX0 * np.cumprod(
        1.0 + rng.normal(0.001, 0.03, size=(len(dates), len(CODES))), axis=0)


@pytest.fixture(scope="module")
def px_wide(dates, levels):
    return pd.DataFrame(levels, index=pd.DatetimeIndex(dates), columns=CODES)


@pytest.fixture(scope="module")
def cash_res(levels, dates):
    return _run(levels, dates, cash_mode=True)


@pytest.fixture(scope="module")
def vector_res(levels, dates):
    return _run(levels, dates, cash_mode=False)


def test_cash_branch_cash_is_not_equity(cash_res):
    """现金支路：现金只占权益的零头（整手取整留下的），不是权益本身。"""
    last = float(cash_res["cash_history"][-1])
    eq = float(cash_res["nav"].iloc[-1]) * CAPITAL
    assert 0.0 <= last / eq < 0.2, f"现金/权益={last / eq:.6f}"


def test_vector_branch_cash_is_equity_minus_weights(vector_res):
    """权重支路：现金 = 权益·(1−Σw)，满仓时≈0（修前是 1.00，即权益）。"""
    last = float(vector_res["cash_history"][-1])
    eq = float(vector_res["nav"].iloc[-1]) * CAPITAL
    w_sum = sum(float(v) for v in vector_res["weight_history"][-1].values())
    assert last / eq == pytest.approx(1.0 - w_sum, abs=1e-9)
    assert last / eq == pytest.approx(0.0, abs=1e-6)


def test_gate_diagnostic_no_longer_reads_zero_invested(vector_res):
    """`invested_ratio = 1 − cash/权益` 必须等于 Σw（修前恒为 0 ⇒ 硬门误判）。"""
    ratios = _invested_ratios(vector_res)
    assert ratios.min() > -1e-9
    assert float(ratios[1:].mean()) == pytest.approx(1.0, abs=1e-6)
    assert int((ratios < 0.5).sum()) <= 1, "只有起点那天是全现金"


def test_identity_cash_plus_market_value_equals_equity(cash_res, vector_res, px_wide):
    """两条支路都必须满足 现金 + 持仓市值 = 权益（相对误差 1e-9）。"""
    for tag, res in (("cash", cash_res), ("vector", vector_res)):
        resid = _residuals(res, px_wide)
        scale = np.abs(np.asarray(res["nav"], dtype=np.float64) * CAPITAL)
        rel = np.abs(resid) / np.where(scale > 0, scale, 1.0)
        assert float(rel.max()) < 1e-9, f"{tag} 支路残差 {rel.max():.3e}"


def test_gross_weight_history_reports_total_exposure(levels, dates):
    """多空臂：净敞口 0、总敞口 2.0 ⇒ 「仓位利用率」对它没有意义，要读总敞口。"""
    res = _run(levels, dates, cash_mode=True, long_short=True)
    gross = res.get("gross_weight_history") or []
    assert gross, "多空支路必须产出总敞口"
    assert float(np.max(np.abs(gross[-1:]))) == pytest.approx(2.0, abs=1e-9)
    ratios = _invested_ratios(res)
    # 净口径本来就该是 0（美元中性），这正是需要 gross 的原因
    assert float(np.abs(ratios).max()) == pytest.approx(0.0, abs=1e-9)


def test_gross_weight_history_aligned_with_cash_history(cash_res, vector_res):
    for res in (cash_res, vector_res):
        assert len(res["gross_weight_history"]) == len(res["cash_history"])
        assert len(res["cash_history"]) == len(res["nav"])


def test_structural_guard_equity_is_not_stored_as_cash():
    """结构守卫：那条 `float(capital * nav[t])` 落 cash 的写法不许回来。"""
    src = SIMULATE.read_text(encoding="utf-8")
    assert not re.search(r"cash_history\.append\(float\(capital \* nav\[t\]\)\)", src)
    assert "gross_weight_history" in src
    assert "gross_weight_history" in RESULT.read_text(encoding="utf-8")
