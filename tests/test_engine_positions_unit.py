"""`positions_history` 的单位必须只有一个（缺陷 GC，§70.105）。

修前两支路落的是两个不同的量，却用同一个键：
- 现金/整手支路：`_record_holdings` 里 `float(sh)` ⇒ **股数**（有多单也有空单）
- 权重向量支路（`cash_mode=False` / `long_short=True`）：`float(v)` 直接把 `hold`
  落进去 ⇒ **权重**

后果不是净值错（`nav` 两支路都不读这个键），而是**任何按持仓反算市值/权重的消费方
静默算错**：`core/paper/rebalance.py::_normalize_positions` 把它当股数用，探针层
「Σ 持仓 × 收盘价 = 权益」这条唯一可信度检查在权重支路必然破掉（§70.34 的 EA 就是
被这个键错位坑过一次）。

修复后：权重支路按 `隐含股数 = w·权益/收盘价`（权益 = `capital·nav[t]`）换算，
单位恒为股数，并在结果里下发 `positions_unit`。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = [f"60000{i}.SH" for i in range(8)]
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
CAPITAL = 1_000_000.0
PX = 10.0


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
    """逐日轮换 1 名：top4 每天只换 1 只，另 3 只留在名单里。"""
    return pd.DataFrame(
        {c: [float(-((j + i) % len(CODES))) for i in range(len(dates))]
         for j, c in enumerate(CODES)},
        index=pd.DatetimeIndex(dates),
    )


def _run(levels, dates, *, cash_mode: bool, top_n: int = 4,
         position_scale: float = 1.0) -> dict:
    frame = _frame(levels, dates)
    return run_backtest(
        frame, codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=CAPITAL, top_n=top_n, freq="daily", warmup_days=0,
        external_scores=_scores(dates),
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0, selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False,
        cash_mode=cash_mode, limit_flags=False,
        min_commission=0.0, spread_bps=0.0, slippage_bps=0.0,
        position_scale=position_scale,
    )


def _last_pos(res: dict) -> dict:
    return (res.get("positions_history") or [{}])[-1]


def _equity(res: dict) -> float:
    return float(res["nav"].iloc[-1]) * CAPITAL


@pytest.fixture(scope="module")
def flat_dates():
    return pd.bdate_range("2024-01-02", periods=12)


@pytest.fixture(scope="module")
def cash_res(flat_dates):
    levels = np.full((len(flat_dates), len(CODES)), PX)
    return _run(levels, flat_dates, cash_mode=True)


@pytest.fixture(scope="module")
def vector_res(flat_dates):
    levels = np.full((len(flat_dates), len(CODES)), PX)
    return _run(levels, flat_dates, cash_mode=False)


def test_cash_branch_positions_are_shares(cash_res):
    """现金支路：股数，且整手（lot_size=100）+ 能与权益对账。"""
    pos = _last_pos(cash_res)
    assert cash_res["positions_unit"] == "shares"
    assert pos, "满仓等权 4 名应当有持仓"
    for sh in pos.values():
        # 股数是整数（除权缩放后仍应是整数比例，这里平盘无企业行为）
        assert float(sh) == pytest.approx(round(float(sh)), abs=1e-6)
        assert abs(float(sh)) >= 100.0, "整手支路一手=100 股"
    mv = sum(float(sh) * PX for sh in pos.values())
    assert mv == pytest.approx(_equity(cash_res), rel=1e-6)


def test_vector_branch_reports_implied_shares_not_weights(vector_res):
    """权重支路：修前落的是 0.25 这种权重，修后应当是 w·权益/收盘价 的股数。"""
    pos = _last_pos(vector_res)
    assert vector_res["positions_unit"] == "shares"
    assert pos
    # 修前的指纹：所有值都 ≤ 1（权重之和为 1）。股数在这里是 2.5 万股量级。
    assert min(abs(float(v)) for v in pos.values()) > 100.0
    # 隐含股数 = w·权益/收盘价，平盘等权 4 名 ⇒ 各 25000 股
    for sh in pos.values():
        assert float(sh) == pytest.approx(_equity(vector_res) / 4.0 / PX, rel=1e-6)


def test_vector_branch_shares_reconcile_with_equity(vector_res):
    """唯一的可信度检查：Σ 股数·收盘价 = 权益 · Σw（满仓时即权益本身）。"""
    pos = _last_pos(vector_res)
    mv = sum(float(sh) * PX for sh in pos.values())
    assert mv == pytest.approx(_equity(vector_res), rel=1e-6)


def test_position_scale_keeps_cash_out_of_positions(flat_dates):
    """`position_scale<1` 时留在现金里的部分不该被写成持仓（权重支路）。"""
    levels = np.full((len(flat_dates), len(CODES)), PX)
    res = _run(levels, flat_dates, cash_mode=False, position_scale=0.5)
    pos = _last_pos(res)
    mv = sum(float(sh) * PX for sh in pos.values())
    assert mv == pytest.approx(0.5 * _equity(res), rel=0.02)


def test_both_branches_share_one_unit(cash_res, vector_res):
    """两支路的键语义必须一致：都是股数，谁都不是权重。"""
    assert cash_res["positions_unit"] == vector_res["positions_unit"] == "shares"


def test_structural_guard_weight_branch_no_longer_dumps_weights():
    """结构守卫：权重支路不得再把 `hold` 的原始值直接落进 positions_history。"""
    src = SIMULATE.read_text(encoding="utf-8")
    bad = re.findall(r"positions_history\.append\(\{codes_used\[k\]: float\(v\)[^}]*\}",
                     src)
    assert bad == [], f"权重支路又直接落权重了：{bad}"
    assert '"positions_unit": "shares"' in src
