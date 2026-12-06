"""向量化支路的成本旋钮必须生效（缺陷 FZ / §70.102）。

背景：`core/engine/simulate.py` 有两条撮合支路——现金支路（`cash_mode=True` 且
`long_short=False`）走 `StockExecutionAdapter`，逐笔整手撮合；向量化支路
（`cash_mode=False` 或 `long_short=True`）只维护权重向量。修前向量化支路**只扣**
`buy_cost` / `sell_cost`，`slippage_bps` / `spread_bps` / `min_commission` /
`impact_coef` 四个旋钮静默失效——同分数同面板下改成本参数，净值逐位不变。
ETF 档默认就带 `spread_bps=2.0` / `min_commission=5.0`，所以这不是「用户乱设」。

修复口径：
  1. 滑点与点差是**每边线性费率**，与现金支路定价同构（买 (1+sl+spr)、卖 (1−sl−spr)）
     ⇒ 直接进成本；
  2. 最低佣金与冲击成本依赖整手撮合与成交额占比，权重向量表达不了 ⇒ **可见告警**
     （纪律 63：参数必须生效或必须可见告警）。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = [f"60000{i}.SH" for i in range(5)]
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"


def _panel(n_days: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rng = np.random.default_rng(7)
    frames = []
    for code in CODES:
        close = 10.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.02, n_days))
        frames.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(n_days, 0.05),
            "amount": np.full(n_days, 1e9),
            "am20": np.full(n_days, 1e9),
            "turn20": np.full(n_days, 0.05),
            "adjfactor": np.ones(n_days),
            "is_st": np.zeros(n_days),
        }))
    return pd.concat(frames, ignore_index=True)


def _scores(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """逐日轮换排序，制造换手（成本才有机会体现）。"""
    return pd.DataFrame(
        {code: [float((d.dayofyear + j) % len(CODES)) for d in dates]
         for j, code in enumerate(CODES)},
        index=dates,
    )


def _nav(frame: pd.DataFrame, **kwargs) -> np.ndarray:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    kw = dict(
        codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=1_000_000.0, top_n=2, freq="daily", warmup_days=0,
        external_scores=_scores(dates),
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0,
        selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False,
    )
    kw.update(kwargs)
    res = run_backtest(frame, **kw)
    nav = res["nav"]
    return np.asarray(nav if not isinstance(nav, pd.Series) else nav.to_numpy(),
                      dtype=float)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _panel()


def test_vectorized_branch_honours_spread(frame):
    """向量化支路：点差必须进成本（修前 Δ 逐位 0）。"""
    base = _nav(frame, cash_mode=False, slippage_bps=0.0, spread_bps=0.0)
    arm = _nav(frame, cash_mode=False, slippage_bps=0.0, spread_bps=200.0)
    assert float(arm[-1]) < float(base[-1]) - 1e-6, (
        f"向量化支路没吃到点差：零成本 {base[-1]:.6f} vs spread=200bps {arm[-1]:.6f}")


def test_vectorized_branch_honours_slippage(frame):
    """向量化支路：滑点必须进成本。"""
    base = _nav(frame, cash_mode=False, slippage_bps=0.0, spread_bps=0.0)
    arm = _nav(frame, cash_mode=False, slippage_bps=200.0, spread_bps=0.0)
    assert float(arm[-1]) < float(base[-1]) - 1e-6


def test_vectorized_spread_and_slippage_are_equivalent(frame):
    """两者都是每边线性费率 ⇒ 同幅度应当给出同一条净值（口径一致性守卫）。"""
    a = _nav(frame, cash_mode=False, slippage_bps=200.0, spread_bps=0.0)
    b = _nav(frame, cash_mode=False, slippage_bps=0.0, spread_bps=200.0)
    assert np.allclose(a, b, rtol=0.0, atol=1e-12)


def test_long_short_branch_honours_spread(frame):
    """`long_short=True` 是向量化支路的另一条入口，成本同样必须生效。"""
    base = _nav(frame, long_short=True, short_n=1, cash_mode=True,
                slippage_bps=0.0, spread_bps=0.0)
    arm = _nav(frame, long_short=True, short_n=1, cash_mode=True,
               slippage_bps=0.0, spread_bps=200.0)
    assert not np.allclose(base, arm, rtol=0.0, atol=1e-12), (
        "多空向量化支路没吃到点差（与多头支路同属权重口径）")


def test_default_path_unchanged(frame):
    """默认口径零影响：不传成本参数 == 显式传 0（纪律：默认路径必须逐位不变）。"""
    implicit = _nav(frame, cash_mode=False)
    explicit = _nav(frame, cash_mode=False, slippage_bps=0.0, spread_bps=0.0,
                    min_commission=0.0, impact_coef=0.0)
    assert np.array_equal(implicit, explicit)


def test_min_commission_and_impact_warn_on_vectorized_branch(frame, capsys):
    """最低佣金 / 冲击成本表达不了 ⇒ 必须打可见告警，且不动净值。"""
    base = _nav(frame, cash_mode=False)
    arm = _nav(frame, cash_mode=False, min_commission=5000.0, impact_coef=0.5)
    err = capsys.readouterr().err
    assert "缺陷 FZ" in err, f"没有可见告警，stderr={err!r}"
    assert "min_commission" in err and "impact_coef" in err
    assert float(arm[-1]) == pytest.approx(float(base[-1]), abs=0.0), (
        "最低佣金/冲击成本在权重口径下不计，净值必须与零成本一致")


def test_cash_branch_still_honours_min_commission(frame):
    """对照臂：现金支路一直吃最低佣金（证明上面那条不是全局行为）。"""
    base = _nav(frame, cash_mode=True, min_commission=0.0)
    arm = _nav(frame, cash_mode=True, min_commission=5000.0)
    assert float(arm[-1]) < float(base[-1]) - 1e-6


def test_structural_guard_side_cost_wired():
    """结构守卫：向量化支路的成本式必须包含 `_side_cost`（防回退成只扣佣金）。"""
    src = SIMULATE.read_text(encoding="utf-8")
    m = re.search(r"_side_cost\s*=\s*\(float\(slippage_bps\)\s*\+\s*float\(spread_bps\)\)\s*/\s*1e4",
                  src)
    assert m, "没找到 _side_cost 的定义（滑点+点差的每边线性费率）"
    tail = src[m.end():]
    assert "_side_cost" in tail.split("nav[t] = nav[t - 1]")[0], (
        "向量化支路的成本式没有用上 _side_cost")
