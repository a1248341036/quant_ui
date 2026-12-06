"""事件驱动引擎（`core.event_engine.runner`）除权除息记账的回归测试（缺陷 EL）。

背景：事件引擎与主引擎是**两套并行实现**（纪律㊷），主引擎的 EC/ED/EJ 修复不会传导到这里。
修复前 `core/event_engine/` 里 `adjfactor` 零引用 ⇒ 除权日跳空被记成真实亏损且永不回补，
基准也在同一口径上（未复权），净值与超额双双失真。

本测试钉住四条语义（单票、满仓买入后不交易，只改 `adjfactor`）：
  1. **净值连续**：10 转 10（价格腰斩、`adjfactor` 1→2）当天净值不腰斩
     —— 发生日增量 ≈ 0，全程累计 ≈ 0（分红/送转本身不创造收益）；
  2. **对照**：关掉开关（`adjust_corporate_actions=False`）⇒ 净值当天腰斩 ≈ −50%
     （阳性对照，证明夹具真有分辨力）；
  3. **基准同口径**：基准在除权日也按 `(1+ret)·r−1` 换算，不发生日不出现 −100%
     （`ret·r` 的错误写法会给出 −100%，见缺陷 EM）；
  4. **面板缺 `adjfactor`** ⇒ 可见告警并退回旧口径（纪律⑭）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.event_engine import EventStrategy, run_event_backtest

CODE = "600000.SH"


class _BuyAndHold(EventStrategy):
    """第一根 bar 满仓买入，之后不再交易。"""

    def on_bar(self, ctx, bar):  # noqa: D401 - 只在首个 bar 下单
        if not ctx.positions and ctx.t == 1:
            ctx.order_target_pct(CODE, 1.0)


def _frame(split_ratio: float = 2.0, with_adj: bool = True) -> pd.DataFrame:
    """价格在正中间一天腰斩（10 转 10），`adjfactor` 同一天翻倍。"""
    n = 8
    dates = pd.bdate_range("2024-01-02", periods=n)
    ex_idx = 4
    price = [10.0] * ex_idx + [10.0 / split_ratio] * (n - ex_idx)
    adj = [1.0] * ex_idx + [split_ratio] * (n - ex_idx)
    data = {
        "date": dates,
        "code": CODE,
        "open": price,
        "close": price,
        "turnover": np.full(n, 0.05),
        "am20": np.full(n, 1e9),
    }
    if with_adj:
        data["adjfactor"] = adj
    return pd.DataFrame(data)


def _run(frame: pd.DataFrame, **kw) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return run_event_backtest(
        frame,
        codes=[CODE],
        strategy_class=_BuyAndHold,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        buy_cost=0.0,
        sell_cost=0.0,
        slippage_bps=0.0,
        limit_flags=False,
        amount_q=0.0,
        **kw,
    )


def _as_series(res: dict, key: str) -> pd.Series:
    values = res[key]
    if isinstance(values, pd.Series):
        return values
    return pd.Series(np.asarray(values, dtype=float), index=pd.to_datetime(res["dates"]))


def test_nav_is_continuous_on_ex_date() -> None:
    """总回报口径下 10 转 10 不创造收益：净值全程不跳变。"""
    res = _run(_frame())
    nav = _as_series(res, "nav").dropna()
    assert abs(float(nav.iloc[-1]) - 1.0) < 1e-9
    assert float(nav.pct_change().abs().max()) < 1e-9


def test_switch_off_halves_nav_on_ex_date() -> None:
    """阳性对照：关掉记账，腰斩就是腰斩（旧口径缺陷 EL 的原貌）。"""
    res = _run(_frame(), adjust_corporate_actions=False)
    nav = _as_series(res, "nav").dropna()
    assert float(nav.iloc[-1]) < 0.6


def test_bench_uses_total_return_on_ex_date() -> None:
    """基准同口径：除权日基准不发生日增量，绝不能是 −100%（缺陷 EM 的 ∓ 号）。"""
    res = _run(_frame())
    bench = _as_series(res, "bench").dropna()
    daily = bench.pct_change().dropna()
    assert float(daily.min()) > -1e-9
    assert abs(float(bench.iloc[-1]) - 1.0) < 1e-9


def test_missing_adjfactor_warns_and_degrades(capsys: pytest.CaptureFixture) -> None:
    """面板缺 adjfactor ⇒ 可见告警 + 退回未复权口径（不得静默，纪律⑭）。"""
    res = _run(_frame(with_adj=False))
    nav = _as_series(res, "nav").dropna()
    assert "adjfactor" in capsys.readouterr().err
    assert float(nav.iloc[-1]) < 0.6
