"""引擎除权除息记账（缺陷 EC 正解）的回归测试。

背景：`core/engine/prepare.py` 全程用**未复权** `close`，除权日跳空被当成真实亏损
且永不回补（§70.43：全样本 28441 个调整事件，等权全池年化被低估 +2.92%/年）。

修复不走「换成 adj_close」（整手取整在复权空间失真），而是除权日按
`adjfactor[t]/adjfactor[t-1]` 缩放**持有股数**，成交与估值仍走原始价。

本测试用合成面板钉住三条语义：
  1. 默认关（`adjust_corporate_actions=False`）⇒ 10 转 10 被读成 −50% 真亏；
  2. 开启后 ⇒ 送转日净值连续（送转不改持有人财富）；
  3. 开启后 ⇒ 纯现金分红同样被回补（分红全额再投资口径）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest


def _frame(closes: list[float], adjfactors: list[float]) -> pd.DataFrame:
    """单票面板：n 个交易日，逐日 close 与 adjfactor，open=close。"""
    n = len(closes)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "date": dates,
        "code": ["600000.SH"] * n,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "turnover": np.full(n, 0.05),
        "amount": np.full(n, 1e9),
        "am20": np.full(n, 1e9),
        "turn20": np.full(n, 0.05),
        "adjfactor": np.asarray(adjfactors, dtype=float),
    })


def _run(frame: pd.DataFrame, adjust: bool | None) -> pd.Series:
    """adjust=None 表示**不传该参数**（用于钉住默认口径）。"""
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = pd.DataFrame(1.0, index=dates, columns=["600000.SH"])
    kw = {} if adjust is None else {"adjust_corporate_actions": adjust}
    res = run_backtest(
        frame,
        codes=["600000.SH"],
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


def test_split_not_counted_as_loss_when_enabled() -> None:
    """10 转 10：价 20 → 10，adjfactor 1 → 2。旧口径读成 −50%，新口径连续。"""
    closes = [20.0] * 6 + [10.0] * 4
    adjf = [1.0] * 6 + [2.0] * 4
    frame = _frame(closes, adjf)

    raw = _run(frame, adjust=False)
    corp = _run(frame, adjust=True)

    # 建仓发生在第 2 个交易日（T+1），比较建仓后到期末的比值
    raw_ratio = float(raw.iloc[-1] / raw.iloc[1])
    corp_ratio = float(corp.iloc[-1] / corp.iloc[1])
    assert raw_ratio == pytest.approx(0.5, abs=0.02), raw_ratio
    assert corp_ratio == pytest.approx(1.0, abs=0.02), corp_ratio


def test_cash_dividend_reinvested_when_enabled() -> None:
    """纯现金分红：价 20 → 19，adjfactor 1 → 1/0.95。旧口径少算 5%，新口径回补。"""
    closes = [20.0] * 6 + [19.0] * 4
    adjf = [1.0] * 6 + [1.0 / 0.95] * 4
    frame = _frame(closes, adjf)

    raw = _run(frame, adjust=False)
    corp = _run(frame, adjust=True)

    raw_ratio = float(raw.iloc[-1] / raw.iloc[1])
    corp_ratio = float(corp.iloc[-1] / corp.iloc[1])
    assert raw_ratio == pytest.approx(0.95, abs=0.02), raw_ratio
    assert corp_ratio == pytest.approx(1.0, abs=0.02), corp_ratio


def test_default_is_on() -> None:
    """默认口径 = 开（2026-12-06 定调）：不传参数与显式 True 必须逐位相同。

    旧口径（未复权）仍可复现，但要显式 `adjust_corporate_actions=False`
    —— 上面两条用例已各自跑过显式 False 臂，这里只钉默认值本身。
    """
    closes = [20.0] * 6 + [10.0] * 4
    adjf = [1.0] * 6 + [2.0] * 4
    frame = _frame(closes, adjf)

    a = _run(frame, adjust=True)
    b = _run(frame, adjust=None)
    assert np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def test_missing_adjfactor_degrades_silently(capsys) -> None:
    """面板无 adjfactor 时不得抛错：降级为旧口径并打印一次可见警告（纪律⑭）。"""
    closes = [20.0] * 6 + [10.0] * 4
    frame = _frame(closes, [1.0] * 10).drop(columns=["adjfactor"])

    nav = _run(frame, adjust=True)
    assert float(nav.iloc[-1] / nav.iloc[1]) == pytest.approx(0.5, abs=0.02)
    err = capsys.readouterr().err
    assert "adjfactor" in err


def _run_bench(frame: pd.DataFrame, adjust: bool) -> pd.Series:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = pd.DataFrame(1.0, index=dates, columns=["600000.SH"])
    res = run_backtest(
        frame,
        codes=["600000.SH"],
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
        adjust_corporate_actions=adjust,
    )
    bench = res["bench"]
    return bench if isinstance(bench, pd.Series) else pd.Series(np.asarray(bench, dtype=float))


def test_bench_total_return_on_event_day() -> None:
    """基准与组合同口径（缺陷 EM）：收益率要按 (1+ret)·r−1 换算，不是 ret·r。

    10 转 10（r=2、原始收益 −50%）下，写成 ret·r 会把基准单日算成 −100%，
    写成 (1+ret)·r−1 才是 0%（送转不改持有人财富）。用单票等权池钉住这一格。
    """
    frame = _frame([20.0] * 6 + [10.0] * 4, [1.0] * 6 + [2.0] * 4)

    bench_off = _run_bench(frame, adjust=False)
    bench_on = _run_bench(frame, adjust=True)

    # 未复权：基准读成 −50%（旧口径，与缺陷 EC 一致）
    assert float(bench_off.iloc[-1]) == pytest.approx(0.5, abs=0.02), float(bench_off.iloc[-1])
    # 复权：基准全程持平（既不是 −100%，也不是 −50%）
    assert float(bench_on.iloc[-1]) == pytest.approx(1.0, abs=1e-9), float(bench_on.iloc[-1])
    assert float(bench_on.min()) == pytest.approx(1.0, abs=1e-9), float(bench_on.min())
