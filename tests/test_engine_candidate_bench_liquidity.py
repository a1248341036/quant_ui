"""候选池基准的**流动性收窄**（缺陷 HK，docs §70.136）的回归测试。

背景：HJ（§70.135）给 `core/engine/simulate.py` 加了第二套基准参照
`bench_candidates`，但第一版掩码只带了 `~np.isnan(fmat[prev])`
（= `exclude_st` / `board` / `min_am20_yuan` 这**三个 score 侧**收窄），
漏了引擎**自己**的流动性收窄：`amount_q`（am20 截面分位下限，引擎默认 0.2
⇒ 再剔 20% 名数）、`am20` 缺失、`turn_mat <= 0`（停牌/无成交）。
「分子可买、分母全池」这条缺陷因此在分母侧只修了三分之一。

本测试钉住五条语义：
  1. 判据只有**一份实现**（`_liquidity_buyable`），两支路都用它，
     选股侧不再自算分位阈值（纪律 116 的结构性守卫）；
  2. `amount_q` 真的参与分母：同一份数据，`amount_q=0.5` 与 `0.0` 读数不同，
     且 `0.0` 时两套基准**逐位相同**（对照臂，证明差异只来自这个旋钮）；
  3. 无成交（`turnover=0`）/ `am20` 缺失的名字不进候选池基准，但仍留在全池基准里；
  4. 方向由被剔票的收益决定（不是常数偏移）——只改收益，符号必须翻面；
  5. 刻意**不**收窄的两项（`limit_up` / `adx_filter`）不得出现在掩码里，
     防止下一轮"顺手补全"把当日执行约束混进分母口径。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest


CODES = ["600000.SH", "000001.SZ", "600519.SH", "000002.SZ"]
# 日收益：两只涨、两只跌。跌的那两只正是低流动性档 ⇒ 「剔低流动性」会抬高分母。
RETS = {
    "600000.SH": 0.010,
    "000001.SZ": 0.010,
    "600519.SH": -0.050,
    "000002.SZ": -0.050,
}
AM20 = {
    "600000.SH": 1.0e9,
    "000001.SZ": 1.0e9,
    "600519.SH": 1.0e6,
    "000002.SZ": 1.0e6,
}


def _frame(n: int = 8, turnover: dict[str, float] | None = None,
           am20: dict[str, float] | None = None) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n)
    turnover = turnover or {}
    am20 = am20 or {}
    rows = []
    for code in CODES:
        r = RETS[code]
        close = 10.0 * np.cumprod(np.concatenate([[1.0], np.full(n - 1, 1.0 + r)]))
        rows.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": close, "high": close, "low": close, "close": close,
            "turnover": np.full(n, turnover.get(code, 0.05)),
            "amount": np.full(n, am20.get(code, AM20[code])),
            "am20": np.full(n, am20.get(code, AM20[code])),
            "turn20": np.full(n, turnover.get(code, 0.05)),
        }))
    return pd.concat(rows, ignore_index=True)


def _scores(dates: pd.DatetimeIndex, nan_codes: tuple[str, ...] = ()) -> pd.DataFrame:
    s = pd.DataFrame(
        {c: np.full(len(dates), 3.0 - i) for i, c in enumerate(CODES)},
        index=dates,
    )
    for c in nan_codes:
        s[c] = np.nan
    return s


def _run(frame: pd.DataFrame, scores: pd.DataFrame, amount_q: float) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return run_backtest(
        frame,
        codes=list(CODES),
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=2,
        freq="daily",
        warmup_days=0,
        external_scores=scores,
        slippage_bps=0.0,
        buy_cost=0.0,
        sell_cost=0.0,
        min_commission=0.0,
        amount_q=amount_q,
        selection_mode="top_n",
        sell_down_to_target=False,
        reject_fallback=False,
    )


def test_liquidity_rule_has_single_implementation():
    """结构性守卫：判据只有一份，选股侧不再自算分位阈值（纪律 116）。"""
    src = (Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
           ).read_text(encoding="utf-8")
    assert src.count("def _liquidity_buyable(") == 1
    # 两支路各调用一次（现金支路 + 权重支路），没有第三份手写副本。
    assert src.count("= _liquidity_buyable(") == 2
    # 修前选股侧与基准侧各算一遍分位阈值；现在只允许 helper 里那一处。
    assert src.count("np.nanquantile(") == 1
    assert "np.nanquantile(am_vals" not in src


def test_amount_q_participates_in_candidate_bench():
    """同一份数据：`amount_q=0.5` 剔掉低流动性两只 ⇒ 候选基准 >> 全池基准。"""
    frame = _frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)

    res_q5 = _run(frame, scores, amount_q=0.5)
    bench, cand = res_q5["bench"], res_q5["bench_candidates"]
    # 全池：两只 +1%/日、两只 −5%/日 ⇒ 等权约 −2%/日，末值明显小于 1。
    assert bench.iloc[-1] < 0.95
    # 候选池（剔掉低流动性两只）只剩 +1%/日 的两只 ⇒ 末值明显大于 1。
    assert cand.iloc[-1] > 1.02

    # 对照臂：`amount_q=0` ⇒ 阈值退化为最小值、不剔任何人 ⇒ 两套基准逐位相同。
    res_q0 = _run(frame, scores, amount_q=0.0)
    assert np.allclose(res_q0["bench_candidates"].to_numpy(),
                       res_q0["bench"].to_numpy(), atol=0.0, rtol=0.0)
    # 而且 q=0 的候选基准必须与 q=0.5 的不同（旋钮真的参与了分母）。
    assert not np.allclose(res_q0["bench_candidates"].to_numpy(),
                           cand.to_numpy(), atol=0.0, rtol=0.0)


def test_untraded_and_missing_am20_excluded_from_candidates():
    """停牌/无成交与 `am20` 缺失的名字不进候选池基准，仍留在全池基准里。"""
    frame = _frame(turnover={"000002.SZ": 0.0}, am20={"600519.SH": np.nan})
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)
    res = _run(frame, scores, amount_q=0.0)
    bench, cand = res["bench"], res["bench_candidates"]
    # `amount_q=0` ⇒ 唯一的差异来源就是「无成交 / am20 缺失」这两条。
    assert not np.allclose(cand.to_numpy(), bench.to_numpy(), atol=1e-12, rtol=0.0)
    # 被剔的两只都是跌的 ⇒ 候选基准更高。
    assert cand.iloc[-1] > bench.iloc[-1]


def test_direction_flips_with_excluded_returns():
    """只改被剔票的收益，符号必须翻面 ⇒ 不是常数偏移。"""
    frame = _frame(am20={"600519.SH": np.nan}, turnover={"000002.SZ": 0.0})
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _scores(dates)
    # 被剔的两只（600519.SH / 000002.SZ）改成大涨 ⇒ 候选基准应低于全池。
    global RETS
    saved = dict(RETS)
    try:
        RETS["600519.SH"] = 0.05
        RETS["000002.SZ"] = 0.05
        frame2 = _frame(am20={"600519.SH": np.nan}, turnover={"000002.SZ": 0.0})
        res2 = _run(frame2, scores, amount_q=0.0)
        assert res2["bench_candidates"].iloc[-1] < res2["bench"].iloc[-1]
    finally:
        RETS.clear()
        RETS.update(saved)


def test_execution_constraints_not_baked_into_candidate_bench():
    """`limit_up` / `adx_filter` 是当日执行/择时约束，刻意不进分母口径。"""
    src = (Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
           ).read_text(encoding="utf-8")
    # 只看函数体（docstring 里本来就要写清「刻意不含哪几项」，不能算命中）。
    body = src[src.index("finite = am_row[~np.isnan(am_row)]"):src.index("def _simulate(")]
    assert "limit_up" not in body
    assert "limit_down" not in body
    assert "adx" not in body
    assert "valid_open" not in body


def test_pool_bench_still_full_pool():
    """结构性守卫：`bench` 一行未动，仍是全池 `elig_c`。"""
    src = (Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
           ).read_text(encoding="utf-8")
    assert "np.where(elig_c, c2c[t], np.nan)" in src
    assert "np.where(elig, rr, np.nan)" in src


def test_candidates_scope_travels_with_reading():
    """口径名必须随读数走（纪律 79）：判据改过了，旧 run 的读数不能用新名解释。"""
    import pandas as pd
    from alphaagent.factor.mining.delivery.engine_gate import bench_scope_diag

    idx = pd.bdate_range("2024-01-02", periods=60)
    t = np.arange(60) / 60.0
    nav, pool, cand = (pd.Series(1 + 0.3 * t, index=idx),
                       pd.Series(1 + 0.1 * t, index=idx),
                       pd.Series(1 + 0.2 * t, index=idx))
    out = bench_scope_diag(nav, pool, cand)
    assert out["candidates_scope"] == "fmat_nan+am20_nonnan+turn_gt0+amount_q"
    # 结构性缺项时口径名**仍然在**——它描述的是判据，不是这条 run 的数据。
    out_none = bench_scope_diag(nav, pool, None)
    assert out_none["candidates_scope"] == "fmat_nan+am20_nonnan+turn_gt0+amount_q"
    assert out_none["candidates"] is None

    # 落盘侧同名键（`ruler`）也要有，否则 rollup 时读不到。
    src = (Path(__file__).resolve().parents[1]
           / "alphaagent" / "factor" / "mining" / "delivery" / "engine_gate.py"
           ).read_text(encoding="utf-8")
    assert '_ruler["bench_candidates_scope"]' in src


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
