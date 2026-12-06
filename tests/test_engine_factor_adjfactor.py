"""引擎内置因子的计价坐标（缺陷 EV / §70.73）。

`core/engine/prepare.py` 的 `close` 是**未复权**原始价（缺陷 EC 定的口径：成交与估值
都走原始价，一条记账链）。但 `core/engine/factors.py` 的因子定义全是**收益率类**运算，
拿原始价算会把除权除息/送转的 ex-date 跳空读成真实涨跌：一次 10 转 10 让 `mom20`
读出 −50%（该票在动量因子里排到最后、在反转因子里排到最前），`vol20` 被顶到分位顶端。

这里锁定五件事：
1. `adjfactor=None`（以及全 1 的 adjfactor）时**逐位**等于旧口径；
2. 送转后 `mom20` 不再读出假暴跌、`vol20` 不再被抬高、`brk20` 不再假破位；
3. 参数化 `ma_cross{fast}_{slow}` 与内置因子走同一坐标；
4. 引擎入口（prepare → factor_matrix → build_factor_frames）真的把 adjfactor 传下去了，
   不是只改函数签名；
5. 面板没有 adjfactor 时退回原始价且能正常跑完（纪律⑭的降级路径）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.engine.factors import (
    _ensure_ma_cross_factor,
    build_factor_frames,
)


def _panel(closes: list[float], adjfs: list[float] | None = None
           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    n = len(closes)
    idx = pd.bdate_range("2024-01-02", periods=n)
    close = pd.DataFrame({"600000.SH": closes}, index=idx, dtype=float)
    am20 = pd.DataFrame({"600000.SH": np.full(n, 1e9)}, index=idx, dtype=float)
    turn20 = pd.DataFrame({"600000.SH": np.full(n, 0.05)}, index=idx, dtype=float)
    adj = (pd.DataFrame({"600000.SH": adjfs}, index=idx, dtype=float)
           if adjfs is not None else None)
    return close, am20, turn20, adj


def _split_panel(days: int = 40, at: int = 20) -> tuple:
    """价 20 走 20 天，第 `at` 天 10 转 10（价折半、adjfactor 翻倍），之后平走。"""
    closes = [20.0] * at + [10.0] * (days - at)
    adjfs = [1.0] * at + [2.0] * (days - at)
    return _panel(closes, adjfs)


# ── 1. 旧口径可回退 ────────────────────────────────────────────

def test_missing_adjfactor_is_bitwise_legacy():
    """不传 adjfactor 与传全 1 的 adjfactor 时，因子矩阵必须逐位相同。"""
    close, am20, turn20, _ = _split_panel()
    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    a = build_factor_frames(close, am20, turn20)
    b = build_factor_frames(close, am20, turn20, adjfactor=ones)
    for name in ("mom20", "mom60", "vol20", "brk20", "ma_cross20_60"):
        pd.testing.assert_frame_equal(a[name], b[name], check_names=False)


# ── 2. 送转不再制造假信号 ──────────────────────────────────────

def test_split_is_not_a_crash_in_momentum():
    """10 转 10：原始价口径读出 −50%，总回报坐标读出 0。"""
    close, am20, turn20, adj = _split_panel()
    raw = build_factor_frames(close, am20, turn20)["mom20"]
    tr = build_factor_frames(close, am20, turn20, adjfactor=adj)["mom20"]
    day = close.index[20]
    assert raw.loc[day].iloc[0] == -0.5                       # 旧口径：假暴跌
    assert abs(tr.loc[day].iloc[0]) < 1e-12                   # 新口径：送转不改财富


def test_split_does_not_inflate_volatility():
    """送转把原始价波动率抬高一个数量级；总回报坐标下应为 0（价平走）。"""
    close, am20, turn20, adj = _split_panel()
    raw = build_factor_frames(close, am20, turn20)["vol20"]
    tr = build_factor_frames(close, am20, turn20, adjfactor=adj)["vol20"]
    day = close.index[30]
    assert raw.loc[day].iloc[0] > 0.05
    assert abs(tr.loc[day].iloc[0]) < 1e-12


def test_split_is_not_a_breakdown():
    """brk20 曾把送转当成「跌破 20 日高点 50%」。"""
    close, am20, turn20, adj = _split_panel()
    raw = build_factor_frames(close, am20, turn20)["brk20"]
    tr = build_factor_frames(close, am20, turn20, adjfactor=adj)["brk20"]
    day = close.index[25]
    assert raw.loc[day].iloc[0] < -0.4
    assert abs(tr.loc[day].iloc[0]) < 1e-12


# ── 3. 参数化双均线同一坐标 ────────────────────────────────────

def test_parametric_ma_cross_uses_adjusted_prices():
    close, am20, turn20, adj = _split_panel()
    got = _ensure_ma_cross_factor({}, close, "ma_cross5_10", adjfactor=adj)["ma_cross5_10"]
    px = close * adj
    want = px.rolling(5).mean() / px.rolling(10).mean() - 1.0
    pd.testing.assert_frame_equal(got, want, check_names=False)
    # 送转日附近：原始价口径会读到夸张的负乖离，总回报坐标里价是平的
    day = close.index[22]
    legacy = _ensure_ma_cross_factor({}, close, "ma_cross5_10")["ma_cross5_10"]
    assert legacy.loc[day].iloc[0] < -0.1
    assert abs(got.loc[day].iloc[0]) < 1e-12


# ── 4. 引擎入口真的接通了 ──────────────────────────────────────

def _engine_frame(days: int = 40, with_adjf: bool = True) -> pd.DataFrame:
    """两票合成面板：600000.SH 中途 10 转 10，600001.SH 平走。"""
    dates = pd.bdate_range("2024-01-02", periods=days)
    px_a = [20.0] * 20 + [10.0] * (days - 20)
    adj_a = [1.0] * 20 + [2.0] * (days - 20)
    px_b = [10.0] * days
    rows = []
    for i, d in enumerate(dates):
        for code, px, adjf in (("600000.SH", px_a[i], adj_a[i]),
                               ("600001.SH", px_b[i], 1.0)):
            row = {"date": d, "code": code, "open": px, "high": px, "low": px,
                   "close": px, "turnover": 0.05, "amount": 1e9,
                   "am20": 1e9, "turn20": 0.05}
            if with_adjf:
                row["adjfactor"] = adjf
            rows.append(row)
    return pd.DataFrame(rows)


def _run(frame: pd.DataFrame, factor: str = "mom20") -> pd.Series:
    from core.engine import run_backtest

    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    codes = sorted(frame["code"].unique().tolist())
    res = run_backtest(
        frame, codes=codes, factor=factor, ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=100_000.0, top_n=1, freq="daily", warmup_days=0,
        slippage_bps=0.0, buy_cost=0.0, sell_cost=0.0, min_commission=0.0,
        amount_q=0.0, selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False)
    nav = res["nav"]
    return nav if isinstance(nav, pd.Series) else pd.Series(np.asarray(nav, float))


def test_engine_passes_adjfactor_into_factor_builder(monkeypatch):
    """prepare → factor_matrix → build_factor_frames 必须带上 adjfactor。"""
    import core.engine.factor_matrix as fm
    from core.engine.factors import build_factor_frames as real_builder

    seen: list[object] = []

    def spy(close, am20, turn20, **kw):
        seen.append(kw.get("adjfactor"))
        return real_builder(close, am20, turn20, **kw)

    monkeypatch.setattr(fm, "build_factor_frames", spy)
    _run(_engine_frame())
    assert seen, "factor_builder 没有被调用"
    assert seen[0] is not None, "adjfactor 没有透传到 build_factor_frames"
    assert seen[0].shape == (40, 2)


def test_engine_factor_values_reflect_total_return(monkeypatch):
    """同一次回测里，送转票的 mom20 不应是 −50%（抓到的是因子值本身）。"""
    import core.engine.factor_matrix as fm
    from core.engine.factors import build_factor_frames as real_builder

    captured: dict[str, pd.DataFrame] = {}

    def spy(close, am20, turn20, **kw):
        out = real_builder(close, am20, turn20, **kw)
        captured["mom20"] = out["mom20"]
        return out

    monkeypatch.setattr(fm, "build_factor_frames", spy)
    _run(_engine_frame())
    mom = captured["mom20"]["600000.SH"]
    day = mom.index[20]
    assert abs(float(mom.loc[day])) < 1e-12


# ── 5. 降级路径 ────────────────────────────────────────────────

def test_engine_without_adjfactor_still_runs():
    """面板没有 adjfactor 时退回原始价，跑得完、净值有限（不抛异常）。"""
    nav = _run(_engine_frame(with_adjf=False))
    assert len(nav) > 0
    assert np.isfinite(nav.to_numpy()).all()
