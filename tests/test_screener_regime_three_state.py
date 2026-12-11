"""regime 三态回归：没测到的行不许被读成「震荡」（§70.258 / 缺陷 NS）。

覆盖四件事：
1. `detect_regime_series_masked` 的 mask 把暖机期标出来（旧签名仍写 0，但那个 0 无意义）；
2. `regime_summary(..., measured=...)` 用**已测到行**做分母，三项之和为 1，母体随行下发；
3. 不给 mask 时退回旧口径（`basis="all_rows_legacy"`），并复现「震荡占比被暖机虚增」；
4. ADX 的 0/0 取 0（Wilder 约定）⇒ 不再毒化其后 `period` 行，也不再把那批行记成震荡；
5. `screen_factors` 在没测到的信号日**不加族偏好**（boost=1.0）、标签印「未测到」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.regime import (
    DEFAULT_ADX_PERIOD,
    DEFAULT_MA_PERIOD,
    RANGE,
    REGIME_UNKNOWN_LABEL,
    TREND_DOWN,
    TREND_UP,
    compute_adx_series,
    detect_regime_series,
    detect_regime_series_masked,
    regime_summary,
)
from core.screener import FACTOR_FAMILY_BOOST, ScreenerConfig, screen_factors

SOURCE_ROOT = None


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2023-01-02", periods=n)


def _trending(n: int = 200, drift: float = 0.8) -> pd.Series:
    return pd.Series(100.0 + drift * np.arange(n), index=_dates(n))


def _flat_band_after_rally() -> pd.Series:
    """先拉 60 天，再在窄带里横向 60 天（无新高低、但真实波幅 > 0）。"""
    n_up, n_flat = 60, 60
    up = 100.0 + 0.5 * np.arange(n_up)
    band = 118.0 + 2.0 * np.sin(np.arange(n_flat) * 1.1)
    vals = np.concatenate([up, band])
    return pd.Series(vals, index=_dates(len(vals)))


# ── 1. mask 与三态 ──────────────────────────────────────────


def test_mask_marks_warmup_rows() -> None:
    s = _trending(200)
    _regime, mask = detect_regime_series_masked(s)
    warm = DEFAULT_MA_PERIOD - 1  # MA(60) ⇒ 前 59 行没测到
    assert mask.iloc[:warm].sum() == 0
    assert mask.iloc[warm:].all()
    assert int(mask.sum()) == len(s) - warm


def test_legacy_series_puts_unmeasured_rows_on_range() -> None:
    """旧签名不丢兼容：没测到的行仍落在 0 上——所以必须靠 mask 过滤。"""
    s = _trending(200)
    legacy = detect_regime_series(s)
    _regime, mask = detect_regime_series_masked(s)
    assert pd.api.types.is_integer_dtype(legacy)
    assert (legacy[~mask] == RANGE).all()
    assert (legacy[mask] == TREND_UP).all()


def test_signal_day_in_warmup_is_unknown_not_range() -> None:
    s = _trending(80)
    _regime, mask = detect_regime_series_masked(s)
    # 第 30 行落在暖机期
    assert not bool(mask.iloc[30])
    assert not bool(mask.iloc[DEFAULT_MA_PERIOD - 2])


# ── 2. 汇总层保三态 ─────────────────────────────────────────


def test_summary_uses_measured_denominator() -> None:
    s = _trending(200)
    regime, mask = detect_regime_series_masked(s)
    d = regime_summary(regime, measured=mask)
    assert d["basis"] == "measured_rows"
    assert d["n_measured"] == int(mask.sum())
    assert d["n_unmeasured"] == int((~mask).sum())
    total = d["trend_up_pct"] + d["range_pct"] + d["trend_down_pct"]
    assert total == pytest.approx(1.0, abs=1e-12)
    # 已测到的行全是上趋势 ⇒ 真震荡 0
    assert d["range_pct"] == pytest.approx(0.0)
    assert d["trend_up_pct"] == pytest.approx(1.0)
    assert d["current_regime"] == TREND_UP
    assert d["current_measured"] is True
    assert d["unmeasured_pct"] == pytest.approx((DEFAULT_MA_PERIOD - 1) / len(s))


def test_summary_legacy_basis_reproduces_inflation() -> None:
    s = _trending(200)
    regime, mask = detect_regime_series_masked(s)
    legacy = regime_summary(regime)
    masked = regime_summary(regime, measured=mask)
    assert legacy["basis"] == "all_rows_legacy"
    # 旧口径把 59 行暖机塞进 range_pct
    assert legacy["range_pct"] == pytest.approx((DEFAULT_MA_PERIOD - 1) / len(s))
    assert masked["range_pct"] == pytest.approx(0.0)
    assert legacy["range_pct"] > masked["range_pct"]


def test_summary_all_unmeasured_is_none_not_zero() -> None:
    s = _trending(20)  # 全在暖机期
    regime, mask = detect_regime_series_masked(s)
    assert not mask.any()
    d = regime_summary(regime, measured=mask)
    assert d["trend_up_pct"] is None
    assert d["range_pct"] is None
    assert d["trend_down_pct"] is None
    assert d["current_regime"] is None
    assert d["current_label"] == REGIME_UNKNOWN_LABEL
    assert d["current_measured"] is False
    assert d["n_measured"] == 0
    assert d["unmeasured_pct"] == pytest.approx(1.0)


def test_summary_empty_series() -> None:
    empty = pd.Series([], dtype=int)
    d = regime_summary(empty, measured=pd.Series([], dtype=bool))
    assert d["current_regime"] is None
    assert d["current_label"] == REGIME_UNKNOWN_LABEL
    assert d["range_pct"] is None
    assert d["unmeasured_pct"] is None


def test_summary_middle_unmeasured_rows_do_not_enter_denominator() -> None:
    s = _trending(200)
    regime, mask = detect_regime_series_masked(s)
    holed = mask.copy()
    holed.iloc[100:140] = False  # 人为挖掉 40 行
    d = regime_summary(regime, measured=holed)
    assert d["n_measured"] == int(mask.sum()) - 40
    assert d["trend_up_pct"] == pytest.approx(1.0)
    assert d["range_pct"] == pytest.approx(0.0)
    assert d["n_unmeasured"] == int((~mask).sum()) + 40


def test_summary_current_none_when_last_row_unmeasured() -> None:
    s = _trending(200)
    regime, mask = detect_regime_series_masked(s)
    holed = mask.copy()
    holed.iloc[-1] = False
    d = regime_summary(regime, measured=holed)
    assert d["current_regime"] is None
    assert d["current_label"] == REGIME_UNKNOWN_LABEL
    assert d["current_measured"] is False
    assert d["trend_up_pct"] == pytest.approx((mask.sum() - 0) / (mask.sum()), abs=1.0)


# ── 3. ADX 的 0/0 取 0，不毒化后续行 ───────────────────────


def test_zero_denominator_dx_does_not_poison_following_rows() -> None:
    s = _flat_band_after_rally()
    adx = compute_adx_series(
        s.rolling(DEFAULT_ADX_PERIOD, min_periods=1).max(),
        s.rolling(DEFAULT_ADX_PERIOD, min_periods=1).min(),
        s, DEFAULT_ADX_PERIOD,
    )
    _regime, mask = detect_regime_series_masked(s)
    tail = slice(DEFAULT_MA_PERIOD, None)
    # 修前：一个 0/0 的 dx 让其后 14 行 ADX 变 NaN ⇒ 这批行全被记成震荡
    assert adx.iloc[tail].notna().all(), "横向段仍有 ADX NaN，说明 0/0 没有被拦下"
    assert mask.iloc[tail].all()
    # 横向段没有方向性移动 ⇒ 判为震荡（这是"测过且为震荡"，不是"没测到"）
    assert (_regime.iloc[tail] == RANGE).any()


def test_raw_zero_over_zero_would_be_nan() -> None:
    """把修前的裸除法摊开，钉住「它确实会 NaN」这一事实。"""
    s = _flat_band_after_rally()
    high = s.rolling(DEFAULT_ADX_PERIOD, min_periods=1).max()
    low = s.rolling(DEFAULT_ADX_PERIOD, min_periods=1).min()
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([(high - low).abs(), (high - s.shift()).abs(),
                    (low - s.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(DEFAULT_ADX_PERIOD).mean()
    pd_di = 100.0 * (plus_dm.rolling(DEFAULT_ADX_PERIOD).mean() / atr)
    md_di = 100.0 * (minus_dm.rolling(DEFAULT_ADX_PERIOD).mean() / atr)
    di_sum = pd_di + md_di
    raw_dx = 100.0 * (pd_di - md_di).abs() / di_sum
    zero_rows = di_sum == 0.0
    zero_rows.iloc[:DEFAULT_MA_PERIOD] = False  # 暖机期不算
    assert zero_rows.any(), "构造没造出 0/0，这个回归锁失效了"
    assert raw_dx[zero_rows].isna().all()
    # 而修后这些位置是有限值（0），ADX 得以继续
    fixed_dx = raw_dx.mask(di_sum == 0.0, 0.0)
    assert fixed_dx[zero_rows].notna().all()


# ── 4. screener：没测到 ⇒ 不加族偏好 ───────────────────────


def _book(n_dates: int, n_codes: int, drift_by_code: np.ndarray):
    idx = _dates(n_dates)
    codes = [f"{i:06d}.SZ" for i in range(n_codes)]
    t = np.arange(n_dates)[:, None]
    shocks = np.random.default_rng(7).normal(0.0, 0.01, size=(n_dates, n_codes))
    close = 10.0 * np.exp(0.002 * t * drift_by_code[None, :] + np.cumsum(shocks, axis=0))
    close_df = pd.DataFrame(close, index=idx, columns=codes)
    return close_df, codes


def _momentum_factor(close_df: pd.DataFrame) -> pd.DataFrame:
    return close_df.pct_change(5)


def test_screener_unmeasured_regime_applies_no_boost() -> None:
    rng = np.random.default_rng(11)
    n_codes = 40
    drift = rng.normal(0.0, 1.0, size=n_codes)
    close_df, _ = _book(60, n_codes, drift)
    factor = _momentum_factor(close_df)
    cfg = ScreenerConfig(lookback=10, min_ic=0.0, use_family_boost=True)
    res = screen_factors({"mom20": factor}, close_df, 20, cfg,
                         all_dates=close_df.index)
    assert res.regime is None
    assert res.regime_measured is False
    assert res.regime_label == REGIME_UNKNOWN_LABEL
    assert res.regime_dist["basis"] == "measured_rows"
    assert res.regime_dist["n_measured"] == 0
    for name, score in res.factor_scores.items():
        assert score == pytest.approx(res.factor_ic[name]), name


def test_screener_measured_regime_applies_family_boost() -> None:
    rng = np.random.default_rng(13)
    n_codes = 40
    drift = rng.normal(0.2, 0.5, size=n_codes)  # 整体上行 ⇒ TREND_UP
    close_df, _ = _book(220, n_codes, drift)
    factor = _momentum_factor(close_df)
    cfg = ScreenerConfig(lookback=10, min_ic=0.0, use_family_boost=True)
    res = screen_factors({"mom20": factor}, close_df, len(close_df) - 1, cfg,
                         all_dates=close_df.index)
    assert res.regime_measured is True
    assert res.regime == TREND_UP, res.regime_dist
    boost = FACTOR_FAMILY_BOOST[TREND_UP]["momentum"]
    assert boost != 1.0
    for name, score in res.factor_scores.items():
        assert score == pytest.approx(res.factor_ic[name] * boost), name
        assert score != pytest.approx(res.factor_ic[name])


def test_screener_result_keeps_regime_dist_population() -> None:
    rng = np.random.default_rng(17)
    close_df, _ = _book(220, 40, rng.normal(0.2, 0.5, size=40))
    cfg = ScreenerConfig(lookback=10, min_ic=0.0)
    res = screen_factors({"mom20": _momentum_factor(close_df)}, close_df,
                         len(close_df) - 1, cfg, all_dates=close_df.index)
    dist = res.regime_dist
    assert dist["n_measured"] + dist["n_unmeasured"] == len(close_df)
    parts = [dist["trend_up_pct"], dist["range_pct"], dist["trend_down_pct"]]
    assert None not in parts
    assert sum(parts) == pytest.approx(1.0, abs=1e-12)


# ── 5. 结构锁 ──────────────────────────────────────────────


def _read(rel: str) -> str:
    global SOURCE_ROOT
    if SOURCE_ROOT is None:
        from pathlib import Path

        SOURCE_ROOT = Path(__file__).resolve().parents[1]
    return (SOURCE_ROOT / rel).read_text(encoding="utf-8")


def test_regime_module_no_legacy_denominator() -> None:
    src = _read("core/regime.py")
    assert "max(len(regime), 1)" not in src, "分母又变回全部行"
    assert "def regime_summary(regime: pd.Series, measured" in src
    assert "def detect_regime_series_masked" in src
    assert "di_sum == 0.0" in src, "ADX 的 0/0 约定被删了"


def test_screener_must_pass_mask() -> None:
    src = _read("core/screener.py")
    assert "detect_regime_series_masked" in src
    assert "regime_summary(regime_up_to, measured=mask_up_to)" in src
    assert "FACTOR_FAMILY_BOOST[current_regime]" not in src
    assert "regime_measured_now" in src


def test_unknown_label_present_in_regime_labels() -> None:
    from core.regime import REGIME_LABELS

    assert REGIME_LABELS[None] == REGIME_UNKNOWN_LABEL
    assert REGIME_UNKNOWN_LABEL != REGIME_LABELS[RANGE]
    assert REGIME_LABELS[TREND_DOWN] != REGIME_LABELS[RANGE]
