"""IC 显著性口径（缺陷 NH，docs §70.244）：日频 IC 的 z 必须尊重前向标签重叠。

守的是三条：
1. 重叠感知的 `z` 与 iid 的 `z_iid` 分开落盘，判读用 `z`；
2. `lags = horizon_days - 1`（h=1 时退化为 lag1，h=5 时 4）；
3. 两个读侧出口（`_pool_ic` / `_blended_oos_ic`）都委托同一实现，脚本里不再有
   `mean/std·√n` 的第二份写法。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.dataset import ic_significance

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_ml_composite.py"


def _white_noise(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(size=n))


def _overlapping(n: int = 400, horizon: int = 5, seed: int = 0) -> pd.Series:
    """把白噪声做 h 日移动平均 ⇒ 与「h 日重叠标签下的 IC 序列」同型的自相关结构。"""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n + horizon)
    sm = np.convolve(base, np.ones(horizon) / horizon, mode="valid")
    return pd.Series(sm[:n])


def _manual_hac(x: np.ndarray, lags: int) -> float:
    dev = x - x.mean()
    n = x.size
    var = float(dev @ dev) / (n - 1)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        var += 2.0 * w * float(dev[lag:] @ dev[:-lag]) / (n - 1)
    return var


# ---------------------------------------------------------------- 基本口径


def test_white_noise_gives_vif_near_one() -> None:
    out = ic_significance(_white_noise(), horizon_days=1)
    assert 0.6 < out["variance_inflation"] < 1.6
    # 独立序列上两个 z 应当接近（差 20% 以内）
    assert abs(out["z"] / out["z_iid"] - 1.0) < 0.2


def test_overlapping_series_inflates_iid_z() -> None:
    out = ic_significance(_overlapping(), horizon_days=5)
    assert out["variance_inflation"] > 2.0, out
    assert abs(out["z"]) < abs(out["z_iid"]) * 0.8


def test_lags_follow_horizon() -> None:
    assert ic_significance(_white_noise(), horizon_days=1)["z_lags"] == 1
    assert ic_significance(_white_noise(), horizon_days=5)["z_lags"] == 4
    assert ic_significance(_white_noise(), horizon_days=10)["z_lags"] == 9
    assert ic_significance(_white_noise(), horizon_days=5)["z_method"] == "hac_bartlett(lags=4)"


def test_vif_grows_with_horizon_on_same_series() -> None:
    ic = _overlapping(n=600, horizon=10, seed=3)
    vifs = [ic_significance(ic, horizon_days=h)["variance_inflation"] for h in (1, 5, 10)]
    assert vifs[0] < vifs[1] < vifs[2], vifs


def test_hac_matches_manual_bartlett() -> None:
    ic = _overlapping(n=200, horizon=5, seed=7)
    x = ic.to_numpy()
    out = ic_significance(ic, horizon_days=5)
    mean = x.mean()
    se = np.sqrt(_manual_hac(x, 4) / x.size)
    assert out["z"] == pytest.approx(mean / se, rel=1e-12)
    assert out["z_iid"] == pytest.approx(mean / (x.std(ddof=1) / np.sqrt(x.size)), rel=1e-12)


def test_autocorr_lag1_reports_overlap() -> None:
    assert ic_significance(_overlapping(horizon=5), horizon_days=5)["autocorr_lag1"] > 0.5
    assert abs(ic_significance(_white_noise(), horizon_days=1)["autocorr_lag1"]) < 0.2


def test_n_eff_overlap_is_days_over_horizon() -> None:
    out = ic_significance(_white_noise(n=300), horizon_days=5)
    assert out["n_days"] == 300
    assert out["n_eff_overlap"] == pytest.approx(60.0)


# ---------------------------------------------------------------- 三态退化


def test_single_observation_claims_nothing() -> None:
    out = ic_significance(pd.Series([0.01]), horizon_days=5)
    assert out["z"] is None and out["z_iid"] is None and out["ic_mean"] is None
    assert out["n_days"] == 1


def test_zero_variance_keeps_mean_but_no_z() -> None:
    out = ic_significance(pd.Series([0.02] * 50), horizon_days=5)
    assert out["ic_mean"] == pytest.approx(0.02)
    assert out["z"] is None and out["z_iid"] is None and out["variance_inflation"] is None


def test_nan_are_dropped_not_counted() -> None:
    ic = pd.Series([0.01] * 100 + [np.nan] * 50)
    out = ic_significance(ic, horizon_days=5)
    assert out["n_days"] == 100


# ---------------------------------------------------------------- 读侧接线


def _toy_arrays(n_days: int = 40, n_per: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n_days)
    dts = pd.Series(np.repeat(days.to_numpy(), n_per))
    values = rng.normal(size=n_days * n_per)
    label = 0.1 * values + rng.normal(size=n_days * n_per)
    return values, label, dts


def test_pool_ic_uses_hac_and_keeps_ic_ir() -> None:
    from scripts.train_ml_composite import _pool_ic

    values, label, dts = _toy_arrays()
    mask = np.ones(len(values), dtype=bool)
    out = _pool_ic(values, label, dts, mask, horizon_days=5)
    assert out["z_lags"] == 4
    assert out["z_method"] == "hac_bartlett(lags=4)"
    # ic_ir 口径未变：mean/std(ddof=1)，逐位相同
    assert out["ic_ir"] == pytest.approx(out["ic_mean"] / out["ic_std"], rel=1e-12)


def test_blended_oos_ic_reports_both_rulers() -> None:
    from scripts.train_ml_composite import _blended_oos_ic

    values, label, dts = _toy_arrays()
    out = _blended_oos_ic(values, label, dts, dts.iloc[0], horizon_days=5)
    assert {"z", "z_iid", "z_lags", "z_method", "n_eff_overlap"} <= set(out)
    assert out["z_lags"] == 4
    assert out["z_iid"] is not None


def test_oos_pool_summary_threads_horizon() -> None:
    from scripts.train_ml_composite import _pool_ic, build_oos_pool, oos_pool_summary

    values, label, dts = _toy_arrays()

    class _Fold:
        oos_dates = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in dts})[12:])
        train_dates = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in dts})[:10])

    folds = [_Fold()]
    panel = pd.DataFrame({"x": np.zeros(len(values))},
                         index=pd.MultiIndex.from_arrays(
                             [pd.to_datetime(dts), [f"S{i}" for i in range(len(values))]],
                             names=["datetime", "instrument"]))
    pool, mask = build_oos_pool(values, panel, folds)
    assert pool is not None
    summary = oos_pool_summary(pool, mask, values, label, dts, horizon_days=5)
    assert summary is not None
    assert summary["pooled_ic"]["z_lags"] == 4
    assert _pool_ic(values, label, dts, mask, horizon_days=5)["z_lags"] == 4


# ---------------------------------------------------------------- 单一实现


def test_script_has_no_second_naive_z_implementation() -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count("ic_significance(") == 2, "两个读侧出口都必须委托同一实现"
    assert "np.sqrt(n" not in src, "mean/std·√n 的旧写法不许留在脚本里"
    assert "ic.std()" not in src


def test_report_keys_are_present_in_both_branches() -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count("horizon_days=args.label_days") >= 5
    assert len(re.findall(r'"oos_ic_blended": _blended_oos_ic\(', src)) == 2
    assert len(re.findall(r'"oos_pool": oos_pool_summary\(', src)) == 2


def test_straddle_warning_only_when_verdict_flips(capsys) -> None:
    from scripts.train_ml_composite import _warn_z_straddle

    _warn_z_straddle({"z": 1.0, "z_iid": 3.0, "variance_inflation": 9.0}, 5)
    assert "口径分歧" in capsys.readouterr().out
    # 两个 z 都过线（或都不过线）⇒ 结论不翻面 ⇒ 不打扰
    _warn_z_straddle({"z": 3.0, "z_iid": 3.4, "variance_inflation": 1.2}, 1)
    assert "口径分歧" not in capsys.readouterr().out
    _warn_z_straddle({"z": None, "z_iid": 3.0}, 5)
    assert "口径分歧" not in capsys.readouterr().out
