"""缺陷 EW 回归：core/risk_model._standardize 曾把样本标准差又除一次 cnt。

退化链：sd 被除以 cnt（截面名数，2000~5000）⇒ 截面 z 放大 cnt 倍 ⇒
``_winsorize(±3)`` 把 99.9% 的格子压成 ±3 ⇒ 暴露矩阵退化成三值变量，
``factor_returns`` / ``neutralize`` / ``portfolio_risk_attribution`` 与
``style_state`` 插件全部建在这个残骸上。

本文件锁定四件事：
1. ``_standardize`` 的横截面 z 真实是单位方差（不是 cnt 倍）；
2. 截尾只吃掉极少数离群格，取值不被压成三值；
3. ``build_exposures`` 交付的暴露矩阵是连续量；
4. ``neutralize`` 的残差对暴露近似正交（回归真的在做事）。
"""
from __future__ import annotations

import numpy as np

from core.risk_model import (_standardize, build_exposures, factor_returns,
                             neutralize, portfolio_risk_attribution)


def _panel(T: int = 40, K: int = 800, seed: int = 7):
    rng = np.random.default_rng(seed)
    close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=(T, K)), axis=0)
    amount = np.abs(rng.normal(1e8, 2e7, size=(T, K)))
    turn20 = np.abs(rng.normal(0.02, 0.005, size=(T, K)))
    mom20 = close / np.vstack([np.full((20, K), np.nan), close[:-20]]) - 1.0
    vol20 = np.full((T, K), np.nan)
    rets = np.diff(np.log(np.vstack([np.ones((1, K)), close])), axis=0)
    for t in range(20, T):
        vol20[t] = rets[t - 19:t + 1].std(axis=0)
    return close, amount, turn20, mom20, vol20


def test_standardize_is_unit_variance_not_cnt_scaled():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 2000))
    z = _standardize(x)
    assert np.all(np.isfinite(z))
    # 真实样本标准差约 1（ddof=1）：修复前这里是 2000（= cnt）
    assert np.allclose(np.nanstd(z, axis=1, ddof=1), 1.0, atol=1e-9)


def test_winsorize_keeps_most_cells_inside_bounds():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 5000))
    z = np.clip(_standardize(x), -3.0, 3.0)
    share_clipped = float((np.abs(z) >= 3.0 - 1e-12).mean())
    # 修复前实测 99.85%；正态数据理应只截掉万分之几
    assert share_clipped < 0.01, share_clipped


def test_standardize_preserves_cross_section_ordering():
    """z 是仿射变换：秩必须与原始值完全一致（截尾前）。"""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 300))
    z = _standardize(x)
    assert np.array_equal(np.argsort(x[0]), np.argsort(z[0]))


def test_standardize_nan_rows_and_singletons():
    mat = np.array([[1.0, 2.0, np.nan, 3.0],
                    [np.nan, np.nan, np.nan, np.nan],
                    [5.0, np.nan, np.nan, np.nan]])
    z = _standardize(mat)
    assert np.all(np.isnan(z[1]))          # 全 NaN 行保留 NaN
    assert np.all(np.isnan(z[2]))          # 单点截面无法标准化
    assert np.isfinite(z[0, [0, 1, 3]]).all()


def test_build_exposures_is_continuous():
    close, amount, turn20, mom20, vol20 = _panel()
    X, names = build_exposures(close, amount, turn20, mom20=mom20, vol20=vol20,
                               industry_map=None, codes=[f"s{i}" for i in range(close.shape[1])])
    assert X.shape[2] == len(names) == 4
    finite = np.isfinite(X)
    assert finite.any()
    share_bound = float((np.abs(X[finite]) >= 3.0 - 1e-12).mean())
    assert share_bound < 0.05, share_bound
    # 单日截面取值数应接近名数（修复前只有 4~10 个取值）
    row = X[25, :, 0]
    n_distinct = np.unique(np.round(row[np.isfinite(row)], 9)).size
    assert n_distinct > 0.5 * close.shape[1], n_distinct


def test_neutralize_residual_is_orthogonal_to_exposures():
    close, amount, turn20, mom20, vol20 = _panel()
    X, names = build_exposures(close, amount, turn20, mom20=mom20, vol20=vol20,
                               industry_map=None, codes=[f"s{i}" for i in range(close.shape[1])])
    score = mom20.copy()
    resid = neutralize(score, X)
    t = 30
    valid = np.isfinite(resid[t]) & np.isfinite(score[t])
    Xv = np.column_stack([np.ones(valid.sum()), X[t][valid]])
    rv = resid[t][valid]
    coef, *_ = np.linalg.lstsq(Xv, rv, rcond=None)
    # 残差对暴露（含截距）的回归系数应为 0
    assert np.allclose(coef, 0.0, atol=1e-8), coef


def test_factor_returns_and_attribution_shape():
    close, amount, turn20, mom20, vol20 = _panel()
    X, names = build_exposures(close, amount, turn20, mom20=mom20, vol20=vol20,
                               industry_map=None, codes=[f"s{i}" for i in range(close.shape[1])])
    rets = np.diff(np.log(np.vstack([np.ones((1, close.shape[1])), close])), axis=0)
    rets = np.vstack([np.full((1, close.shape[1]), np.nan), rets])
    beta, spec = factor_returns(rets, X)
    assert beta.shape == (close.shape[0], len(names))
    assert np.isfinite(beta[30:]).any()
    w = np.zeros(close.shape[1])
    w[:20] = 1.0 / 20.0
    from core.risk_model import covariance_from_exposures
    _, fcov, svar = covariance_from_exposures(X, rets)
    att = portfolio_risk_attribution(w, X, fcov, svar, names)
    assert abs(sum(att.values()) - 1.0) < 1e-9


# ---------- 风险归因的收益坐标必须与净值同边界（缺陷 EJ 同型漏项） ----------

class _Cfg:
    def __init__(self, bench_basis_cash: str = "close") -> None:
        self.bench_basis_cash = bench_basis_cash


def test_risk_return_matrix_follows_cash_path_close_basis():
    from core.engine.result import _risk_return_matrix
    o2o, c2c = np.zeros((2, 2)), np.ones((2, 2))
    prep = {"use_cash": True, "o2o": o2o, "c2c": c2c}
    assert _risk_return_matrix(_Cfg("close"), prep) is c2c
    assert _risk_return_matrix(_Cfg("open"), prep) is o2o


def test_risk_return_matrix_weight_continuous_path_uses_o2o():
    from core.engine.result import _risk_return_matrix
    o2o, c2c = np.zeros((2, 2)), np.ones((2, 2))
    prep = {"use_cash": False, "o2o": o2o, "c2c": c2c}
    assert _risk_return_matrix(_Cfg("close"), prep) is o2o
