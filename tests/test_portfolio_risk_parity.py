"""组合优化器风险平价 / 上限投影的回归测试（缺陷：risk_parity 静默退化为等权）。

修前 `risk_parity_weights` 有三处病：

1. **目标是错的**：`obj = np.var((w·mrc)²)`，平方后各项按自身波动率加权、且量纲随
   `vol⁴` 漂移 ⇒ SLSQP 的有限差分梯度被压到判不出差别，**在初始点上就地判 success**
   （实测三资产 vol 0.10/0.165/0.412 返回等权，RC 极差/均值 0.70）；
2. **Σ=1 当作等式约束交给 SLSQP**：目标不尺度不变时它直接返回 w0，看上去「收敛」；
3. **`max_weight` 会被归一化顶掉**：`min(w,cap)` 后除以和，n=3/cap=0.2 返回 1/3 每个
   —— 调用方以为上限生效。

修法：Spinu(2013) 凸形式 `min ½w'Σw − Σb_i ln w_i` 解无约束（L-BFGS-B 带解析梯度）
再归一化；上限走 water-filling 投影；不可行上限与不收敛都 `warnings` 出声。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import core.portfolio as pf
from core.portfolio import (
    _project,
    max_diversification_weights,
    mean_variance_weights,
    risk_parity_weights,
    weights_from_returns,
)

TOL = 1e-9


def _rc(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    vol = float(np.sqrt(max(w @ cov @ w, 1e-18)))
    return w * (cov @ w) / vol


def _rc_spread(w: np.ndarray, cov: np.ndarray) -> float:
    r = _rc(w, cov)
    return float((r.max() - r.min()) / r.mean())


def _cov(vols, corr=None) -> np.ndarray:
    vols = np.asarray(vols, dtype=float)
    c = np.eye(len(vols)) if corr is None else np.asarray(corr, dtype=float)
    return np.outer(vols, vols) * c


# ---------------------------------------------------------------- 风险平价求解正确性


def test_risk_parity_uncorrelated_equals_inverse_vol():
    """不相关时风险平价的解析解就是逆波动率权重。"""
    vols = [0.10, 0.10, 0.40]
    cov = _cov(vols)
    w = risk_parity_weights(cov)
    inv = 1.0 / np.array(vols)
    np.testing.assert_allclose(w, inv / inv.sum(), atol=1e-6)


def test_risk_parity_risk_contributions_are_equal():
    """相关资产：三份风险贡献必须相等（修前极差/均值 0.70）。"""
    cov = _cov([0.10, 0.165, 0.412],
               corr=[[1.0, 0.6, 0.2], [0.6, 1.0, 0.3], [0.2, 0.3, 1.0]])
    w = risk_parity_weights(cov)
    assert _rc_spread(w, cov) < 1e-4
    np.testing.assert_allclose(_rc(w, cov), np.full(3, _rc(w, cov)[0]), atol=1e-6)


@pytest.mark.parametrize("scale", [10.0, 100.0, 1000.0, 10000.0])
def test_risk_parity_extreme_vol_ratio_still_exact(scale):
    """波动率比拉到 1:1:1/scale 也得是精确平价（修前 RC 极差/均值 1.5~3.0）。"""
    vols = [1.0, 1.0, 1.0 / scale]
    cov = _cov(vols)
    w = risk_parity_weights(cov)
    assert _rc_spread(w, cov) < 1e-4
    # 不相关时解析解 = 逆波动率 ⇒ 低波资产权重 scale/(scale+2)
    assert w[2] > scale / (scale + 2.0) - 0.01


def test_risk_parity_is_scale_invariant():
    """cov 整体乘一个常数不许改权重（修前目标带 vol⁴ 量纲，会漂）。"""
    cov = _cov([0.10, 0.20, 0.40])
    w1 = risk_parity_weights(cov)
    w2 = risk_parity_weights(cov * 1e4)
    np.testing.assert_allclose(w1, w2, atol=1e-6)


def test_risk_parity_permutation_equivariant():
    """打乱资产顺序，权重必须跟着一起打乱。"""
    cov = _cov([0.10, 0.20, 0.40])
    w = risk_parity_weights(cov)
    perm = [2, 0, 1]
    w_perm = risk_parity_weights(cov[np.ix_(perm, perm)])
    np.testing.assert_allclose(w_perm, w[perm], atol=1e-8)


def test_risk_parity_single_asset():
    np.testing.assert_allclose(risk_parity_weights(np.array([[0.04]])), [1.0])


def test_risk_parity_degenerate_zero_cov_is_equal_weight_without_warning():
    """全零协方差是「风险都为 0」的合法极限，解就是等权——这不该靠退回兜底。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = risk_parity_weights(np.zeros((4, 4)))
    np.testing.assert_allclose(w, np.full(4, 0.25), atol=1e-8)


def test_risk_parity_handles_nan_covariance():
    cov = _cov([0.10, 0.20, 0.40])
    cov[0, 1] = cov[1, 0] = np.nan
    w = risk_parity_weights(cov)
    assert np.all(np.isfinite(w))
    assert abs(w.sum() - 1.0) < TOL


def test_risk_parity_warns_and_falls_back_when_solver_fails(monkeypatch):
    """不收敛不许静默退回等权（纪律：降级必须可见）。"""
    class _Bad:
        success = False
        x = np.array([np.nan, np.nan, np.nan])
        message = "boom"

    monkeypatch.setattr(pf, "minimize", lambda *a, **k: _Bad())
    with pytest.warns(RuntimeWarning, match="未收敛"):
        w = risk_parity_weights(_cov([0.10, 0.20, 0.40]))
    np.testing.assert_allclose(w, np.full(3, 1.0 / 3), atol=1e-8)


def test_risk_parity_objective_no_longer_uses_variance_of_rc():
    """结构锁：旧目标的指纹 `np.var(` 不许再出现在函数体里。"""
    import inspect

    src = inspect.getsource(pf.risk_parity_weights)
    body = src.split('"""')[-1]          # 跳过 docstring，只看代码
    assert "np.var(" not in body
    assert "np.log(w)" in body


# ---------------------------------------------------------------- 单票上限


def test_max_weight_respected_after_normalization():
    """上限必须真的生效：n=4 / cap=0.3（修前归一化会把压顶项重新抬过 cap）。"""
    cov = _cov([0.01, 0.02, 0.03, 0.10])
    for fn in (risk_parity_weights, max_diversification_weights):
        w = fn(cov, max_weight=0.3)
        assert w.max() <= 0.3 + 1e-9
        assert abs(w.sum() - 1.0) < TOL

    rets = np.random.default_rng(0).standard_normal((600, 4)) * np.array([0.01, 0.02, 0.03, 0.10])
    w = max_diversification_weights(np.cov(rets, rowvar=False), max_weight=0.3)
    assert w.max() <= 0.3 + 1e-9 and abs(w.sum() - 1.0) < TOL


def test_mean_variance_max_weight_respected():
    rng = np.random.default_rng(3)
    rets = rng.standard_normal((1200, 3)) * np.array([0.10, 0.20, 0.40]) + np.array([1e-4, 8e-4, 2e-3])
    w = mean_variance_weights(rets, gamma=1.0, max_weight=0.5)
    assert w.max() <= 0.5 + 1e-9 and abs(w.sum() - 1.0) < TOL
    assert not np.allclose(w, np.full(3, 1.0 / 3))  # 不是站在原地


def test_infeasible_max_weight_is_relaxed_with_warning():
    """上限 × 名数 < 1 不可行：放宽到 1/n 并告警，不许静默抹掉上限后返回 1/n 却不说话。"""
    with pytest.warns(RuntimeWarning, match="不可行"):
        w = risk_parity_weights(_cov([0.10, 0.20, 0.40]), max_weight=0.2)
    assert abs(w.sum() - 1.0) < TOL
    assert w.max() <= 1.0 / 3 + 1e-9


@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_max_weight_raises(bad):
    with pytest.raises(ValueError):
        risk_parity_weights(_cov([0.10, 0.20, 0.40]), max_weight=bad)


def test_project_water_filling():
    """压顶 + 均摊的投影：Σ=1、上限不破，且不许在不可行时静默返回 Σ≠1。"""
    w = _project(np.array([0.9, 0.05, 0.05]), 0.4)
    np.testing.assert_allclose(w, [0.4, 0.3, 0.3], atol=1e-12)
    assert abs(w.sum() - 1.0) < TOL
    w2 = _project(np.array([0.5, 0.5, 0.0]), None)
    np.testing.assert_allclose(w2, [0.5, 0.5, 0.0], atol=1e-12)
    w3 = _project(np.zeros(3), None)
    np.testing.assert_allclose(w3, np.full(3, 1.0 / 3), atol=1e-12)
    w4 = _project(np.array([-1.0, 0.0, 2.0]), None)
    np.testing.assert_allclose(w4, [0.0, 0.0, 1.0], atol=1e-12)


# ---------------------------------------------------------------- DataFrame 入口


@pytest.mark.parametrize("method", ["risk_parity", "mean_variance", "max_diversification"])
def test_weights_from_returns_sums_to_one(method):
    rng = np.random.default_rng(7)
    df = pd.DataFrame(rng.standard_normal((300, 3)) * [0.01, 0.02, 0.05], columns=list("ABC"))
    out = weights_from_returns(df, method=method, max_weight=0.6)
    assert set(out) <= set("ABC")
    assert abs(sum(out.values()) - 1.0) < 1e-6
    assert max(out.values()) <= 0.6 + 1e-9


def test_weights_from_returns_empty_and_unknown_method():
    assert weights_from_returns(pd.DataFrame()) == {}
    df = pd.DataFrame(np.random.default_rng(1).standard_normal((50, 2)), columns=["a", "b"])
    with pytest.raises(ValueError):
        weights_from_returns(df, method="sharpe_max")
