"""§1.15 `_open_to_open_returns` 与 pandas 路径的逐位等价性。

原实现（prepare.py）：
    open_ff = open_.where(open_ > 0).ffill()
    o2o = np.nan_to_num(open_ff.pct_change().values, nan=0, posinf=0, neginf=0)

新实现走纯 numpy（ffill 用 maximum.accumulate 求最近有效行号）。这里的判据是
**逐位相同**（`np.array_equal`，不是 allclose）：同一个除法、同一处 nan_to_num，
没有任何求和顺序变化，所以不容许「差不多」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.prepare import _ffill_last_valid, _open_to_open_returns


def _pandas_reference(open_mat: np.ndarray) -> np.ndarray:
    """逐位复刻修前实现（行索引/列都用整数，避免日期对齐干扰）。"""
    frame = pd.DataFrame(open_mat.copy())
    open_ff = frame.where(frame > 0).ffill()
    out = np.nan_to_num(open_ff.pct_change().values, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(out, dtype=float)


def _valid(open_mat: np.ndarray) -> np.ndarray:
    return ~np.isnan(open_mat) & (open_mat > 0)


def _check(open_mat: np.ndarray, tag: str) -> None:
    got = _open_to_open_returns(open_mat, _valid(open_mat))
    want = _pandas_reference(open_mat)
    assert got.shape == want.shape, tag
    assert np.array_equal(got, want), (
        f"{tag}: 与 pandas 路径不一致，max|diff|={np.nanmax(np.abs(got - want)):.3e}"
    )


def test_plain_series_bit_identical() -> None:
    rng = np.random.default_rng(20261213)
    mat = 10.0 + rng.normal(0, 0.5, size=(40, 7)).cumsum(axis=0)
    _check(mat, "无停牌的连续价格")


def test_nan_and_zero_suspensions_bit_identical() -> None:
    """停牌既可能记 NaN 也可能记 0（加载器两种都出现过），两者都必须等价。"""
    rng = np.random.default_rng(7)
    mat = 10.0 + rng.normal(0, 0.4, size=(60, 9)).cumsum(axis=0)
    mask = rng.random(mat.shape) < 0.18
    mat[mask] = np.nan
    mat[rng.random(mat.shape) < 0.10] = 0.0
    _check(mat, "NaN 与 0 混合的停牌")


def test_column_without_any_valid_value_bit_identical() -> None:
    """整列从无有效价（新上市/已退市）：必须整列为 0，不能出现 inf 或 NaN。"""
    mat = np.full((30, 4), np.nan)
    mat[:, 0] = 10.0
    mat[:, 2] = 0.0
    got = _open_to_open_returns(mat, _valid(mat))
    _check(mat, "两列全程无有效价")
    assert np.all(got[:, 1] == 0.0) and np.all(got[:, 2] == 0.0)
    assert np.isfinite(got).all()


def test_leading_invalid_block_then_trading_bit_identical() -> None:
    """上市前若干行无效，随后才有价：首笔有效价那一行不能算出收益。"""
    mat = np.full((25, 3), np.nan)
    mat[5:, 0] = np.linspace(10.0, 12.0, 20)
    mat[2:, 1] = 0.0
    mat[2:, 1] = np.linspace(20.0, 25.0, 23)
    _check(mat, "前段无价后段有价")


def test_suspension_then_resume_carries_price() -> None:
    """停牌 5 天后复牌：收益一次性按「复牌价 / 停牌前最后有效价」结转。"""
    mat = np.array([[10.0], [11.0], [np.nan], [np.nan], [np.nan], [np.nan],
                    [np.nan], [12.1]])
    got = _open_to_open_returns(mat, _valid(mat))
    _check(mat, "停牌后复牌")
    assert got[2:7, 0].tolist() == [0.0] * 5
    assert got[7, 0] == pytest.approx(12.1 / 11.0 - 1.0, rel=0, abs=1e-15)


def test_tiny_and_zero_denominator_is_finite() -> None:
    """极小/零分母不许出 inf 或 NaN（nan_to_num 兜底），且与 pandas 路径一致。"""
    mat = np.array([[1e-12], [0.0], [1.0], [2.0], [np.nan]])
    got = _open_to_open_returns(mat, _valid(mat))
    _check(mat, "极小分母")
    assert np.isfinite(got).all()


def test_single_row_input_returns_zeros() -> None:
    mat = np.array([[10.0, np.nan, 0.0]])
    got = _open_to_open_returns(mat, _valid(mat))
    assert got.shape == (1, 3) and np.all(got == 0.0)


def test_random_matrices_fuzz_bit_identical() -> None:
    """随机 30 例（形状/停牌密度/量级都变），逐位比。"""
    rng = np.random.default_rng(2026)
    for case in range(30):
        T = int(rng.integers(2, 45))
        K = int(rng.integers(1, 12))
        scale = float(10.0 ** rng.integers(-3, 4))
        mat = scale * (1.0 + rng.normal(0, 0.05, size=(T, K)).cumsum(axis=0))
        mat[rng.random((T, K)) < rng.random() * 0.5] = np.nan
        mat[rng.random((T, K)) < 0.05] = 0.0
        _check(mat, f"fuzz case {case}")


def test_ffill_helper_matches_pandas_ffill() -> None:
    rng = np.random.default_rng(11)
    mat = 5.0 + rng.normal(0, 0.3, size=(20, 5)).cumsum(axis=0)
    mat[rng.random(mat.shape) < 0.3] = np.nan
    valid = ~np.isnan(mat)
    got = _ffill_last_valid(np.where(valid, mat, np.nan), valid)
    want = pd.DataFrame(np.where(valid, mat, np.nan)).ffill().values
    # 前段无有效值处两边都是 NaN，NaN != NaN，必须 equal_nan
    assert np.array_equal(got, want, equal_nan=True)


def test_prepare_uses_the_vectorized_helper() -> None:
    """结构锁：prepare 不许再走 pandas 的 `open_.where(...).ffill().pct_change()` 那条
    0.413s 的路径；也顺手保证 ffill 语义仍由同一个 helper 提供。"""
    import inspect
    import io
    import tokenize

    from core.engine import prepare

    src = inspect.getsource(prepare._prepare_backtest)
    assert "o2o = _open_to_open_returns(open_mat, valid_open)" in src
    # 注释里点名了旧实现，所以按 **代码 token** 判，不按原文子串判
    code = "".join(
        tok.string for tok in tokenize.generate_tokens(io.StringIO(src).readline)
        if tok.type not in (tokenize.COMMENT, tokenize.STRING)
    )
    assert "pct_change" not in code
    assert "open_ff" not in code
    helper_src = inspect.getsource(prepare._open_to_open_returns)
    assert "_ffill_last_valid" in helper_src
