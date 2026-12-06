"""ridge 腿缺失填充口径（`ridge_fill`）的回归。

背景（2026-12-06）：特征按日截面 zscore 后，旧口径要求「全部特征有限」才进 ridge
⇒ 56 个特征时联合覆盖率只剩 4% 量级（实测 ridge 折内 n_train=76,975 vs
lgbm=1,827,112），`--model both` 名义是双模型集成，实际 96% 的票只有 LGBM 打分。
新口径：缺失填 0（= 当日截面中位），只按行覆盖率剔除。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.model import (
    RIDGE_MIN_FEATURE_COVERAGE,
    WalkForwardFold,
    fit_predict_walkforward,
    ridge_fill,
)


def test_fill_keeps_rows_above_coverage_threshold():
    X = np.array(
        [
            [1.0, np.nan, np.nan, np.nan],   # 覆盖 25% → 剔除
            [1.0, 2.0, np.nan, np.nan],      # 覆盖 50% → 剔除
            [1.0, 2.0, 3.0, np.nan],         # 覆盖 75% → 剔除
            [1.0, 2.0, 3.0, 4.0],            # 覆盖 100% → 保留
        ],
        dtype=np.float32,
    )
    mask, filled = ridge_fill(X)
    assert mask.tolist() == [False, False, False, True]
    # 保留行的填充值必须是 0（截面中位），且原值不动
    assert np.isfinite(filled).all()
    assert filled[0, 0] == pytest.approx(1.0)
    assert filled[0, 1] == 0.0


def test_fill_threshold_matches_constant():
    """门限就是模块常量：覆盖恰好等于门限的行保留，略低的行剔除。"""
    n_feat = 10
    need = int(np.ceil(RIDGE_MIN_FEATURE_COVERAGE * n_feat))
    X = np.full((2, n_feat), np.nan, dtype=np.float32)
    X[0, :need] = 1.0
    if need > 0:
        X[1, : need - 1] = 1.0
    mask, _ = ridge_fill(X)
    assert bool(mask[0]) is True
    assert bool(mask[1]) is False


def test_fill_noop_when_complete_and_empty():
    X = np.arange(8, dtype=np.float32).reshape(2, 4)
    mask, filled = ridge_fill(X)
    assert mask.all()
    assert filled is X  # 无缺失时不复制内存

    empty = np.empty((3, 0), dtype=np.float32)
    mask_e, filled_e = ridge_fill(empty)
    assert mask_e.all()
    assert filled_e.shape == (3, 0)


def test_walk_forward_ridge_covers_sparse_rows():
    """端到端：稀疏特征下 ridge 的折内 n_train/n_oos 必须显著大于「全集有限」口径。"""
    rng = np.random.default_rng(7)
    n_days, n_names, n_feat = 60, 40, 12
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    date_idx = np.repeat(dates, n_names)
    X = rng.normal(size=(n_days * n_names, n_feat)).astype(np.float32)
    # 每个特征独立丢 8% ⇒ 全集有限的期望覆盖 ≈ 0.92^12 ≈ 37%，覆盖率门限下 ≈ 85%
    X[rng.random(X.shape) < 0.08] = np.nan
    label = rng.normal(size=X.shape[0]).astype(np.float32)
    label[rng.random(label.shape[0]) < 0.05] = np.nan

    fold = WalkForwardFold(train_dates=dates[:40], oos_dates=dates[40:])
    old_rows = int(
        (np.isfinite(X).all(axis=1) & np.isfinite(label) & np.isin(date_idx, dates[:40])).sum()
    )
    pred, report, _weights, _contrib = fit_predict_walkforward(
        X,
        label,
        pd.Series(date_idx),
        [fold],
        kind="ridge",
        collect_diagnostics=False,
    )
    new_rows = int(report[0]["n_train"])
    assert old_rows > 0
    assert new_rows > old_rows * 1.5, f"填充后训练行应显著增加（{old_rows} → {new_rows}）"
    assert np.isfinite(pred).sum() > 0
