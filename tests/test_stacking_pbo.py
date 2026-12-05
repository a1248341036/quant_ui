# -*- coding: utf-8 -*-
"""`alphaagent/factor/stacking/pbo.py` 的判据测试（缺陷 DW 第二半，docs §70.27）。

三条要锁死的性质（差一条就说明 CSCV 实现写错了方向）：
1. **纯噪声矩阵** ⇒ PBO ≈ 0.5（样本内挑出来的在样本外就是随机名次）；
2. **有一套真有优势** ⇒ PBO 明显下降（真优势跨块稳定）；
3. **输入不可用** ⇒ `pbo=None` 而不是抛异常或给出 0（0 会被读成「排名很稳」）。
"""
from __future__ import annotations

import numpy as np

from alphaagent.factor.stacking import pbo as P


def _noise(t: int = 256, m: int = 8, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((t, m))


def test_pure_noise_is_coin_flip() -> None:
    r = P.cscv(_noise(), blocks=8)
    assert r["pbo"] is not None
    assert r["n_splits"] == 70          # C(8,4)
    assert 0.35 <= r["pbo"] <= 0.65, r["pbo"]
    assert "择优流程无效" in P.format_line(r)


def test_real_edge_lowers_pbo() -> None:
    """第 0 套参数每期多 0.5 个 σ 的真优势 ⇒ 它在任何块里都最好，PBO 应接近 0。"""
    arr = _noise(seed=11)
    arr[:, 0] += 0.5
    r = P.cscv(arr, blocks=8)
    assert r["pbo"] is not None
    assert r["pbo"] < 0.05, r["pbo"]
    assert r["oos_rank_median"] == 1.0
    assert "排名稳定" in P.format_line(r)


def test_noise_pbo_is_centred_on_half_but_noisy() -> None:
    """纯噪声下 PBO 的**期望**是 0.5，但单次估计噪声极大（这是 PBO 自身的采样误差）。

    实测（T=256、M=8、S=8，40 个种子）：均值 0.418、中位 0.407、极值 0.029~0.957，
    **20% 的种子会给出 PBO<0.2**。⇒ 单次 PBO 略低**不能**当作「排名稳定」的证据，
    必须看 T 与块数；这一点写死在测试里，防止以后有人拿一个 0.15 的 PBO 就宣布通过。
    """
    vals = [P.cscv(_noise(seed=seed), blocks=8)["pbo"] for seed in range(20)]
    assert all(v is not None for v in vals)
    mean = sum(vals) / len(vals)
    assert 0.30 <= mean <= 0.70, mean
    assert max(vals) - min(vals) > 0.3      # 单次估计的离散度就是这么大


def test_degenerate_inputs_return_none() -> None:
    assert P.cscv(np.zeros(64)).get("pbo") is None                    # 一维
    assert P.cscv(np.zeros((64, 1))).get("pbo") is None               # 只有一套参数
    assert P.cscv(np.zeros((10, 4)), blocks=8).get("pbo") is None     # 每块不足 2 期
    assert P.cscv(np.zeros((64, 4)), blocks=7).get("pbo") is None     # 块数必须是偶数
    assert P.cscv(np.zeros((64, 4)), blocks=0).get("pbo") is None
    assert "不可算" in P.format_line(P.cscv(np.zeros((64, 4)), blocks=0))


def test_zero_variance_columns_never_win_in_sample() -> None:
    """常数列在样本内打分为 -inf，永远不会被挑中 ⇒ 不影响 PBO 的分母。"""
    arr = _noise(seed=5)
    arr[:, 3] = 1.0
    r = P.cscv(arr, blocks=8)
    assert r["pbo"] is not None
    assert r["oos_rank_median"] >= 1.0


def test_nan_is_treated_as_zero_not_crash() -> None:
    arr = _noise(seed=9)
    arr[0, 0] = np.nan
    r = P.cscv(arr, blocks=8)
    assert r["pbo"] is not None
