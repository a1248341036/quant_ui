from __future__ import annotations

"""组合优化器：风险平价 / 均值方差权重求解。

输入历史收益矩阵，输出目标权重向量。约束：全仓、单票权重上限。
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .risk_model import _shrink_cov

# 优化器不收敛时不许静默退回等权：退回要用 warnings 出声（纪律：降级必须可见）。
_FALLBACK_WARN = "组合优化未收敛，已退回 %s；读数不可当优化结果使用"
_UNCONVERGED_WARN = "组合优化未完全收敛，返回迭代到的最优解（未退回等权，读数请自查）"


def _usable(x: np.ndarray, n: int) -> bool:
    """优化器输出可用性：全有限、全正（ln 的定义域）、长度对。"""
    x = np.asarray(x, dtype=float)
    return x.shape == (n,) and bool(np.all(np.isfinite(x)) and np.all(x > 0.0))


def _feasible_max_weight(max_weight: float | None, n: int) -> float | None:
    """单票上限可行性校验：上限 × 名数 < 1 时约束不可行。

    放宽到 1/n 并告警——`_project` 里 `min(w, cap)` 再归一化会把上限**整个抹掉**
    （n=3、cap=0.2 时返回 1/3 每个），调用方会以为约束生效。
    """
    if max_weight is None:
        return None
    cap = float(max_weight)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"max_weight 必须为有限正数，收到 {max_weight!r}")
    if cap * n < 1.0 - 1e-12:
        warnings.warn(
            f"max_weight={cap:.4f} × n={n} = {cap * n:.4f} < 1，单票上限不可行，"
            f"已放宽到 1/n={1.0 / n:.4f}",
            RuntimeWarning,
            stacklevel=3,
        )
        return 1.0 / n
    return cap



def shrink_covariance(rets: np.ndarray) -> np.ndarray:
    """收益矩阵 -> 收缩协方差（LedoitWolf 优先，退化时常数收缩近似）。"""
    mat = np.asarray(rets, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        return np.atleast_2d(np.cov(mat, rowvar=False))
    if mat.shape[1] == 2:
        # LedoitWolf 对单变量/奇异样本不稳定，直接退化常数收缩
        S = np.cov(mat, rowvar=False)
        S = np.nan_to_num(S, nan=0.0)
        alpha = max(0.1, min(1.0, 50.0 / (mat.shape[0] + 50)))
        return alpha * np.diag(np.diag(S)) + (1.0 - alpha) * S
    return _shrink_cov(mat)


def portfolio_vol(close_wide: pd.DataFrame | None,
                  window: int = 60,
                  codes: list | None = None,
                  min_obs: int | None = None,
                  periods_per_year: int = 252) -> float:
    """持仓等权组合日收益的滚动已实现波动（年化）——vol targeting 的 σ_p 预测。

    close_wide 为收盘价宽表（index=交易日、columns=code、停牌/缺失为 NaN）；
    codes 为当前持仓票（None=全部列）。取最近 window+1 行，逐日对"当日有
    有效收益的票"等权平均得到组合日收益序列，样本 std（ddof=1）后按
    √periods_per_year 年化。

    选择滚动已实现波动而非 shrink_covariance：权重出口每个调仓日只需要一个
    标量 σ_p，等权组合日收益的滚动 std 为 O(window×N) 且无优化器不稳定问题；
    协方差法仍留给完整优化器（weights_from_returns）。

    安全退化（窗口不足/数据无效 → 返回 NaN，调用方将 vol scale 退化为 1）：
    - close_wide 为 None/空、codes 全部不在列中、window <= 0；
    - 有效收益观测数 < min_obs（默认 max(2, window//2)，即窗口不足）；
    - 全部收益非有限（NaN/inf，如 0 价格污染）。
    σ_p 恰为 0（收益恒为 0，如长期停牌价格不变）时返回 0.0，由调用方按
    "零波动=数据不可信"退化为 scale=1，而非放大仓位。
    """
    if close_wide is None or window <= 0:
        return float("nan")
    frame = close_wide
    if codes is not None:
        cols = [c for c in codes if c in frame.columns]
        if not cols:
            return float("nan")
        frame = frame[cols]
    if frame.empty or frame.shape[1] == 0:
        return float("nan")
    frame = frame.tail(int(window) + 1)
    # fill_method=None：停牌/缺失保持 NaN（不前向填充），停牌日被逐日等权
    # 均值剔除；复牌日收益跨停牌期结转（lump），与 pct_change 语义一致。
    rets = frame.pct_change(fill_method=None)
    port = rets.mean(axis=1)
    vals = port.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if min_obs is None:
        min_obs = max(2, int(window) // 2)
    if len(vals) < max(2, int(min_obs)):
        return float("nan")
    sigma_daily = float(np.std(vals, ddof=1))
    if not np.isfinite(sigma_daily):
        return float("nan")
    return float(sigma_daily * np.sqrt(periods_per_year))


def _project(w: np.ndarray, max_weight: float | None) -> np.ndarray:
    """把权重投影到可行域：非负、单票上限、Σ=1（water-filling，上限不会被归一化顶破）。"""
    w = np.maximum(np.asarray(w, dtype=float), 0.0)
    n = len(w)
    cap = None if max_weight is None else float(max_weight)
    s = w.sum()
    # 先归一化再压顶：反过来的话「未归一化的解全大于 cap」会被整片削平（= 静默变等权）
    w = np.ones(n) / n if s <= 0 else w / s
    if cap is None:
        return w
    # 压顶后 Σ<1：缺口均摊给未压顶项，均摊可能把别人顶破上限 ⇒ 迭代到不再有溢出。
    for _ in range(4 * n + 8):
        w = np.minimum(w, cap)
        gap = 1.0 - float(w.sum())
        free = w < cap - 1e-15
        if gap <= 1e-15 or not free.any():   # 全压顶 = 上限不可行，_feasible_max_weight 先拦
            break
        w[free] += gap / float(free.sum())
    return np.minimum(w, cap)


def risk_parity_weights(cov: np.ndarray,
                        max_weight: float | None = None) -> np.ndarray:
    """风险平价：各资产风险贡献相等。

    用 Spinu(2013) 的凸形式：min ½·w'Σw − Σ b_i·ln(w_i)（b_i = 1/n），解归一化后
    即为风险贡献相等的权重。凸、尺度无关、对角为 0（退化协方差）时也有良定义解。

    **旧实现是错的**：目标是 `np.var((w·mrc)²)`，平方后各资产按自身波动率被加权，
    极差/均值实测 0.70（真平价应为 0，等权为 1.11 量级），且尺度不可比；名数越大、
    波动率越分散，解越偏离平价。
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    # 对称化 + 对角非负：上游传进来的协方差若含负方差，SLSQP 会解出荒诞解
    cov = 0.5 * (cov + cov.T)
    np.fill_diagonal(cov, np.maximum(np.diag(cov), 0.0))
    # 归一到「平均方差=1」：把 Σ 乘常数不改变归一化后的解，但能让 quadratic 项
    # 与 log 项同量级（原始量纲下 L-BFGS-B 会在 gtol 上判不收敛）。
    _scale = float(np.mean(np.diag(cov)))
    if _scale > 0:
        cov = cov / _scale
    cap = _feasible_max_weight(max_weight, n)

    b = np.ones(n) / n

    def obj(w: np.ndarray) -> float:
        return 0.5 * float(w @ cov @ w) - float(b @ np.log(w))

    def jac(w: np.ndarray) -> np.ndarray:
        return cov @ w - b / w

    # 不带上限先解无约束凸问题（唯一极小），再归一化 + water-filling 投影；
    # 不能把 Σ=1 当等式约束交给 SLSQP：它会在初始点上就地"收敛"，实测返回 w0（等权）。
    w0 = np.ones(n)
    res = minimize(obj, w0, jac=jac, method="L-BFGS-B",
                   bounds=[(1e-12, None)] * n,
                   options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-10})
    if not _usable(res.x, n):
        # 换一个解法重试一次：极端波动率比下 L-BFGS-B 会 ABNORMAL_TERMINATION_IN_LNSRCH
        res = minimize(obj, w0, jac=jac, method="TNC",
                       bounds=[(1e-12, None)] * n,
                       options={"maxfun": 20000, "ftol": 1e-16, "gtol": 1e-12})
    if not _usable(res.x, n):
        warnings.warn(_FALLBACK_WARN % "等权", RuntimeWarning, stacklevel=2)
        return _project(np.ones(n) / n, cap)
    if not res.success:
        # 解可用但没完全收敛：出声，仍返回这个解（等权比它更差）
        warnings.warn(_UNCONVERGED_WARN, RuntimeWarning, stacklevel=2)
    return _project(res.x, cap)


def mean_variance_weights(returns: np.ndarray,
                          gamma: float = 1.0,
                          max_weight: float | None = None) -> np.ndarray:
    """均值方差：最大化 w'μ - γ·w'Σw（γ 为风险厌恶系数）。"""
    n = returns.shape[1]
    mu = np.nanmean(returns, axis=0)
    mu = np.nan_to_num(mu, nan=0.0)
    cov = np.cov(returns, rowvar=False)
    cov = np.nan_to_num(cov, nan=0.0)
    if n == 1:
        return np.ones(1)
    cap = _feasible_max_weight(max_weight, n)

    def neg_obj(w: np.ndarray) -> float:
        w = w / w.sum()
        return float(-(w @ mu - gamma * w @ cov @ w))

    w0 = _project(np.ones(n) / n, cap)
    bounds = [(0.0, cap if cap is not None else 1.0)] * n
    res = minimize(neg_obj, w0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 200, "ftol": 1e-8})
    if not res.success:
        warnings.warn(_FALLBACK_WARN % "等权", RuntimeWarning, stacklevel=2)
        return _project(w0, cap)
    return _project(res.x, cap)


def max_diversification_weights(cov: np.ndarray,
                                max_weight: float | None = None) -> np.ndarray:
    """最大化分散化比率：DR = Σ(w_i·σ_i) / sqrt(w'Σw)。

    DR² 对权重尺度不变 ⇒ 令 `w'σ = 1` 并把 `w'Σw` 最小化，一阶条件给出**闭式解**
    `w ∝ Σ⁻¹σ`（等号无需迭代）。旧实现把这个尺度不变的目标交给带 Σ=1 等式约束的
    SLSQP，与修前的风险平价同一种病：目标梯度被尺度吃掉，解停在初始点
    （n=4、cap=0.3 实测直接 `success=False`）。

    闭式解只给到「正负号自由」的那一支（可能含负权）⇒ 截负再归一化，长仓近似；
    上限仍走 `_project` 的 water-filling（属于投影，不保证 DR 最优）。
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = 0.5 * (cov + cov.T)
    np.fill_diagonal(cov, np.maximum(np.diag(cov), 0.0))
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    cap = _feasible_max_weight(max_weight, n)
    # 协方差退化（全 0）时伪逆给出 0 权 ⇒ 退回等权等价解，属正解不是兜底
    w = np.linalg.pinv(cov) @ vol
    if not np.all(np.isfinite(w)) or not np.any(w > 0):
        return _project(np.ones(n) / n, cap)
    return _project(np.maximum(w, 0.0), cap)


def weights_from_returns(returns: pd.DataFrame,
                         method: str = "risk_parity",
                         gamma: float = 1.0,
                         max_weight: float | None = None,
                         cov_shrink: bool = True) -> dict[str, float]:
    """DataFrame 版本：列=股票，行=收益。返回 {列名: 权重}。"""
    if returns.empty or len(returns.columns) == 0:
        return {}
    mat = returns.values.astype(float)
    if method == "risk_parity":
        cov = shrink_covariance(mat) if cov_shrink else np.cov(mat, rowvar=False)
        cov = np.nan_to_num(cov, nan=0.0)
        w = risk_parity_weights(cov, max_weight=max_weight)
    elif method == "mean_variance":
        w = mean_variance_weights(mat, gamma=gamma, max_weight=max_weight)
    elif method == "max_diversification":
        cov = shrink_covariance(mat) if cov_shrink else np.cov(mat, rowvar=False)
        cov = np.nan_to_num(cov, nan=0.0)
        w = max_diversification_weights(cov, max_weight=max_weight)
    else:
        raise ValueError(f"未知组合优化方法: {method}")
    return {c: float(wi) for c, wi in zip(returns.columns, w) if wi > 1e-8}
