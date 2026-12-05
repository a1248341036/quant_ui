# -*- coding: utf-8 -*-
"""夏普的显著性：PSR / Deflated Sharpe / MinTRL（缺陷 DU 的「多重比较」半边，docs §70.26）。

`resolution.py` 回答「**这一条**读数够不够分辨力」，本模块回答更难的那一半：
**「我看了 N 个 run，最好的那个夏普是不是撞出来的」**。两者缺一不可——

- 单条 z：T 太短时 SE 巨大 ⇒ 84/86 个 run 的 |z|<2（§70.25）；
- 多重比较：跑 86 个组合，即使全是纯噪声，**期望最大值**也有 `σ_SR·E[max]`（N=86 时约 2.0σ），
  所以「最好的 run 夏普 1.88」在零假设下的出现概率并不低。只看最大值 = 系统性高估。

三个量（Bailey & López de Prado, 2012/2014，全部按**每期**夏普定义，本模块内部换算）：

    PSR(SR*)  = Φ( (SR_hat − SR*)·√(n−1) / √(1 − γ3·SR_hat + ((γ4−1)/4)·SR_hat²) )
    E[max SR] ≈ σ_SR·[ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]        γ = Euler–Mascheroni
    DSR       = PSR(SR* = E[max SR])
    MinTRL    = 1 + [1 − γ3·SR_hat + ((γ4−1)/4)·SR_hat²]·(Φ⁻¹(1−α)/(SR_hat − SR*))²

`SR_hat`、`SR*`、`σ_SR` 全部对**每期**取值；本模块对外统一收**年化**夏普 + 年数，
内部用 `TRADING_DAYS_PER_YEAR` 换算（与 `excess_annual` 的分母同源，缺陷 BB）。

判读（本项目口径）：
- `dsr < DSR_CONFIDENCE` ⇒ **不能声称该策略有正夏普**，哪怕它是最好的那个 run；
- `MinTRL > 可用窗口` ⇒ 现在无论看哪个数都还早（这是比 p 值更硬的「等数据」判据）。

注意本项目已知的两个上界（缺陷 CS/BC/DA/DB）：`t_max = √(2T)`、`t_agg = SR√D/√(1+SR²/2)`
与窗口切法无关 ⇒ **多跑实验不增加统计功效**，只抬高 E[max SR]。这两个事实在本模块里
表现为：`deflated_sharpe(n_trials=86)` 的合格线比 `n_trials=1` 高得多，而可用窗口一天没变。
"""
from __future__ import annotations

import math

#: 判「显著」的置信度（`DSR ≥ 0.95` 等价 α=5%）。改它 = 改口径，须同步 docs 与测试。
DSR_CONFIDENCE = 0.95

#: 一年交易日数（与 `excess_annual` 分母同源）。
TRADING_DAYS_PER_YEAR = 244.0

#: Euler–Mascheroni 常数（Bailey 的 E[max] 近似式里那个 γ）。
EULER_GAMMA = 0.5772156649015329

#: 正态分位数求解的迭代次数上限（二分法，1e-13 精度足够，无需 scipy）。
_PPF_ITERS = 200


def _norm_cdf(x: float) -> float:
    """标准正态 CDF（erf 实现，无第三方依赖）。"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """标准正态分位数（二分法；p 严格在 (0,1) 内，越界返回 ±inf）。"""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    lo, hi = -40.0, 40.0
    for _ in range(_PPF_ITERS):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def annual_to_periodic(sr_annual: float, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float:
    """年化夏普 → 每期夏普（夏普随 √时间缩放）。"""
    return float(sr_annual) / math.sqrt(float(periods_per_year))


def probabilistic_sharpe_ratio(
    *,
    sr_annual: float,
    t_years: float,
    sr_benchmark_annual: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float | None:
    """``SR > SR*`` 的概率（1.0 表示几乎确定，0.5 表示与基准不可区分）。

    参数都是**年化**口径；``skew``/``kurt`` 是收益率的样本偏度/峰度（正态 = 0 / 3）。
    退化：``t_years <= 0`` 或分母 ≤0 ⇒ ``None``（不抛异常，交给调用方判读）。
    """
    if t_years is None or t_years <= 0:
        return None
    n = float(t_years) * float(periods_per_year)
    if n <= 1:
        return None
    sr = annual_to_periodic(sr_annual, periods_per_year)
    sr0 = annual_to_periodic(sr_benchmark_annual, periods_per_year)
    var_term = 1.0 - float(skew) * sr + ((float(kurt) - 1.0) / 4.0) * sr * sr
    if var_term <= 0:
        return None
    return _norm_cdf((sr - sr0) * math.sqrt(n - 1.0) / math.sqrt(var_term))


def expected_max_sharpe(*, n_trials: float, sr_std_annual: float,
                        mean_sharpe_annual: float = 0.0,
                        periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float | None:
    """N 个独立试验下**最大年化夏普的期望**（Bailey 近似式）。

        E[max SR] ≈ mean_SR + σ_SR·[ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]

    ``mean_sharpe_annual`` 默认 0（Bailey 原始写法）；`vectorbt` 的实现把试验均值也加进来，
    两者差异 = 这批试验的夏普均值（本项目超额夏普均值 +0.076，可忽略；绝对夏普 +0.67 不可忽略，
    所以调用方要显式选择是否传）。

    ``n_trials <= 1`` ⇒ ``mean``（只有一个试验就没有「挑最好」这件事）；
    ``sr_std_annual`` 传 0 ⇒ 只剩 ``mean``；``n_trials`` 非法 ⇒ ``None``。
    """
    if n_trials is None or n_trials < 1:
        return None
    mean = float(mean_sharpe_annual or 0.0)
    if sr_std_annual is None or sr_std_annual <= 0:
        return mean
    if n_trials == 1:
        return mean
    n = float(n_trials)
    z1 = _norm_ppf(1.0 - 1.0 / n)
    z2 = _norm_ppf(1.0 - 1.0 / (n * math.e))
    return mean + float(sr_std_annual) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def min_track_record_length(
    *,
    sr_annual: float,
    sr_benchmark_annual: float = 0.0,
    confidence: float = DSR_CONFIDENCE,
    skew: float = 0.0,
    kurt: float = 3.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float | None:
    """要让 ``SR > SR*`` 达到 ``confidence`` 所需的**年数**。

    ``sr_annual <= sr_benchmark_annual`` ⇒ ``None``（永远达不到：样本再多也只会更确定「不到」）。
    """
    sr = annual_to_periodic(sr_annual, periods_per_year)
    sr0 = annual_to_periodic(sr_benchmark_annual, periods_per_year)
    gap = sr - sr0
    if gap <= 0:
        return None
    var_term = 1.0 - float(skew) * sr + ((float(kurt) - 1.0) / 4.0) * sr * sr
    if var_term <= 0:
        return None
    z = _norm_ppf(float(confidence))
    n_obs = 1.0 + var_term * (z / gap) ** 2
    return n_obs / float(periods_per_year)


def deflated_sharpe(
    *,
    sr_annual: float,
    t_years: float,
    n_trials: float = 1.0,
    sr_std_annual: float = 0.0,
    mean_sharpe_annual: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    confidence: float = DSR_CONFIDENCE,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> dict:
    """返回 ``{expected_max_sharpe, psr, dsr, judged, min_track_record_years}``。

    - ``psr``：对 ``SR*=0`` 的概率（单条读数、无多重比较）；
    - ``dsr``：对 ``SR* = E[max SR]`` 的概率（**这才是「最好的那个 run」该看的数**）；
    - ``judged``：``dsr >= confidence``；
    - ``min_track_record_years``：达到 ``confidence``（对本条 ``SR*=0``）所需年数。

    退化：``t_years<=0`` 或分母非正 ⇒ 相关项 ``None``、``judged=False``。
    """
    out: dict = {
        "expected_max_sharpe": expected_max_sharpe(
            n_trials=n_trials, sr_std_annual=sr_std_annual,
            mean_sharpe_annual=mean_sharpe_annual, periods_per_year=periods_per_year),
        "psr": None,
        "dsr": None,
        "judged": False,
        "min_track_record_years": None,
    }
    emax = out["expected_max_sharpe"] or 0.0
    out["psr"] = probabilistic_sharpe_ratio(
        sr_annual=sr_annual, t_years=t_years, sr_benchmark_annual=0.0,
        skew=skew, kurt=kurt, periods_per_year=periods_per_year)
    out["dsr"] = probabilistic_sharpe_ratio(
        sr_annual=sr_annual, t_years=t_years, sr_benchmark_annual=emax,
        skew=skew, kurt=kurt, periods_per_year=periods_per_year)
    out["judged"] = out["dsr"] is not None and out["dsr"] >= float(confidence)
    out["min_track_record_years"] = min_track_record_length(
        sr_annual=sr_annual, sr_benchmark_annual=0.0, confidence=confidence,
        skew=skew, kurt=kurt, periods_per_year=periods_per_year)
    return out


def format_line(result: dict, *, label: str = "夏普显著性") -> str:
    """一行可读结论（报告里直接打印，禁止只给概率不给结论）。"""
    def _p(v: float | None) -> str:
        return "  -  " if v is None else f"{v:.3f}"

    emax = result.get("expected_max_sharpe")
    emax_txt = "  -  " if emax is None else f"{emax:.3f}"
    verdict = "可判读" if result.get("judged") else "不显著（不得据此声称有正夏普）"
    mtrl = result.get("min_track_record_years")
    mtrl_txt = "不可达" if mtrl is None else f"{mtrl:.2f}y"
    return (f"{label}：E[max SR]={emax_txt}  PSR={_p(result.get('psr'))}  "
            f"DSR={_p(result.get('dsr'))}  MinTRL={mtrl_txt}  ⇒ {verdict}")
