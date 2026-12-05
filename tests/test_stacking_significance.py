# -*- coding: utf-8 -*-
"""`alphaagent/factor/stacking/significance.py` 的判据测试（docs §70.26）。

锁住三件事：
1. 正态分位数与 PSR 的算式本身对得上闭式解（防止把「年化/每期」换算写反）；
2. 「跑得越多，合格线越高」——E[max SR] 随试验数单调上升，DSR 随试验数单调下降；
3. 本项目实测参数（SR≈0.076 / 7.16 年）必须判「不显著」，且 MinTRL 远超可用窗口。
"""
from __future__ import annotations

import math

from alphaagent.factor.stacking import significance as S


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_ppf_matches_known_quantiles() -> None:
    assert math.isclose(S._norm_ppf(0.975), 1.959963985, rel_tol=1e-8)
    assert math.isclose(S._norm_ppf(0.5), 0.0, abs_tol=1e-9)
    assert S._norm_ppf(0.0) == -math.inf and S._norm_ppf(1.0) == math.inf


def test_psr_matches_closed_form() -> None:
    """年化 100%、1 年、正态 ⇒ 每期 SR=1/√244，n=244，PSR=Φ(0.997)。"""
    sr_p = 1.0 / math.sqrt(S.TRADING_DAYS_PER_YEAR)
    expect = _phi(sr_p * math.sqrt(244 - 1) / math.sqrt(1.0 + 0.5 * sr_p ** 2))
    got = S.probabilistic_sharpe_ratio(sr_annual=1.0, t_years=1.0)
    assert math.isclose(got, expect, rel_tol=1e-9)


def test_psr_zero_sharpe_is_half() -> None:
    """SR=0 时「跑赢 0」的概率就是 0.5，与窗口无关。"""
    for years in (0.25, 1.0, 7.0):
        assert math.isclose(S.probabilistic_sharpe_ratio(sr_annual=0.0, t_years=years), 0.5, abs_tol=1e-9)


def test_psr_rises_with_window() -> None:
    psrs = [S.probabilistic_sharpe_ratio(sr_annual=0.4, t_years=y) for y in (0.25, 1.0, 4.0, 16.0)]
    assert psrs == sorted(psrs)


def test_expected_max_sharpe_monotone_in_trials() -> None:
    assert S.expected_max_sharpe(n_trials=1, sr_std_annual=0.5) == 0.0
    vals = [S.expected_max_sharpe(n_trials=n, sr_std_annual=0.5) for n in (2, 10, 86, 1000)]
    assert vals == sorted(vals) and all(v > 0 for v in vals)
    # N=86、σ_SR=0.5 时 E[max]≈1.24（约 2.5σ），这就是「挑最好的那个」要付的折扣
    assert 1.2 < vals[2] < 1.3
    assert S.expected_max_sharpe(n_trials=86, sr_std_annual=0.0) == 0.0
    # 试验均值可选（vectorbt 口径加、Bailey 原始写法不加）：默认 0，显式传就整体上移
    shifted = S.expected_max_sharpe(n_trials=86, sr_std_annual=0.5, mean_sharpe_annual=0.67)
    assert math.isclose(shifted, vals[2] + 0.67, rel_tol=1e-12)
    assert S.expected_max_sharpe(n_trials=1, sr_std_annual=0.5, mean_sharpe_annual=0.3) == 0.3


def test_deflated_sharpe_penalises_multiple_testing() -> None:
    one = S.deflated_sharpe(sr_annual=1.88, t_years=1.62, n_trials=1, sr_std_annual=0.0)
    many = S.deflated_sharpe(sr_annual=1.88, t_years=1.62, n_trials=86, sr_std_annual=0.5)
    assert one["dsr"] == one["psr"]                      # 无多重比较时两者同值
    assert many["expected_max_sharpe"] > 1.0
    assert many["dsr"] < one["dsr"]
    assert many["judged"] is False


def test_repo_best_observation_is_not_significant() -> None:
    """DB 的实测参数：SR=0.0757、D=7.16 年 ⇒ PSR 远低于 0.95，MinTRL 远超可用窗口。"""
    r = S.deflated_sharpe(sr_annual=0.0757, t_years=7.16, n_trials=1, sr_std_annual=0.0)
    assert r["psr"] < 0.60
    assert r["judged"] is False
    assert r["min_track_record_years"] > 7.16 * 10


def test_min_track_record_length_behaviour() -> None:
    hi = S.min_track_record_length(sr_annual=2.0)
    lo = S.min_track_record_length(sr_annual=0.5)
    assert hi is not None and lo is not None and hi < lo
    # 达不到基准就没有「需要多久」这回事
    assert S.min_track_record_length(sr_annual=0.1, sr_benchmark_annual=0.2) is None


def test_degenerate_inputs_do_not_raise() -> None:
    r = S.deflated_sharpe(sr_annual=1.0, t_years=0.0)
    assert r["psr"] is None and r["dsr"] is None and r["judged"] is False
    assert S.probabilistic_sharpe_ratio(sr_annual=1.0, t_years=-1.0) is None
    assert S.expected_max_sharpe(n_trials=0.5, sr_std_annual=0.3) is None


def test_format_line_never_hides_verdict() -> None:
    r = S.deflated_sharpe(sr_annual=0.0757, t_years=7.16)
    line = S.format_line(r)
    assert "DSR=" in line and "不显著" in line and "%" not in line
    ok = S.deflated_sharpe(sr_annual=3.0, t_years=7.16)
    assert "可判读" in S.format_line(ok)
