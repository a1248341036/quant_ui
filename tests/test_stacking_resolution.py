# -*- coding: utf-8 -*-
"""`alphaagent/factor/stacking/resolution.py` 的判据测试（docs §70.25）。

锁住「超额读数必须先算分辨率」这件事：
1. 半年窗口 + 高波动 ⇒ SE 几十 pp，|z|<2，不得判读；
2. 同样收益放进 7 年窗口 ⇒ |z| 抬高（这正是 DQ 的结论：变精密只能靠拉长窗口）；
3. 退化输入不抛异常，只把 z 置 None。
"""
from __future__ import annotations

import math

from alphaagent.factor.stacking import resolution as R


def test_half_year_is_unresolvable() -> None:
    """2024H2 实测型：年化 42%、夏普 1.12、半年窗口 ⇒ SE 约 53pp，超额 −17% 只有 z≈−0.33。"""
    s = R.resolution_stats(annual_return=0.42, sharpe=1.12, n_days=119, excess_annual=-0.174)
    assert abs(s["t_years"] - 119 / 244) < 1e-9
    assert s["sigma_ann"] == 0.42 / 1.12
    # SE = σ/√T
    assert math.isclose(s["se_excess"], (0.42 / 1.12) / math.sqrt(119 / 244), rel_tol=1e-12)
    assert abs(s["z"]) < 2
    assert s["judged"] is False


def test_longer_window_raises_z() -> None:
    """同一组收益/波动，窗口从半年拉到 7 年，|z| 按 √(T) 放大。

    注意「放大」不等于「能判读」：σ_ann=25%、超额 5% 拉满 7 年也只有 z≈1.14。
    要过 2，年化超额得 ≥ 2·σ/√T（σ=25%、T=7 → 18.9%）。这条本身就是结论：
    **靠拉长窗口救不了小超额，只有提高名数降 σ 或接受「只否决不择优」。**
    """
    short = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=122, excess_annual=0.05)
    long = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=1708, excess_annual=0.05)
    ratio = abs(long["z"]) / abs(short["z"])
    assert math.isclose(ratio, math.sqrt(1708 / 122), rel_tol=1e-9)
    assert long["judged"] is False and short["judged"] is False   # 放大 4 倍仍然判读不了

    # 同一 7 年窗口，超额抬到 25% 才过线
    strong = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=1708, excess_annual=0.25)
    assert strong["judged"] is True


def test_excess_sign_flips_z() -> None:
    a = R.resolution_stats(annual_return=0.30, sharpe=1.0, n_days=488, excess_annual=0.10)
    b = R.resolution_stats(annual_return=0.30, sharpe=1.0, n_days=488, excess_annual=-0.10)
    assert a["z"] == -b["z"]


def test_sharpe_zero_degrades() -> None:
    s = R.resolution_stats(annual_return=0.10, sharpe=0.0, n_days=122, excess_annual=0.05)
    assert s["se_excess"] is None and s["z"] is None and s["judged"] is False
    assert s["t_years"] is not None


def test_empty_window_degrades() -> None:
    for n in (0, -5):
        s = R.resolution_stats(annual_return=0.1, sharpe=1.0, n_days=n, excess_annual=0.01)
        assert s["t_years"] is None and s["z"] is None


def test_no_excess_gives_se_only() -> None:
    s = R.resolution_stats(annual_return=0.2, sharpe=1.0, n_days=244)
    assert s["se_excess"] is not None and s["z"] is None and s["judged"] is False


def test_zero_volatility_no_z() -> None:
    """annual_return=0 且 sharpe≠0 ⇒ σ=0 ⇒ 除零必须挡住。"""
    s = R.resolution_stats(annual_return=0.0, sharpe=1.5, n_days=244, excess_annual=0.01)
    assert s["sigma_ann"] == 0.0
    assert s["se_excess"] == 0.0
    assert s["z"] is None and s["judged"] is False


def test_format_line_never_hides_z() -> None:
    ok = R.format_line(R.resolution_stats(annual_return=0.3, sharpe=1.0, n_days=1708, excess_annual=0.25))
    assert "可判读" in ok and "z=" in ok
    noise = R.format_line(R.resolution_stats(annual_return=0.42, sharpe=1.12, n_days=119, excess_annual=-0.17))
    assert "无分辨力" in noise
    bad = R.format_line({"se_excess": None})
    assert "不可算" in bad


def test_threshold_is_documented_constant() -> None:
    assert R.MIN_ABS_Z == 2.0
    assert R.TRADING_DAYS_PER_YEAR == 244.0
