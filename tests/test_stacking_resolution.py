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
    short = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=122, excess_annual=0.05,
                               sigma_ann=0.25)
    long = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=1708, excess_annual=0.05,
                              sigma_ann=0.25)
    ratio = abs(long["z"]) / abs(short["z"])
    assert math.isclose(ratio, math.sqrt(1708 / 122), rel_tol=1e-9)
    assert long["judged"] is False and short["judged"] is False   # 放大 4 倍仍然判读不了

    # 同一 7 年窗口，超额抬到 25% 才过线（σ 必须同源，否则 §70.265 不给判读权）
    strong = R.resolution_stats(annual_return=0.25, sharpe=1.0, n_days=1708, excess_annual=0.25,
                               sigma_ann=0.25)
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
    ok = R.format_line(R.resolution_stats(annual_return=0.3, sharpe=1.0, n_days=1708,
                                          excess_annual=0.25, sigma_ann=0.25))
    assert "可判读" in ok and "z=" in ok
    noise = R.format_line(R.resolution_stats(annual_return=0.42, sharpe=1.12, n_days=119, excess_annual=-0.17))
    assert "无分辨力" in noise
    bad = R.format_line({"se_excess": None})
    assert "不可算" in bad


def test_threshold_is_documented_constant() -> None:
    assert R.MIN_ABS_Z == 2.0
    assert R.TRADING_DAYS_PER_YEAR == 244.0


# ── §70.57 / 缺陷 EH：σ 必须来自超额净值序列，不能由 ann/sharpe 反解 ──────────


def test_derived_sigma_mixes_geometric_and_arithmetic() -> None:
    """回归：旧法 σ=ann/sharpe 在「几何年化与算术夏普不同号量级」时严重失真。

    实测样本（run `20261206_130000`）：几何年化 +1.82%、算术夏普 +0.212 ⇒ 反解 8.57%，
    而净值真实波动 30.3%。这里锁住两个数都被复现，并且 z 差 3 倍以上——
    谁把退回分支当默认，就会把「超额 +3.2% 判不动」读成「z=+0.52」。
    """
    derived = R.resolution_stats(annual_return=0.0182, sharpe=0.212, n_days=469, excess_annual=0.0323)
    assert math.isclose(derived["sigma_ann"], 0.0182 / 0.212, rel_tol=1e-12)
    assert derived["sigma_source"] == "derived"

    real = R.resolution_stats(
        annual_return=0.0182, sharpe=0.212, n_days=469, excess_annual=0.0323, sigma_ann=0.3032
    )
    assert real["sigma_source"] == "excess_series"
    assert math.isclose(real["sigma_ann"], 0.3032, rel_tol=1e-12)
    assert math.isclose(real["se_excess"], 0.3032 / math.sqrt(469 / 244), rel_tol=1e-12)
    # 反解的 σ 只有真值的 1/3.5 ⇒ |z| 被放大 3.5 倍
    assert derived["sigma_ann"] * 3.0 < real["sigma_ann"]
    assert abs(derived["z"]) > 3.0 * abs(real["z"])
    assert real["judged"] is False


def test_explicit_sigma_beats_bad_sharpe() -> None:
    """给了 σ 就不该再看 sharpe：sharpe=0（原本会直接退化）也要能算出 SE/z。"""
    s = R.resolution_stats(
        annual_return=0.10, sharpe=0.0, n_days=244, excess_annual=0.05, sigma_ann=0.20
    )
    assert s["sigma_ann"] == 0.20
    assert math.isclose(s["z"], 0.05 / 0.20, rel_tol=1e-12)
    assert s["sigma_source"] == "excess_series"
    # 非法 σ（NaN/0/负）不接管，仍退回旧法
    for bad in (float("nan"), 0.0, -0.3):
        s2 = R.resolution_stats(
            annual_return=0.20, sharpe=1.0, n_days=244, excess_annual=0.05, sigma_ann=bad
        )
        assert s2["sigma_source"] == "derived"
        assert math.isclose(s2["sigma_ann"], 0.20, rel_tol=1e-12)


def test_excess_sigma_ann_from_series() -> None:
    """超额波动从 nav/bench 的日变化算：交替 ±1% 的已知答案可手算。"""
    n = 101
    bench = [100.0] * n                     # 基准恒定 ⇒ 超额就是组合收益
    nav = [100.0]
    for i in range(1, n):
        nav.append(nav[-1] * (1.0 + (0.01 if i % 2 else -0.01)))
    got = R.excess_sigma_ann(nav, bench)
    rets = [(0.01 if i % 2 else -0.01) for i in range(1, n)]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    assert got is not None
    assert math.isclose(got, math.sqrt(var) * math.sqrt(244.0), rel_tol=1e-9)


def test_excess_sigma_ann_degrades_safely() -> None:
    """反方向：长度不等、点太少、基准含 0/负值（未复权 0 价）都必须给 None 而不是 inf。"""
    assert R.excess_sigma_ann([1.0, 1.1], [1.0]) is None
    assert R.excess_sigma_ann([1.0, 1.1, 1.2], [1.0, 1.0, 1.0]) is None       # 只有 2 个收益点
    assert R.excess_sigma_ann([1.0, 0.0, 1.1, 1.2], [1.0, 1.0, 0.0, 1.0]) is None
    assert R.excess_sigma_ann([1.0, 1.1, 1.2, 1.3], [1.0, -1.0, 1.0, 1.0]) is None
    # 零波动（恒定超额）⇒ None，避免 se=0 造出 z=inf
    assert R.excess_sigma_ann([1.0, 1.1, 1.21, 1.331], [1.0, 1.0, 1.0, 1.0]) is None


# ── §70.265 / 缺陷 NZ：反解口径的 z 不许被判读 ────────────────────────────────


def test_derived_sigma_is_never_judged() -> None:
    """σ 反解出来的 z 再大也只有记录权：judged=False、z_usable=False。

    构造：几何年化 50% / 夏普 1.0 ⇒ σ_反解=50%，7 年窗口 SE≈18.9pp，超额 60% ⇒ z≈3.17
    （旧法会判「可判读」）；真 σ 若为 100%，SE≈37.8pp ⇒ z≈1.59，判不动。
    """
    derived = R.resolution_stats(annual_return=0.50, sharpe=1.0, n_days=1708, excess_annual=0.60)
    assert derived["sigma_source"] == "derived"
    assert abs(derived["z"]) >= R.MIN_ABS_Z          # 数字照给
    assert derived["judged"] is False                 # 判读权收回
    assert derived["z_usable"] is False

    real = R.resolution_stats(annual_return=0.50, sharpe=1.0, n_days=1708,
                              excess_annual=0.60, sigma_ann=1.0)
    assert real["sigma_source"] == "excess_series"
    assert abs(real["z"]) < R.MIN_ABS_Z
    assert real["judged"] is False and real["z_usable"] is True


def test_excess_series_sigma_keeps_judging_power() -> None:
    """同源 σ 的 z 过线仍然可判读：修 NZ 只收反解口径，没把判据关掉。"""
    s = R.resolution_stats(annual_return=0.30, sharpe=1.0, n_days=1708,
                           excess_annual=0.40, sigma_ann=0.20)
    assert s["z_usable"] is True and s["judged"] is True
    assert abs(s["z"]) >= R.MIN_ABS_Z


def test_z_usable_is_always_present() -> None:
    """三态键位在各退化分支都必须存在（读侧不需要 .get 兜底）。"""
    cases = [
        dict(annual_return=0.2, sharpe=1.0, n_days=244),
        dict(annual_return=0.2, sharpe=0.0, n_days=244, excess_annual=0.05),
        dict(annual_return=0.2, sharpe=1.0, n_days=0, excess_annual=0.05),
        dict(annual_return=0.2, sharpe=1.0, n_days=244, excess_annual=0.05, sigma_ann=0.3),
    ]
    for kw in cases:
        out = R.resolution_stats(**kw)
        assert "z_usable" in out and isinstance(out["z_usable"], bool)
        assert out["judged"] is (out["z_usable"] and out["z"] is not None
                                 and abs(out["z"]) >= R.MIN_ABS_Z)


def test_format_line_marks_derived_as_unjudgeable() -> None:
    """反解口径即使 |z|≥2 也必须在人话里说不许判读（否则读的人只看得到「可判读」）。"""
    line = R.format_line(R.resolution_stats(annual_return=0.50, sharpe=1.0,
                                            n_days=1708, excess_annual=0.60))
    assert "不可判读" in line and "反解" in line
    ok = R.format_line(R.resolution_stats(annual_return=0.30, sharpe=1.0, n_days=1708,
                                          excess_annual=0.40, sigma_ann=0.20))
    assert "可判读" in ok and "超额净值序列" in ok


def test_probe_gate_matrix_passes_real_sigma() -> None:
    """结构锁：臂矩阵探针必须把超额序列的 σ 传进去，且不许再对 None 调 isfinite。

    缺陷 NZ 修前 `resolution()` 从不传 `sigma_ann`、z 列用
    `f"{r['z']:+.2f}" if np.isfinite(r["z"])` 格式化 ⇒ 一是印失效口径的 z，
    二是任一臂退化成 `z=None` 时整张表抛 TypeError。
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "probe_gate_matrix.py").read_text(
        encoding="utf-8")
    body = src.split("def resolution(", 1)[1].split("\ndef ", 1)[0]
    assert "excess_sigma_ann(" in body
    assert "sigma_ann=sigma" in body
    assert "np.isfinite(r[\"z\"])" not in src        # None 必须走三态，不许交给 isfinite
    assert "可判读" in src                            # 判读列随表印出

