# -*- coding: utf-8 -*-
"""缺陷 NT（§70.259）：`compute_metrics` 的胜率母体。

`胜率 = (rets > 0).mean()` 把平盘（收益恰 0.0）与亏损合并且都算「没赢」：
一段全程持币 / 整天没成交的窗口净值恒定 ⇒ 印出「胜率 0.0000」= 每一场都输，
而可裁决日数其实是 0。本文件钉住三态语义与随行母体。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.metrics import compute_excess_profile, compute_metrics
from core.walkforward import _metrics_row

METRICS_SRC = Path(__file__).resolve().parents[1] / "core" / "metrics.py"


def _nav(rets: list[float], start: float = 1.0) -> pd.Series:
    vals = [start]
    for r in rets:
        vals.append(vals[-1] * (1.0 + r))
    idx = pd.bdate_range("2024-01-02", periods=len(vals))
    return pd.Series(vals, index=idx)


class TestThreeState:
    def test_all_flat_is_measured_but_undecidable(self):
        """净值恒定（全程持币）⇒ 胜率 NaN，平盘日数 = 天数，裁决日数 = 0。"""
        nav = pd.Series([1.0] * 61, index=pd.bdate_range("2024-01-02", periods=61))
        m = compute_metrics(nav)
        assert np.isnan(m["胜率"])
        assert m["裁决日数"] == 0
        assert m["平盘日数"] == 60

    def test_flat_days_do_not_enter_denominator(self):
        """赢 2 天、亏 1 天、平 3 天 ⇒ 胜率 = 2/3，不是 2/6。"""
        m = compute_metrics(_nav([0.01, -0.01, 0.0, 0.0, 0.01, 0.0]))
        assert m["裁决日数"] == 3
        assert m["平盘日数"] == 3
        assert m["胜率"] == pytest.approx(2.0 / 3.0)

    def test_no_flat_days_matches_legacy(self):
        """没有平盘日时新旧读数逐位相同（存量语料就是这一支）。"""
        rets = [0.01, -0.02, 0.03, -0.005, 0.0, 0.02]
        rets = [r if r != 0.0 else 0.0001 for r in rets]
        series = _nav(rets)
        m = compute_metrics(series)
        legacy = float((series.pct_change().dropna() > 0).mean())
        assert m["胜率"] == pytest.approx(legacy)

    def test_population_adds_up(self):
        """赢 + 亏 + 平 == 收益天数 —— 三态不许漏样本。"""
        rets = [0.01, -0.01, 0.0, 0.02, 0.0, -0.03, 0.0]
        m = compute_metrics(_nav(rets))
        assert m["裁决日数"] + m["平盘日数"] == len(rets)

    def test_win_and_loss_counts_recover(self):
        """由公开键可反解赢/亏两侧，避免下游再自算一份。"""
        m = compute_metrics(_nav([0.01, 0.02, -0.01, 0.0]))
        wins = int(round(m["胜率"] * m["裁决日数"]))
        losses = m["裁决日数"] - wins
        assert (wins, losses, m["平盘日数"]) == (2, 1, 1)

    def test_short_series_keeps_structural_keys(self):
        """`len(nav) < 2` 的空分支也必须带母体键（纪律 79：结构性缺项要显式）。"""
        m = compute_metrics(pd.Series([1.0], index=pd.bdate_range("2024-01-02", periods=1)))
        assert np.isnan(m["胜率"])
        assert m["裁决日数"] == 0
        assert m["平盘日数"] == 0

    def test_empty_series(self):
        m = compute_metrics(pd.Series([], dtype=float))
        assert np.isnan(m["胜率"]) and m["裁决日数"] == 0


class TestWalkerForwardConsistency:
    def test_all_flat_fold_reports_unmeasured_not_zero(self):
        """逐折表 `win_rate` 与 `_outcome_counts` 必须同语义：全平盘折 ⇒ NaN 而非 0.0。"""
        nav = pd.Series([1.0] * 31, index=pd.bdate_range("2024-01-02", periods=31))
        res = {"metrics": compute_metrics(nav), "nav": nav}
        row = _metrics_row(1, "2024-01-02", "2024-02-12", res)
        assert np.isnan(row["win_rate"])
        assert row["total"] == pytest.approx(0.0)

    def test_mixed_fold_win_rate_is_daily_decided(self):
        nav = _nav([0.01, -0.01, 0.0, 0.0])
        res = {"metrics": compute_metrics(nav), "nav": nav}
        row = _metrics_row(1, "2024-01-02", "2024-01-08", res)
        assert row["win_rate"] == pytest.approx(0.5)


class TestStructuralLocks:
    def test_no_truthiness_win_rate_left(self):
        """`metrics.py` 里不许再有 `float((x > 0).mean())` 式真值胜率写法。

        只锁**赋值形态**：文档里描述旧写法（`(rets > 0).mean()`）不算违规。
        """
        src = METRICS_SRC.read_text(encoding="utf-8")
        offenders = re.findall(r"float\(\([a-z_]+ > 0\)\.mean\(\)\)", src)
        assert not offenders, f"仍有把平盘/缺值当失败的真值胜率写法: {offenders}"

    def test_monthly_win_rate_has_population(self):
        """月度超额胜率也要带母体：平盘月单独计数、不进分母，全平盘 ⇒ None。"""
        idx = pd.date_range("2024-01-31", periods=8, freq="ME")
        nav = pd.Series(np.linspace(1.0, 2.0, 8), index=idx)
        bench = nav * 2.0                                  # active 恒为 0.5 ⇒ 每月超额恰 0
        out = compute_excess_profile(nav, bench)
        assert out["覆盖月数"] == 7
        assert out["月度平盘数"] == 7
        assert out["月度超额胜率"] is None                 # 没测到，不是 0%

    def test_population_keys_always_present(self):
        """任何返回分支都要带 `裁决日数` / `平盘日数`（三种形态各测一次）。"""
        cases = [
            pd.Series([], dtype=float),
            pd.Series([1.0], index=pd.bdate_range("2024-01-02", periods=1)),
            _nav([0.01, -0.01]),
        ]
        for nav in cases:
            m = compute_metrics(nav)
            assert "裁决日数" in m and "平盘日数" in m
