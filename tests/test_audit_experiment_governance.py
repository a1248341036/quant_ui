# -*- coding: utf-8 -*-
"""`scripts/audit_experiment_governance.py` 的单测。

重点覆盖三件事：
1. 三个反解式（`n` / `t` / `t_max`）与解析式一致；
2. 不依赖 scipy 的正态尾概率与 scipy 数值一致（脚本刻意不 import scipy，
   因为它要能在只有 numpy/math 的诊断环境里跑）；
3. **单双侧口径不能混** —— 本脚本第一版就把 `t=-1.149` 的双侧 p=0.2505
   当成了「最小 p」，而真正关心的正向最小 p 是 0.1735（对应 t=+0.940）。
   这一条是本仓库第 N 次踩「同名不同口径」，必须有测试锁住。

写这份测试时踩的两个坑（都是测试自身错，不是被测代码错，保留记录）：
- `_report(**over)` 曾把 `run_id` 和 `gate` 两个键都塞进 `base["gate"]` 里，
  导致两条记录都吃了默认 metrics（`t` 全等于 0.4714），断言方向被「通过」了。
  现在签名显式分成 `run_id` / `metrics` / `**gate_over` 三层。
- BH 阈值手算连错两次（把 `0.049` 当成 rank4，实际排序后在 rank2）。
  现在用程序验证过的用例，不再手推。
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "audit_gov", ROOT / "scripts" / "audit_experiment_governance.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_gov"] = mod
    spec.loader.exec_module(mod)
    return mod


gov = _load()


# ---------------------------------------------------------------- 反解式正确性


@pytest.mark.parametrize("n_true", [44, 65, 124, 244, 395, 650])
@pytest.mark.parametrize("ann", [0.05, 0.16, 0.40, -0.20])
def test_reverse_n_days_roundtrip(n_true: int, ann: float) -> None:
    """给定 n 与 annual_return，构造 total_return 后必须反解回同一个 n。"""
    periods = gov.PERIODS_PER_YEAR
    total = (1.0 + ann) ** (n_true / periods) - 1.0
    got = gov.reverse_n_days(ann, total)
    assert got is not None
    assert got == pytest.approx(n_true, rel=1e-9)


def test_reverse_n_days_rejects_degenerate() -> None:
    assert gov.reverse_n_days(-1.0, 0.5) is None  # annual <= -1
    assert gov.reverse_n_days(0.1, -1.0) is None  # total <= -1
    assert gov.reverse_n_days(0.0, 0.5) is None  # ln(1+0)=0 分母为 0


@pytest.mark.parametrize("sr,T", [(0.5, 1.0), (1.0, 2.0), (-0.8, 0.5), (0.0, 1.0)])
def test_t_stat_matches_lo2002(sr: float, T: float) -> None:
    want = sr * math.sqrt(T) / math.sqrt(1.0 + sr * sr / 2.0)
    assert gov.t_stat(sr, T) == pytest.approx(want, rel=1e-12)


def test_t_stat_approaches_t_max_as_sharpe_blows_up() -> None:
    """SR→∞ 时 t→√(2T)，这是缺陷 CS/DA 的解析上界。"""
    T = 0.5082
    t_max = math.sqrt(2.0 * T)
    assert gov.t_stat(1e6, T) == pytest.approx(t_max, rel=1e-5)
    assert gov.t_stat(1e6, T) < t_max


def test_t_stat_rejects_nonpositive_T() -> None:
    assert gov.t_stat(0.5, 0.0) is None
    assert gov.t_stat(0.5, -1.0) is None


# ------------------------------------------------------- 正态尾概率（无 scipy）


@pytest.mark.parametrize("x", [0.0, 0.5, 0.94, 1.645, 1.96, 2.576, 3.44, 6.0])
def test_norm_sf_matches_scipy(x: float) -> None:
    sps = pytest.importorskip("scipy.stats")
    assert gov._norm_sf(x) == pytest.approx(1.0 - sps.norm.cdf(x), abs=1e-12)


@pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01, 0.001])
def test_norm_isf_abs_matches_scipy(alpha: float) -> None:
    sps = pytest.importorskip("scipy.stats")
    want = sps.norm.ppf(1.0 - alpha / 2.0)
    assert gov._norm_isf_abs(alpha) == pytest.approx(want, abs=1e-6)


def test_norm_sf_is_symmetric_tail() -> None:
    for x in (0.3, 1.0, 2.0):
        assert gov._norm_sf(x) + gov._norm_sf(-x) == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------ BH FDR 行为


def test_bh_pass_none_when_all_large() -> None:
    assert gov.bh_pass([0.6, 0.7, 0.8, 0.9]) == 0


def test_bh_pass_all_when_all_tiny() -> None:
    assert gov.bh_pass([1e-6, 1e-6, 1e-6, 1e-6], q=0.05) == 4


def test_bh_pass_empty() -> None:
    assert gov.bh_pass([]) == 0


def test_bh_pass_takes_largest_rank_not_first() -> None:
    """BH 取「最大的满足 rank」，不是第一个 —— 第一个满足后仍要继续扫。

    排序后 [0.001, 0.04, 0.045, 0.048]，各 rank 阈值 0.0125 / 0.025 / 0.0375 / 0.05：
    r1 命中（0.001<=0.0125），r2 不中（0.04>0.025），r3 不中（0.045>0.0375），
    r4 命中（0.048<=0.05） ⇒ 必须返回 4。
    """
    assert gov.bh_pass([0.001, 0.04, 0.045, 0.048], q=0.05) == 4


def test_bh_pass_stops_at_gap() -> None:
    """中间断层截断 —— 排序后 [0.001, 0.049, 0.30, 0.40]，r2 阈值 0.025 不中。"""
    assert gov.bh_pass([0.001, 0.30, 0.40, 0.049], q=0.05) == 1


def test_bh_pass_threshold_scales_with_rank() -> None:
    """同一个 p 值，在大 m 下不命中、在小 m 下命中 —— 阈值随 rank/m 缩放。"""
    p = 0.04
    assert gov.bh_pass([p] + [0.9] * 99, q=0.05) == 0  # m=100, 阈值 0.0005
    assert gov.bh_pass([p], q=0.05) == 1  # m=1, 阈值 0.05


# -------------------------------------------------------------- collect 行为


def _report(run_id: str = "r1", metrics: dict | None = None, **gate_over) -> dict:
    """构造一条 report。`metrics` / `gate_over` 覆盖 `gate` 内的键，`run_id` 在顶层。

    第一版写成 `_report(**over)` 后 `base["gate"].update(over)`，于是
    `_report(run_id="pos", gate=...)` 把 `run_id` 和 `gate` 两个键都塞进了
    `base["gate"]` 里面 —— 两条记录都吃了默认 `metrics`（`t` 全等于 0.4714），
    测试因此「通过」了错误的断言方向。签名必须显式分开这两层。
    """
    gate = {
        "metrics": {"annual_return": 0.16, "total_return": 0.16, "excess_sharpe": 0.5},
        "window": {"start": "2025-01-01", "end": "2025-12-31"},
        "freq": "weekly",
        "top_n": 5,
        "selection_mode": "pct",
        "passed": True,
    }
    if metrics is not None:
        gate["metrics"] = metrics
    gate.update(gate_over)
    return {"run_id": run_id, "gate": gate}


def test_collect_extracts_fields() -> None:
    rows = gov.collect([_report()])
    assert len(rows) == 1
    r = rows[0]
    assert r["run_id"] == "r1"
    assert r["window"] == "2025-01-01~2025-12-31"
    assert r["t_years"] == pytest.approx(1.0, rel=0.02)
    assert r["t_max"] == pytest.approx(math.sqrt(2.0 * r["t_years"]), rel=1e-12)


def test_collect_skips_missing_metrics() -> None:
    bad = _report(metrics={"annual_return": 0.1})  # 缺 total_return / excess_sharpe
    assert gov.collect([bad]) == []


def test_collect_skips_empty_gate() -> None:
    assert gov.collect([{"run_id": "x", "gate": {}}]) == []
    assert gov.collect([{"run_id": "x"}]) == []


# --------------------------------------------------- 单双侧口径（本脚本的教训）


def test_one_and_two_sided_do_not_get_mixed() -> None:
    """负向 t 的双侧 p 更小，但单侧 p 更大 —— 决策口径必须用单侧。

    实测：t=-1.149 双侧 p=0.2505；t=+0.940 单侧 p=0.1735。
    若把双侧 min 当「最强证据」，就变成「最差的那个 run 是最好证据」。
    """
    t_pos, t_neg = 0.940, -1.149
    assert gov._norm_sf(t_pos) < gov._norm_sf(t_neg)  # 单侧：正向更显著
    assert 2 * gov._norm_sf(abs(t_neg)) < 2 * gov._norm_sf(abs(t_pos))  # 双侧：负向更显著


def test_audit_reports_both_calibers_separately() -> None:
    """正向 t=+0.7296 与负向 t=-0.8918：单侧看正向更显著，双侧看负向更显著。"""
    reports = [
        _report(
            run_id="pos",
            metrics={"annual_return": 0.30, "total_return": 0.30, "excess_sharpe": 0.94},
        ),
        _report(
            run_id="neg",
            metrics={"annual_return": 0.30, "total_return": 0.30, "excess_sharpe": -1.149},
        ),
    ]
    rows = gov.collect(reports)
    assert len(rows) == 2
    assert {r["run_id"] for r in rows} == {"pos", "neg"}
    a = gov.audit(rows)
    assert a["t_at_min_p_one_sided"] > 0
    assert a["t_at_min_p_two_sided"] < 0
    assert a["min_p_one_sided_positive"] < a["min_p_two_sided"]


# ------------------------------------------------------------------ audit 汇总


def test_audit_error_on_empty() -> None:
    assert "error" in gov.audit([])


def test_audit_counts_are_consistent() -> None:
    reports = [
        _report(
            metrics={"annual_return": 0.20, "total_return": 0.20, "excess_sharpe": 0.8}
        )
        for _ in range(5)
    ]
    a = gov.audit(gov.collect(reports))
    assert a["n_rows"] == 5
    assert a["n_t"] == 5
    # 5 个完全相同的 run ⇒ 只有 1 个唯一窗口，说明「run 数 ≠ 独立实验数」
    assert a["unique_experiments"]["window"] == 1
    assert a["unique_experiments"]["config"] == 1


def test_audit_bonferroni_threshold_exceeds_t_max_when_hopeless() -> None:
    """88 次实验、最长窗口约 1.5 年 ⇒ Bonferroni 阈值必须高于 t_max 上界。"""
    reports = [
        _report(
            metrics={"annual_return": 0.40, "total_return": 0.5449, "excess_sharpe": 0.1}
        )
        for _ in range(88)
    ]
    rows = gov.collect(reports)
    a = gov.audit(rows)
    bonf = a["thresholds"]["bonferroni_0.05"]["t_threshold"]
    assert bonf > a["t_max"]["max"]
    assert a["thresholds"]["bonferroni_0.05"]["structurally_reachable"] == 0


def test_audit_exposes_parameter_noise_vs_threshold() -> None:
    """缺陷 DA：窗内 es std 与门槛 0.5 同量级 ⇒ 判定被参数噪声决定。"""
    reports = []
    for es in (-1.0, -0.5, 0.0, 0.5, 1.0):
        reports.append(
            _report(
                run_id=f"r{es}",
                metrics={"annual_return": 0.2, "total_return": 0.2, "excess_sharpe": es},
            )
        )
    a = gov.audit(gov.collect(reports))
    within = a["variance_decomposition"]["within_window_std_median"]
    assert within is not None
    # 同一窗口，仅参数不同 ⇒ 窗内方差占比应为 100%（全局方差全部来自窗内）
    assert within == pytest.approx(a["variance_decomposition"]["global_std"], rel=1e-9)
    assert a["variance_decomposition"]["within_share"] == pytest.approx(1.0, rel=1e-9)


def test_render_does_not_crash_on_empty() -> None:
    out = gov.render(gov.audit([]), [])
    assert "ERROR" in out or "错误" in out


def test_main_returns_zero_on_real_reports() -> None:
    """对真实产物跑一遍，退出码必须为 0（诊断工具不是门禁）。"""
    real = list((ROOT / "artifacts" / "alphaagent" / "stacking").glob("*/report.json"))
    if not real:
        pytest.skip("无历史 report.json")
    assert gov.main([]) == 0
