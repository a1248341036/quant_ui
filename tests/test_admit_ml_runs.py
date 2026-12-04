"""`scripts/admit_ml_runs.py` 的准入判定守卫（docs §51、§52）。

被测的四态判定：

    ADMIT          bench 公允（down <= bench <= fair）且 folds >= min_folds
    REJECT:bench   基准不合格（过强 > fair，或下跌 < down）
    REJECT:folds   折数不足或缺失
    REJECT:both    两者都不合格

这些用例只用临时目录里的合成 `report.json`，不碰真实 artifacts。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))

from admit_ml_runs import (  # noqa: E402
    DEFAULT_MIN_FOLDS,
    _folds,
    _gross_alpha,
    admitted_run_ids,
    collect,
)


def _write_run(
    root: Path,
    name: str,
    *,
    annual: float = 0.10,
    excess: float = 0.05,
    folds: int | None = 4,
    freq: str = "weekly",
    turnover: float | None = 0.5,
    bench: float | None = None,
    enabled: bool = True,
    window: tuple[str, str] = ("2025-01-27", "2026-09-11"),
) -> None:
    """在 `root/name/report.json` 落一个最小可判 report。"""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    gate: dict = {
        "enabled": enabled,
        "freq": freq,
        "window": {"start": window[0], "end": window[1]},
        "metrics": {"annual_return": annual, "excess_annual": excess},
        "diagnostics": {},
    }
    if turnover is not None:
        gate["diagnostics"]["avg_daily_turnover"] = turnover
    if bench is not None:
        gate["bench_metrics"] = {"年化收益": bench}
    rep: dict = {"gate": gate}
    if folds is not None:
        rep["folds"] = folds
    d.joinpath("report.json").write_text(json.dumps(rep), encoding="utf-8")


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    return tmp_path


# ── 四态判定 ────────────────────────────────────────────────────────────

def test_admit_when_bench_fair_and_folds_enough(root: Path):
    # bench = (1.10)/(1.05)-1 = 4.76% -> FAIR
    _write_run(root, "ok", annual=0.10, excess=0.05, folds=4)
    rows = collect(root, 0.20, 0.0, 2)
    assert len(rows) == 1
    assert rows[0]["state"] == "ADMIT"
    assert rows[0]["bench_verdict"] == "FAIR"


def test_reject_bench_when_bench_too_strong(root: Path):
    # bench = (1.60)/(1.05)-1 = 52.4% -> BENCH-UP
    _write_run(root, "strong", annual=0.60, excess=0.05, folds=4)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["state"] == "REJECT:bench"
    assert rows[0]["bench_verdict"] == "BENCH-UP"


def test_reject_bench_when_bench_negative(root: Path):
    # bench = (0.80)/(1.05)-1 = -23.8% -> BENCH-DN
    _write_run(root, "down", annual=-0.20, excess=0.05, folds=4)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["state"] == "REJECT:bench"
    assert rows[0]["bench_verdict"] == "BENCH-DN"


def test_reject_folds_when_single_fold(root: Path):
    _write_run(root, "one_fold", annual=0.10, excess=0.05, folds=1)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["state"] == "REJECT:folds"


def test_reject_both_when_neither_passes(root: Path):
    _write_run(root, "both_bad", annual=0.60, excess=0.05, folds=1)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["state"] == "REJECT:both"


# ── 折数字段 ────────────────────────────────────────────────────────────

def test_folds_missing_is_not_admitted(root: Path):
    """folds 缺失必须判「折数不足」，不能因为「没传」就默认通过（缺陷 BI 类比）。"""
    _write_run(root, "no_folds", annual=0.10, excess=0.05, folds=None)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["folds"] is None
    assert rows[0]["state"] == "REJECT:folds"


def test_folds_bool_is_rejected():
    """`True` 是 int 的子类，不能被当成 folds=1 之外的东西。"""
    assert _folds({"folds": True}) is None
    assert _folds({"folds": False}) is None


def test_folds_int_like_float_is_accepted():
    assert _folds({"folds": 4.0}) == 4
    assert isinstance(_folds({"folds": 4.0}), int)


def test_folds_2d_list_is_rejected():
    """`fold_metrics` 才是列表，`folds` 是数量；误传列表时不能崩。"""
    assert _folds({"folds": [{"ic": 0.1}, {"ic": 0.2}]}) is None


def test_default_min_folds_is_2():
    """下限是 2 不是 3：3 折会把干净池从 23 砍到 5（docs §50.3）。"""
    assert DEFAULT_MIN_FOLDS == 2


def test_min_folds_3_shrinks_pool(root: Path):
    for i, nf in enumerate([2, 3, 4]):
        _write_run(root, f"r{i}", annual=0.10 + i * 0.01, excess=0.05, folds=nf)
    ids2 = admitted_run_ids(root, min_folds=2)
    ids3 = admitted_run_ids(root, min_folds=3)
    assert ids2 == {"r0", "r1", "r2"}
    assert ids3 == {"r1", "r2"}


# ── 基准反推 ────────────────────────────────────────────────────────────

def test_bench_derived_when_bench_metrics_absent(root: Path):
    """老 run 没有 `gate.bench_metrics`，必须能用恒等式反推出同一结果。"""
    _write_run(root, "derived", annual=0.10, excess=0.05, folds=4, bench=None)
    # 恒等式: 1+bench = (1+annual)/(1+excess)
    _write_run(root, "stored", annual=0.10, excess=0.05, folds=4, bench=1.10 / 1.05 - 1.0)
    rows = {r["run"]: r for r in collect(root, 0.20, 0.0, 2)}
    assert rows["derived"]["bench"] == pytest.approx(rows["stored"]["bench"], abs=1e-9)
    assert rows["derived"]["state"] == "ADMIT"


def test_zero_denominator_does_not_crash(root: Path):
    """excess = -1 时 1+excess = 0，反推要返回 None 而不是抛 ZeroDivisionError。"""
    _write_run(root, "zero", annual=0.10, excess=-1.0, folds=4)
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["bench"] is None
    assert rows[0]["bench_verdict"] == "UNKNOWN"
    assert rows[0]["state"] == "REJECT:bench"


# ── 关闭的 gate 不参与 ─────────────────────────────────────────────────

def test_disabled_gate_is_skipped(root: Path):
    _write_run(root, "off", enabled=False, folds=4)
    assert collect(root, 0.20, 0.0, 2) == []


# ── 毛 alpha 估算 ──────────────────────────────────────────────────────

def test_gross_alpha_uses_rebalance_count_not_daily():
    """`avg_daily_turnover` 是每期单边换手（缺陷 BN），成本必须乘年调仓次数。"""
    # weekly: 0.50 * 0.0015 * 52 = 0.039
    assert _gross_alpha(0.05, 0.50, "weekly") == pytest.approx(0.05 + 0.039)
    # daily: 0.20 * 0.0015 * 244 = 0.0732
    assert _gross_alpha(0.05, 0.20, "daily") == pytest.approx(0.05 + 0.0732)
    # monthly: 0.50 * 0.0015 * 12 = 0.009
    assert _gross_alpha(0.05, 0.50, "monthly") == pytest.approx(0.05 + 0.009)


def test_gross_alpha_none_when_turnover_missing():
    assert _gross_alpha(0.05, None, "weekly") is None


def test_gross_alpha_unknown_freq_falls_back_to_weekly():
    assert _gross_alpha(0.05, 0.50, "hourly") == pytest.approx(_gross_alpha(0.05, 0.50, "weekly"))


# ── 窗口集中度统计所需字段 ─────────────────────────────────────────────

def test_window_field_is_populated(root: Path):
    """`gate.ruler` 在历史 report 里是空 {}，窗口只能从 `gate.window` 取（缺陷 CE）。"""
    _write_run(root, "w", window=("2025-01-27", "2026-09-11"))
    rows = collect(root, 0.20, 0.0, 2)
    assert rows[0]["window"] == "2025-01-27~2026-09-11"
