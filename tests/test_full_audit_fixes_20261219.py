# -*- coding: utf-8 -*-
"""2026-12-19 全仓静态审计修复与性能/内存优化回归测试。"""
from __future__ import annotations

import json
import sqlite3
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_missing_typing_imports_resolve():
    from alphaagent.dsl.core import operators
    from alphaagent.dsl import eval as dsl_eval
    from alphaagent.factor.mining.agent import agentscope_run

    assert "Optional" in typing.get_type_hints(operators.SMA) or operators.Optional is not None
    assert operators.Optional is not None
    assert hasattr(operators, "Optional")
    assert hasattr(dsl_eval, "Iterable")
    assert hasattr(agentscope_run, "Callable")
    assert "Callable" in str(typing.get_type_hints(agentscope_run._build_model)["usage_listener"])


def test_backtest_alpha_factors_handles_exception_without_name_error(monkeypatch):
    from backend.routers import backtest as bt_router
    import backend.alphaagent_service as aa_svc

    def _boom(**_kw):
        raise RuntimeError("boom_list_factors")

    monkeypatch.setattr(aa_svc, "list_factors", _boom)
    res = bt_router.alpha_factors(library="production")
    assert res["factors"] == []
    assert res["n_factors"] == 0
    assert "boom_list_factors" in res["error"]


def test_run_metrics_scorecard_populates_submit_review_counts(tmp_path: Path, monkeypatch):
    from alphaagent.factor.mining import run_metrics as rm
    from core import factor_categories as fc

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    (run_dir / "steps.log").write_text(
        "\n".join([
            "2026-12-19 00:00:01 | submit.start | f1",
            "2026-12-19 00:00:02 | submit.review | f1 | verdict=approve",
            "2026-12-19 00:00:03 | submit.review | f2 | verdict=revise",
            "2026-12-19 00:00:04 | submit.review | f3 | verdict=reject",
            "2026-12-19 00:00:05 | submit.review | f4 | verdict=none",
            "2026-12-19 00:00:06 | submit.review | f5 | verdict=approve",
        ]) + "\n",
        encoding="utf-8",
    )
    c_reg = tmp_path / "cand.json"
    p_reg = tmp_path / "prod.json"
    c_reg.write_text("{}", encoding="utf-8")
    p_reg.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(fc, "candidate_registry_path", lambda _mode: c_reg)
    monkeypatch.setattr(fc, "production_registry_path", lambda _mode: p_reg)

    sc = rm.generate_scorecard("run_001", run_dir)
    integrity = sc.get("integrity") or sc.get("ext", {}).get("integrity") or {}
    # 若 ext["integrity"] 位于顶层 integrity 或被合入 scorecard
    assert integrity.get("submit_review_approve_n") == 2
    assert integrity.get("submit_review_revise_n") == 1
    assert integrity.get("submit_review_reject_n") == 1
    assert integrity.get("submit_review_none_n") == 1


def test_memory_ingestion_record_edit_pattern_no_name_error(tmp_path: Path):
    from alphaagent.factor.mining.memory.ingestion import IngestionMixin
    from alphaagent.factor.mining.memory.expressions import _parse_expression_structure

    db_path = tmp_path / "mem.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE memory_entries (
            id TEXT PRIMARY KEY, expression TEXT, structure_fingerprint TEXT,
            operator_list_json TEXT, window_params_json TEXT, metrics_json TEXT
        )"""
    )
    conn.execute(
        """CREATE TABLE edit_patterns (
            id TEXT PRIMARY KEY, parent_expression TEXT, child_expression TEXT,
            parent_fingerprint TEXT, child_fingerprint TEXT, edit_type TEXT,
            edit_detail_json TEXT, parent_ic REAL, child_ic REAL, delta_ic REAL,
            parent_icir REAL, child_icir REAL, delta_icir REAL,
            verdict TEXT, confidence REAL, total_uses INTEGER,
            success_count INTEGER, vetoed INTEGER, family TEXT,
            parent_entry_id TEXT, child_entry_id TEXT,
            created_at TEXT, updated_at TEXT
        )"""
    )
    parent_expr = "TS_MEAN($close, 10)"
    child_expr = "TS_MEAN($close, 20)"
    conn.execute(
        "INSERT INTO memory_entries VALUES (?, ?, ?, ?, ?, ?)",
        ("p1", parent_expr, "fp1", "[]", "{}", json.dumps({"ic": 0.02, "icir": 0.3})),
    )
    conn.commit()
    conn.close()

    class _Dummy(IngestionMixin):
        def _open(self):
            c = sqlite3.connect(str(db_path))
            c.row_factory = sqlite3.Row
            return c

    child_struct = _parse_expression_structure(child_expr)
    pid = _Dummy()._record_edit_pattern_from_parent(
        parent_id="p1",
        child_id="c1",
        child_expression=child_expr,
        child_struct=child_struct,
        child_metrics={"ic": 0.035, "icir": 0.5},
    )
    # 不抛 NameError（_parse_expression_structure / classify_family 已导入）
    assert pid is None or isinstance(pid, str)


def test_dispatch_recommend_mrmr_preserves_zero_max_corr(monkeypatch):
    from alphaagent.factor.mining.tools._dispatch import _DispatchMixin
    from alphaagent.factor.stacking import dataset as ds_mod

    captured: dict = {}

    class _Tool(_DispatchMixin):
        pass

    monkeypatch.setattr(
        ds_mod, "collect_factor_entries",
        lambda **kw: [
            SimpleNamespace(name="f1", expr="$close", library="candidate"),
            SimpleNamespace(name="f2", expr="$volume", library="candidate"),
        ],
    )
    import alphaagent.factor.stacking as st_mod
    monkeypatch.setattr(st_mod, "collect_factor_entries", ds_mod.collect_factor_entries)

    def _fake_build(_panel, _entries, **kw):
        captured["max_corr"] = kw.get("max_corr")
        raise RuntimeError("stop_after_capture")

    monkeypatch.setattr(st_mod, "build_stacking_dataset", _fake_build)
    tool = _Tool()
    tool.session_id = "s1"
    tool.service = SimpleNamespace(sessions={"s1": SimpleNamespace(panel=pd.DataFrame({"close": [1.0, 2.0]}), ctx=SimpleNamespace(label_col="label_5d_close_to_close"))})

    with pytest.raises(RuntimeError, match="stop_after_capture"):
        tool._dispatch_recommend_mrmr_factors({"k": 5, "max_corr": 0.0})
    assert captured["max_corr"] == 0.0


def test_train_ml_composite_bad_screening_report_no_name_error(tmp_path: Path):
    import subprocess
    import sys

    bad_rep = tmp_path / "bad_screen.json"
    bad_rep.write_text(json.dumps({"rows": [{"wrong_key": "x"}]}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/train_ml_composite.py", "--screening-report", str(bad_rep), "--no-gate", "--no-write-pred"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 1
    assert "NameError" not in proc.stdout + proc.stderr
    assert "结构非法" in proc.stdout + proc.stderr


def test_fund_nav_vectorized_mdd_and_r2_parity():
    from core.engine.factors import build_factor_frames

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2023-01-01", periods=100)
    cols = ["F1", "F2", "F3", "F4"]
    px = pd.DataFrame(1.0 + np.cumsum(rng.normal(0.001, 0.015, (100, 4)), axis=0), index=dates, columns=cols)
    px.iloc[10:15, 1] = np.nan
    px.iloc[:, 3] = 1.0  # 常数序列 → ss_yy=0 → R² 应为 NaN
    am20 = pd.DataFrame(1.0, index=dates, columns=cols)
    turn20 = am20.copy()

    frames = build_factor_frames(px, am20, turn20, asset_type="fund_nav")

    # 对照参考实现：mdd20/mdd60
    ref_mdd20 = px.apply(lambda s: s / s.rolling(20, min_periods=1).max() - 1.0)
    ref_mdd60 = px.apply(lambda s: s / s.rolling(60, min_periods=1).max() - 1.0)
    pd.testing.assert_frame_equal(frames["mdd20"], ref_mdd20)
    pd.testing.assert_frame_equal(frames["mdd60"], ref_mdd60)

    # 对照参考实现：nav_stability (rolling R² w=60)
    w = 60
    x = np.arange(w, dtype=np.float64)
    xm = x.mean()
    xv = ((x - xm) ** 2).sum()

    def _ref_r2(win):
        if len(win) < w or np.isnan(win).any():
            return np.nan
        ym = win.mean()
        ss_xy = ((x - xm) * (win - ym)).sum()
        ss_yy = ((win - ym) ** 2).sum()
        return np.nan if ss_yy < 1e-12 else float((ss_xy ** 2) / (xv * ss_yy))

    ref_r2 = px.apply(lambda s: s.rolling(w, min_periods=w).apply(_ref_r2, raw=True))
    np.testing.assert_allclose(frames["nav_stability"].to_numpy(), ref_r2.to_numpy(), atol=1e-12, equal_nan=True)


def test_ffill_along_time_preserves_float32_and_values():
    from alphaagent.factor.stacking.dataset import _ffill_along_time

    dates = pd.bdate_range("2024-01-01", periods=5)
    insts = ["A", "B"]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    panel = pd.DataFrame(index=idx)
    arr = np.array([
        [np.nan, 1.0],
        [2.0, np.nan],
        [np.nan, np.nan],
        [4.0, 3.0],
        [np.nan, np.nan],
        [np.nan, np.nan],
        [np.nan, 5.0],
        [6.0, np.nan],
        [7.0, 8.0],
        [np.nan, np.nan],
    ], dtype=np.float32)
    out = _ffill_along_time(arr, panel)
    assert out.dtype == np.float32
    expected = pd.DataFrame(arr, index=idx).groupby(level="instrument", sort=False).ffill().to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(out, expected)


def test_wma_smooth_scores_vectorized_parity():
    from alphaagent.factor.stacking.serve import wma_smooth_scores

    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2024-01-01", periods=25)
    insts = ["A", "B", "C", "D"]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    panel = pd.DataFrame(index=idx)
    vals = rng.normal(size=len(idx)).astype(np.float64)
    vals[rng.random(len(idx)) < 0.2] = np.nan
    vals[5] = np.inf
    # D 列全 NaN
    vals[3::4] = np.nan

    win = 7
    actual = wma_smooth_scores(vals, panel, win)

    # 参考逐列 convolve 实现
    ser = pd.Series(vals, index=idx)
    wide = ser.unstack("instrument")
    wd = np.arange(win, 0, -1, dtype=np.float64)
    wd /= wd.sum()
    ref_cols = {}
    for col in wide.columns:
        v = wide[col].to_numpy(dtype=np.float64)
        m = np.isfinite(v)
        if not m.any():
            ref_cols[col] = v
            continue
        num = np.convolve(np.where(m, v, 0.0), wd, mode="full")[: len(v)]
        den = np.convolve(m.astype(np.float64), wd, mode="full")[: len(v)]
        sm = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
        sm[~m] = np.nan
        ref_cols[col] = sm
    ref_wide = pd.DataFrame(ref_cols, index=wide.index, columns=wide.columns)
    ref = ref_wide.stack(future_stack=True).reindex(idx).to_numpy(dtype=np.float32)

    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, ref, atol=1e-6, equal_nan=True)
