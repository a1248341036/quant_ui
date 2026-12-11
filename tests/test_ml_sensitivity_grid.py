# -*- coding: utf-8 -*-
"""`train_ml_composite` 的超参敏感性网格接线（P0-5 / §70.241）。

守三件事：
1. 各臂净值 → (T,M) 矩阵的读法对（`date` 作列、作索引两种落盘形状都认）；
2. 表与 PBO **同一个矩阵**（M 不一致直接抛，不许两份口径）；
3. 单臂失败不许静默——要留名、要影响「够不够 2 臂」的判定。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_TMC_PATH = ROOT / "scripts" / "train_ml_composite.py"


@pytest.fixture(scope="module")
def tmc():
    spec = importlib.util.spec_from_file_location("tmc_sensitivity_under_test", _TMC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_nav(path, *, mode="index", n=80, seed=0, drift=0.001):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    r = rng.normal(drift, 0.01, n)
    b = rng.normal(drift * 0.5, 0.008, n)
    nav = pd.DataFrame({"nav": np.cumprod(1 + r), "bench": np.cumprod(1 + b)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "index":
        nav.index = pd.Index(dates, name="date")
        nav.to_parquet(path)
    else:
        nav = nav.assign(date=dates)[["date", "nav", "bench"]]
        nav.to_parquet(path)


def test_parse_csv_dedups_and_keeps_order(tmc):
    assert tmc._parse_csv("5, 10;20", int) == [5, 10, 20]
    assert tmc._parse_csv("0.20,0.25,0.20", float) == [0.20, 0.25]
    assert tmc._parse_csv("", int) == []
    assert tmc._parse_csv(None, float) == []


def test_excess_series_accepts_both_parquet_layouts(tmc, tmp_path):
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    _write_nav(a, mode="index")
    _write_nav(b, mode="column")
    sa = tmc._excess_returns_from_nav(a)
    sb = tmc._excess_returns_from_nav(b)
    assert len(sa) == len(sb) == 79          # 首期无 pct_change
    assert np.allclose(sa.to_numpy(), sb.to_numpy())


def test_excess_series_is_nav_minus_bench(tmc, tmp_path):
    path = tmp_path / "c.parquet"
    dates = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame({"nav": [1.0, 1.10, 1.21], "bench": [1.0, 1.00, 1.00]},
                      index=pd.Index(dates, name="date"))
    df.to_parquet(path)
    got = tmc._excess_returns_from_nav(path)
    assert np.allclose(got.to_numpy(), [0.10, 0.10])


def _patch_engine(monkeypatch, spec_per_arm):
    """把 `run_engine_gate` 换成立即落盘假净值的桩（每个臂用不同 drift）。"""
    import alphaagent.factor.mining.engine_gate as eg

    calls = []

    def fake(panel, scores, *, val_start, val_end, policy, ruler_source, ruler_extra,
             nav_out_path, n_folds):
        arm = ruler_extra["sensitivity_arm"]
        calls.append({"arm": arm, "policy": dict(policy), "ruler_source": ruler_source,
                      "n_folds": n_folds, "val": (val_start, val_end)})
        if arm in spec_per_arm.get("fail", set()):
            raise RuntimeError("模拟臂失败")
        _write_nav(nav_out_path, seed=len(calls), drift=spec_per_arm["drift"][arm])
        return {"enabled": True, "passed": True, "metrics": {"excess_annual": None,
                                                            "excess_sharpe": None}}

    monkeypatch.setattr(eg, "run_engine_gate", fake)
    return calls


def test_grid_builds_one_matrix_for_table_and_pbo(tmc, monkeypatch, tmp_path):
    arms = {"n5": 0.0012, "n10": 0.0008, "n20": 0.0004}
    calls = _patch_engine(monkeypatch, {"drift": arms})
    table = tmc.run_sensitivity_grid(
        panel=None, scores=None, val_start="2024-01-01", val_end="2024-12-31",
        base_policy={"top_n": 10, "freq": "daily", "no_trade_band": 0.25},
        out_dir=tmp_path, top_ns=[5, 10, 20], bands=[], fold_diag={"effective": 2})
    assert [c["arm"] for c in calls] == ["n5", "n10", "n20"]
    assert all(c["ruler_source"] == "ml_sensitivity" for c in calls)
    assert all(c["policy"]["selection_mode"] == "top_n" for c in calls)
    assert table["n_arms"] == 3
    assert table["pbo"]["n_strategies"] == 3          # 同一个矩阵，一份口径
    assert table["n_arms_matches_pbo"] is True
    assert table["best"]["arm"] == "n5"               # drift 最大 ⇒ 夏普最高
    assert table["worst"]["arm"] == "n20"
    assert table["arm_failures"] == []
    assert (tmp_path / "sensitivity" / "sensitivity.json").exists()
    # bands 为空 ⇒ 不覆盖 no_trade_band（沿用 base_policy）
    assert all("no_trade_band" not in c["policy"] or c["policy"]["no_trade_band"] == 0.25
               for c in calls)


def test_grid_band_override_only_when_given(tmc, monkeypatch, tmp_path):
    calls = _patch_engine(monkeypatch, {"drift": {"n5_b0.20": 0.001, "n5_b0.30": 0.0005}})
    table = tmc.run_sensitivity_grid(
        panel=None, scores=None, val_start="2024-01-01", val_end="2024-12-31",
        base_policy={"top_n": 10, "no_trade_band": 0.25}, out_dir=tmp_path,
        top_ns=[5], bands=[0.20, 0.30], fold_diag={"effective": 1})
    assert {c["arm"] for c in calls} == {"n5_b0.20", "n5_b0.30"}
    assert [c["policy"]["no_trade_band"] for c in calls] == [0.20, 0.30]
    assert table["n_arms"] == 2


def test_failed_arm_is_recorded_and_blocks_table(tmc, monkeypatch, tmp_path):
    _patch_engine(monkeypatch, {"drift": {"n5": 0.001, "n10": 0.0005}, "fail": {"n10"}})
    table = tmc.run_sensitivity_grid(
        panel=None, scores=None, val_start="2024-01-01", val_end="2024-12-31",
        base_policy={"top_n": 10}, out_dir=tmp_path, top_ns=[5, 10], bands=[],
        fold_diag={"effective": 1})
    assert table["n_arms"] == 1
    assert table["pbo"] is None
    assert len(table["arm_failures"]) == 1
    assert table["arm_failures"][0]["arm"] == "n10"
    assert "≥2" in table["note"] or "不可算" in table["note"]
