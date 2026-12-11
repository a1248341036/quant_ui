# -*- coding: utf-8 -*-
"""逐日 IC 序列落盘（缺陷 NH 欠账，docs §70.245）。

NH 把 `z` 换成 Bartlett-HAC 之后，存量 run 的新 `z` **不可回算**：`oos_pool.parquet`
只有分数没有标签，复核要另取面板标签，而重新成组会改变参与天数（同一批分数 361 天 vs
307 天）⇒「回算的 z」与「run 里记的 z」不是同一个量。

§70.245 的处置是把 `ic_significance` 的**输入**（逐日 IC 序列）落成
`oos_pool_ic.parquet`。本文件的断言守三件事：

1. **同源**：落盘序列重建出来的 `ic_significance` 与 `_pool_ic` 逐位相同——落盘对象与
   报出来的 `z` 必须是同一个量（纪律 258：不许两份实现）。
2. **可审计**：`scripts/recompute_ic_significance.py` 从落盘文件回算能对上 `report.json`；
   缺文件 / 缺 `label_days` 时必须判「口径未知」而不是猜一个数。
3. **天数差异有据**：`n_codes` 随序列走——「某天少了」到底是成组门槛剔掉的，还是本来
   没有标签，读的人必须能自己判。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.dataset import ic_significance

ROOT = Path(__file__).resolve().parent.parent
_TMC_PATH = ROOT / "scripts" / "train_ml_composite.py"
_RECALC_PATH = ROOT / "scripts" / "recompute_ic_significance.py"


@pytest.fixture(scope="module")
def tmc():
    spec = importlib.util.spec_from_file_location("tmc_ic_series_under_test", _TMC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def recalc():
    spec = importlib.util.spec_from_file_location("recalc_ic_under_test", _RECALC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ 夹具


class _Fixture:
    """两折玩具池：30 天 × 20 票，fold 0 取前 20 天、fold 1 取后 10 天。"""

    def __init__(self, *, horizon: int = 5, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.n_days, self.n_codes = 30, 20
        days = pd.bdate_range("2024-01-01", periods=self.n_days)
        self.dts = np.repeat(days.to_numpy(), self.n_codes)
        n = self.dts.size
        self.values = rng.normal(size=n)
        self.label = 0.6 * self.values + rng.normal(size=n) * 0.8
        self.horizon = horizon

        fold0 = np.arange(0, 20 * self.n_codes)
        fold1 = np.arange(20 * self.n_codes, n)
        self.pool = pd.DataFrame({
            "date": self.dts[np.concatenate([fold0, fold1])],
            "code": [f"{i % self.n_codes:06d}" for i in range(n)],
            "score": self.values[np.concatenate([fold0, fold1])],
            "fold_id": np.concatenate([np.zeros(len(fold0), dtype=int),
                                       np.ones(len(fold1), dtype=int)]),
            "is_oos": True,
            "train_end": pd.Timestamp("2023-12-01"),
            "gap_days": 20,
            "row_pos": np.concatenate([fold0, fold1]).astype(np.int64),
        })
        self.mask = np.zeros(n, dtype=bool)
        self.mask[self.pool["row_pos"].to_numpy()] = True


# ------------------------------------------------------------------ 同源


def test_frame_reproduces_pooled_ic_exactly(tmc) -> None:
    f = _Fixture()
    frame = tmc.oos_pool_ic_frame(f.pool, f.mask, f.values, f.label, f.dts)
    assert frame is not None
    pooled = frame[frame["fold_id"] < 0].sort_values("date")
    series = pd.Series(pooled["ic"].to_numpy(dtype=float),
                       index=pd.DatetimeIndex(pooled["date"]))
    recomputed = ic_significance(series, horizon_days=f.horizon)
    reported = tmc._pool_ic(f.values, f.label, f.dts, f.mask, horizon_days=f.horizon)

    for key in ("ic_mean", "ic_std", "ic_ir", "n_days", "z", "z_iid",
                "variance_inflation", "autocorr_lag1"):
        assert recomputed[key] == pytest.approx(reported[key], rel=0.0, abs=1e-12), key


def test_per_fold_rows_match_fold_summary(tmc) -> None:
    f = _Fixture()
    frame = tmc.oos_pool_ic_frame(f.pool, f.mask, f.values, f.label, f.dts)
    summary = tmc.oos_pool_summary(f.pool, f.mask, f.values, f.label, f.dts,
                                   horizon_days=f.horizon)
    for row in summary["folds"]:
        fid = row["fold_id"]
        sub = frame[frame["fold_id"] == fid].sort_values("date")
        series = pd.Series(sub["ic"].to_numpy(dtype=float),
                           index=pd.DatetimeIndex(sub["date"]))
        sig = ic_significance(series, horizon_days=f.horizon)
        assert sig["ic_mean"] == pytest.approx(row["ic_mean"], rel=0.0, abs=1e-12)
        assert sig["z"] == pytest.approx(row["z"], rel=0.0, abs=1e-12)
        assert sig["n_days"] == row["n_days"]


def test_pooled_rows_cover_all_fold_days(tmc) -> None:
    f = _Fixture()
    frame = tmc.oos_pool_ic_frame(f.pool, f.mask, f.values, f.label, f.dts)
    pooled_days = set(pd.DatetimeIndex(frame.loc[frame["fold_id"] < 0, "date"]))
    fold_days = set(pd.DatetimeIndex(frame.loc[frame["fold_id"] >= 0, "date"]))
    assert pooled_days == fold_days
    assert len(pooled_days) == f.n_days


def test_n_codes_carries_group_size(tmc) -> None:
    f = _Fixture()
    frame = tmc.oos_pool_ic_frame(f.pool, f.mask, f.values, f.label, f.dts)
    pooled = frame[frame["fold_id"] < 0]
    assert (pooled["n_codes"] == f.n_codes).all()


def test_unlabeled_day_is_absent_not_zero(tmc) -> None:
    """某天标签全 NaN ⇒ 该天**不在**序列里，而不是带一个 ic=0 的行（纪律 243 同族）。"""
    f = _Fixture()
    label = f.label.copy()
    dropped_day = pd.Timestamp(f.dts[0])
    label[pd.DatetimeIndex(f.dts) == dropped_day] = np.nan
    frame = tmc.oos_pool_ic_frame(f.pool, f.mask, f.values, label, f.dts)
    assert dropped_day not in set(pd.DatetimeIndex(frame.loc[frame["fold_id"] < 0, "date"]))


def test_empty_pool_returns_none(tmc) -> None:
    f = _Fixture()
    assert tmc.oos_pool_ic_frame(None, f.mask, f.values, f.label, f.dts) is None
    assert tmc.oos_pool_ic_frame(f.pool, None, f.values, f.label, f.dts) is None
    empty = f.pool.iloc[:0]
    assert tmc.oos_pool_ic_frame(empty, f.mask, f.values, f.label, f.dts) is None


# ------------------------------------------------------------------ 落盘


def test_write_creates_parquet_with_expected_columns(tmc, tmp_path, capsys) -> None:
    f = _Fixture()
    frame = tmc._write_oos_pool_ic(f.pool, f.mask, f.values, f.label, f.dts, tmp_path)
    path = tmp_path / "oos_pool_ic.parquet"
    assert path.exists()
    back = pd.read_parquet(path)
    assert list(back.columns) == ["date", "fold_id", "ic", "n_codes", "n_used"]
    assert len(back) == len(frame)
    # `n_used`（缺陷 NU / §70.260）是真正参与 IC 的票数，`n_codes` 是它的上界
    assert (back["n_used"] <= back["n_codes"]).all()
    assert (back["n_used"] >= 3).all()
    out = capsys.readouterr().out
    assert "逐日 IC 序列" in out and "oos_pool_ic.parquet" in out


def test_write_prints_when_nothing_to_write(tmc, tmp_path, capsys) -> None:
    f = _Fixture()
    assert tmc._write_oos_pool_ic(None, f.mask, f.values, f.label, f.dts, tmp_path) is None
    assert not (tmp_path / "oos_pool_ic.parquet").exists()
    assert "无有效 OOS 行" in capsys.readouterr().out


# ------------------------------------------------------------------ 回算 CLI


def _make_run_dir(root: Path, tmc, fixture: _Fixture, *, tamper: bool = False,
                  label_days: int | None = None) -> Path:
    run = root / "20260101_000000"
    run.mkdir(parents=True, exist_ok=True)
    tmc._write_oos_pool_ic(fixture.pool, fixture.mask, fixture.values, fixture.label,
                           fixture.dts, run)
    summary = tmc.oos_pool_summary(fixture.pool, fixture.mask, fixture.values,
                                   fixture.label, fixture.dts, horizon_days=fixture.horizon)
    pooled = dict(summary["pooled_ic"])
    if tamper:
        pooled["z"] = pooled["z"] * 2.0
    report = {
        "label_days": fixture.horizon if label_days is None else label_days,
        "oos_pool": {"pooled_ic": pooled},
    }
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return run


def test_cli_recompute_matches_report(recalc, tmc, tmp_path, capsys) -> None:
    f = _Fixture()
    run = _make_run_dir(tmp_path, tmc, f)
    assert recalc.audit(run)["status"] == "ok"
    rc = recalc.main([str(run)])
    assert rc == 0
    assert "可审计" in capsys.readouterr().out


def test_cli_flags_mismatch(recalc, tmc, tmp_path) -> None:
    f = _Fixture()
    run = _make_run_dir(tmp_path, tmc, f, tamper=True)
    res = recalc.audit(run)
    assert res["status"] == "mismatch"
    assert "z" in res["diffs"]
    assert recalc.main([str(run)]) == 1


def test_cli_refuses_when_series_missing(recalc, tmc, tmp_path) -> None:
    f = _Fixture()
    run = _make_run_dir(tmp_path, tmc, f)
    (run / "oos_pool_ic.parquet").unlink()
    res = recalc.audit(run)
    assert res["status"] == "caliber_unknown"
    assert "§70.245" in res["reason"]
    assert recalc.main([str(run)]) == 2


def test_cli_refuses_without_label_days(recalc, tmc, tmp_path) -> None:
    f = _Fixture()
    run = _make_run_dir(tmp_path, tmc, f, label_days=0)
    res = recalc.audit(run)
    assert res["status"] == "caliber_unknown"
    assert "label_days" in res["reason"]
    assert recalc.main([str(run)]) == 2


def test_cli_all_summary_exit_code(recalc, tmc, tmp_path, monkeypatch, capsys) -> None:
    f = _Fixture()
    good = _make_run_dir(tmp_path, tmc, f)
    bad = tmp_path / "20260101_000001"
    bad.mkdir()
    monkeypatch.setattr(recalc, "RUNS_DIR", tmp_path)
    assert recalc.main(["--all"]) == 0
    out = capsys.readouterr().out
    assert "可审计 1" in out and "口径未知 1" in out
    assert good.exists() and bad.exists()


# ------------------------------------------------------------------ 结构锁


def test_single_definition_of_daily_ic_series() -> None:
    src = _TMC_PATH.read_text(encoding="utf-8")
    # 逐日 IC 只有两个出口：`_pool_daily_ic`（唯一实现）+ fused 预览（不走 OOS 池）
    # `daily_spearman_ic_with_width`（缺陷 NU / §70.260）替掉 `daily_spearman_ic`，
    # 因为它同时给出当日截面宽度——宽度与 IC 必须出自同一次计算，否则又变成两份口径
    assert src.count("daily_spearman_ic_with_width(") == 2
    assert src.count("daily_spearman_ic(") == 1  # 只剩 fused 预览那一处
    assert "daily_spearman_ic_with_width(" in src.split("def _pool_daily_ic(", 1)[1].split("\ndef ", 1)[0]
    # `_blended_oos_ic` 同样必须走带宽度出口（宽度读数要能随 oos_ic_blended 一起落盘）
    blended = src.split("def _blended_oos_ic(", 1)[1].split("\ndef ", 1)[0]
    assert "daily_spearman_ic_with_width(" in blended
    assert "widths=width" in blended
    # `_pool_ic` 必须委托、不许自己再算一遍序列
    body = src.split("def _pool_ic(", 1)[1].split("\ndef ", 1)[0]
    assert "daily_spearman_ic(" not in body
    assert "_pool_daily_ic(" in body
    assert "widths=width" in body
    # 落盘入口一处在库函数、两处在两个 report 分支
    assert src.count("_write_oos_pool_ic(") == 3
    assert src.count("oos_pool_ic_frame(") == 2
    # 两个分支的落盘与读数必须用**同一个标签数组**（分频 blended_label / 非分频 dataset.label）
    for tag in ("blended_label", "dataset.label"):
        assert f"_write_oos_pool_ic(oos_pool_df, oos_pool_mask, stacked, {tag}, dts, out_dir)" in src
        assert f"oos_pool_summary(oos_pool_df, oos_pool_mask, stacked, {tag}, dts," in src
    assert "\ufffd" not in src
