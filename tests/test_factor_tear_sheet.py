# -*- coding: utf-8 -*-
"""``alphaagent/factor/evaluation/tear_sheet.py`` 与 ``scripts/factor_tear_sheet.py`` 的回归。

全部合成数据（numpy / pandas 现造），**不读任何 parquet 面板、不加载面板缓存、不跑回测**。
覆盖点：
    · 单调因子的 ``monotonicity≈1`` 且 ``spread>0``；
    · 随机噪声因子的 ``|ic_mean|<0.05``；
    · 名数不足的期被**跳过并计入 dropped**（不是填 0）；
    · 缺市值列 ⇒ ``exposure is None`` 且 ``exposure_missing`` 非空；
    · ``quantiles=10`` 撞上小样本 / 大量并列时 ``duplicates="drop"`` 不抛；
    · ``label_days`` 只经 ``ic_significance(horizon_days=...)`` 生效（monkeypatch 捕获参数），
      且模块里没有第二份 ``mean/std·√n``；
    · 返回值可 ``json.dumps``（无 numpy 标量）；
    · ``turnover`` 的成分重叠在「两期完全相同」为 1.0、「完全不重叠」为 0.0；
    · CLI 缺 ``--panel-cache`` 文件时退出码 2，正样本跑通并落 JSON。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

import alphaagent.factor.evaluation.tear_sheet as ts  # noqa: E402
from alphaagent.factor.stacking.dataset import ic_significance  # noqa: E402


# --------------------------------------------------------------------------- #
# 合成数据
# --------------------------------------------------------------------------- #
def _make_frame(
    *,
    n_dates: int = 30,
    n_names: int = 40,
    seed: int = 0,
    monotone: bool = True,
    extra_cols: bool = False,
) -> pd.DataFrame:
    """造一张长表：单调因子的前向收益严格随因子排名上升；噪声因子两者独立。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{i:06d}" for i in range(1, n_names + 1)]
    frames = []
    for d in dates:
        f = rng.normal(size=n_names)
        if monotone:
            ret = pd.Series(f).rank(pct=True).to_numpy() * 0.04
        else:
            ret = rng.normal(size=n_names) * 0.04
        rec = {"trade_date": d, "ts_code": codes, "factor": f, "fwd_ret": ret}
        if extra_cols:
            rec["industry_sw_l1"] = [f"IND{(i % 4) + 1}" for i in range(n_names)]
            rec["tot_cap"] = 10.0 ** (9.0 + 0.1 * np.arange(n_names) + 0.02 * len(frames))
        frames.append(pd.DataFrame(rec))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# 1. 单调因子
# --------------------------------------------------------------------------- #
def test_monotone_factor_has_unit_monotonicity_and_positive_spread() -> None:
    res = ts.factor_tear_sheet(_make_frame(monotone=True), label_days=1, min_names=10)
    assert res["monotonicity"] == pytest.approx(1.0, abs=1e-9)
    assert res["spread"]["top_minus_bottom"]["mean"] > 0
    means = [res["quantile_returns"][k]["mean"] for k in sorted(res["quantile_returns"])]
    assert means == sorted(means)  # 分位均值严格随因子值上升
    assert res["spread"]["top_minus_middle"]["mean"] > 0


# --------------------------------------------------------------------------- #
# 2. 噪声因子没有 IC
# --------------------------------------------------------------------------- #
def test_noise_factor_ic_is_near_zero() -> None:
    res = ts.factor_tear_sheet(
        _make_frame(n_names=80, n_dates=40, seed=7, monotone=False),
        label_days=1,
        min_names=10,
    )
    assert abs(res["ic"]["ic_mean"]) < 0.05
    assert res["ic"]["n_days"] == 40
    # 噪声因子的单调性不该是 1
    assert abs(res["monotonicity"]) < 0.95


# --------------------------------------------------------------------------- #
# 3. 名数不足的期被跳过并记账（缺失 ≠ 零）
# --------------------------------------------------------------------------- #
def test_short_periods_are_dropped_not_zero_filled() -> None:
    full = _make_frame(n_dates=10, n_names=40, seed=3)
    thin_dates = pd.bdate_range("2024-06-03", periods=4)
    thin = []
    for d in thin_dates:
        thin.append(
            pd.DataFrame(
                {
                    "trade_date": d,
                    "ts_code": [f"{i:06d}" for i in range(1, 6)],  # 每期只有 5 只
                    "factor": np.linspace(-1, 1, 5),
                    "fwd_ret": np.linspace(-1, 1, 5) * 0.01,
                }
            )
        )
    df = pd.concat([full, *thin], ignore_index=True)

    res = ts.factor_tear_sheet(df, label_days=1, min_names=20)
    meta = res["meta"]
    assert meta["dropped_periods"] == 4
    assert meta["dropped_rows"] == 20  # 4 期 × 5 行，不是 0
    assert meta["n_dates"] == 10  # 只有名数够的期参与
    for block in res["quantile_returns"].values():
        assert block["n_dates"] == 10
        assert block["mean"] is not None
    # 被跳过的期不许以 0 出现在任何分位里
    assert all(
        abs(b["mean"]) > 1e-12 for b in res["quantile_returns"].values()
    )


def test_all_periods_dropped_yields_none_not_zero() -> None:
    df = _make_frame(n_dates=3, n_names=5, seed=1)
    res = ts.factor_tear_sheet(df, label_days=1, min_names=50)
    assert res["meta"]["n_dates"] == 0
    assert res["meta"]["dropped_periods"] == 3
    assert res["quantile_returns"] == {}
    assert res["monotonicity"] is None
    assert res["spread"]["top_minus_bottom"]["mean"] is None
    assert res["spread"]["top_minus_bottom"]["t_hac"] is None
    assert res["ic"]["ic_mean"] is None
    assert res["turnover"]["membership_overlap_mean"] is None


# --------------------------------------------------------------------------- #
# 4. 暴露：缺列给 None + exposure_missing（不给半张画像）
# --------------------------------------------------------------------------- #
def test_exposure_is_none_when_cap_columns_missing() -> None:
    df = _make_frame(n_dates=5, n_names=30, seed=2)
    df["industry_sw_l1"] = ["IND1"] * len(df)  # 有行业、没有市值列
    res = ts.factor_tear_sheet(df, label_days=1, min_names=10)
    assert res["exposure"] is None
    assert "tot_cap" in res["exposure_missing"]
    assert "float_cap" in res["exposure_missing"]
    assert res["exposure_missing"] == res["meta"]["exposure_missing"]
    assert res["exposure_missing"]  # 非空


def test_exposure_present_reports_industry_top3_and_log_cap() -> None:
    df = _make_frame(n_dates=6, n_names=40, seed=4, extra_cols=True)
    res = ts.factor_tear_sheet(df, label_days=1, min_names=10)
    ex = res["exposure"]
    assert ex is not None
    assert ex["exposure_missing"] == []
    assert ex["cap_column"] == "tot_cap"
    assert len(ex["by_quantile"]) >= 2
    for block in ex["by_quantile"].values():
        assert len(block["industry_top3"]) <= 3
        shares = [t["share"] for t in block["industry_top3"]]
        assert all(0.0 <= s <= 1.0 for s in shares)
        assert block["log_cap_mean"] is not None
        assert block["log_cap_median"] is not None


# --------------------------------------------------------------------------- #
# 5. quantiles=10 撞小样本 / 大量并列：duplicates="drop" 生效且不抛
# --------------------------------------------------------------------------- #
def test_qcut_duplicates_drop_survives_ties_and_small_samples() -> None:
    dates = pd.bdate_range("2024-03-01", periods=3)
    frames = []
    for d in dates:
        n = 12  # 名数少于分位档数
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": d,
                    "ts_code": [f"{i:06d}" for i in range(n)],
                    # 只有 3 个不同取值 ⇒ 大量并列
                    "factor": [-1.0] * 4 + [0.0] * 4 + [1.0] * 4,
                    "fwd_ret": np.linspace(-0.02, 0.02, n),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    res = ts.factor_tear_sheet(df, quantiles=10, label_days=1, min_names=2)
    assert isinstance(res, dict)
    assert res["meta"]["quantiles"] == 10
    # 并列把 10 档压到 ≤3 档：这是预期，不是异常
    assert 2 <= res["meta"]["n_quantile_bins"] <= 3
    assert res["meta"]["n_dates"] == 3


def test_constant_factor_period_is_dropped() -> None:
    dates = pd.bdate_range("2024-04-01", periods=4)
    frames = []
    for i, d in enumerate(dates):
        n = 30
        fac = np.zeros(n) if i < 2 else np.linspace(-1, 1, n)  # 前两期全并列
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": d,
                    "ts_code": [f"{j:06d}" for j in range(n)],
                    "factor": fac,
                    "fwd_ret": np.linspace(-0.01, 0.01, n),
                }
            )
        )
    res = ts.factor_tear_sheet(pd.concat(frames, ignore_index=True), label_days=1, min_names=10)
    assert res["meta"]["dropped_periods"] == 2
    assert res["meta"]["n_dates"] == 2


# --------------------------------------------------------------------------- #
# 6. label_days 只经 ic_significance(horizon_days=...) 生效；无第二份 sqrt(n)
# --------------------------------------------------------------------------- #
def test_label_days_only_flows_as_horizon_days(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    real = ts.ic_significance

    def spy(series, *, horizon_days=1):
        calls.append((int(horizon_days), int(len(pd.Series(series).dropna()))))
        return real(series, horizon_days=horizon_days)

    monkeypatch.setattr(ts, "ic_significance", spy)
    df = _make_frame(n_dates=8, n_names=30, seed=5)
    res = ts.factor_tear_sheet(df, quantiles=4, label_days=7, min_names=10)

    assert calls, "没有调用 ic_significance ⇒ 显著性走的是别的实现"
    assert all(h == 7 for h, _ in calls)
    # 分位 4 档 + spread 2 条 + IC 1 条 ⇒ 至少 7 次
    assert len(calls) >= 4 + 2 + 1
    assert res["ic"]["horizon_days"] == 7
    assert res["meta"]["label_days"] == 7


def test_no_second_implementation_of_iid_significance() -> None:
    src = (ROOT / "alphaagent" / "factor" / "evaluation" / "tear_sheet.py").read_text(
        encoding="utf-8"
    )
    assert "sqrt" not in src, "模块里出现 sqrt ⇒ 疑似第二份 mean/std·√n"
    # 只允许两处调用（分位块 / IC 块），都委托给同一个唯一实现
    assert src.count("sig = ic_significance(") == 2
    assert "daily_spearman_ic(" in src


def test_t_hac_equals_ic_significance_z() -> None:
    res = ts.factor_tear_sheet(
        _make_frame(n_dates=20, n_names=30, seed=6, monotone=False), label_days=5, min_names=10
    )
    series = pd.Series(
        dx["value"]
        for dx in res["spread"]["top_minus_bottom"]["series"]
        if dx["value"] is not None
    )
    assert len(series) == 20
    block = res["spread"]["top_minus_bottom"]
    assert block["t_hac"] is not None
    ref = ic_significance(series, horizon_days=5)["z"]
    assert block["t_hac"] == pytest.approx(ref, rel=1e-12)
    assert block["z_lags"] == 4  # lags = label_days - 1
    assert block["n_eff_overlap"] == pytest.approx(20 / 5)


def test_degenerate_series_gives_none_not_zero() -> None:
    """分位收益每期完全相同（标准差为 0）⇒ 分辨率无定义，给 None 不给 0。"""
    res = ts.factor_tear_sheet(_make_frame(n_dates=10, n_names=30, seed=2), label_days=1, min_names=10)
    for block in res["quantile_returns"].values():
        assert block["t_hac"] is None
        assert block["mean"] is not None


# --------------------------------------------------------------------------- #
# 7. JSON 可序列化（无 numpy 标量）
# --------------------------------------------------------------------------- #
def test_result_is_json_serializable_without_numpy_scalars() -> None:
    df = _make_frame(n_dates=6, n_names=30, seed=8, extra_cols=True)
    res = ts.factor_tear_sheet(df, label_days=3, min_names=10)
    text = json.dumps(res, ensure_ascii=False)  # numpy 标量会在这里直接抛
    assert json.loads(text)["meta"]["label_days"] == 3

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert isinstance(k, str)
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        else:
            assert not isinstance(obj, np.generic), f"numpy 标量泄漏: {type(obj)}"

    walk(res)


# --------------------------------------------------------------------------- #
# 8. turnover 的成分重叠定义
# --------------------------------------------------------------------------- #
def _two_period_frame(codes_a: list[str], codes_b: list[str], factors: list[float]) -> pd.DataFrame:
    d1, d2 = pd.bdate_range("2024-05-06", periods=2)
    rows = []
    for d, codes in ((d1, codes_a), (d2, codes_b)):
        rows.append(
            pd.DataFrame(
                {
                    "trade_date": d,
                    "ts_code": codes,
                    "factor": factors,
                    "fwd_ret": factors,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_turnover_overlap_is_one_for_identical_periods() -> None:
    n = 40
    codes = [f"{i:06d}" for i in range(n)]
    fac = np.linspace(-1, 1, n).tolist()
    res = ts.factor_tear_sheet(
        _two_period_frame(codes, codes, fac), quantiles=4, label_days=1, min_names=10
    )
    assert res["turnover"]["membership_overlap_n"] == 4
    assert res["turnover"]["membership_overlap_mean"] == pytest.approx(1.0)
    assert res["turnover"]["rank_autocorr_lag1_mean"] == pytest.approx(1.0)


def test_turnover_overlap_is_zero_for_disjoint_periods() -> None:
    n = 40
    codes_a = [f"{i:06d}" for i in range(n)]
    codes_b = [f"{i + 500:06d}" for i in range(n)]
    fac = np.linspace(-1, 1, n).tolist()
    res = ts.factor_tear_sheet(
        _two_period_frame(codes_a, codes_b, fac), quantiles=4, label_days=1, min_names=10
    )
    assert res["turnover"]["membership_overlap_n"] == 4
    assert res["turnover"]["membership_overlap_mean"] == pytest.approx(0.0)
    assert res["turnover"]["rank_autocorr_lag1_mean"] is None  # 无共同标的 ⇒ 不编造 0


# --------------------------------------------------------------------------- #
# 9. 契约键
# --------------------------------------------------------------------------- #
def test_required_keys_present() -> None:
    res = ts.factor_tear_sheet(_make_frame(n_dates=5, n_names=25, seed=9), label_days=2, min_names=5)
    for key in ("quantile_returns", "spread", "ic", "turnover", "exposure", "meta"):
        assert key in res
    for key in ("quantiles", "label_days", "n_dates", "n_rows", "dropped_rows", "horizon_note"):
        assert key in res["meta"]
    for key in ("ic_mean", "ic_ir", "z", "z_iid", "n_days", "n_eff_overlap"):
        assert key in res["ic"]
    block = res["quantile_returns"][sorted(res["quantile_returns"])[0]]
    for key in ("mean", "t_hac", "n_dates"):
        assert key in block


# --------------------------------------------------------------------------- #
# 10. CLI
# --------------------------------------------------------------------------- #
def _write_cli_fixtures(tmp: Path) -> tuple[Path, Path]:
    n_dates, n_names = 12, 40
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-07-01", periods=n_dates + 6)
    codes = [f"{i:06d}" for i in range(1, n_names + 1)]
    panel_rows, score_rows = [], []
    for d in dates:
        close = 10.0 + np.cumsum(rng.normal(scale=0.05, size=n_names))
        panel_rows.append(
            pd.DataFrame(
                {
                    "trade_date": d,
                    "ts_code": [f"{c}.SZ" for c in codes],
                    "close": close,
                    "tot_cap": close * 1e8,
                    "industry_sw_l1": [f"IND{(i % 3) + 1}" for i in range(n_names)],
                }
            )
        )
        score_rows.append(
            pd.DataFrame({"date": d, "code": codes, "score": rng.normal(size=n_names)})
        )
    panel = pd.concat(panel_rows, ignore_index=True)
    scores = pd.concat(score_rows, ignore_index=True)
    p_scores = tmp / "scores_small.parquet"
    p_panel = tmp / "panel_small.parquet"
    scores.to_parquet(p_scores, index=False)
    panel.to_parquet(p_panel, index=False)
    return p_scores, p_panel


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(
        {
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(ROOT),
            "MPLBACKEND": "Agg",
        }
    )
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "factor_tear_sheet.py"), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        env=env,
        timeout=300,
    )


def test_cli_missing_panel_cache_exits_2(tmp_path: Path) -> None:
    scores, _ = _write_cli_fixtures(tmp_path)
    proc = _run_cli(
        [
            "--scores",
            str(scores),
            "--panel-cache",
            str(tmp_path / "不存在_panel.parquet"),
            "--out",
            str(tmp_path / "ts.json"),
        ]
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "面板缓存不存在" in proc.stdout
    assert not (tmp_path / "ts.json").exists()


def test_cli_smoke_writes_json_and_prints_table(tmp_path: Path) -> None:
    scores, panel = _write_cli_fixtures(tmp_path)
    out = tmp_path / "ts.json"
    proc = _run_cli(
        [
            "--scores",
            str(scores),
            "--panel-cache",
            str(panel),
            "--label-days",
            "2",
            "--quantiles",
            "3",
            "--min-names",
            "10",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["meta"]["quantiles"] == 3
    assert payload["meta"]["n_dates"] > 0
    assert "t_hac" in proc.stdout and "n_dates" in proc.stdout
    # 重叠标签口径必须写进 JSON 与屏上
    assert "重叠" in payload["meta"]["horizon_note"]
    assert "重叠" in proc.stdout
