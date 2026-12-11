"""推理侧融合权重的「名义 vs 实际生效」读数（缺陷 OA，docs §70.266）。

背景：``model_card.json`` 里的 ``blend_effective_weights`` 来自**最后一折训练 OOS
窗口**，描述的是训练折不是部署对象（纪律 340）。推理面板的逐腿覆盖与训练窗口不同，
两个数会不相等——本次把这件事变成随 pred 落盘的读数，而不是靠人去推断。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.serve import (
    _blend_with_diag,
    blend_group_scores_fixed,
)

ROOT = Path(__file__).resolve().parents[1]
SERVE_SRC = (ROOT / "alphaagent" / "factor" / "stacking" / "serve.py").read_text(
    encoding="utf-8"
)
PREDICT_SRC = (ROOT / "scripts" / "predict_ml_composite.py").read_text(encoding="utf-8")


def _dates(n: int = 6) -> pd.DatetimeIndex:
    return pd.bdate_range("2025-01-02", periods=n)


def _three_legs(n_days: int = 6, n_codes: int = 8, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = _dates(n_days)
    leg_dates = np.repeat(dates.to_numpy(), n_codes)
    scores = {
        k: rng.normal(size=n_days * n_codes).astype(np.float64)
        for k in ("1d", "5d", "20d")
    }
    weights = {"1d": 0.370096, "5d": 0.373389, "20d": 0.256515}
    return scores, weights, leg_dates


def test_all_legs_present_effective_equals_nominal():
    scores, weights, dates = _three_legs()
    diag: dict = {}
    blend_group_scores_fixed(scores, weights, dates, diag=diag)

    assert diag["n_days"] == 6
    assert diag["n_days_no_leg"] == 0
    for k, w in weights.items():
        assert diag["effective_weights"][k] == pytest.approx(w, abs=1e-6)
        assert diag["leg_days_contributing"][k] == 6
    assert sum(diag["effective_weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert diag["zero_weight_legs"] == []


def test_missing_leg_days_shift_effective_weights():
    """一条腿在部分日子全 NaN：权重不进分母 ⇒ 生效份额下降、其余腿被放大。"""
    scores, weights, dates = _three_legs()
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    missing_days = np.unique(date_np)[:3]
    scores["20d"] = np.where(np.isin(date_np, missing_days), np.nan, scores["20d"])

    diag: dict = {}
    blended = blend_group_scores_fixed(scores, weights, dates, diag=diag)

    eff = diag["effective_weights"]
    assert eff["20d"] < weights["20d"] - 0.05          # 明显下降
    assert eff["1d"] > weights["1d"]                   # 其余腿被放大
    assert eff["5d"] > weights["5d"]
    assert sum(eff.values()) == pytest.approx(1.0, abs=1e-6)
    assert diag["leg_days_contributing"]["20d"] == 3
    assert diag["leg_days_contributing"]["1d"] == 6
    # 有分数的那几天仍然出分
    assert np.isfinite(blended).sum() == len(blended)


def test_zero_weight_leg_is_named_not_silent():
    scores, weights, dates = _three_legs()
    weights = {"1d": 0.5, "5d": 0.5, "20d": 0.0}
    diag: dict = {}
    blend_group_scores_fixed(scores, weights, dates, diag=diag)
    assert diag["zero_weight_legs"] == ["20d"]
    assert diag["leg_days_contributing"]["20d"] == 0
    assert diag["effective_weights"]["20d"] == pytest.approx(0.0, abs=1e-12)


def test_blend_values_unchanged_by_diag():
    """加读数不许改融合值：带 diag 与不带 diag 逐位相同（旧口径等价性锁）。"""
    scores, weights, dates = _three_legs()
    plain = blend_group_scores_fixed(scores, weights, dates)
    diag: dict = {}
    with_diag = blend_group_scores_fixed(scores, weights, dates, diag=diag)
    assert np.array_equal(
        np.nan_to_num(plain, nan=-1.0), np.nan_to_num(with_diag, nan=-1.0)
    )

    # 与旧实现的手写公式对撞（不只自比）
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    from alphaagent.factor.stacking.groups import daily_zscore

    num = np.zeros(len(date_np))
    den = np.zeros(len(date_np))
    for k, s in scores.items():
        z = daily_zscore(np.asarray(s, dtype=np.float64), date_np)
        finite = np.isfinite(z)
        num += np.where(finite, z * weights[k], 0.0)
        den += np.where(finite, weights[k], 0.0)
    ok = den > 1e-12
    expect = np.where(ok, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
    assert np.array_equal(
        np.nan_to_num(expect, nan=-1.0), np.nan_to_num(plain, nan=-1.0)
    )


def test_all_legs_missing_reports_no_leg_days():
    scores, weights, dates = _three_legs()
    for k in scores:
        scores[k] = np.full_like(scores[k], np.nan)
    diag: dict = {}
    blended = blend_group_scores_fixed(scores, weights, dates, diag=diag)
    assert diag["n_days"] == 0
    assert diag["n_days_no_leg"] == 6
    assert np.isnan(blended).all()
    # 没测到不许写成 0.0（三态：None 与 0.0 不同形）
    assert all(v == pytest.approx(0.0) for v in diag["effective_weights"].values())


def test_diag_note_says_card_has_different_window():
    scores, weights, dates = _three_legs()
    diag: dict = {}
    blend_group_scores_fixed(scores, weights, dates, diag=diag)
    assert "model_card.json" in diag["note"]
    assert "部署对象" in diag["note"]


def test_predict_served_forwards_diag():
    """结构锁：推理函数必须把 diag 透给融合（否则落盘的仍是名义权重）。"""
    body = SERVE_SRC.split("def predict_served(")[1].split("\ndef ")[0]
    assert "diag: dict | None = None" in body
    assert "diag=diag" in body
    assert "实际生效" in body


def test_blend_with_diag_is_single_implementation():
    """结构锁：融合的加权归一只有一处累加（改一处就够，不会两份口径）。"""
    assert SERVE_SRC.count("num += np.where(finite, z * w, 0.0)") == 1
    assert SERVE_SRC.count("den += np.where(finite, w, 0.0)") == 1


def _load_predict_module():
    path = ROOT / "scripts" / "predict_ml_composite.py"
    spec = importlib.util.spec_from_file_location("_predict_ml_composite_oa", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Served:
    def __init__(self, weights: dict[str, float]):
        self.blend_weights = weights

    def group_keys(self):
        return sorted(self.blend_weights)


def test_report_blend_diag_prints_warning_on_mismatch(capsys):
    mod = _load_predict_module()
    served = _Served({"1d": 0.37, "5d": 0.37, "20d": 0.26})
    diag = {
        "nominal_weights": {"1d": 0.45, "5d": 0.45, "20d": 0.10},
        "effective_weights": {"1d": 0.50, "5d": 0.50, "20d": 0.0},
        "n_days": 10,
        "n_days_no_leg": 0,
    }
    off = mod._report_blend_diag(diag, served)
    assert off == ["20d"]
    err = capsys.readouterr().err
    assert "告警" in err and "20d" in err and "部署对象" in err


def test_report_blend_diag_silent_when_close(capsys):
    mod = _load_predict_module()
    served = _Served({"1d": 0.5, "5d": 0.5})
    diag = {
        "nominal_weights": {"1d": 0.5, "5d": 0.5},
        "effective_weights": {"1d": 0.51, "5d": 0.49},
        "n_days": 10,
        "n_days_no_leg": 0,
    }
    assert mod._report_blend_diag(diag, served) == []
    assert "告警" not in capsys.readouterr().err


def test_report_blend_diag_handles_empty():
    mod = _load_predict_module()
    served = _Served({"1d": 1.0})
    assert mod._report_blend_diag({}, served) == []
    assert mod._report_blend_diag({"n_days": 0, "nominal_weights": {"1d": 1.0}}, served) == []


def test_predict_script_writes_diag_sidecar():
    """结构锁：部署读数必须落盘（只印在控制台里等于没留证据）。"""
    assert "_blend_diag.json" in PREDICT_SRC
    assert "weights_off_nominal" in PREDICT_SRC
    assert "blend_effective_weights" in PREDICT_SRC
