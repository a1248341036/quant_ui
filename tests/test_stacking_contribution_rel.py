# -*- coding: utf-8 -*-
"""置换贡献的三态与比值读法（§70.268，缺陷 OC）。

修前两处病：①置换后一天 IC 都没测出时 `drops = base_ic - 0.0`，等于宣布「这个因子贡献了
组合全部 IC」，聚合侧再把缺值写成 `ic_drop = 0.0`（没测到 = 零贡献）；②`ic_drop_rel` 的
分母 `base_ic` 从不落盘，守卫只有 `abs(base_ic) > 1e-12` ⇒ 分母 0.004 时比值能到 6.37
（「该因子驱动了 637% 的组合 IC」）。修后：缺值保持 `None`、`base_ic` 随比值下发、
可读性由 `ic_drop_rel_usable` + `rel_note` 三态决定，**数值本身逐位不变**。
"""

import math

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.model import (
    CONTRIB_REL_MIN_BASE_IC,
    contribution_rel,
    fit_predict_walkforward,
    walk_forward_splits,
)

MODEL_SRC = __import__("pathlib").Path(
    __import__("alphaagent.factor.stacking.model", fromlist=["x"]).__file__
)


# ── contribution_rel：唯一实现的取值表 ──────────────────────────────────────
def test_rel_normal_ok():
    rel, usable, note = contribution_rel(0.02, 0.08)
    assert rel == pytest.approx(0.25, abs=1e-12)
    assert usable is True and note == "ok"


def test_rel_real_zero_drop_is_a_reading():
    """真 0.0（测到且为零）必须保留，不许被当成缺值。"""
    rel, usable, note = contribution_rel(0.0, 0.05)
    assert rel == 0.0 and usable is True and note == "ok"


def test_rel_near_zero_denominator_number_kept_but_unusable():
    """本地语料那条 6.374：分母 0.0042 —— 数值照给，判读权收回。"""
    rel, usable, note = contribution_rel(0.0268, 0.0042)
    assert rel == pytest.approx(6.3809, abs=1e-3)
    assert usable is False and note == "denominator_near_zero"


def test_rel_threshold_boundary():
    assert contribution_rel(0.001, CONTRIB_REL_MIN_BASE_IC)[1] is True
    assert contribution_rel(0.001, CONTRIB_REL_MIN_BASE_IC * 0.999)[1] is False
    assert contribution_rel(0.001, CONTRIB_REL_MIN_BASE_IC * 0.999)[2] == "denominator_near_zero"


def test_rel_negative_denominator_unusable():
    """组合 IC 为负 ⇒ 比值符号语义翻面（正贡献印成「拖后腿 20%」）。"""
    rel, usable, note = contribution_rel(0.01, -0.05)
    assert rel == pytest.approx(-0.2, abs=1e-12)
    assert usable is False and note == "denominator_negative"


def test_rel_missing_drop_not_zero():
    for bad in (None, float("nan"), float("inf")):
        rel, usable, note = contribution_rel(bad, 0.05)
        assert rel is None and usable is False and note == "ic_drop_missing"


def test_rel_unusable_denominator():
    for bad in (None, 0.0, 1e-13, -1e-13, float("nan"), float("inf")):
        rel, usable, note = contribution_rel(0.01, bad)
        assert rel is None and usable is False and note == "no_base_ic"


# ── 真跑一折：行结构 + 分母随比值落盘 + 母体计数 ────────────────────────────
def _synthetic(n_days: int = 260, n_stocks: int = 30, seed: int = 7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}" for i in range(n_stocks)]
    idx = pd.MultiIndex.from_product([days, codes], names=["datetime", "instrument"])
    signal = rng.normal(0, 1, len(idx)).astype(np.float32)
    feats = np.column_stack([signal, rng.normal(0, 1, (len(idx), 3)).astype(np.float32)])
    label = (signal * 0.01 + rng.normal(0, 0.01, len(idx))).astype(np.float32)
    return feats, label, pd.Series(np.repeat(days, n_stocks))


@pytest.fixture(scope="module")
def contrib_rows():
    feats, label, dts = _synthetic()
    folds = walk_forward_splits(pd.DatetimeIndex(dts.unique()), train_start=dts.min(),
                                train_months=4, step_months=3, purge_days=5)
    names = ["alpha_signal", "noise_a", "noise_b", "noise_c"]
    _, report, _, contrib = fit_predict_walkforward(
        feats, label, dts, folds, kind="ridge", feature_names=names
    )
    return contrib, report, names


def test_rows_carry_denominator_and_counts(contrib_rows):
    contrib, report, names = contrib_rows
    assert contrib is not None and len(contrib) == len(names)
    n_folds = sum(1 for r in report if not r.get("skipped") and r.get("ic_mean") is not None)
    assert n_folds >= 1
    for row in contrib:
        # 分母必须随比值落盘（纪律 333）
        assert isinstance(row["base_ic"], float) and math.isfinite(row["base_ic"])
        for key in ("ic_drop_rel_usable", "rel_note", "n_perm_measured",
                    "n_folds", "n_folds_no_perm"):
            assert key in row
        assert row["n_folds"] == n_folds
        assert row["n_perm_measured"] == n_folds
        assert row["n_folds_no_perm"] == 0


def test_rel_matches_landed_denominator(contrib_rows):
    contrib, _, _ = contrib_rows
    for row in contrib:
        base = row["base_ic"]
        assert row["rel_note"] == ("ok" if abs(base) >= CONTRIB_REL_MIN_BASE_IC else "denominator_near_zero")
        if row["ic_drop_rel"] is None:
            assert row["ic_drop_rel_usable"] is None
            continue
        # ic_drop 落盘时舍到 6 位、rel 舍到 4 位 ⇒ 允许这条舍入差
        assert row["ic_drop_rel"] == pytest.approx(row["ic_drop"] / base, abs=5e-4)
        assert isinstance(row["ic_drop_rel_usable"], bool)


def test_sort_keeps_descending_and_none_last(contrib_rows):
    contrib, _, _ = contrib_rows
    measured = [c["ic_drop"] for c in contrib if c["ic_drop"] is not None]
    assert measured == sorted(measured, reverse=True)
    flags = [c["ic_drop"] is None for c in contrib]
    assert flags == sorted(flags)  # 缺值全部排在后面


# ── 结构锁：假零与假守卫不许回潮 ───────────────────────────────────────────
def test_no_fake_zero_for_missing_permutation_ic():
    src = MODEL_SRC.read_text(encoding="utf-8")
    assert "if len(ic_p) else 0.0" not in src
    assert 'if (ic_drop := _mean_nonull("drops", n)) is not None else 0.0' not in src


def test_no_lone_tiny_denominator_guard():
    src = MODEL_SRC.read_text(encoding="utf-8")
    assert "abs(base_ic) > 1e-12" not in src
    assert "CONTRIB_REL_MIN_BASE_IC" in src
