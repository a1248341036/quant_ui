# -*- coding: utf-8 -*-
"""组间融合的「腿」记账（缺陷 NW / §70.262）。

覆盖三件事：
1. 名义权重 ≠ 实际生效权重——逐日有限值加权归一让某条腿可以整天零贡献，
   落盘的 `weights` 是名义值，`effective_weights` 才是当天真正起作用的份额；
2. 「没测到」与「测到但 ICIR 为 0」必须分开记（`icir_missing` / `dropped`），
   回落原因词不许把「全都没测到」写成 `all_icir_nonpositive`；
3. 只加读数——对健康输入，融合值与 `blend_weights` 的 icir 权重必须逐位不变。
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alphaagent.factor.stacking.dataset import (  # noqa: E402
    FactorEntry,
    build_dataset_from_values,
)
from alphaagent.factor.stacking.groups import blend_weights  # noqa: E402
from alphaagent.factor.stacking.split_fusion import (  # noqa: E402
    blend_group_scores,
    build_frequency_folds,
    split_factor_groups,
    train_frequency_model,
)


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    n_days, n_inst = 400, 40
    days = pd.bdate_range("2020-01-01", periods=n_days)
    inst = [f"{i:06d}.SZ" for i in range(500000, 500000 + n_inst)]
    idx = pd.MultiIndex.from_product([days, inst], names=["datetime", "instrument"])
    shock = rng.normal(0, 0.02, (n_days, n_inst))
    ret = np.empty_like(shock)
    ret[0] = shock[0]
    for t in range(1, n_days):
        ret[t] = 0.5 * ret[t - 1] + shock[t]
    close = 100.0 * np.exp(np.cumsum(ret, axis=0)).ravel(order="F")
    return pd.DataFrame(
        {"adj_close": close, "float_cap": rng.uniform(1e9, 1e11, len(idx))},
        index=idx,
    )


def _entries() -> list[FactorEntry]:
    out = []
    for key, days in (("f1d", "label_1d_close_to_close"),
                      ("f5d", "label_5d_close_to_close"),
                      ("f20d", "label_20d_close_to_close")):
        for j in range(2):
            out.append(FactorEntry(
                factor_id=f"{key}_{j}", name=f"{key}_{j}", expr="dummy",
                library="candidate_technical", label_col=days,
            ))
    return out


@pytest.fixture(scope="module")
def fusion(panel: pd.DataFrame):
    """3 组（1d/5d/20d）× 各自 2 个成员的完整融合产物。"""
    mining_end = pd.Timestamp("2020-11-30")
    groups, _ = split_factor_groups(_entries(), blend_label_days=5)
    rng = np.random.default_rng(7)
    n = len(panel)
    datasets = {}
    for key, members in groups.items():
        label_days = int(key[:-1])
        amp = 0.5 if label_days == 20 else 0.2
        mat = [
            (e, (amp * rng.normal(size=n) + rng.normal(0, 0.3, size=n)).astype(np.float32))
            for e in members
        ]
        datasets[key] = build_dataset_from_values(
            panel, mat, label_days=label_days, mining_end=mining_end,
            ics_for_quality={e.name: 0.01 for e in members},
        )
    dts = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
    folds = build_frequency_folds(
        dts, isolation="strict",
        panel_start=mining_end - pd.DateOffset(months=8),
        mining_end=mining_end, group_label_days=[1, 5, 20],
        train_months=3, step_months=2, purge_days=3,
    )
    date_series = pd.Series(dts)
    first_oos = pd.Timestamp(folds[0].oos_dates.min())
    results = [
        train_frequency_model(ds, date_series, folds, kinds=["ridge"],
                              first_oos=first_oos, group_members=groups[key])
        for key, ds in datasets.items()
    ]
    return results, folds, date_series, first_oos


KEYS = {"1d", "5d", "20d"}


# ── 名义 vs 实际生效 ────────────────────────────────────────────────────────

def test_equal_fold_reports_effective_weights(fusion) -> None:
    results, folds, date_series, first_oos = fusion
    _, diag = blend_group_scores(
        results, folds, date_series, first_oos=first_oos,
        blend_weight="equal", blend_label_days=5,
    )
    for fw in diag["fold_weights"]:
        assert set(fw["weights"]) == KEYS
        eff = fw["effective_weights"]
        assert set(eff) == KEYS
        # 实际生效权重是逐日归一的份额 ⇒ 每天和为 1，均值也应和为 1
        assert abs(sum(eff.values()) - 1.0) < 1e-5
        assert all(v >= 0.0 for v in eff.values())
        assert isinstance(fw["dropped"], dict)
        assert fw["n_days"] >= 1


def test_nominal_differs_from_effective_when_leg_all_nan(fusion) -> None:
    """一条腿折内全 NaN：名义仍 1/3，实际生效 0，且融合值与直接删掉该腿逐位相同。"""
    results, folds, date_series, first_oos = fusion
    broken = deepcopy(results)
    for r in broken:
        if r.key == "1d":
            r.scores = np.full_like(r.scores, np.nan)
    blended, diag = blend_group_scores(
        broken, folds, date_series, first_oos=first_oos,
        blend_weight="equal", blend_label_days=5,
    )
    assert diag["fold_weights"], "至少一折"
    for fw in diag["fold_weights"]:
        assert set(fw["weights"]) == KEYS  # 名义覆盖全腿
        assert abs(fw["weights"]["1d"] - 1 / 3) < 1e-6
        assert fw["effective_weights"]["1d"] == 0.0  # 实际零贡献
        assert fw["dropped"]["1d"] == "no_finite_score_in_fold"
        assert abs(sum(fw["effective_weights"].values()) - 1.0) < 1e-5

    only_present = [r for r in results if r.key != "1d"]
    blended_ref, _ = blend_group_scores(
        only_present, folds, date_series, first_oos=first_oos,
        blend_weight="equal", blend_label_days=5,
    )
    # 删腿与「腿在但全 NaN」在数值上等价（旧版就是这个行为），读数现在能看到差别
    both_nan = np.isnan(blended) & np.isnan(blended_ref)
    assert np.allclose(blended[~both_nan], blended_ref[~both_nan], rtol=0, atol=1e-6)


# ── 缺失成因可读 ────────────────────────────────────────────────────────────

def test_icir_fold_records_dropped_reason(fusion) -> None:
    results, folds, date_series, first_oos = fusion
    broken = deepcopy(results)
    for r in broken:
        if r.key == "20d":
            r.scores = np.full_like(r.scores, np.nan)
    _, diag = blend_group_scores(
        broken, folds, date_series, first_oos=first_oos,
        blend_weight="icir", blend_label_days=5,
    )
    # 首折等权，后续折 icir 分支里该腿应带成因（历史不足或折内无分数）
    tail = diag["fold_weights"][1:]
    assert tail, "历史折存在"
    for fw in tail:
        assert fw["effective_weights"]["20d"] == 0.0
        assert "20d" in fw["dropped"]
        assert fw["dropped"]["20d"] in (
            f"hist_rows<{100}", "no_finite_score_in_fold",
        )


def test_fallback_all_icir_missing_when_no_history(fusion) -> None:
    """每折历史都不足 ⇒ 回落等权，原因词必须是 all_icir_missing（不是 nonpositive）。"""
    results, folds, date_series, first_oos = fusion
    _, diag = blend_group_scores(
        results, folds, date_series, first_oos=first_oos,
        blend_weight="icir", blend_label_days=5, min_hist_rows=10 ** 9,
    )
    words = [fw["fallback"] for fw in diag["fold_weights"]]
    assert words[0] == "equal_first_fold"  # 首折必然等权（i > 0 才估计 icir）
    assert set(words[1:]) == {"all_icir_missing"}


# ── blend_weights（mining 窗口那一套）──────────────────────────────────────

def _bw_fixture(n_days: int = 60, n_inst: int = 12, seed: int = 5):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n_days)
    dts = np.repeat(days.to_numpy(), n_inst)
    label = rng.normal(size=n_days * n_inst).astype(np.float64)
    label -= label.mean()
    return rng, pd.DatetimeIndex(dts), label


def test_blend_weights_icir_missing_key() -> None:
    rng, dts, label = _bw_fixture()
    good = (label + rng.normal(0, 0.1, size=len(label))).astype(np.float64)
    dead = np.full(len(label), np.nan)
    w, diag = blend_weights(
        {"good": good, "dead": dead}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    assert diag["icir_missing"] == {"dead": "no_ic_days"}
    assert w["dead"] == 0.0 and w["good"] == pytest.approx(1.0)
    assert diag["icir"]["good"] > 0


def test_blend_weights_icir_healthy_has_no_missing_key() -> None:
    rng, dts, label = _bw_fixture()
    a = (label + rng.normal(0, 0.1, size=len(label))).astype(np.float64)
    b = (label + rng.normal(0, 0.2, size=len(label))).astype(np.float64)
    w, diag = blend_weights(
        {"a": a, "b": b}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    assert "icir_missing" not in diag
    assert w["a"] + w["b"] == pytest.approx(1.0)


def test_blend_weights_icir_numeric_unchanged() -> None:
    """健康输入下权重仍是老的「半衰期加权 ICIR 非负归一」，逐位对账。"""
    rng, dts, label = _bw_fixture()
    a = (label + rng.normal(0, 0.1, size=len(label))).astype(np.float64)
    b = (label + rng.normal(0, 0.3, size=len(label))).astype(np.float64)
    w, _ = blend_weights(
        {"a": a, "b": b}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    # 直接用 diag 里落盘的 icir（round 到 4 位）复算归一，误差只来自 round
    _, diag = blend_weights(
        {"a": a, "b": b}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    pos = {k: max(v, 0.0) for k, v in diag["icir"].items()}
    total = sum(pos.values())
    for k in ("a", "b"):
        assert w[k] == pytest.approx(pos[k] / total, abs=2e-4)


def test_blend_weights_fallback_words_split() -> None:
    """全都没测到 → all_icir_missing；测到但全非正 → all_icir_nonpositive。"""
    rng, dts, label = _bw_fixture()
    nan_scores = np.full(len(label), np.nan)
    _, d1 = blend_weights(
        {"x": nan_scores, "y": nan_scores.copy()}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    assert d1["fallback"] == "all_icir_missing"
    assert set(d1["icir_missing"].values()) == {"no_ic_days"}
    # 反向分数：IC ≈ −1 每天恒定 ⇒ ICIR 为负（且离散近零）
    _, d2 = blend_weights(
        {"x": -label, "y": -label.copy()}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="icir",
    )
    assert d2["fallback"] == "all_icir_nonpositive"
    assert d2["icir_missing"] == {"x": "zero_ic_dispersion", "y": "zero_ic_dispersion"}


def test_blend_weights_equal_unaffected() -> None:
    rng, dts, label = _bw_fixture()
    nan_scores = np.full(len(label), np.nan)
    w, diag = blend_weights(
        {"x": nan_scores, "y": label}, label, dts,
        mining_end=pd.Timestamp(dts.max()), method="equal",
    )
    assert w == {"x": 0.5, "y": 0.5} and "icir_missing" not in diag


# ── 结构锁 ──────────────────────────────────────────────────────────────────

def test_structure_locks() -> None:
    g_src = (ROOT / "alphaagent/factor/stacking/groups.py").read_text(encoding="utf-8")
    f_src = (ROOT / "alphaagent/factor/stacking/split_fusion.py").read_text(encoding="utf-8")
    s_src = (ROOT / "scripts/train_ml_composite.py").read_text(encoding="utf-8")
    assert '"icir_missing"' in g_src
    assert 'icir_missing[g] = "no_ic_days"' in g_src
    assert 'icir_missing[g] = "zero_ic_dispersion"' in g_src
    assert '"all_icir_missing"' in g_src and '"all_icir_nonpositive"' in g_src
    assert "effective_weights" in f_src and '"dropped": dict(dropped)' in f_src
    assert 'dropped[g.key] = f"hist_rows<{min_hist_rows}"' in f_src
    assert '"all_icir_missing"' in f_src
    # 融合值与记账分离：num/den 的累加顺序不许被读数改动打乱
    assert f_src.count("den += np.where(finite, w, 0.0)") == 1
    assert f_src.count("den_by_leg[g.key] += np.where(finite, w, 0.0)") == 1
    # 脚本侧：两个折权重打印点都接注记，served meta 落生效权重与缺腿
    assert s_src.count("_blend_legs_note(fw_row)") == 1
    assert '"blend_effective_weights"' in s_src and '"blend_dropped"' in s_src
    for src in (g_src, f_src, s_src):
        assert "\ufffd" not in src


def test_blend_legs_note_formats_gap_and_dropped() -> None:
    from scripts.train_ml_composite import _blend_legs_note

    assert _blend_legs_note({}) == ""
    healthy = {
        "weights": {"1d": 0.5, "5d": 0.5},
        "effective_weights": {"1d": 0.5, "5d": 0.5},
        "dropped": {},
    }
    assert _blend_legs_note(healthy) == ""
    gap = {
        "weights": {"1d": 0.5, "5d": 0.5},
        "effective_weights": {"1d": 0.0, "5d": 1.0},
        "dropped": {"1d": "no_finite_score_in_fold"},
    }
    note = _blend_legs_note(gap)
    assert "1d 0.500→0.000" in note and "5d 0.500→1.000" in note
    assert "缺腿 1d=no_finite_score_in_fold" in note
