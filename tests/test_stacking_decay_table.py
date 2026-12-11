# -*- coding: utf-8 -*-
"""衰减表（幸存者偏差量化）的读数可判读性（缺陷 NV，docs §70.261）。

三件事必须钉住：
1. 老的三列（``ic_mining`` / ``ic_oos`` / ``decay_ratio``）**逐位不变**——
   本次只加读数，不改比值；
2. 三态（``decay_usable`` = ``None`` / ``False`` / ``True``）各自的触发条件，
   且降级**不删行**；
3. 两句结构锁：比值必须走 ``daily_spearman_ic_with_width``（读数与宽度同一次计算，
   纪律 332）、``horizon_days`` 必须传进 ``ic_significance``（重叠标签，§70.244）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking import (
    MIN_DECAY_DAYS,
    decay_retention_summary,
    decay_table,
)
from alphaagent.factor.stacking.dataset import (
    FactorEntry,
    _decay_usability,
    daily_spearman_ic,
)
from alphaagent.factor.stacking.resolution import MIN_ABS_Z


N_INSTRUMENTS = 30


def _panel(days: int = 60) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=days)
    idx = pd.MultiIndex.from_product(
        [dates, [f"{i:06d}.SZ" for i in range(N_INSTRUMENTS)]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame({"close": np.linspace(10.0, 20.0, len(idx))}, index=idx)


def _entry(name: str = "f") -> FactorEntry:
    return FactorEntry(factor_id=name, name=name, expr="close", library="candidate_technical")


def _ordered_factor(n_rows: int) -> np.ndarray:
    """每日截面内递增（与同构标签完全同序 ⇒ 每天 IC = +1）。"""
    return np.tile(np.arange(N_INSTRUMENTS, dtype=np.float64), n_rows // N_INSTRUMENTS)


def _panel_dts(panel: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(panel.index.get_level_values("datetime"))


def test_old_columns_bit_identical_to_bare_daily_ic() -> None:
    panel = _panel()
    factor = _ordered_factor(len(panel))
    label = factor.copy()
    mining_end = _panel_dts(panel).unique()[40]

    rows = decay_table(
        [(_entry(), factor)], panel, label, mining_end=mining_end, decay_months=12
    )
    assert len(rows) == 1
    row = rows[0]

    dts = _panel_dts(panel)
    m_mask = (dts <= mining_end) & (dts >= mining_end - pd.DateOffset(months=12))
    o_mask = dts > mining_end
    ic_m = daily_spearman_ic(factor[m_mask], label[m_mask], dts[m_mask])
    ic_o = daily_spearman_ic(factor[o_mask], label[o_mask], dts[o_mask])
    assert row["ic_mining"] == pytest.approx(float(ic_m.mean()), rel=0, abs=0)
    assert row["ic_oos"] == pytest.approx(float(ic_o.mean()), rel=0, abs=0)
    assert row["decay_ratio"] == pytest.approx(
        float(ic_o.mean()) / float(ic_m.mean()), rel=0, abs=0
    )
    assert row["n_mining_days"] == len(ic_m)
    assert row["n_oos_days"] == len(ic_o)


def test_healthy_windows_are_usable_and_report_width() -> None:
    panel = _panel()
    factor = _ordered_factor(len(panel))
    mining_end = _panel_dts(panel).unique()[40]
    rows = decay_table(
        [(_entry(), factor)], panel, factor.copy(), mining_end=mining_end, decay_months=12
    )
    row = rows[0]
    assert row["n_mining_days"] == 41
    assert row["n_oos_days"] == 19
    assert row["width_mining_median"] == N_INSTRUMENTS
    # 完全单调 ⇒ 每天 IC = +1 ⇒ 零方差 ⇒ 显著性读数是「没测到」，不是「测到零」
    assert row["decay_usable"] is False
    assert "mining_t=None" in row["decay_note"]


def test_narrow_cross_section_days_are_not_counted() -> None:
    """宽度 < MIN_CROSS_SECTION 的天不产出 IC ⇒ 不计入 ``n_*_days``（§70.260 的下游）。"""
    panel = _panel()
    factor = _ordered_factor(len(panel)).copy()
    dts = _panel_dts(panel)
    days = dts.unique()
    # 让 mining 窗口里一半的天只剩 2 只票有值（老口径下这 2 只票也能凑出 ±1 的 IC）
    narrowed = 0
    for i, d in enumerate(days[:41]):
        if i % 2:
            continue
        pos = np.flatnonzero(dts == d)
        factor[pos[2:]] = np.nan
        narrowed += 1
    rows = decay_table(
        [(_entry(), factor)], panel, factor.copy(), mining_end=days[40], decay_months=12
    )
    row = rows[0]
    assert narrowed == 21
    # 41 天里 21 天宽度只有 2 ⇒ 它们不产出 IC ⇒ 只剩 20 天
    assert row["n_mining_days"] == 20
    assert row["width_mining_median"] == N_INSTRUMENTS


def test_thin_mining_window_is_flagged_but_row_kept() -> None:
    panel = _panel()
    factor = _ordered_factor(len(panel))
    dts = _panel_dts(panel)
    mining_end = dts.unique()[9]  # 1 个月窗口里只有 ~10 天
    rows = decay_table(
        [(_entry(), factor)], panel, factor.copy(), mining_end=mining_end, decay_months=1
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["n_mining_days"] < MIN_DECAY_DAYS
    assert row["decay_usable"] is False
    assert f"thin_mining_days={row['n_mining_days']}" in row["decay_note"]
    # 降级只标记：比值仍在（分母非零时）
    assert row["ic_mining"] is not None


def test_missing_mining_ic_gives_none_not_false() -> None:
    panel = _panel()
    factor = np.full(len(panel), np.nan)
    factor[_panel_dts(panel) > _panel_dts(panel).unique()[40]] = 1.0  # 只有 OOS 有值
    rows = decay_table(
        [(_entry(), factor)], panel, np.zeros(len(panel)), mining_end=_panel_dts(panel).unique()[40]
    )
    row = rows[0]
    assert row["ic_mining"] is None
    assert row["decay_ratio"] is None
    assert row["decay_usable"] is None
    assert row["decay_note"] == "no_mining_ic"


def test_noise_denominator_is_flagged() -> None:
    """分母与 0 不可区分时比值只是把噪声放大 1/|ic_mining| 倍 ⇒ 标记不可读。"""
    panel = _panel()
    factor = _ordered_factor(len(panel))
    dts = _panel_dts(panel)
    label = factor.copy()
    # 逐日交替正负 ⇒ 每天 IC = ±1，41 天均值≈0、标准差≈1 ⇒ t 极小
    for i, d in enumerate(dts.unique()):
        if i % 2:
            m = dts == d
            label[m] = -label[m]
    rows = decay_table(
        [(_entry(), factor)], panel, label, mining_end=dts.unique()[40], decay_months=12
    )
    row = rows[0]
    assert row["decay_ratio"] is not None
    assert row["decay_usable"] is False
    assert "mining_t=" in row["decay_note"]
    assert abs(float(row["mining_t"])) < MIN_ABS_Z


def test_usability_helper_three_states() -> None:
    ok_sig = {"ic_mean": 0.05, "n_days": 200, "z": 4.0}
    assert _decay_usability(1.2, ok_sig, ok_sig) == (True, None)

    noisy = dict(ok_sig, z=0.4)
    usable, note = _decay_usability(1.2, noisy, ok_sig)
    assert usable is False and note == "mining_t=+0.40"

    thin = dict(ok_sig, n_days=MIN_DECAY_DAYS - 1)
    usable, note = _decay_usability(1.2, thin, ok_sig)
    assert usable is False and note.startswith(f"thin_mining_days={MIN_DECAY_DAYS - 1}")

    assert _decay_usability(None, {"ic_mean": None}, ok_sig) == (None, "no_mining_ic")
    assert _decay_usability(None, ok_sig, {"ic_mean": None}) == (None, "no_oos_ic")
    assert _decay_usability(None, ok_sig, ok_sig) == (None, "zero_mining_ic")

    # 两个原因同时成立时都要报出来（不吞后一条）
    usable, note = _decay_usability(1.2, dict(thin, z=0.1), ok_sig)
    assert usable is False and note.count("、") == 1


def test_min_decay_days_constant() -> None:
    assert MIN_DECAY_DAYS == 20


def test_retention_summary_separates_usable_from_all() -> None:
    """单行 109.83（分母 6.6e-4）不许再把「全量均值」当唯一读数（缺陷 NV 一）。"""
    rows = [
        {"decay_ratio": 1.0, "decay_usable": True},
        {"decay_ratio": 1.1, "decay_usable": True},
        {"decay_ratio": 109.83, "decay_usable": False},   # 分母 ~1e-3
        {"decay_ratio": None, "decay_usable": None},      # 比值没算出来
        {"decay_ratio": 0.9, "decay_usable": None},       # 旧 run：没有可读性读数
    ]
    out = decay_retention_summary(rows)
    assert out["n_total"] == 4            # 4 个有限比值
    assert out["n_usable"] == 2
    assert out["n_unreadable"] == 1
    assert out["n_not_measured"] == 2     # 无比值那条 + 旧 run 那条
    assert out["retention_usable_mean"] == pytest.approx(1.05)
    assert out["retention_all_mean"] == pytest.approx((1.0 + 1.1 + 109.83 + 0.9) / 4)
    # 两格必须同时给：只出全量均值等于把 109.83 摊进「平均保留比」
    assert out["retention_all_mean"] > 10 * out["retention_usable_mean"]


def test_retention_summary_empty_and_all_unmeasured() -> None:
    empty = decay_retention_summary([])
    assert empty["retention_all_mean"] is None
    assert empty["retention_usable_mean"] is None
    assert empty["n_total"] == 0
    # 存量 run（无 decay_usable 键）⇒ 全量均值仍在，可读均值是 None 而不是 0
    legacy = decay_retention_summary([{"decay_ratio": 1.2}, {"decay_ratio": 0.8}])
    assert legacy["retention_all_mean"] == pytest.approx(1.0)
    assert legacy["retention_usable_mean"] is None
    assert legacy["n_not_measured"] == 2
    # inf/nan 不进任何均值（否则 inf 会把均值污染成非有限值）
    dirty = decay_retention_summary(
        [{"decay_ratio": float("inf")}, {"decay_ratio": float("nan"), "decay_usable": True}]
    )
    assert dirty["n_total"] == 0 and dirty["n_usable"] == 0


def test_structure_locks() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    src = (root / "alphaagent" / "factor" / "stacking" / "dataset.py").read_text(
        encoding="utf-8"
    )
    body = src.split("def decay_table(")[1]
    # 比值与宽度必须出自同一次计算（纪律 332）
    assert body.count("daily_spearman_ic_with_width(") == 2
    # 真正出数的路径里不许再出现裸的 daily_spearman_ic(
    assert "daily_spearman_ic(raw[" not in body
    # 重叠标签：horizon 必须传进显著性读数
    assert body.count("horizon_days=horizon_days") == 2

    script = (root / "scripts" / "train_ml_composite.py").read_text(encoding="utf-8")
    # 两个 decay_table 调用点都必须带节拍（分频走组节拍、非分频走全局 label_days）
    assert script.count("horizon_days=gr.label_days") == 1
    assert script.count("horizon_days=args.label_days,") == 2
    # 打印侧必须把可读性带上，否则降级信息只在 json 里
    assert script.count("_decay_note(row)") == 2
    assert "\ufffd" not in src and "\ufffd" not in script
