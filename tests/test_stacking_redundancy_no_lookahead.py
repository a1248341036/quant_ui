"""冗余过滤（特征选择）不许看 mining 之后的截面（2026-12-13）。

`build_dataset_from_values` 的 `max_corr` 贪心剔除把**整份 panel** 传给
`_sampled_corr`，而 panel 覆盖 val / OOS / 盲测段 ⇒ 「哪些因子进模型」这件事
偷看了样本外：两个在样本外高度相关的因子会被剔掉一个。

这组用例钉住判据：同一份数据、同一份阈值，只改 `mining_end` 的位置——
mining 窗口内不相关、样本外完全相关的两个因子，**在正确的边界下必须都留下**；
把边界放到数据末尾（等价于修前的「整份 panel」）时，旧行为必然剔掉一个，
说明用例有分辨力。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

N_DAYS = 30
N_CODES = 20
MINING_DAYS = 10  # 前 10 天属于 mining 窗口


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2023-01-02", periods=N_DAYS, freq="B")
    codes = [f"{i:06d}.SZ" for i in range(N_CODES)]
    rows = [(d, c) for d in dates for c in codes]
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "datetime": [r[0] for r in rows],
            "instrument": [r[1] for r in rows],
            "adj_close": 10.0 + rng.random(len(rows)).cumsum() * 0.1,
            "close": 10.0 + rng.random(len(rows)).cumsum() * 0.1,
        }
    ).set_index(["datetime", "instrument"]).sort_index()


def _two_factors(panel: pd.DataFrame) -> list[tuple[SimpleNamespace, np.ndarray]]:
    rng = np.random.default_rng(11)
    n = len(panel)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    # 样本外（mining_end 之后）：b 与 a 逐点相同 ⇒ 那一段的截面相关恒 1.0
    day_pos = _day_positions(panel)
    future = day_pos >= MINING_DAYS
    b[future] = a[future]
    e1 = SimpleNamespace(name="f_a", library="technical", expr="close", facets=())
    e2 = SimpleNamespace(name="f_b", library="technical", expr="close", facets=())
    return [(e1, a), (e2, b)]


def _day_positions(panel: pd.DataFrame) -> np.ndarray:
    dts = panel.index.get_level_values("datetime")
    uniq = {d: i for i, d in enumerate(pd.unique(dts))}
    return np.array([uniq[d] for d in dts])


def _kept_names(panel, factors, mining_end):
    from alphaagent.factor.stacking.dataset import build_dataset_from_values

    ds = build_dataset_from_values(
        panel,
        factors,
        label_days=5,
        mining_end=mining_end,
        size_neutral=False,
        max_corr=0.6,
        ics_for_quality={"f_a": 0.05, "f_b": 0.04},
    )
    return [e.name for e, _ in factors if e.name not in {d["name"] for d in ds.dropped}], ds


def test_redundancy_ignores_post_mining_section():
    panel = _panel()
    factors = _two_factors(panel)
    dates = pd.unique(panel.index.get_level_values("datetime"))

    kept, ds = _kept_names(panel, factors, pd.Timestamp(dates[MINING_DAYS - 1]))
    assert kept == ["f_a", "f_b"], (
        "mining 窗口内两因子不相关 ⇒ 不许因为样本外高相关把它们剔掉："
        f"kept={kept} dropped={[d['name'] for d in ds.dropped]}"
    )
    assert [d["name"] for d in ds.dropped] == []


def test_same_data_with_boundary_at_end_still_drops_one():
    """对照：边界放到数据末尾（= 修前整份 panel 的行为）必然剔掉一个 ⇒ 用例有分辨力。"""
    panel = _panel()
    factors = _two_factors(panel)
    dates = pd.unique(panel.index.get_level_values("datetime"))

    kept, ds = _kept_names(panel, factors, pd.Timestamp(dates[-1]))
    assert kept == ["f_a"], f"对照臂应剔掉冗余的那个：kept={kept}"
    assert ds.dropped and ds.dropped[0]["reason"].startswith("redundant_with=")


def test_mining_window_mask_is_day_aligned_prefix():
    from alphaagent.factor.stacking.dataset import _mining_window_mask

    panel = _panel()
    dates = pd.unique(panel.index.get_level_values("datetime"))
    mask = _mining_window_mask(panel, pd.Timestamp(dates[MINING_DAYS - 1]))
    assert mask.dtype == bool and mask.sum() == MINING_DAYS * N_CODES
    # 按日过滤 ⇒ 保留的是连续前缀，`_sampled_corr` 的日块语义才不变
    assert mask[: MINING_DAYS * N_CODES].all()
    assert not mask[MINING_DAYS * N_CODES :].any()
    # 整段都在窗口内时全 True（走不切片的快路径）
    assert _mining_window_mask(panel, pd.Timestamp(dates[-1])).all()
