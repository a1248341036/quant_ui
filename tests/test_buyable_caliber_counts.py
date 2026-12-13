"""`core.buyable` 剔除披露的两张表（缺陷 NX，§70.300）。

现象：`caliber["dropped"]` 四个理由**可重叠**，同一只票（ST 且在双创、或双创且超价格
上限）会被数多次 ⇒ 真实面板单日 `sum(dropped)=5124 > n_raw=5108`，而真被剔掉的是 3530
（多算 45%）。读的人把四个键加起来就是「剔了 5124 只」。

处置：`dropped` 保留「各理由命中数」（要占比读它），新增 `dropped_exclusive`
（按 `SIGNAL_DROP_KEYS` 固定顺序首次归属，四者之和恒等于 `n_dropped`）与 `drop_overlap`。
本文件钉住：两张表的分母、重叠量、顺序归属、以及「缺价放行但不静默」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.buyable import SIGNAL_DROP_KEYS, signal_universe_mask


def _snap(codes: dict[str, float]) -> pd.Series:
    idx = pd.Index(list(codes), name="code")
    return pd.Series(list(codes.values()), index=idx, dtype=float)


def _panel(rows: dict[str, dict]) -> pd.DataFrame:
    idx = pd.Index(list(rows), name="code")
    return pd.DataFrame(list(rows.values()), index=idx)


def _check_invariants(cal: dict) -> None:
    """两张表的硬关系：分母、和、重叠量。"""
    assert set(cal["dropped"]) == set(SIGNAL_DROP_KEYS)
    assert set(cal["dropped_exclusive"]) == set(SIGNAL_DROP_KEYS)
    assert cal["n_kept"] + cal["n_dropped"] == cal["n_raw"]
    # 首次归属四者之和 = 真被剔掉的个数（这条就是本缺陷的判据）
    assert sum(cal["dropped_exclusive"].values()) == cal["n_dropped"]
    # 命中数逐理由 ≥ 首次归属数
    for k in SIGNAL_DROP_KEYS:
        assert cal["dropped_exclusive"][k] <= cal["dropped"][k], k
    assert cal["drop_overlap"] == sum(cal["dropped"].values()) - cal["n_dropped"]
    assert cal["drop_overlap"] >= 0


def test_disjoint_reasons_sum_equals_exclusive():
    """三个理由互不重叠时两张表必须给出同一个数（overlap=0）。"""
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0, "600003.SH": 7.0,
                  "600004.SH": 6.0})
    panel = _panel({
        "600001.SH": {"is_st": 1, "is_trade": 1, "close": 5.0},    # ST
        "600002.SH": {"is_st": 0, "is_trade": 0, "close": 5.0},    # 停牌
        "600003.SH": {"is_st": 0, "is_trade": 1, "close": 50.0},   # 超价格上限
        "600004.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
    })
    _, cal = signal_universe_mask(
        snap, panel, exclude_st=True, boards="main", price_ceiling=10.0)
    assert cal["dropped"] == {"st": 1, "board": 0, "halted": 1, "price": 1}
    assert cal["dropped_exclusive"] == cal["dropped"]
    assert cal["n_dropped"] == 3 and cal["drop_overlap"] == 0
    _check_invariants(cal)


def test_overlapping_reasons_do_not_inflate_total():
    """双创 + 超价格上限的同一只票：命中数各算一次，真剔除只算一次。"""
    snap = _snap({"300001.SZ": 9.0, "600001.SH": 8.0})
    panel = _panel({
        "300001.SZ": {"is_st": 0, "is_trade": 1, "close": 50.0},   # 双创且超上限
        "600001.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
    })
    _, cal = signal_universe_mask(
        snap, panel, exclude_st=False, boards="main", price_ceiling=10.0)
    # 命中表：两个理由各 1（加起来 2 > 总名数 2 的一半也没关系，它就是「命中数」）
    assert cal["dropped"]["board"] == 1 and cal["dropped"]["price"] == 1
    # 归属表：board 在 SIGNAL_DROP_KEYS 里先于 price ⇒ 该票算 board 的
    assert cal["dropped_exclusive"]["board"] == 1
    assert cal["dropped_exclusive"]["price"] == 0
    assert cal["n_dropped"] == 1
    assert cal["drop_overlap"] == 1
    assert sum(cal["dropped"].values()) == 2 != cal["n_dropped"]
    _check_invariants(cal)


def test_st_wins_attribution_over_board():
    """ST 在归属顺序里排第一：ST 且在双创的票记给 st，不记给 board。"""
    snap = _snap({"300002.SZ": 9.0, "600002.SH": 8.0})
    panel = _panel({
        "300002.SZ": {"is_st": 1, "is_trade": 1, "close": 5.0},
        "600002.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
    })
    _, cal = signal_universe_mask(snap, panel, exclude_st=True, boards="main")
    assert cal["dropped"]["st"] == 1 and cal["dropped"]["board"] == 1
    assert cal["dropped_exclusive"]["st"] == 1
    assert cal["dropped_exclusive"]["board"] == 0
    assert cal["n_dropped"] == 1 and cal["drop_overlap"] == 1
    _check_invariants(cal)


def test_exclude_st_off_keeps_names_but_disclosure_is_consistent():
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0})
    panel = _panel({
        "600001.SH": {"is_st": 1, "is_trade": 1, "close": 5.0},
        "600002.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
    })
    off, cal_off = signal_universe_mask(snap, panel, exclude_st=False, boards="all")
    assert len(off) == 2 and cal_off["dropped"]["st"] == 0
    assert cal_off["n_dropped"] == 0 and cal_off["drop_overlap"] == 0
    _check_invariants(cal_off)


def test_missing_close_is_disclosed_and_name_is_kept():
    """close 缺格：按「不超上限」放行（行为不变），但必须报出来（纪律 53/54）。"""
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0})
    panel = _panel({
        "600001.SH": {"is_st": 0, "is_trade": 1, "close": np.nan},
        "600002.SH": {"is_st": 0, "is_trade": 1, "close": 50.0},
    })
    kept, cal = signal_universe_mask(
        snap, panel, exclude_st=False, boards="all", price_ceiling=10.0)
    assert list(kept.index) == ["600001.SH"]          # 缺价没被价格上限剔掉
    assert cal["dropped"]["price"] == 1                # 只有真超上限的那只
    joined = " | ".join(cal["not_delivered"])
    assert "close 缺格 1 行" in joined, joined
    _check_invariants(cal)


def test_missing_close_column_still_disclosed():
    snap = _snap({"600001.SH": 9.0})
    panel = pd.DataFrame({}, index=pd.Index(["600001.SH"], name="code"))
    _, cal = signal_universe_mask(
        snap, panel, exclude_st=True, boards="all", price_ceiling=10.0)
    joined = " | ".join(cal["not_delivered"])
    assert "面板无 close 列" in joined, joined
    assert cal["drop_overlap"] == 0
    _check_invariants(cal)


@pytest.mark.parametrize("boards", ["main", "main_chinext", "all"])
def test_invariants_hold_across_board_calibers(boards):
    """三个板块口径 × 超价格上限：两条不变式都不许破。"""
    codes = {"600001.SH": 5.0, "300001.SZ": 5.0, "688001.SH": 5.0,
             "830001.BJ": 5.0, "600002.SH": 4.0}
    snap = _snap(codes)
    panel = _panel({
        "600001.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
        "300001.SZ": {"is_st": 1, "is_trade": 1, "close": 50.0},
        "688001.SH": {"is_st": 0, "is_trade": 0, "close": 50.0},
        "830001.BJ": {"is_st": 0, "is_trade": 1, "close": 3.0},
        "600002.SH": {"is_st": 1, "is_trade": 1, "close": 50.0},
    })
    _, cal = signal_universe_mask(
        snap, panel, exclude_st=True, boards=boards, price_ceiling=10.0)
    _check_invariants(cal)


def test_single_implementation_disclosure_keys():
    """结构锁：两张表与重叠量是 `caliber` 的固定键，不许只在某个分支里出现。"""
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "core" / "buyable.py"
    ).read_text(encoding="utf-8")
    for key in ('"n_dropped"', '"dropped_exclusive"', '"drop_overlap"'):
        assert key in source, key
    # 四个理由只许在 `_drop` 一处收口（各分支不许自己改 keep/dropped）
    assert source.count("keep &= ") == 1, source.count("keep &= ")
    assert source.count("dropped[") == 1, source.count("dropped[")
