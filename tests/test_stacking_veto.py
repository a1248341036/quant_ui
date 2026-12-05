# -*- coding: utf-8 -*-
"""`alphaagent/factor/stacking/veto.py` 的判据测试（缺陷 DT 落地件，docs §70.24）。

锁三件事：
1. 只剔底部分位，且切点向下取整（宁可少剔一个，不在边界上含糊）；
2. 默认只作用 weekly —— monthly 底部在数据里并不坏，剔它是白丢（§70.24 七）；
3. 名字对不上的一律保留（池子与因子库增量不同步时，漏剔优于错剔）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.stacking import veto


def _rows(n_weekly: int, n_monthly: int = 0) -> list[dict]:
    rows = []
    for i in range(n_weekly):
        rows.append({"factor": f"w{i:02d}", "freq": "weekly", "excess_annual": 0.01 * i})
    for i in range(n_monthly):
        rows.append({"factor": f"m{i:02d}", "freq": "monthly", "excess_annual": 0.01 * i})
    return rows


def test_bottom_quantile_uses_floor() -> None:
    rows = _rows(11)  # 11 * 0.20 = 2.2 → 剔 2 个
    got = veto.build_veto_set(rows)
    assert got == {"w00", "w01"}


def test_small_pool_still_drops_one() -> None:
    """n*q < 1 时至少剔 1 个，否则规则在小池上静默失效。"""
    assert veto.build_veto_set(_rows(3)) == {"w00"}


def test_monthly_untouched_by_default() -> None:
    rows = _rows(10, n_monthly=10)
    got = veto.build_veto_set(rows)
    assert got == {"w00", "w01"}
    assert not any(name.startswith("m") for name in got)


def test_freq_none_covers_all() -> None:
    rows = _rows(5, n_monthly=5)
    got = veto.build_veto_set(rows, freq=None)
    assert len(got) == 2  # 10 * 0.2
    assert got == {"w00", "m00"}


def test_missing_field_is_not_bad() -> None:
    rows = _rows(10)
    rows.append({"factor": "w_no_field", "freq": "weekly"})  # 没有 excess_annual
    rows.append({"factor": "w_null", "freq": "weekly", "excess_annual": None})
    got = veto.build_veto_set(rows)
    assert "w_no_field" not in got and "w_null" not in got
    assert got == {"w00", "w01"}


def test_quantile_zero_or_none_is_noop() -> None:
    rows = _rows(10)
    assert veto.build_veto_set(rows, keep_quantile=0) == set()
    assert veto.build_veto_set(rows, keep_quantile=None) == set()
    assert veto.build_veto_set([], keep_quantile=0.2) == set()


def test_sort_is_stable_on_ties() -> None:
    rows = [{"factor": f"t{i}", "freq": "weekly", "excess_annual": 0.0} for i in range(10)]
    assert veto.build_veto_set(rows) == {"t0", "t1"}


def test_apply_veto_keeps_unknown_names() -> None:
    class E:
        def __init__(self, name: str) -> None:
            self.name = name

    kept, dropped = veto.apply_veto([E("w00"), E("new_factor")], {"w00"})
    assert [e.name for e in kept] == ["new_factor"]
    assert dropped == ["w00"]


def test_load_pool_and_pipeline(tmp_path: Path) -> None:
    pool = {
        "schema_version": 1,
        "params": {"st_mask": False, "amount_q": 0.0, "materialize": "full"},
        "rows": _rows(10, n_monthly=4),
    }
    p = tmp_path / "val.json"
    p.write_text(json.dumps(pool), encoding="utf-8")
    got = veto.build_veto_set(veto.load_pool(p))
    assert got == {"w00", "w01"}


def test_load_pool_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="val 池不存在"):
        veto.load_pool(tmp_path / "nope.json")


def test_defaults_are_the_documented_ones() -> None:
    """默认值本身就是口径，改了必须改 docs 与测试（docs §70.24 四）。"""
    assert veto.VETO_KEEP_QUANTILE == 0.20
    assert veto.VETO_FREQ == "weekly"
    assert veto.VETO_FIELD == "excess_annual"
