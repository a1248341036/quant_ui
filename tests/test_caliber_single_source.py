# -*- coding: utf-8 -*-
"""口径标签单一真源（缺陷 LH，docs §70.204）。

守的是「**同一个问题不许有两个答案**」：`admit_ml_runs.py`（候选池准入）与
`recompute_resolution.py`（从 nav 回算 z）都在问「这条 run 的口径可判吗」，修前各自
写一份 `CALIBER_KEYS` + 各自的判据。任何一边新增判定键，另一边就会把跨口径读数当成
口径已知 —— 这正是 LG（§70.203）那条「候选池中位数不是答案」的翻版。

四组断言：
1. 键清单只有一个真源（其它脚本的常量必须**等于**模块常量，不是「碰巧相同」）；
2. 判定口径 = 两键存在且非 None（显式 None 不得读成「已标注」）；
3. 三个消费方对同一份 report 给出**同一个**结论；
4. 与 §70.62 基线的一致性判定只看判定键。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from alphaagent.factor.stacking.caliber import (  # noqa: E402
    BASELINE_ADJUST_CA,
    BASELINE_BENCH_BASIS,
    DISPLAY_CALIBER_KEYS,
    ENGINE_CALIBER_KEYS,
    POOL_CALIBER_KEYS,
    baseline_mismatch,
    caliber_label,
    engine_caliber,
    ruler_of,
)


def _load(name: str, filename: str):
    """按文件名加载脚本模块（`scripts/` 不是包）。"""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _rep(ruler: dict | None) -> dict:
    return {"gate": {"enabled": True, "ruler": {} if ruler is None else ruler}}


# --- 1. 单源 ------------------------------------------------------------------

def test_engine_keys_are_the_two_bias_inputs():
    """判定键就是两个真的改变超额序列的开关（EC 复权 / EJ 基准估值边界）。"""
    assert ENGINE_CALIBER_KEYS == ("adjust_corporate_actions", "bench_basis_cash")


def test_pool_keys_are_display_only_and_appended_after():
    """显示键不得进判定；顺序 = 先判定键、后显示键（报表按此顺序出列）。"""
    assert set(POOL_CALIBER_KEYS).isdisjoint(ENGINE_CALIBER_KEYS)
    assert DISPLAY_CALIBER_KEYS == ENGINE_CALIBER_KEYS + POOL_CALIBER_KEYS


def test_scripts_share_the_single_source():
    """两个脚本的键清单必须**就是**模块常量——不许再各写一份。"""
    admit = _load("admit_lh", "admit_ml_runs.py")
    recompute = _load("recompute_lh", "recompute_resolution.py")
    assert admit.CALIBER_KEYS == DISPLAY_CALIBER_KEYS
    assert recompute.CALIBER_KEYS == ENGINE_CALIBER_KEYS


def test_trading_days_denominator_is_single_sourced():
    """年化分母也必须单源：脚本里再写一份 244.0，改一处就会让同一个 z 差 1.6%。"""
    from alphaagent.factor.stacking import resolution

    recompute = _load("recompute_lh2", "recompute_resolution.py")
    assert recompute.TRADING_DAYS_PER_YEAR == resolution.TRADING_DAYS_PER_YEAR


# --- 2. 判定口径 --------------------------------------------------------------

def test_labeled_needs_both_keys_present_and_non_null():
    assert engine_caliber(_rep({"adjust_corporate_actions": True}))["labeled"] is False
    assert engine_caliber(_rep({"bench_basis_cash": "close"}))["labeled"] is False
    # 显式 None 不是「已标注」：历史实现用 `k in ruler`，会把 None 读成已知口径。
    mixed = engine_caliber(_rep({"adjust_corporate_actions": True, "bench_basis_cash": None}))
    assert mixed["labeled"] is False
    assert mixed["missing"] == ["bench_basis_cash"]
    full = engine_caliber(_rep({"adjust_corporate_actions": True, "bench_basis_cash": "close"}))
    assert full["labeled"] is True and full["missing"] == []


def test_ruler_present_distinguishes_empty_from_unlabeled():
    """空 `{}` 与「有内容但没落这两键」都判未知，但成因不同，必须能分开看。"""
    empty = engine_caliber(_rep(None))
    other = engine_caliber(_rep({"board": "main", "freq": "daily"}))
    assert empty["labeled"] is False and empty["ruler_present"] is False
    assert other["labeled"] is False and other["ruler_present"] is True


def test_ruler_of_tolerates_broken_shapes():
    """脏形状一律给空 dict，不抛——扫语料时一条坏 report 不该中断整轮。"""
    assert ruler_of({}) == {}
    assert ruler_of({"gate": None}) == {}
    assert ruler_of({"gate": {"ruler": []}}) == {}
    assert engine_caliber(None)["labeled"] is False


def test_display_keys_do_not_gate():
    """只落显示键的三条 run：标签带出来，但仍判未知（纳进硬门会把门变成恒真拒绝）。"""
    cal = engine_caliber(_rep({"exclude_st": True, "st_mask": False, "amount_q": 0.2}))
    assert cal["labeled"] is False
    assert cal["exclude_st"] is True and cal["st_mask"] is False
    assert caliber_label(cal) == "unknown"


# --- 3. 三个消费方同答案 ------------------------------------------------------

@pytest.mark.parametrize("ruler", [
    None,
    {},
    {"board": "main"},
    {"adjust_corporate_actions": True},
    {"bench_basis_cash": "close"},
    {"adjust_corporate_actions": True, "bench_basis_cash": "close"},
    {"adjust_corporate_actions": True, "bench_basis_cash": "close", "exclude_st": True},
    {"adjust_corporate_actions": None, "bench_basis_cash": "close"},
])
def test_all_readers_agree_on_labeled(ruler):
    """admit（准入）/ recompute（回算门）对同一份 report 必须给出同一个「可判」结论。"""
    admit = _load("admit_lh3", "admit_ml_runs.py")
    recompute = _load("recompute_lh3", "recompute_resolution.py")
    rep = _rep(ruler)
    assert admit._caliber(rep)["labeled"] == recompute.caliber_gate(rep)["ok"]
    assert admit._caliber(rep)["labeled"] == engine_caliber(rep)["labeled"]


def test_label_shapes():
    full = {"adjust_corporate_actions": True, "bench_basis_cash": "close",
            "exclude_st": True, "labeled": True}
    off = {"adjust_corporate_actions": False, "bench_basis_cash": "open",
           "exclude_st": False, "labeled": True}
    assert caliber_label(full) == "CA/close/noST"
    assert caliber_label(off) == "noCA/open/ST"
    assert caliber_label({"adjust_corporate_actions": True, "bench_basis_cash": "close",
                          "labeled": True}) == "CA/close/ex?"


# --- 4. 与基线同表 ------------------------------------------------------------

def test_baseline_mismatch_reads_engine_keys_only():
    base = {"adjust_corporate_actions": BASELINE_ADJUST_CA,
            "bench_basis_cash": BASELINE_BENCH_BASIS, "labeled": True}
    assert baseline_mismatch(base) == []
    # 显示键不同不影响「能否与基线同表」——它改水平，不是这把尺子的边界。
    assert baseline_mismatch({**base, "exclude_st": False}) == []
    assert baseline_mismatch({**base, "adjust_corporate_actions": False}) == ["adjust_corporate_actions"]
    assert baseline_mismatch({**base, "bench_basis_cash": "open"}) == ["bench_basis_cash"]
    # 未知不猜：直接说不可判，不给一份「差异清单」假装算过。
    assert baseline_mismatch({"labeled": False}) == ["unknown"]
    assert baseline_mismatch(None) == ["unknown"]


def test_median_of_even_count_is_not_upper_median():
    """报表印的是「中位」，偶数个点就必须取中间两个的平均（修前是上中位）。"""
    admit = _load("admit_lh4", "admit_ml_runs.py")
    assert admit._median([1.0, 2.0, 3.0]) == 2.0
    assert admit._median([1.0, 2.0, 3.0, 4.0]) == 2.5      # 上中位会是 3.0
    assert admit._median([4.0, 1.0]) == 2.5
    assert admit._median([]) is None
