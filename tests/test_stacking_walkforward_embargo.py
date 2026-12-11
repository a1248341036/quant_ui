"""缺陷 NB / docs §70.238：walk-forward 折只有 purge，没有 embargo。

背景（与 qlib / mlfinlab 的能力差距盘点 P0-3）：`--purge-days 5` 只剔「**标签窗口**与
训练段重叠」的样本；`embargo` 剔的是「训练段末尾的**特征窗口**仍受测试段影响」的样本
（60 日均量、20 日波动这类长窗口特征）。两者语义不同，mlfinlab 的
`PurgedKFold(n_splits, embargo)` 两个都要。修复前 `embargo` 这个概念在整个
`alphaagent/` / `core/` 里零命中，只硬编码在 `scripts/full_period_sharpe.py:148`（20 天）。

本文件的守卫：
1. `walk_forward_splits(embargo_days=0)` 与旧口径**逐位相同**（历史 run 不受影响）；
2. 每个折满足 `oos_start − train_end >= max(purge_days, embargo_days)`，且折上带
   `gap_days` **实际**间隔读数（要求 vs 读数是两个量，纪律 218）；
3. `gap_days` 按**交易日**网格量，不是日历天；
4. embargo 只动训练段尾部，不动 OOS 窗口；
5. `split_fusion.build_frequency_folds` 的 embargo **独立透传**，不被「最慢组标签期」
   那个 purge 合并掉；
6. 脚本层不空转：`--embargo-days` 有入口，且每一处折生成调用都把它传下去、
   两个 report 字典都把 `fold_gap` 落盘（「只改默认值不传参」是本仓库的既有坑型）。
7. **缺陷 NG（docs §70.243）**：`fold_gap_report` 的「要求」必须含**折上实际生效的
   purge**（分频模式 = 最慢组标签期 20 日），且 `embargo <= 生效 purge` 时必须报
   `embargo_noop` —— 否则 `--embargo-days 20` 是「参数变了、训练集一字未动」的静默空转
   （纪律 284）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from alphaagent.factor.stacking import EMBARGO_DAYS_DEFAULT, walk_forward_splits
from alphaagent.factor.stacking.model import WalkForwardFold, fold_gap_report
from alphaagent.factor.stacking.split_fusion import build_frequency_folds

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_ml_composite.py"

DTS = pd.bdate_range("2020-01-01", "2024-12-31")
TRAIN_START = pd.Timestamp("2021-01-01")


def _legacy_splits(
    dates: pd.DatetimeIndex,
    *,
    train_start: pd.Timestamp,
    train_months: int,
    step_months: int,
    purge_days: int,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """修复前的实现（只有 purge、没有 gap 读数）——用于锁「embargo=0 逐位不变」。"""
    trading_days = dates.unique().sort_values()
    start = pd.Timestamp(train_start)
    out: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    i = 0
    while True:
        oos_start = start + pd.DateOffset(months=train_months + i * step_months)
        oos_end = oos_start + pd.DateOffset(months=step_months)
        oos = trading_days[(trading_days >= oos_start) & (trading_days < oos_end)]
        if oos.empty:
            break
        train = trading_days[(trading_days >= start) & (trading_days < oos[0])]
        if purge_days > 0 and len(train) > purge_days:
            train = train[:-purge_days]
        if len(train) >= 20:
            out.append((pd.DatetimeIndex(train), pd.DatetimeIndex(oos)))
        i += 1
    return out


def _folds(**kwargs) -> list[WalkForwardFold]:
    params = dict(train_start=TRAIN_START, train_months=12, step_months=6, purge_days=5)
    params.update(kwargs)
    return walk_forward_splits(DTS, **params)


# ── 1. 缺省不改变历史口径 ────────────────────────────────────────────────────
def test_default_embargo_is_zero_and_bit_identical_to_legacy():
    assert EMBARGO_DAYS_DEFAULT == 0
    legacy = _legacy_splits(
        DTS, train_start=TRAIN_START, train_months=12, step_months=6, purge_days=5
    )
    folds = _folds()  # 不传 embargo_days ⇒ 用缺省
    assert len(folds) == len(legacy) > 1
    for fold, (train, oos) in zip(folds, legacy):
        assert list(fold.train_dates) == list(train)
        assert list(fold.oos_dates) == list(oos)


def test_embargo_not_larger_than_purge_is_a_noop():
    base = _folds(embargo_days=0)
    for embargo in (1, 3, 5):  # <= purge_days=5
        folds = _folds(embargo_days=embargo)
        assert len(folds) == len(base)
        for a, b in zip(folds, base):
            assert list(a.train_dates) == list(b.train_dates)
            assert a.gap_days == b.gap_days == 5


# ── 2. 要求 vs 实际间隔 ──────────────────────────────────────────────────────
@pytest.mark.parametrize("purge,embargo", [(5, 0), (5, 20), (10, 7), (0, 30), (20, 20)])
def test_gap_days_satisfies_max_of_purge_and_embargo(purge, embargo):
    folds = _folds(purge_days=purge, embargo_days=embargo)
    assert folds
    required = max(purge, embargo)
    for fold in folds:
        assert fold.gap_days == required
        assert fold.gap_days >= required


def test_embargo_trims_exactly_the_difference_in_trading_days():
    base = _folds(purge_days=5, embargo_days=0)
    wide = _folds(purge_days=5, embargo_days=20)
    assert len(base) == len(wide) > 1
    for a, b in zip(base, wide):
        assert len(b.train_dates) == len(a.train_dates) - 15
        assert list(b.train_dates) == list(a.train_dates)[: len(b.train_dates)]


def test_embargo_never_moves_oos_window():
    base = _folds(embargo_days=0)
    for embargo in (10, 20, 60):
        folds = _folds(embargo_days=embargo)
        assert [list(f.oos_dates) for f in folds] == [list(f.oos_dates) for f in base]


def test_gap_days_counts_trading_days_not_calendar_days():
    # 故意挖掉一段（模拟长假/停牌），日历间隔远大于交易日间隔
    sparse = pd.DatetimeIndex(
        [d for d in DTS if not (pd.Timestamp("2022-06-01") <= d < pd.Timestamp("2022-09-01"))]
    )
    folds = walk_forward_splits(
        sparse, train_start=TRAIN_START, train_months=12, step_months=6,
        purge_days=5, embargo_days=20,
    )
    assert folds
    for fold in folds:
        assert fold.gap_days == 20
        calendar_gap = int((fold.oos_dates[0] - fold.train_dates[-1]).days)
        if calendar_gap > 30:  # 跨过那个洞时日历间隔必然更大
            assert calendar_gap != fold.gap_days


def test_negative_days_rejected():
    with pytest.raises(ValueError):
        _folds(purge_days=-1)
    with pytest.raises(ValueError):
        _folds(embargo_days=-5)


def test_fold_dataclass_gap_defaults_to_zero_for_handmade_folds():
    fold = WalkForwardFold(train_dates=pd.DatetimeIndex(["2023-01-02"]),
                           oos_dates=pd.DatetimeIndex(["2023-02-01"]))
    assert fold.gap_days == 0


# ── 3. 分频折：embargo 独立透传 ──────────────────────────────────────────────
def test_frequency_folds_pass_embargo_through_independently():
    common = dict(
        isolation="strict", panel_start=pd.Timestamp("2020-01-01"),
        mining_end=pd.Timestamp("2021-01-01"), group_label_days=[5, 20],
        train_months=12, step_months=6, purge_days=5,
    )
    no_embargo = build_frequency_folds(DTS, embargo_days=0, **common)
    assert no_embargo and all(f.gap_days == 20 for f in no_embargo)  # 最慢组标签期
    with_embargo = build_frequency_folds(DTS, embargo_days=45, **common)
    assert with_embargo and all(f.gap_days == 45 for f in with_embargo)
    # 小于最慢组标签期的 embargo 不该把要求**降**下来
    small = build_frequency_folds(DTS, embargo_days=7, **common)
    assert small and all(f.gap_days == 20 for f in small)


def test_frequency_folds_holdout_passes_embargo_through():
    folds = build_frequency_folds(
        DTS, isolation="holdout", panel_start=pd.Timestamp("2020-01-01"),
        mining_end=pd.Timestamp("2022-01-01"), group_label_days=[5, 20],
        train_months=12, step_months=6, purge_days=5, embargo_days=30,
    )
    assert folds
    assert all(f.gap_days == 30 for f in folds)
    # holdout 的既有承诺：OOS 完全晚于 mining_end
    assert all(pd.Timestamp(f.oos_dates.min()) >= pd.Timestamp("2022-01-01") for f in folds)


# ── 4. 脚本层不空转 ────────────────────────────────────────────────────────
def _script_tree() -> ast.Module:
    return ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_script_exposes_embargo_arg():
    tree = _script_tree()
    flags = {
        arg.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }
    assert "--embargo-days" in flags


def test_every_fold_generation_call_passes_embargo():
    targets = {"walk_forward_splits", "build_frequency_folds"}
    seen = 0
    for node in ast.walk(_script_tree()):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name not in targets:
            continue
        seen += 1
        kwargs = {kw.arg for kw in node.keywords}
        assert "embargo_days" in kwargs, f"{name} 调用没传 embargo_days：只改默认值等于空转"
    assert seen >= 4  # 分频 / holdout / tuning / 多路径 ×2


def test_script_writes_fold_gap_into_both_reports():
    source = SCRIPT.read_text(encoding="utf-8")
    assert source.count('"fold_gap": fold_gap') == 2
    # 唯一实现在 model.fold_gap_report（纪律 258：重复实现要删掉、不要对齐）
    assert "fold_gap = fold_gap_report(" in source
    assert "fold_gap = {" not in source


# ── 5. 缺陷 NG（§70.243）：「要求」必须含折上生效的 purge ───────────────────
def _handmade(n_oos: int = 3, gap_days: int = 20) -> list[WalkForwardFold]:
    d = pd.bdate_range("2024-01-01", periods=60)
    return [WalkForwardFold(train_dates=d[:30], oos_dates=d[50:50 + n_oos],
                            gap_days=gap_days)]


def test_required_days_includes_effective_purge():
    rep = fold_gap_report(_handmade(), purge_days=5, label_days=5,
                          embargo_days=0, effective_purge_days=20)
    # 修前是 max(5, 5, 0) = 5 ⇒ 把真的要求 20 报小，satisfied 恒真
    assert rep["required_days"] == 20
    assert rep["effective_purge_days"] == 20
    assert rep["satisfied"] is True


def test_embargo_at_effective_purge_is_flagged_as_noop():
    rep = fold_gap_report(_handmade(), purge_days=5, label_days=5,
                          embargo_days=20, effective_purge_days=20)
    assert rep["embargo_extra_days"] == 0
    assert rep["embargo_noop"] is True


def test_embargo_above_effective_purge_is_not_noop():
    rep = fold_gap_report(_handmade(gap_days=40), purge_days=5, label_days=5,
                          embargo_days=40, effective_purge_days=20)
    assert rep["embargo_extra_days"] == 20
    assert rep["embargo_noop"] is False
    assert rep["required_days"] == 40
    assert rep["satisfied"] is True


def test_embargo_zero_is_never_noop():
    rep = fold_gap_report(_handmade(), purge_days=5, label_days=5,
                          embargo_days=0, effective_purge_days=20)
    assert rep["embargo_noop"] is False
    assert rep["embargo_extra_days"] == 0


def test_effective_purge_defaults_to_max_purge_label():
    rep = fold_gap_report(_handmade(gap_days=5), purge_days=5, label_days=5,
                          embargo_days=0)
    assert rep["effective_purge_days"] == 5
    assert rep["required_days"] == 5


def test_unsatisfied_gap_is_reported_not_silently_passed():
    rep = fold_gap_report(_handmade(gap_days=3), purge_days=5, label_days=5,
                          embargo_days=40, effective_purge_days=20)
    assert rep["satisfied"] is False
    assert rep["actual_min_days"] == 3


def test_empty_folds_give_no_satisfied_claim():
    rep = fold_gap_report([], purge_days=5, label_days=5, embargo_days=0,
                          effective_purge_days=20)
    assert rep["actual_min_days"] is None
    assert rep["satisfied"] is None


def test_frequency_folds_really_are_identical_below_group_purge():
    """空转的**证明**：embargo <= 最慢组标签期时训练集逐位不变。"""
    common = dict(
        isolation="strict", panel_start=pd.Timestamp("2020-01-01"),
        mining_end=pd.Timestamp("2021-01-01"), group_label_days=[5, 20],
        train_months=12, step_months=6, purge_days=5,
    )
    a = build_frequency_folds(DTS, embargo_days=0, **common)
    b = build_frequency_folds(DTS, embargo_days=20, **common)
    assert len(a) == len(b)
    for fa, fb in zip(a, b):
        assert fa.train_dates.equals(fb.train_dates)
        assert fa.oos_dates.equals(fb.oos_dates)
        assert fa.gap_days == fb.gap_days
