"""缺陷 NQ（§70.256）：扫描/滚动汇总的「母体」必须是可裁决折。

修前三处病（`core/walkforward.py::_aggregate` / `_rolling_summary`）：

1. `win_rate = (windows["total"] > 0).mean()` —— NaN 比较恒 `False`、「不交易」的
   平盘折（`total == 0.0`）也是 `False` ⇒ **没测到被记成一票失败**，且分母含没测到的折；
   而同一行的 `mean_sharpe` 走 pandas NaN 跳过语义（分母 = 有读数的折）⇒ 同表两列母体不同。
2. `std_total` / `std_sharpe` 在 `len(windows) <= 1` 时写 `0.0` ⇒ 与「所有折完全一致」
   同形（纪律 315 家族）。
3. 没有「参与折数」这个读数 ⇒ 「均值夏普 1.5」不可追问、参数择优被「只在 1 折上测到」
   的组合污染。

本文件锁住：三态计数、单折 `std=None`、`win_rate` 的分母、`partial_measure`、
`golden_cross_sweep` 的排序把缺折组合排后、前端不许把 `null` 胜率印成 `0%`。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _fold(fold: int, total: float, sharpe: float, mdd: float = -0.05) -> dict:
    return {
        "fold": fold, "start": "a", "end": "b", "n_days": 20,
        "total": total, "annual": total, "sharpe": sharpe, "mdd": mdd,
        "calmar": np.nan, "win_rate": 0.5, "end_nav": 1.0 + total,
        "trained": True,
    }


def _df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 1. 读数本体
def test_measured_drops_nan_and_inf_but_keeps_real_zero():
    from core.walkforward import _measured

    rows = _df(_fold(1, 0.0, np.nan), _fold(2, np.nan, 1.0),
               _fold(3, np.inf, -np.inf), _fold(4, 0.05, 0.3))
    assert list(_measured(rows, "total")) == [0.0, 0.05]   # 真 0 保留、inf 剔除
    assert list(_measured(rows, "sharpe")) == [1.0, 0.3]   # -inf 剔除
    # 缺列 ⇒ 空序列（不抛）
    assert len(_measured(rows, "no_such_col")) == 0


def test_col_stat_three_state():
    from core.walkforward import _col_stat

    empty = _df(_fold(1, np.nan, np.nan))
    assert _col_stat(empty, "total") == (None, None, None, 0)

    single = _df(_fold(1, 0.04, 1.1))
    mean, median, std, n = _col_stat(single, "total")
    assert (mean, median, std, n) == (0.04, 0.04, None, 1)   # 单折 ⇒ std 必须 None

    two = _df(_fold(1, 0.0, 0.0), _fold(2, 0.10, 2.0))
    mean, median, std, n = _col_stat(two, "total")
    assert n == 2 and std == pytest.approx(float(np.std([0.0, 0.10], ddof=1)))
    assert mean == pytest.approx(0.05) and median == pytest.approx(0.05)


def test_outcome_counts_separates_tie_and_unmeasured():
    from core.walkforward import _outcome_counts

    rows = _df(_fold(1, 0.04, 1.0), _fold(2, -0.02, -0.4),
               _fold(3, 0.0, np.nan), _fold(4, np.nan, np.nan))
    out = _outcome_counts(rows)
    assert (out["win_n"], out["loss_n"], out["tie_n"], out["unmeasured_n"]) == (1, 1, 1, 1)
    # 平盘与没测到都不进分母：1 / (1 + 1)
    assert out["win_rate"] == pytest.approx(0.5)


def test_outcome_counts_all_ties_or_all_missing_is_none():
    from core.walkforward import _outcome_counts

    ties = _df(_fold(1, 0.0, np.nan), _fold(2, 0.0, np.nan))
    out = _outcome_counts(ties)
    assert out["tie_n"] == 2 and out["win_rate"] is None   # 不是 0.0

    missing = _df(_fold(1, np.nan, np.nan))
    out = _outcome_counts(missing)
    assert out["win_rate"] is None and out["unmeasured_n"] == 1


def test_zero_fold_table_is_not_a_zero_win_rate():
    from core.walkforward import _aggregate, _rolling_summary

    empty = pd.DataFrame(columns=["total", "sharpe", "mdd", "trained"])
    agg = _aggregate(empty, {"short": 3, "long": 10})
    assert agg["n_windows"] == 0
    assert agg["win_rate"] is None and agg["mean_sharpe"] is None
    assert agg["std_sharpe"] is None and agg["worst_total"] is None
    summ = _rolling_summary(empty)
    assert summ["win_rate"] is None and summ["mean_total"] is None


# --------------------------------------------------------------- 2. 汇总行
def test_aggregate_counts_and_rate_on_decisive_folds_only():
    from core.walkforward import _aggregate

    rows = _df(_fold(1, 0.04, 1.10), _fold(2, -0.02, -0.40),
               _fold(3, 0.0, np.nan), _fold(4, np.nan, np.nan))
    agg = _aggregate(rows, {"short": 3, "long": 10})
    assert agg["n_windows"] == 4
    assert agg["n_total_measured"] == 3 and agg["n_sharpe_measured"] == 2
    assert agg["win_rate"] == pytest.approx(0.5)     # 修前是 0.25
    assert agg["partial_measure"] is True
    # mean 只在有读数的折上取（与 win_rate 同一母体口径，不再各算一套）
    assert agg["mean_total"] == pytest.approx((0.04 - 0.02 + 0.0) / 3)
    assert agg["mean_sharpe"] == pytest.approx((1.10 - 0.40) / 2)
    assert agg["std_sharpe"] == pytest.approx(float(np.std([1.10, -0.40], ddof=1)))


def test_aggregate_single_window_std_is_none_not_zero():
    from core.walkforward import _aggregate

    agg = _aggregate(_df(_fold(1, 0.04, 1.1)), {"short": 3, "long": 10})
    assert agg["std_total"] is None      # 修前 0.0 =「完全稳定」
    assert agg["std_sharpe"] is None
    assert agg["partial_measure"] is False   # 唯一一折测到了，不算缺折


def test_rolling_summary_mirrors_the_same_three_states():
    from core.walkforward import _rolling_summary

    rows = _df(_fold(1, 0.04, 1.10), _fold(2, -0.02, -0.40),
               _fold(3, 0.0, np.nan), _fold(4, np.nan, np.nan))
    rows["trained"] = [True, True, True, False]
    summ = _rolling_summary(rows)
    assert summ["n_windows"] == 4 and summ["trained_windows"] == 3
    assert (summ["win_n"], summ["loss_n"], summ["tie_n"], summ["unmeasured_n"]) == (1, 1, 1, 1)
    assert summ["win_rate"] == pytest.approx(0.5)
    assert summ["n_total_measured"] == 3 and summ["n_sharpe_measured"] == 2
    assert summ["partial_measure"] is True
    assert summ["worst_total"] == pytest.approx(-0.02)   # 只从有读数的折里取
    assert summ["best_total"] == pytest.approx(0.04)


# --------------------------------------------------------------- 3. 择优排序
def test_sweep_ranks_completely_measured_arms_first(monkeypatch):
    """「只在 1 折上测到、均值夏普 3.0」不许排在「4 折全测到、均值夏普 1.0」前面。"""
    from core import walkforward as wf

    def fake_walk_forward(panel, codes, fac, start, end, capital, **kwargs):
        short, long = fac.short, fac.long
        if short == 3 and long == 10:      # 缺折臂：只 1 折有读数
            return _df(_fold(1, 0.20, 3.0), _fold(2, np.nan, np.nan),
                       _fold(3, np.nan, np.nan), _fold(4, np.nan, np.nan))
        return _df(_fold(1, 0.02, 1.0), _fold(2, 0.01, 1.0),
                   _fold(3, 0.03, 1.0), _fold(4, 0.00, 1.0))

    monkeypatch.setattr(wf, "walk_forward_event", fake_walk_forward)
    summary, _heatmap, _windows = wf.golden_cross_sweep(
        pd.DataFrame(columns=["date", "code", "close"]), [],
        "2024-01-01", "2024-12-31", 1e5,
        short_list=[3, 5], long_list=[10],
    )
    assert list(summary["short"]) == [5, 3], "缺折臂被排到了前面"
    first, last = summary.iloc[0], summary.iloc[1]
    # DataFrame 中转后是 np.bool_ ⇒ 用 == 比较（`is` 会因 numpy 标量红）
    assert (first["partial_measure"] == False) and (last["partial_measure"] == True)  # noqa: E712
    assert last["mean_sharpe"] > first["mean_sharpe"]       # 点估计确实更高，只是母体不可比
    assert last["n_sharpe_measured"] == 1


# --------------------------------------------------------------- 4. 结构锁
def test_core_has_no_truthiness_win_rate_anymore():
    """`(windows["total"] > 0).mean()` 这个写法本身是缺陷指纹，不许复活。"""
    offenders = []
    for path in (REPO / "core").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if '(windows["total"] > 0)' in text:
            offenders.append(str(path.relative_to(REPO)))
    assert not offenders, f"仍有把缺值/平盘当失败的胜率写法: {offenders}"


def test_std_is_never_written_as_zero_for_single_window():
    """`std(...) if len(...) > 1 else 0.0` 这一族（单点零方差）不许再出现。"""
    text = (REPO / "core" / "walkforward.py").read_text(encoding="utf-8")
    # 旧写法指纹：直接对 windows 列求 std
    assert 'float(windows["total"].std(' not in text
    assert 'float(windows["sharpe"].std(' not in text
    # 唯一允许的标准差出口必须带 n>1 的守卫并回落 None
    assert "std = float(vals.std(ddof=1)) if n > 1 else None" in text


def test_frontend_does_not_render_null_win_rate_as_zero():
    """`Math.round((r.win_rate||0)*100)` 会把「没测到」印成 `0%`（纪律 307 同族）。"""
    vue = (REPO / "static" / "src" / "views" / "Backtest.vue").read_text(encoding="utf-8")
    assert "win_rate||0" not in vue
    assert "winRateText(" in vue
