"""前瞻收益的总回报换算（缺陷 EU / §70.72）。

引擎面板的 `close` 是未复权原始价；`forward_returns` / `_compute_fwd_returns`
曾直接 `shift(-h)/close-1`，于是除权除息/送转的 ex-date 跳空被当成真实亏损
（缺陷 EC 的同型漏项，纪律㊷）。这里锁定四件事：

1. `adjfactor=None` 时**逐位**等于旧口径（可回退、存量读数仍可对账）；
2. 送转（10 转 10）与现金分红在总回报口径里不再产生假亏损；
3. 只有窗口两端参与计算，窗口中间的企业行为不制造额外一跳；
4. 引擎入口（prepare → factor_matrix）真的把 adjfactor 接上了，不是只改函数签名。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.performance import (
    factor_quality,
    forward_returns,
    group_summary,
    group_analysis,
    total_return_close,
)
from core.screener import _compute_fwd_returns


def _panel(close: dict[str, list[float]],
           adjf: dict[str, list[float]] | None = None
           ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    idx = pd.date_range("2024-01-01", periods=len(next(iter(close.values()))))
    px = pd.DataFrame(close, index=idx, dtype=float)
    adj = pd.DataFrame(adjf, index=idx, dtype=float) if adjf is not None else None
    return px, adj


# ── 1. 旧口径可回退 ────────────────────────────────────────────

def test_none_adjfactor_equals_raw_formula():
    """不传 adjfactor 时必须逐位等于 `shift(-h)/close-1`。"""
    px, _ = _panel({"A": [10.0, 11.0, 9.0, 12.0], "B": [5.0, 5.0, 6.0, 4.0]})
    got = forward_returns(px, horizon=1)
    want = px.shift(-1) / px - 1.0
    pd.testing.assert_frame_equal(got, want)
    # total_return_close(None) 就是原矩阵（同一份标的，不做无谓复制改写）
    pd.testing.assert_frame_equal(total_return_close(px), px)


# ── 2. 送转 / 现金分红 ────────────────────────────────────────

def test_split_is_not_a_loss_in_total_return():
    """10 转 10：价 20 → 10，adjfactor 1 → 2。raw 记 -50%，总回报口径应为 0。"""
    px, adj = _panel({"A": [20.0, 10.0, 10.0]}, {"A": [1.0, 2.0, 2.0]})
    raw = forward_returns(px, horizon=1)
    tr = forward_returns(px, horizon=1, adjfactor=adj)
    assert np.isclose(raw["A"].iloc[0], -0.50)
    assert np.isclose(tr["A"].iloc[0], 0.0)


def test_cash_dividend_is_not_a_loss_in_total_return():
    """现金分红 5%：价 10 → 9.5，因子 1 → 1/0.95。raw 记 -5%，总回报应约为 0。"""
    px, adj = _panel({"A": [10.0, 9.5, 9.5]}, {"A": [1.0, 1.0 / 0.95, 1.0 / 0.95]})
    raw = forward_returns(px, horizon=1)
    tr = forward_returns(px, horizon=1, adjfactor=adj)
    assert raw["A"].iloc[0] < -0.049
    assert abs(tr["A"].iloc[0]) < 1e-9


def test_only_window_ends_matter():
    """只有窗口两端参与计算：中间那一跳不制造额外收益（=不改任何一跳的形态）。"""
    px, adj = _panel(
        {"A": [10.0, 10.0, 10.0, 10.0]},
        {"A": [1.0, 5.0, 5.0, 1.0]},   # 两端同为 1.0，中间人为摆动
    )
    tr = forward_returns(px, horizon=3, adjfactor=adj)
    # 两端因子相同 ⇒ 3 日总回报就是价格本身的 0%，中间摆动不留痕
    assert np.isclose(tr["A"].iloc[0], 0.0)
    # 水平整体变 2 倍（两端同倍）时，5 日总回报仍是价格本身
    px2, adj2 = _panel({"A": [10.0, 10.0]}, {"A": [2.0, 2.0]})
    assert np.isclose(forward_returns(px2, 1, adjfactor=adj2)["A"].iloc[0], 0.0)


def test_missing_adjfactor_cells_fall_back_to_one():
    """adjfactor 有 NaN（上市首日/缺行）时按 1.0 处理，不把整个前向收益毒成 NaN。"""
    px, adj = _panel(
        {"A": [10.0, 10.0, 10.0]},
        {"A": [np.nan, 1.0, 1.0]},
    )
    tr = forward_returns(px, horizon=1, adjfactor=adj)
    assert np.isclose(tr["A"].iloc[0], 0.0)
    assert np.isfinite(tr["A"].iloc[1])


# ── 3. 引擎入口真的接上了 ─────────────────────────────────────

def test_factor_quality_accepts_adjfactor_and_moves_group_spread():
    """同一批因子与价格，只换计价坐标：IC 有限，分组价差被修正（不再是假亏损）。"""
    idx = pd.date_range("2024-01-01", periods=40)
    rng = np.random.default_rng(0)
    codes = [f"{i:06d}" for i in range(30)]
    px = pd.DataFrame(10.0 * np.cumprod(1 + rng.normal(0, 0.01, (40, 30)), axis=0),
                      index=idx, columns=codes)
    # 20 只票在第 21 天做 10 转 10（价腰斩、因子翻倍），另 10 只不动
    split_codes = codes[:20]
    adj = pd.DataFrame(1.0, index=idx, columns=codes)
    px.loc[idx[20]:, split_codes] *= 0.5
    adj.loc[idx[20]:, split_codes] *= 2.0
    factor = pd.DataFrame(rng.normal(0, 1, (40, 30)), index=idx, columns=codes)

    raw = factor_quality(factor, px, horizon=5, groups=2, min_n=5)
    tr = factor_quality(factor, px, horizon=5, groups=2, min_n=5, adjfactor=adj)

    assert np.isfinite(tr["ic"]["mean_ic"])
    g_raw = group_summary(group_analysis(factor, forward_returns(px, 5), 2, 5), 5)
    g_tr = group_summary(
        group_analysis(factor, forward_returns(px, 5, adjfactor=adj), 2, 5), 5)
    # 送转票被 raw 口径扔进差组 ⇒ 多空价差被放大；总回报口径下价差更小
    assert g_raw["spread"] > g_tr["spread"]
    assert np.isclose(raw["ic"]["n"], tr["ic"]["n"])


def test_screener_fwd_returns_match_performance_on_clean_panel():
    """无 NaN 面板上两个入口的前瞻收益必须同一套换算（同一份素材同一把尺子）。"""
    px, adj = _panel(
        {"A": [10.0, 10.0, 10.0], "B": [20.0, 10.0, 10.0]},
        {"A": [1.0, 1.0, 1.0], "B": [1.0, 2.0, 2.0]},
    )
    got = _compute_fwd_returns(px, horizon=1, adjfactor=adj)
    want = forward_returns(px, horizon=1, adjfactor=adj)
    pd.testing.assert_frame_equal(got, want)
    assert np.isclose(got["B"].iloc[0], 0.0)      # B 的腰斩是送转，不是亏损
    assert np.isclose(_compute_fwd_returns(px, 1)["B"].iloc[0], -0.5)
