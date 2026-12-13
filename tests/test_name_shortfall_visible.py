"""缺陷 JY（§70.174）：选股链路「凑不满请求名数」必须看得见。

修前两条链路都在**静默**给出短名单：

* 名单链路 `latest_signals`：`top = cand.head(top_n)`，候选不足时直接返回 N 只以下，
  `caliber` 里只有「剔掉几只」，没有「请求几只 / 可买几只 / 实际给几只」；
* 引擎现金支路 `_simulate`（`use_cash=True`，页面与模拟盘走的就是这条）：
  `build_targets` 返回几名就按几名等权建仓，连一次告警都没有；权重支路那边
  早有 `n_avail < min_cand` 的告警（缺陷 FX），现金支路是漏掉的那一半。

为什么这是口径缺陷而不是「本来就要买 4 只」：`price_ceiling`（门禁默认 10 元）、
`amount_q`（默认 0.2）、`industry_cap`、`SelectionPolicy.gate` 任一收缩都会改名数，
而名数直接决定单名权重、集中度和换手——用户把上界从 0 调到 10 元，看到的应当
是「名数从 10 掉到 4」，而不是「今天只有 4 只票」。

守卫四层：①名单链路三个数（有分数/可买/实际）都随 `caliber` 交出去；②凑不满时
打印可见告警；③引擎现金支路统计 `thin_days / min_selected_names` 并随结果返回；
④请求名数取 `selection_count` 的真值（pct 模式下不是 `top_n`）。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from core.engine import run_backtest
from core.engine.result import latest_signals
from core.selection import PortfolioBuilder, SelectionPolicy
from conftest import CODES, END, START


# ── 名单链路 ──────────────────────────────────────────────────────────────
def _panel() -> pd.DataFrame:
    """5 只票、40 个交易日；mom20 按代码序递减，收盘价 50/40/5/4/3 元。"""
    dates = pd.bdate_range("2026-01-05", periods=40)
    rows = []
    for i, (code, close) in enumerate(zip(("600001", "600002", "600003",
                                           "600004", "600005"),
                                          (50.0, 40.0, 5.0, 4.0, 3.0))):
        slope = 0.002 * (5 - i)
        for d, day in enumerate(dates):
            rows.append({"date": day, "code": code,
                         "close": close * (1 + slope * d),
                         "am20": 5e8 + 1e7 * i, "turn20": 1.0 + 0.1 * i,
                         "turnover": 2.0 + i})
    return pd.DataFrame(rows)


PCODES = ["600001", "600002", "600003", "600004", "600005"]


def test_signals_caliber_reports_three_stage_name_counts() -> None:
    """10 元上界只剩 3 只可买，请求 4 只 ⇒ 画像必须写清三段名数与缺口。"""
    cal: dict = {}
    sig, _ = latest_signals(_panel(), PCODES, "mom20", False, top_n=4,
                            price_ceiling=10.0, caliber_out=cal)
    assert cal["requested_names"] == 4
    assert cal["universe_names"] == 5          # 截面上有分数的票
    assert cal["buyable_names"] == 3           # 过完 ST/流动性/上界/可交易性
    assert cal["selected_names"] == 3          # 实际给出几只
    assert cal["name_shortfall"] == 1
    assert len(sig) == 3


def test_signals_shortfall_warns_visibly(capsys) -> None:
    """纪律 79：凑不满时不许只留数字，必须打印一行可搜的告警。"""
    latest_signals(_panel(), PCODES, "mom20", False, top_n=4, price_ceiling=10.0)
    err = capsys.readouterr().err
    assert "缺陷 JY" in err
    assert "请求 4 只" in err and "可买候选只有 3 只" in err


def test_signals_no_shortfall_is_silent(capsys) -> None:
    """没缺口时不许报警（告警不能变成噪音，否则真缺口会被淹掉）。"""
    cal: dict = {}
    latest_signals(_panel(), PCODES, "mom20", False, top_n=2,
                   price_ceiling=10.0, caliber_out=cal)
    assert cal["selected_names"] == 2
    assert cal["name_shortfall"] == 0
    assert "缺陷 JY" not in capsys.readouterr().err


# ── 请求名数的真值：pct 模式下按**池**算，不是 top_n ──────────────────────
def _policy(**kw) -> SimpleNamespace:
    base = dict(
        top_n=10, count_mode="top_n", pct=0.10, min_positions=1,
        max_positions=None, ascending=False, weight_mode="equal",
        gate=lambda cand, scores: cand,
        # 缺陷 S1/S3 起 `build_targets` 走 `policy.gate_mask`（位置掩码一次算完），
        # 桩对象必须同形提供，否则这里会 `AttributeError` 而不是测到东西。
        gate_mask=lambda cand, scores: np.ones(len(cand), dtype=bool),
        # 同上：`build_targets` 还走 `policy.order_by_quality`（全序位次一次算），
        # 直接挂真实现（`staticmethod`，未经绑定）以免桩对象把口径测成假的。
        order_by_quality=SelectionPolicy.order_by_quality,
        scale_for_regime=lambda adx: 1.0, vol_target_annual=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_selection_count_pct_is_pool_based() -> None:
    """`count_mode="top_pct"` 时请求名数是 ceil(池×pct)，不是 `top_n`。

    这条同时是缺陷 JY 的机关守卫：`selection_count` 末尾有
    `min(candidate_count, count)`，所以**不能**用「当日可买候选数」当分母
    （掩码先收缩候选，再拿候选数算 N ⇒ 永远凑得满，缺口算不出来）。
    """
    expected = PortfolioBuilder.selection_count(6, 10, "top_pct", 0.50, 1, None)
    assert expected == 3
    assert PortfolioBuilder.selection_count(6, 10, "top_pct", 0.50, 1, 5) == 3
    # 同一个 N 在「候选被掩码收缩到 3 只」时会被 min() 吃掉 —— 这就是不能用它算 N 的原因
    assert PortfolioBuilder.selection_count(3, 10, "top_n", 0.10, 1, None) == 3


def test_builder_no_longer_keeps_a_truncated_requested_count() -> None:
    """`build_targets` 里不留「请求名数」副本（它会带上 `min(候选数, N)` 的假值）。"""
    builder = PortfolioBuilder(codes=[f"{i:06d}" for i in range(6)])
    builder.build_targets(_policy(top_n=5), np.arange(6), np.linspace(1.0, 0.0, 6))
    assert not hasattr(builder, "last_requested_count")


# ── 引擎现金支路 ──────────────────────────────────────────────────────────
def _run(**kw):
    return run_backtest(
        panel=kw.pop("panel"), codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=4, freq="monthly",
        amount_q=0.0, **kw)


def test_engine_cash_branch_counts_thin_days(panel) -> None:
    """不设上界：4 只候选 ⇒ 名数满档，`thin_days` 必须为 0（阴性对照）。"""
    res = _run(panel=panel)
    sf = res["name_shortfall"]
    assert sf is not None and sf["applied"] is True
    assert sf["rebalance_days"] > 0
    assert sf["requested_names"] == 4
    assert sf["thin_days"] == 0, sf
    assert sf["min_selected_names"] is None
    assert sf["last_selected_names"] == 4
    assert 0.0 <= sf["thin_days_ratio"] <= 1.0


def test_engine_counts_empty_days_separately_from_thin_days(panel) -> None:
    """「一只都没买」与「只买到几只」分开记：0 仓不写「单名权重被抬高」。"""
    res = _run(panel=panel)
    sf = res["name_shortfall"]
    # 首日暖机段没有任何有效候选 ⇒ 空仓，不许算进 thin_days（会把等权口径读错）
    assert sf["empty_days"] >= 1, sf
    assert sf["min_selected_names"] is None
    assert sf["thin_days"] == 0


def test_engine_cash_branch_reports_shortfall_and_warns(panel, capsys) -> None:
    """价格上界把高价票挡掉 ⇒ 名数不足要计数、要报最差名数、要打印告警。"""
    res = _run(panel=panel, price_ceiling=12.0)
    sf = res["name_shortfall"]
    assert sf["applied"] is True
    assert sf["requested_names"] == 4
    assert sf["thin_days"] > 0, sf
    assert sf["min_selected_names"] is not None and sf["min_selected_names"] < 4
    assert 0.0 < sf["thin_days_ratio"] <= 1.0
    assert "缺陷 JY" in capsys.readouterr().err


def test_engine_shortfall_profile_is_populated_on_both_branches(panel) -> None:
    """权重支路不统计名数缺口 ⇒ `applied=False`，与「没有缺口」可区分（纪律 134）。"""
    res = run_backtest(panel=panel, codes=CODES, factor="mom20", ascending=False,
                       start=START, end=END, capital=1_000_000, top_n=4,
                       freq="monthly", amount_q=0.0, cash_mode=False)
    sf = res["name_shortfall"]
    assert sf is not None
    assert sf["applied"] is False
    assert sf["rebalance_days"] == 0
