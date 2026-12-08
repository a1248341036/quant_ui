"""派生四列（夏普 / 超额夏普 / 最大回撤 / 日重叠）的口径标签必须能被读到（缺陷 LA，§70.198）。

背景：缺陷 KW（§70.194）把 `sharpe` / `excess_sharpe` / `max_drawdown` / `daily_overlap`
四列从「单条腿」改成「腿 + 标签」清点，并让 `_compact_metrics` 透传四个 `*_source`
——**写侧齐了，读侧没接**：`_portfolio_view` 的块字段里根本没有 `excess_sharpe`，
`caliber` 也只搬 sharpe / 回撤 / 换手三项，`daily_overlap` 连键都没有；研究总结页
这四格更是一直渲染裸数字。同一列里 `engine_gate`（引擎净值，含成本/拒单/整手）/
`topn_portfolio`（top-N 净值）/ `quantile_top_group`（十分位组内，无整手、无拒单）
是三个不同的量，不带标签读不出这一格是谁（纪律 91/198）。

本文件锁四件事：
1. 四个派生量在 API 面上都带 `_source`（结构锁：键存在，缺标签时为 None，不猜）；
2. registry 形状按登记表优先级取值，`excess_sharpe` 也有引擎腿；
3. 记忆层**摊平形状**（`sharpe` + `sharpe_source` 扁平键）同样能读到值与标签
   —— 否则「库里明明有、页面是空的」；
4. 前端两个读面（表格角标 + CSV 列）逐个 grep 到命中（纪律 198 的第三面）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.alphaagent_service import _portfolio_view

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_VUE = ROOT / "static" / "src" / "components" / "alphaagent" / "ResearchSummary.vue"

# 落库侧（`_compact_metrics` 字符串门）与读侧共用的四个规范键。
DERIVED = ("sharpe", "excess_sharpe", "max_drawdown", "daily_overlap")


def _reg_metrics(**overrides):
    """registry 形状：引擎腿 + 十分位组内腿，两档都给四列。"""
    metrics = {
        "engine_gate": {
            "annual_return": 0.05,
            "excess_annual": -0.04,
            "sharpe": 0.30,
            "excess_sharpe": 0.11,
            "max_drawdown": -0.51,
            "daily_overlap": 0.27,
        },
        "quantile_portfolio": {
            "top_group_annualized_return": 0.32,
            "top_group_annualized_excess_return": 0.15,
            "top_group_sharpe": 1.20,
            "top_group_excess_sharpe": 0.95,
            "top_group_max_drawdown": 0.38,
            "avg_daily_side_turnover": 0.49,
        },
    }
    metrics.update(overrides)
    return metrics


# ── 1. 结构锁：四个 `_source` 键必须存在于 caliber ──────────────────────


def test_every_derived_column_has_a_source_key_in_caliber():
    pv = _portfolio_view(_reg_metrics())
    for key in DERIVED:
        assert key in pv["caliber"], f"caliber 缺 {key}"
        assert f"{key}_source" in pv["caliber"], f"caliber 缺 {key}_source"
        assert key in pv, f"视图顶层缺 {key}（前端读的是摊平后的这一层）"
        assert f"{key}_source" in pv


# ── 2. registry 形状：优先级来自登记表，`excess_sharpe` 也有引擎腿 ──────


def test_engine_gate_wins_all_four_derived_columns():
    pv = _portfolio_view(_reg_metrics())
    assert pv["sharpe"] == pytest.approx(0.30)
    assert pv["sharpe_source"] == "engine_gate"
    # 修复前 `excess_sharpe` 不是块字段 ⇒ 这一格永远是 None（十分位组内的 0.95 也读不到）
    assert pv["excess_sharpe"] == pytest.approx(0.11)
    assert pv["excess_sharpe_source"] == "engine_gate"
    assert pv["max_drawdown"] == pytest.approx(-0.51)
    assert pv["max_drawdown_source"] == "engine_gate"
    assert pv["daily_overlap"] == pytest.approx(0.27)
    assert pv["daily_overlap_source"] == "engine_gate"


def test_quantile_leg_uses_its_own_excess_sharpe_key():
    """十分位组的超额夏普键名是 `top_group_excess_sharpe`（不是 `excess_sharpe`）。"""
    metrics = _reg_metrics()
    metrics.pop("engine_gate")
    pv = _portfolio_view(metrics)
    assert pv["excess_sharpe"] == pytest.approx(0.95)
    assert pv["excess_sharpe_source"] == "quantile_top_group"
    assert pv["sharpe_source"] == "quantile_top_group"


def test_quantile_leg_has_no_daily_overlap_and_does_not_borrow_one():
    """十分位组内**没有**日重叠（`overlap` 是空元组）⇒ 该格缺值，不许拿别的来源顶包。"""
    metrics = _reg_metrics()
    metrics.pop("engine_gate")
    pv = _portfolio_view(metrics)
    assert pv["daily_overlap"] is None
    assert pv["daily_overlap_source"] is None


def test_zero_is_a_valid_reading_not_a_missing_value():
    """0.0 的夏普/回撤是有效读数（红线 2：不许被 `or` 吃掉）。"""
    metrics = _reg_metrics(
        engine_gate={
            "annual_return": 0.0,
            "excess_annual": 0.0,
            "sharpe": 0.0,
            "excess_sharpe": 0.0,
            "max_drawdown": 0.0,
            "daily_overlap": 0.0,
        }
    )
    pv = _portfolio_view(metrics)
    for key in DERIVED:
        assert pv[key] == pytest.approx(0.0), key
        assert pv[f"{key}_source"] == "engine_gate", key


# ── 3. 记忆层摊平形状：值与标签都在扁平键上 ────────────────────────────


def test_flattened_record_reads_value_and_label_from_flat_keys():
    """`_flatten_backtest_metrics` 写的是扁平 `键 + _source`（无嵌套字典）。

    修复前这类记录四格全 None：库里有值有标签，页面上却是空的（写侧交付、读侧没接）。
    """
    metrics = {
        "sharpe": 1.90,
        "sharpe_source": "engine_gate",
        "excess_sharpe": 0.83,
        "excess_sharpe_source": "topn_portfolio",
        "max_drawdown": -0.22,
        "max_drawdown_source": "engine_gate",
        "daily_overlap": 0.61,
        "daily_overlap_source": "topn_portfolio",
    }
    pv = _portfolio_view(metrics)
    assert pv["sharpe"] == pytest.approx(1.90)
    assert pv["sharpe_source"] == "engine_gate"
    assert pv["excess_sharpe"] == pytest.approx(0.83)
    assert pv["excess_sharpe_source"] == "topn_portfolio"
    assert pv["max_drawdown"] == pytest.approx(-0.22)
    assert pv["max_drawdown_source"] == "engine_gate"
    assert pv["daily_overlap"] == pytest.approx(0.61)
    assert pv["daily_overlap_source"] == "topn_portfolio"


def test_flattened_value_without_label_keeps_value_and_no_guessed_source():
    """存量记录只有值、没有 `_source` ⇒ 值照读，标签留空（不猜来源，与 KU/KV/KZ 同规则）。"""
    pv = _portfolio_view({"sharpe": 1.20, "max_drawdown": 0.30})
    assert pv["sharpe"] == pytest.approx(1.20)
    assert pv["sharpe_source"] is None
    assert pv["max_drawdown"] == pytest.approx(0.30)
    assert pv["max_drawdown_source"] is None


# ── 4. 前端读面：表格角标 + CSV 列 ────────────────────────────────────


def test_summary_table_renders_a_badge_for_each_derived_column():
    src = SUMMARY_VUE.read_text(encoding="utf-8")
    for key in DERIVED:
        assert f"derivedCaliber(entry, '{key}')" in src, f"研究总结页没有读 {key} 的口径标签"
        assert f"derivedHint(entry, '{key}'" in src, f"研究总结页没有给 {key} 写悬停说明"


def test_summary_csv_exports_the_four_source_columns():
    src = SUMMARY_VUE.read_text(encoding="utf-8")
    for label in ("夏普口径", "超额夏普口径", "最大回撤口径", "日重叠口径"):
        assert f"'{label}'" in src, f"研究总结 CSV 缺「{label}」列"
    for key in DERIVED:
        assert f"derivedCaliber(e, '{key}')?.source" in src, f"研究总结 CSV 没有导出 {key} 的来源"
