"""缺陷 KU（docs §70.192）：方向来源必须能读到「读数的人」手里。

背景：KR（门禁 / `train_ic`）、KS（十分位 / `in_sample_ic`）、KT（毛值十分组）三处
已经把「这个方向是谁定的」随读数返回并落库，但**读侧一个键都没有**：

* `memory/schema.py::_flatten_backtest_metrics` 只给 quantile / long_group 写过规范键
  `annualized_excess_return_direction_source`；优先级最高的 `engine_gate`（交付门禁 /
  实盘名单那一把尺子）与 `topn_portfolio` **从来没写过**——它们的方向来源分别在
  `engine_gate_ruler.direction_source`（rulerExtra 摊平）与 `topn_portfolio` 嵌套字典里，
  不是原先 `_flatten` 看的地方；
* `backend/alphaagent_service.py::_portfolio_view` 的 `caliber` 表只有「哪把尺子」
  （`annualized_excess_return_source`），没有「方向怎么定」；
* 前端没有任何方向标签。

⇒ 方向标签止步于数据库：`+12%` 到底是 Q10 多头还是 Q1 反向、是样本内挑的还是 train
定的，页面上一律看不出来（KS 存量 1,755 条里 467 条 = 26.6% 站在反向那一边）。

本文件钉住四件事：
1. 登记表 `DIRECTION_CALIBERS` 与 `EXCESS_CALIBERS` **逐行对齐**（纪律 196：按登记表清点）；
2. `_flatten` 按登记表补规范键，且**只在该标签正是规范键来源时**才补（纪律 89）；
3. `_portfolio_view` 回传方向来源 + 定号统计量，并**跟着超额选中的来源走**（纪律 91）；
4. 缺键时留空，不猜默认值（读侧不替写侧表态）。
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.memory.constants import (
    CANONICAL_DIRECTION_IC_KEY,
    CANONICAL_DIRECTION_SOURCE_KEY,
    DIRECTION_CALIBERS,
    EXCESS_CALIBERS,
)
from alphaagent.factor.mining.memory.schema import SchemaMixin
from backend.alphaagent_service import _portfolio_view


def _flatten(payload: dict) -> dict:
    return SchemaMixin._flatten_backtest_metrics(payload, payload)


# ── 1. 登记表自洽 ───────────────────────────────────────────────────────────


def test_direction_registry_covers_every_excess_label():
    """方向登记表必须与年化超额登记表逐行对齐（新增一档要两张表同时加）。"""
    excess_labels = [label for _key, label, _note in EXCESS_CALIBERS]
    direction_labels = [row[0] for row in DIRECTION_CALIBERS]
    assert direction_labels == excess_labels
    for label, src_path, stat_path, note in DIRECTION_CALIBERS:
        assert src_path, f"{label} 缺 source 键路径"
        assert note, f"{label} 缺口径说明"


# ── 2. 写侧：规范键按登记表补齐 ─────────────────────────────────────────────


def test_flatten_fills_engine_gate_direction_source():
    """engine_gate 是优先级最高的一档，方向来源在 `engine_gate_ruler` 里。

    修前：`annualized_excess_return` 有值、`..._source` 说明是门禁，方向键**恒为空**
    ——恰好在最常用的那一档上缺失。
    """
    flat = _flatten(
        {
            "excess_annual": 0.12,
            "annual_return": 0.30,
            "engine_gate_ruler": {"direction_source": "train_ic"},
        }
    )
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert flat[CANONICAL_DIRECTION_SOURCE_KEY] == "train_ic"


def test_flatten_fills_topn_direction_source_and_ic():
    flat = _flatten(
        {
            "topn_portfolio": {
                "annualized_excess_return": 0.08,
                "direction_source": "in_sample_ic",
                "direction_ic": -0.031,
            }
        }
    )
    assert flat["annualized_excess_return_source"] == "topn_portfolio"
    assert flat[CANONICAL_DIRECTION_SOURCE_KEY] == "in_sample_ic"
    assert flat[CANONICAL_DIRECTION_IC_KEY] == pytest.approx(-0.031)


def test_flatten_does_not_borrow_direction_from_a_losing_label():
    """纪律 89：规范键只允许拿到「自己那一档」的方向来源。

    long_group 也给了方向，但它不是规范键的来源（门禁胜出）⇒ 不许借用它的标签，
    也不许因为借不到就把门禁那档标成毛值的方向。
    """
    flat = _flatten(
        {
            "excess_annual": 0.12,
            "engine_gate_ruler": {"direction_source": "train_ic"},
            "long_group_annual_excess_return": 0.30,
            "long_group_annual_excess_direction_source": "in_sample_ic",
        }
    )
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert flat[CANONICAL_DIRECTION_SOURCE_KEY] == "train_ic"


def test_flatten_leaves_direction_empty_when_absent():
    """缺键就是缺：读侧不替写侧表态（`in_sample_ic` 不该被猜出来）。"""
    flat = _flatten({"excess_annual": 0.12})
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert CANONICAL_DIRECTION_SOURCE_KEY not in flat


def test_flatten_tolerates_non_dict_intermediate():
    """路径中间层不是 dict 时不许抛（口径标签缺不该让整条落库链挂掉）。"""
    flat = _flatten(
        {
            "excess_annual": 0.12,
            "engine_gate_ruler": "not-a-dict",
        }
    )
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert CANONICAL_DIRECTION_SOURCE_KEY not in flat


# ── 3. 读侧：caliber 表要带方向 ─────────────────────────────────────────────


def test_portfolio_view_exposes_winning_direction():
    view = _portfolio_view(
        {
            "engine_gate": {"excess_annual": 0.12},
            "engine_gate_ruler": {"direction_source": "train_ic"},
            "quantile_portfolio": {
                "top_group_annualized_excess_return": 0.40,
                "direction_source": "in_sample_ic",
            },
        }
    )
    caliber = view["caliber"]
    assert caliber["annualized_excess_return_source"] == "engine_gate"
    assert caliber["annualized_excess_return_direction_source"] == "train_ic"
    # 各档方向各自留档：同一列里三档超额的符号约定可能相反（KR/KS/KT 来源不同）
    assert caliber["portfolio_directions"]["quantile_top_group"] == {"source": "in_sample_ic"}
    # 顶层的扁平副本同样带（页面/CSV 直接读顶层键）
    assert view["annualized_excess_return_direction_source"] == "train_ic"


def test_portfolio_view_direction_follows_the_winning_caliber():
    """纪律 91：方向必须跟着超额选中的来源走，不许取自另一档。"""
    view = _portfolio_view(
        {
            "quantile_portfolio": {
                "top_group_annualized_excess_return": 0.40,
                "direction_source": "override",
                "direction_ric": -0.05,
            },
            "engine_gate_ruler": {"direction_source": "train_ic"},
        }
    )
    caliber = view["caliber"]
    assert caliber["annualized_excess_return_source"] == "quantile_top_group"
    assert caliber["annualized_excess_return_direction_source"] == "override"
    assert caliber["annualized_excess_return_direction_ic"] == pytest.approx(-0.05)


def test_portfolio_view_direction_is_none_when_unrecorded():
    """存量记录（2026-12 之前）没有方向键 ⇒ 留空，不回落成任何默认标签。"""
    view = _portfolio_view({"engine_gate": {"excess_annual": 0.12}})
    caliber = view["caliber"]
    assert caliber["annualized_excess_return_direction_source"] is None
    assert caliber["annualized_excess_return_direction_ic"] is None
    assert caliber["portfolio_directions"] == {}
