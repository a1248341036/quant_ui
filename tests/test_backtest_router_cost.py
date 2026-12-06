"""缺陷 HM / docs §70.138：成本读数必须到得了消费者。

背景：§70.137（缺陷 HL）让引擎在两个撮合支路都下发 `result["cost"]`
（`fee_total` / `fee_annual_pct` / `borrow_fee_total` / `branch` / `fee_basis`），
但修前 `backend/routers/backtest.py` **没有任何一处返回它**、归档 `summary` 里也没有
⇒ 页面侧看到的仍是「净值 + 收益指标」，年成本要靠「再跑一遍零成本对照相减」才知道。
这正是纪律 130 记的原始场景（成本是唯一符号已知的量，却是唯一读不到的量），
也是纪律 79「结构性不支持 / 结构性缺失必须显式且随读数走」的违反形态。

本文件的守卫：
1. `_cost_payload` 的语义：缺列 ≠ 成本为零；NaN/inf → None；口径标签原样保留；
2. 三个返回点（单策略 / 对比 / QuantStats 标题）都带成本；
3. 归档 `summary` 带 `fee_annual_pct` / `fee_basis`，历史 run 才能区分「没测」与「为零」。
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from backend.routers.backtest import _cost_payload

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"


def _router_src() -> str:
    return ROUTER.read_text(encoding="utf-8")


def test_missing_cost_is_explicit_not_zero():
    """缺列必须报 available=False，且带一句人话 —— 空 dict 会被读成「零成本」。"""
    for payload in (None, {}, []):
        out = _cost_payload(payload)
        assert out["available"] is False
        assert "不代表成本为零" in out["note"]


def test_cost_payload_sanitizes_numbers_and_keeps_caliber():
    """数值过 JSON 清洗（NaN/inf → None），口径字段原样带出（纪律 79/131）。"""
    cost = {
        "fee_total": 5812.1086,
        "fee_annual_pct": float("nan"),
        "fee_days": 114,
        "borrow_fee_total": float("inf"),
        "branch": "vector_weight",
        "fee_basis": "explicit_fees_plus_spread_and_slippage",
        "fee_basis_note": "权重支路的 fee 含点差与滑点",
    }
    out = _cost_payload(cost)
    assert out["available"] is True
    assert out["fee_total"] == pytest.approx(5812.1086)
    assert out["fee_annual_pct"] is None
    assert out["borrow_fee_total"] is None
    assert out["fee_days"] == 114
    # 口径标签不能丢，否则两支路的成本列会被当成同一个量比较
    assert out["branch"] == "vector_weight"
    assert out["fee_basis"] == "explicit_fees_plus_spread_and_slippage"
    assert "点差" in out["fee_basis_note"]


def test_cost_payload_keeps_zero_as_zero():
    """0.0 是值不是缺值（AGENTS 红线 2 的同族坑）。"""
    out = _cost_payload({"fee_total": 0.0, "fee_annual_pct": 0.0})
    assert out["fee_total"] == 0.0
    assert out["fee_annual_pct"] == 0.0
    assert out["available"] is True


def test_single_backtest_response_carries_cost():
    """主回测入口：`res["cost"]` 必须进响应（修前 grep 命中 0）。"""
    src = _router_src()
    # 四个消费点：单策略响应 / 对比页每个策略 / QuantStats 标题 /
    # 归因入口（缺陷 HP / §70.141 补上的第四条腿）。
    assert src.count('_cost_payload(res.get("cost"))') == 4, (
        "四个消费点都要带成本：单策略响应 / 对比页每个策略 / QuantStats 标题 / 归因"
    )
    # 单策略返回体里必须出现 "cost": cost
    tree = ast.parse(src)
    has_cost_key = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            if {"metrics", "bench_metrics", "nav", "bench"} <= set(keys) and "cost" in keys:
                has_cost_key = True
    assert has_cost_key, "主回测返回体缺 cost 键"


def test_compare_items_carry_cost():
    """对比页 = 「哪个策略好」的决策面，缺成本会把高换手策略读成更优。"""
    tree = ast.parse(_router_src())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            if {"name", "group", "desc", "metrics", "nav"} <= set(keys):
                assert "cost" in keys, "对比页 item 缺 cost"
                return
    raise AssertionError("找不到对比页 item 的字面量")


def test_archive_summary_carries_cost_caliber():
    """归档 summary 必须落成本口径：历史 run 才能区分「没测成本」与「成本为零」。"""
    src = _router_src()
    assert '"fee_annual_pct": cost.get("fee_annual_pct")' in src
    assert '"fee_basis": cost.get("fee_basis")' in src
    assert '"cost_available": cost.get("available")' in src
    # 对比页 summary 逐策略一行
    assert '"fee_annual_pct": it["cost"].get("fee_annual_pct")' in src


def test_quantstats_title_reports_cost():
    """QuantStats 报告只有净值曲线：标题不带成本就会被当毛额读（§70.32/DZ）。"""
    src = _router_src()
    assert "年成本" in src
    assert "仅显式费用（滑点已折进成交价）" in src
