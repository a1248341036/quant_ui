"""缺陷 HU（§70.144）：模拟盘因子回放没有「选股池价格上界」，与页面/门禁/实盘名单不同域。

背景（缺陷 HS，§70.143）：页面/门禁自 HS 起默认 `trading_config.GATE_PRICE_CEILING=10.0`
（`EngineGateCriteria.price_ceiling`），实盘推分 `predict_ml_composite._apply_low_price_floor`
也默认把 `close > 10` 的 (date, code) 打分置 NaN ⇒ **实盘名单只含 ≤10 元的票**。
但真正被执行的第三条链路——`core/paper/rebalance._run_one_factor`——此前只有引擎
dataclass 默认 `price_ceiling=0.0`（= 不设上界），且 `PAPER_CALIBER_KEYS` 里**没有这个键**
⇒ 按纪律 123，缺登记 = 这条差异永远不可能被报出来；按纪律 145，可买集合的收窄必须
**同时**存在于读数链路与下单链路，否则「回测/门禁买不到的名字，模拟盘照买」。

本文件锁五件事：
1. 口径表登记了 `price_ceiling`，参照值真源只有 `trading_config.GATE_PRICE_CEILING`；
2. `DEFAULT_RISK["price_ceiling"]` 仍是 **0.0**（= 引擎 dataclass 默认）⇒ 存量账户
   全量重放逐位不变（与 GI 同一条理由：改默认会重写已发出的历史成交）；
3. 新账户 `NEW_ACCOUNT_RISK_CALIBER` 写成量产口径（10.0），从此与页面默认可比；
4. `rebalance` 把它从 `caliber` 取（单一真源），并在 `run_backtest` 之前算出来
   （纪律 59：只改默认值不传参 = 空转）；
5. **ETF 腿传 0.0**——10 元是个股 close 的门槛，基金腿与页面同口径。
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from core import trading_config
from core.paper import rebalance as rebalance_mod
from core.paper import storage

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------- 1. 口径登记 + 参照真源 ----------

def test_price_ceiling_is_registered_in_paper_caliber_keys():
    assert "price_ceiling" in storage.PAPER_CALIBER_KEYS


def test_backtest_reference_comes_from_config_center():
    """参照值 = 页面/门禁默认，真源只有 `trading_config.GATE_PRICE_CEILING`（纪律 116）。"""
    assert storage.BACKTEST_REFERENCE_CALIBER["price_ceiling"] == pytest.approx(
        float(trading_config.GATE_PRICE_CEILING)
    )
    assert float(trading_config.GATE_PRICE_CEILING) > 0.0


def test_page_and_gate_defaults_are_the_same_constant():
    """页面请求模型 / 交付门禁 / 实盘推分三处都要落到同一个常量上。"""
    router = (REPO_ROOT / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    assert "price_ceiling: float = trading_config.GATE_PRICE_CEILING" in router
    criteria = (REPO_ROOT / "alphaagent" / "factor" / "mining" / "delivery"
                / "delivery_criteria.py").read_text(encoding="utf-8")
    assert "price_ceiling: float = trading_config.GATE_PRICE_CEILING" in criteria


# ---------- 2. 默认值不变（存量账户逐位重放） ----------

def test_default_risk_keeps_engine_default_zero():
    """0.0 = 引擎 dataclass 默认 = 历史模拟盘一直在用的口径。"""
    assert storage.DEFAULT_RISK["price_ceiling"] == pytest.approx(0.0)


def test_new_account_gets_production_caliber():
    assert storage.NEW_ACCOUNT_RISK_CALIBER["price_ceiling"] == pytest.approx(
        float(trading_config.GATE_PRICE_CEILING)
    )


# ---------- 3. 差异必须显式随读数走（纪律 79 / 123） ----------

def test_legacy_account_is_reported_as_diverging_from_page_default():
    cal = storage.risk_caliber(None)
    assert "price_ceiling" in cal["differences"]
    assert cal["matches_backtest_default"] is False
    assert cal["differences"]["price_ceiling"]["account"] == pytest.approx(0.0)
    assert cal["differences"]["price_ceiling"]["backtest_default"] == pytest.approx(
        float(trading_config.GATE_PRICE_CEILING)
    )


def test_account_on_page_caliber_reports_no_divergence():
    cal = storage.risk_caliber({"price_ceiling": float(trading_config.GATE_PRICE_CEILING)})
    assert "price_ceiling" not in cal["differences"]


def test_explicit_zero_is_a_value_not_missing():
    """0.0 是值（AGENTS 红线 2）：显式「不设上界」不许被 `or` 掉成 10.0。"""
    cal = storage.risk_caliber({"price_ceiling": 0.0})
    assert cal["price_ceiling"] == 0.0
    assert "price_ceiling" in cal["differences"]


# ---------- 4. rebalance 真的把它传下去（纪律 59） ----------

def _run_one_factor_src() -> str:
    return inspect.getsource(rebalance_mod._run_one_factor)


def test_rebalance_reads_price_ceiling_from_caliber():
    src = _run_one_factor_src()
    assert 'float(caliber["price_ceiling"])' in src
    # 不许有第二份 `risk.get("price_ceiling", ...)`（纪律 116）
    assert 'risk.get("price_ceiling"' not in src


def test_rebalance_computes_caliber_before_run_backtest():
    src = _run_one_factor_src()
    assert src.index("caliber = risk_caliber(") < src.index("res = run_backtest(")


def test_etf_leg_is_exempt_from_stock_price_ceiling():
    """ETF 腿必须传 0.0：10 元是个股 close 门槛，与页面 `_is_etf(...)` 三分支同口径。"""
    src = _run_one_factor_src()
    assert "0.0 if is_etf else" in src
    router = (REPO_ROOT / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    assert "price_ceiling=req.price_ceiling if not _is_etf(req.universe) else 0.0" in router


# ---------- 5. 不许出现第二份字面量 ----------

def test_no_hardcoded_price_ceiling_literal_in_rebalance():
    """`core/paper/` 里不许把 `price_ceiling` 写成裸数字（必须走 caliber 或显式 0.0 例外）。"""
    for py in (REPO_ROOT / "core" / "paper").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg != "price_ceiling":
                    continue
                if isinstance(kw.value, ast.Constant):
                    # 唯一允许的裸值：ETF 分支的 0.0（= 不设上界）
                    assert float(kw.value.value) == 0.0, (
                        f"{py.name}: price_ceiling 被写成字面量 {ast.dump(kw.value)}"
                    )
