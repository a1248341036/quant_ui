"""缺陷 HI（§70.134）：模拟盘/回测页的 `amount_q` 与生产 ML 门禁的 `amount_q` 是两个候选域。

背景（AGENTS.md 定调 + §70.86 收口）：`trading_config.AMOUNT_Q = 0.2` 是**全局**默认
（引擎 dataclass / 回测页三处请求模型 / 模拟盘 `DEFAULT_RISK` 都取它），而 ML 生产链路
`train_ml_composite` 的 `--gate-amount-q` **默认是 None**（= 不改引擎默认），AGENTS 要求
显式传 `0`——因为 ML 组合的 alpha 尾部全在 am20 最低 20% 里。⇒ 「按 AGENTS 训练的分数」
和「模拟盘/页面重放它的口径」是两个候选域，而 `PAPER_CALIBER_KEYS` 里此前**没有这个键**
⇒ 按纪律 123，缺登记 = 这条差异永远不可能被报出来。

本文件锁四件事：
1. 口径表里有 `amount_q`，且**两套参照**（回测页默认 vs 生产门禁）各自独立可查；
2. `DEFAULT_RISK["amount_q"]` 仍是 `AMOUNT_Q`（存量账户读数逐位不变，模拟盘全量重放）；
3. `rebalance` 把 `amount_q` 从 `caliber` 取（单一真源，不再写第二份 `risk.get(...)`），
   并**在 `run_backtest` 之前**算出来（纪律 59：只改默认值不传参 = 空转）；
4. 生产参照值的真源只有 `trading_config.PROD_AMOUNT_Q`（纪律 116：不许第二份字面量）。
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


# ---------- 1. 口径表登记 + 两套参照 ----------

def test_amount_q_is_registered_in_paper_caliber_keys():
    assert "amount_q" in storage.PAPER_CALIBER_KEYS


def test_backtest_reference_uses_global_default():
    """回测页三处请求模型都写 `amount_q: float = trading_config.AMOUNT_Q`。"""
    assert storage.BACKTEST_REFERENCE_CALIBER["amount_q"] == pytest.approx(
        float(trading_config.AMOUNT_Q)
    )


def test_prod_reference_comes_from_config_center():
    """生产参照只有 `PROD_AMOUNT_Q` 一个真源，且**只有**它刻意不同于页面默认。"""
    assert storage.PROD_REFERENCE_CALIBER == {
        "amount_q": float(trading_config.PROD_AMOUNT_Q),
    }
    assert storage.PROD_REFERENCE_CALIBER["amount_q"] == pytest.approx(0.0)


def test_two_references_are_not_collapsed():
    """AGENTS 定调的生产口径（0）与页面默认（0.2）必须同时存在，不许合并成一个。"""
    assert trading_config.PROD_AMOUNT_Q != trading_config.AMOUNT_Q


# ---------- 2. 默认值不变（存量账户逐位重放） ----------

def test_default_risk_keeps_legacy_amount_q():
    assert storage.DEFAULT_RISK["amount_q"] == pytest.approx(
        float(trading_config.AMOUNT_Q)
    )
    # 新账户口径 = 回测页默认（不把生产特例写进通用默认）
    assert storage.NEW_ACCOUNT_RISK_CALIBER["amount_q"] == pytest.approx(
        float(trading_config.AMOUNT_Q)
    )


def test_legacy_account_reports_prod_divergence_but_not_page_divergence():
    """存量账户：与回测页**一致**（都是 0.2），与生产门禁**不一致**（0.2 vs 0.0）。"""
    cal = storage.risk_caliber(None)
    assert "amount_q" not in cal["differences"]
    assert cal["matches_prod_caliber"] is False
    assert set(cal["prod_differences"]) == {"amount_q"}
    assert cal["prod_differences"]["amount_q"]["account"] == pytest.approx(
        float(trading_config.AMOUNT_Q)
    )
    assert cal["prod_differences"]["amount_q"]["prod"] == pytest.approx(
        float(trading_config.PROD_AMOUNT_Q)
    )


def test_prod_caliber_account_is_reported_as_matching_prod():
    cal = storage.risk_caliber({"amount_q": float(trading_config.PROD_AMOUNT_Q)})
    assert cal["matches_prod_caliber"] is True
    assert cal["prod_differences"] == {}
    # 但它与回测页默认不一致 —— 两套参照各报各的，谁都不遮蔽谁
    assert "amount_q" in cal["differences"]
    assert cal["matches_backtest_default"] is False


def test_explicit_zero_amount_q_is_a_value_not_missing():
    """0.0 是值（AGENTS 红线 2）：显式写 0.0 不许被 `or` 掉成默认 0.2。"""
    cal = storage.risk_caliber({"amount_q": 0.0})
    assert cal["amount_q"] == 0.0
    cal2 = storage.risk_caliber({"amount_q": None})
    assert cal2["amount_q"] == 0.0  # `_caliber_value` 的 None 归一（浮点缺省 0.0）


# ---------- 3. rebalance 真的把它传下去（纪律 59） ----------

def _run_one_factor_src() -> str:
    return inspect.getsource(rebalance_mod._run_one_factor)


def test_rebalance_reads_amount_q_from_caliber():
    src = _run_one_factor_src()
    assert 'amount_q=float(caliber["amount_q"])' in src
    # 不许再有第二份 `risk.get("amount_q", ...)`（纪律 116）
    assert 'risk.get("amount_q"' not in src


def test_rebalance_computes_caliber_before_run_backtest():
    """结构守卫：口径必须在引擎调用之前算出来，否则传的是上一轮的默认。"""
    src = _run_one_factor_src()
    assert src.index("caliber = risk_caliber(") < src.index("res = run_backtest(")


def test_rebalance_warns_when_prod_caliber_diverges():
    src = _run_one_factor_src()
    assert "matches_prod_caliber" in src
    assert "缺陷 HI" in src


# ---------- 4. 生产口径真源不许出现第二份字面量 ----------

def test_no_hardcoded_gate_amount_q_literal_in_paper():
    """`core/paper/` 里不许出现 `amount_q = 0.0` 这类字面量（必须走 trading_config）。"""
    for py in (REPO_ROOT / "core" / "paper").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg != "amount_q":
                        continue
                    # 允许 `float(caliber["amount_q"])` 之类的表达式，只禁裸数字
                    assert not isinstance(kw.value, ast.Constant), (
                        f"{py.name}: amount_q 被写成字面量 {ast.dump(kw.value)}"
                    )


def test_predict_pipeline_has_no_amount_q_knob():
    """`predict_ml_composite` 不做流动性过滤 ⇒ 生产分数里**保留**着低流动性尾部。

    这条是 HI 的存在前提：如果推分链路自己就按 0.2 剔过一遍，模拟盘再剔一遍只是重复
    同一个口径，不是缺陷。实测它只有低价池/ST/板块三个掩码。
    """
    src = (REPO_ROOT / "scripts" / "predict_ml_composite.py").read_text(encoding="utf-8")
    assert "amount_q" not in src
    assert "_apply_low_price_floor" in src and "_apply_st_mask" in src
