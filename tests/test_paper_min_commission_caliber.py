"""缺陷 MU（§70.231）：模拟盘新建股票账户的最低佣金被静默关掉（模拟盘 ≠ 回测的第五次命中）。

背景：引擎侧 `core/assets.STOCK_PROFILE.min_commission` 一直是 5.0，而 `core/paper/storage`
的 `DEFAULT_RISK["min_commission"]` 是 0.0。`rebalance._run_one_factor` 从合并后的 risk 里
取值并**显式**传给 `run_backtest`，而 `prepare` 的回落条件写的是「`is None` 才用 profile」
⇒ 传进来的 0.0 覆盖了 5.0，**最低佣金在模拟盘里从未生效过**。与 GI / HU / HV 同族
（同一批「模拟盘走的不是回测那套规则」），只是这次漏的是成本项。

实测（`data/db/quant.db`，同为 5 万本金）：
  · 账户 7（`min_commission=5.0`）422 笔成交里 **232 笔（55.0%）**恰好 5.0000 元，中位 5.0000；
  · 账户 8/9（`=0.0`）中位 **1.2291 / 3.2699** 元 —— 同一批单，成本差 4 倍。

本文件锁五件事（与 `test_paper_price_ceiling.py` 同构）：
1. 口径表登记了 `min_commission`，参照值真源只有 `trading_config.MIN_COMMISSION`；
2. `DEFAULT_RISK["min_commission"]` 仍是 **0.0**（= 历史重放口径）⇒ 存量账户逐位不变；
3. 新账户 `NEW_ACCOUNT_RISK_CALIBER` 写成 5.0，从此与引擎 profile / 回测同尺；
4. `rebalance._run_one_factor` 真的把它传进 `run_backtest`（纪律 59：改默认值不传参 = 空转）；
5. `core/` 里不许出现第二份 `5.0` 字面量（纪律 116）。
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from core import trading_config
from core.assets import ETF_PROFILE, STOCK_PROFILE
from core.engine import run_backtest
from core.paper import rebalance as rebalance_mod
from core.paper import storage

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------- 1. 口径登记 + 参照真源 ----------

def test_min_commission_is_registered_in_paper_caliber_keys():
    assert "min_commission" in storage.PAPER_CALIBER_KEYS


def test_backtest_reference_comes_from_config_center():
    """参照值 = 引擎 profile 的那把尺子，真源只有 `trading_config.MIN_COMMISSION`（纪律 116）。"""
    assert storage.BACKTEST_REFERENCE_CALIBER["min_commission"] == pytest.approx(
        float(trading_config.MIN_COMMISSION)
    )
    assert float(trading_config.MIN_COMMISSION) > 0.0


def test_profile_and_config_center_share_one_constant():
    """`STOCK_PROFILE` 不许再写裸 5.0 —— 真源必须是配置中心那一个常量。"""
    assert STOCK_PROFILE.min_commission == pytest.approx(float(trading_config.MIN_COMMISSION))
    assets_src = (REPO_ROOT / "core" / "assets.py").read_text(encoding="utf-8")
    assert "min_commission=trading_config.MIN_COMMISSION" in assets_src
    assert "min_commission=5.0" not in assets_src


def test_engine_signature_accepts_min_commission():
    """旋钮必须是 `run_backtest` 的真形参，否则「登记了但传不进去」。"""
    assert "min_commission" in inspect.signature(run_backtest).parameters


def test_api_request_default_comes_from_config_center():
    """缺陷 MU 的老二：**API 建户路径**默认值写 0.0，经 `risk.setdefault` 覆盖账户口径。

    这条断言是 OCR review 抓出来的（一轮制，已修）：`AccountRequest.min_commission`
    若是 0.0，`account_create` 会把它 setdefault 进 risk_config，而 `create_account`
    的合并顺序让 risk_config 最内层优先 ⇒ 页面建户的股票账户仍是 0.0。
    """
    from backend.routers.paper import AccountRequest

    req = AccountRequest(name="t", strategy_name="t", factor="mom20",
                         universe="全A主板", capital=50_000.0, top_n=10, freq="monthly")
    assert req.min_commission == pytest.approx(float(trading_config.MIN_COMMISSION))
    router_src = (REPO_ROOT / "backend" / "routers" / "paper.py").read_text(encoding="utf-8")
    assert "min_commission: float = trading_config.MIN_COMMISSION" in router_src
    assert "min_commission: float = 0.0" not in router_src


# ---------- 2. 默认值不变（存量账户逐位重放） ----------

def test_default_risk_keeps_historical_zero():
    """0.0 = 历史模拟盘一直在用的口径；改成 None 会让 prepare 回落 profile，等于改历史成交。"""
    assert storage.DEFAULT_RISK["min_commission"] == pytest.approx(0.0)


def test_new_account_gets_engine_caliber():
    assert storage.NEW_ACCOUNT_RISK_CALIBER["min_commission"] == pytest.approx(
        float(trading_config.MIN_COMMISSION)
    )


def test_new_stock_account_merges_to_five():
    """与 `account.create_account` 同一条合并顺序：DEFAULT_RISK → 新账户口径 → 调用方显式值。"""
    risk = {**storage.DEFAULT_RISK, **storage.NEW_ACCOUNT_RISK_CALIBER}
    assert risk["min_commission"] == pytest.approx(float(trading_config.MIN_COMMISSION))


def test_legacy_account_replay_unchanged():
    """存量账户 risk_config 里存的是 0.0 字面值 ⇒ 重放必须仍是 0.0。"""
    risk = {**storage.DEFAULT_RISK, **{"min_commission": 0.0}}
    assert risk["min_commission"] == pytest.approx(0.0)


def test_etf_profile_is_still_five():
    """ETF 腿不受影响（本来就是 5.0，走 `ETF_PROFILE`）。"""
    assert ETF_PROFILE.min_commission == pytest.approx(float(trading_config.ETF_MIN_COMMISSION))


# ---------- 3. 差异必须显式随读数走（纪律 79 / 123） ----------

def test_legacy_account_is_reported_as_diverging():
    cal = storage.risk_caliber(None)
    assert "min_commission" in cal["differences"]
    assert cal["matches_backtest_default"] is False
    assert cal["differences"]["min_commission"]["account"] == pytest.approx(0.0)
    assert cal["differences"]["min_commission"]["backtest_default"] == pytest.approx(
        float(trading_config.MIN_COMMISSION)
    )


def test_account_on_engine_caliber_reports_no_divergence():
    cal = storage.risk_caliber({"min_commission": float(trading_config.MIN_COMMISSION)})
    assert "min_commission" not in cal["differences"]


def test_explicit_zero_is_a_value_not_missing():
    """0.0 是值（AGENTS 红线 2）：显式「不设最低佣金」不许被 `or` 掉成 5.0。"""
    cal = storage.risk_caliber({"min_commission": 0.0})
    assert cal["min_commission"] == 0.0
    assert "min_commission" in cal["differences"]


def test_engine_caliber_kwargs_carries_it():
    """`engine_caliber_kwargs` 是「模拟盘 == 回测」守卫（缺陷 HW）的输入，必须带这一项。"""
    kw = storage.engine_caliber_kwargs({"min_commission": float(trading_config.MIN_COMMISSION)})
    assert kw["min_commission"] == pytest.approx(float(trading_config.MIN_COMMISSION))


# ---------- 4. rebalance 真的把它传下去（纪律 59） ----------

def _run_one_factor_src() -> str:
    return inspect.getsource(rebalance_mod._run_one_factor)


def test_rebalance_passes_min_commission_explicitly():
    src = _run_one_factor_src()
    assert "min_commission=" in src
    # `None` 才回落 profile（prepare 的判定），`0.0` 是**值**必须原样传下去，不许被 `or` 吃掉
    assert 'risk["min_commission"]' in src
    assert 'risk.get("min_commission") is not None' in src
    assert "min_commission=5.0" not in src  # 不许出现第二份字面量


def test_caliber_is_computed_before_run_backtest():
    """口径必须在 `run_backtest` 之前算出来并参与调用（否则登记了也是空转）。"""
    src = _run_one_factor_src()
    assert src.index("risk_caliber(") < src.index("res = run_backtest(")


# ---------- 5. 不许出现第二份字面量 ----------

def test_no_hardcoded_min_commission_literal_in_core():
    """`core/` 里除配置中心定义处外，不许再写 `min_commission=5.0` 这类裸数字。"""
    hits: list[str] = []
    for py in (REPO_ROOT / "core").rglob("*.py"):
        if py.name == "trading_config.py":
            continue  # 真源定义处
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "min_commission" and isinstance(kw.value, ast.Constant):
                        hits.append(f"{py.relative_to(REPO_ROOT)}:{node.lineno} = {kw.value.value}")
            elif isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if (isinstance(k, ast.Constant) and k.value == "min_commission"
                            and isinstance(v, ast.Constant) and isinstance(v.value, (int, float))
                            and not isinstance(v.value, bool) and float(v.value) > 0.0):
                        hits.append(f"{py.relative_to(REPO_ROOT)}:{node.lineno} = {v.value}")
    assert not hits, "口径数字必须走 trading_config.MIN_COMMISSION：" + "; ".join(hits)
