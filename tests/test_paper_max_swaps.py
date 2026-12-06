"""缺陷 HV（docs §70.145）：模拟盘因子回放补上「硬换手上限」入口。

页面 `BacktestRequest.max_swaps` 有入口、门禁 `bt_kwargs` 有透传、
`engine_gate._RESULT_AFFECTING` 把它列进「会改读数」的名单，模拟盘这条链路
修前连键都没有（`DEFAULT_RISK` 没这个键、`run_backtest(...)` 不传）⇒ 账户存档里
写 `max_swaps` 静默无效（纪律 63）。

它不是「省钱旋钮」：`=1` 等于冻结组合（§70.39 两窗超额 −25.52 / −15.50 pp），
所以这条差异必须能被 `risk_caliber()` 报出来（纪律 123）。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from core import trading_config
from core.paper import storage

ROOT = Path(__file__).resolve().parents[1]
REBALANCE = ROOT / "core" / "paper" / "rebalance.py"


def test_key_registered() -> None:
    assert "max_swaps" in storage.PAPER_CALIBER_KEYS
    assert "max_swaps" in storage.BACKTEST_REFERENCE_CALIBER
    assert "max_swaps" in storage.DEFAULT_RISK


def test_reference_is_config_center_truth() -> None:
    """口径数字只活在配置中心（纪律 58）。"""
    assert storage.BACKTEST_REFERENCE_CALIBER["max_swaps"] == int(
        trading_config.GATE_MAX_SWAPS
    )


def test_new_account_writes_gate_value() -> None:
    assert storage.NEW_ACCOUNT_RISK_CALIBER["max_swaps"] == int(
        trading_config.GATE_MAX_SWAPS
    )


def test_legacy_default_is_engine_default() -> None:
    """存量账户重放必须逐位不变：`DEFAULT_RISK` 用引擎 dataclass 默认。"""
    from core.engine.config import run_backtest

    import inspect

    eng_default = inspect.signature(run_backtest).parameters["max_swaps"].default
    assert storage.DEFAULT_RISK["max_swaps"] == eng_default


def test_legacy_account_reports_the_difference() -> None:
    """偏离量产口径的账户必须被报出来，而不是静默回放。"""
    cal = storage.risk_caliber({"max_swaps": 1})
    assert cal["max_swaps"] == 1
    diffs = cal["differences"]
    assert "max_swaps" in diffs, "写进账户却没被报出 = 纪律 123 的缺登记"
    assert diffs["max_swaps"]["account"] == 1
    assert diffs["max_swaps"]["backtest_default"] == int(trading_config.GATE_MAX_SWAPS)
    assert cal["matches_backtest_default"] is False


def test_explicit_gate_value_is_comparable() -> None:
    cal = storage.risk_caliber({"max_swaps": int(trading_config.GATE_MAX_SWAPS)})
    assert "max_swaps" not in cal["differences"]


def test_zero_is_a_value_not_missing() -> None:
    """显式 0 = 不限换手，是**有意义的取值**（AGENTS 红线 2）。"""
    cal = storage.risk_caliber({"max_swaps": 0})
    assert cal["max_swaps"] == 0


def _call_keywords(path: Path) -> dict[str, str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            label = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if label == "run_backtest":
                return {
                    kw.arg: ast.unparse(kw.value)
                    for kw in node.keywords
                    if kw.arg is not None
                }
    raise AssertionError(f"{path} 里没找到 run_backtest 调用")


def test_replay_reads_max_swaps_from_caliber() -> None:
    kw = _call_keywords(REBALANCE)
    assert "max_swaps" in kw, "模拟盘必须显式传 max_swaps，否则吃引擎默认=空转"
    expr = kw["max_swaps"].replace('"', "'")
    assert "caliber['max_swaps']" in expr, (
        "取值必须走 risk_caliber 单一真源（纪律 116），不要在 rebalance 里再解析一遍"
    )
    src = REBALANCE.read_text(encoding="utf-8")
    assert 'risk.get("max_swaps"' not in src


def test_caliber_computed_before_engine_call() -> None:
    src = REBALANCE.read_text(encoding="utf-8")
    assert src.index("caliber = risk_caliber(") < src.index("res = run_backtest(")


def test_no_bare_max_swaps_literal_in_paper() -> None:
    """结构守卫：`core/paper/*.py` 里不许出现字面量 max_swaps=N（N 非 0）。"""
    bad = []
    for path in (ROOT / "core" / "paper").glob("*.py"):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"max_swaps\s*=\s*(?!0\b)\d", line):
                bad.append(f"{path.name}:{i}: {line.strip()}")
    assert not bad, bad


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
