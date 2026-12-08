# -*- coding: utf-8 -*-
"""`quantile_portfolio_metrics` 的建仓方向来源（缺陷 KS / docs §70.190）。

未显式传 ``direction`` 时，它用**本次评估窗口自己的**全样本截面 RankIC 符号挑多头侧
（in-sample selection on sign），与 KR 修掉的 engine gate 旧行为同型；而这条腿正是
研究总结「年化超额」一列的规范来源（缺陷 DH 已证 setdefault 让 quantile 恒胜）。

本条不改读数（改了会让存量读数全部失效），只做两件事：
1. 允许显式覆盖（有 train 窗口/有先验方向的调用方必须传）；
2. 把 ``direction_source`` / ``direction_ric`` / ``direction_ric_days`` 随读数返回，
   **且每个返回分支都必须带**（DF 的教训：只在成功分支给 ⇒ 消费方永远读 None）。
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.metrics import quantile_portfolio_metrics as _qp_public
from alphaagent.factor.metrics.portfolio import quantile_portfolio_metrics as _qpm  # 实现本体

DIR_KEYS = {"direction_source", "direction_ric", "direction_ric_days"}


def _panel(sign: float = 1.0, n_days: int = 6, n_inst: int = 40) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    insts = [f"S{i:03d}" for i in range(n_inst)]
    index = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    x = rng.normal(size=(n_days, n_inst))
    y = sign * x + rng.normal(0, 0.05, (n_days, n_inst))
    fac = pd.Series(x.ravel(), index=index, name="x")
    lab = pd.Series(y.ravel(), index=index, name="label")
    return fac, lab


def _qp(sign: float = 1.0, **kw):
    """走公开包装（它负责注入 `_day_slices`）；行为与实现本体同一条代码路径。"""
    fac, lab = _panel(sign)
    kw.setdefault("cost_bps", 0.0)
    return _qp_public(fac, lab, **kw)


def test_in_sample_sign_is_labelled():
    out = _qp(+1.0)
    assert out["available"] is True
    assert out["direction"] == 1
    assert out["direction_source"] == "in_sample_ic"
    assert out["direction_ric"] > 0
    assert out["direction_ric_days"] > 0
    assert out["long_side"] == "Q10"


def test_in_sample_negative_sign_long_side_is_q1():
    out = _qp(-1.0)
    assert out["direction"] == -1
    assert out["direction_source"] == "in_sample_ic"
    assert out["direction_ric"] < 0
    assert out["long_side"] == "Q1"


def test_explicit_direction_overrides_and_is_labelled():
    """反号因子 + 显式 direction=+1 ⇒ 不许被窗口 RankIC 改写，且标 override。"""
    out = _qp(-1.0, direction=1)
    assert out["direction"] == 1
    assert out["direction_source"] == "override"
    assert out["direction_ric"] is None
    assert out["direction_ric_days"] == 0
    assert out["long_side"] == "Q10"


def test_insufficient_data_branch_carries_direction_keys():
    """每天名数 < min_stocks ⇒ n_days=0 分支；来源键也必须在（否则读者以为「没方向」）。"""
    fac, lab = _panel(+1.0, n_days=4, n_inst=8)
    out = _qp_public(fac, lab, cost_bps=0.0)
    assert out["available"] is False
    assert out["error"] == "insufficient_data"
    assert DIR_KEYS <= set(out)
    assert out["direction_source"] == "in_sample_ic"


def test_collapse_branch_carries_direction_keys():
    """每日截面全同值 ⇒ 分箱塌缩分支；来源键同样必须带。"""
    fac, lab = _panel(+1.0, n_days=6, n_inst=40)
    flat = fac.copy()
    for _dt, idx in flat.groupby(level="datetime").groups.items():
        flat.loc[idx] = 1.0
    out = _qp_public(flat, lab, cost_bps=0.0)
    assert out["available"] is False
    assert out["error"] == "insufficient_distinct_values"
    assert DIR_KEYS <= set(out)
    assert out["direction_source"] == "in_sample_ic"


def test_depth_only_branch_carries_direction_keys():
    fac, lab = _panel(+1.0)
    out = _qp_public(fac, lab, cost_bps=0.0, depth_ks=(5,), depth_only=True)
    assert DIR_KEYS <= set(out)
    assert out["direction_source"] == "in_sample_ic"


def test_public_wrapper_passes_direction_through():
    fac, lab = _panel(-1.0)
    out = _qp_public(fac, lab, cost_bps=0.0, direction=-1)
    assert out["direction"] == -1
    assert out["direction_source"] == "override"


def test_every_return_branch_includes_direction_keys():
    """AST 守卫：实现里每个返回字典都必须展开 `_direction_keys`（DF：漏一个分支 = 静默 None）。"""
    src = inspect.getsource(_qpm)
    tree = ast.parse(inspect.cleandoc(src) if src.startswith((" ", "\t")) else src)
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    # 只走本函数体的语句，**不进嵌套函数**（内部小工具函数的返回字典与本约定无关）
    stack: list[ast.AST] = list(fn.body)
    dict_returns: list[ast.Dict] = []
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            dict_returns.append(node.value)
        stack.extend(ast.iter_child_nodes(node))

    assert len(dict_returns) >= 6, f"返回字典只找到 {len(dict_returns)} 个，守卫可能失效"
    missing = [d.lineno for d in dict_returns if not any(k is None for k in d.keys)]
    assert not missing, f"这些返回分支没展开 _direction_keys：行 {missing}"


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_direction_ric_sign_matches_direction(sign: float):
    out = _qp(sign)
    assert np.sign(out["direction_ric"]) == np.sign(out["direction"])


def test_persisted_metrics_carry_direction_source():
    """落库侧：方向来源必须和规范「年化超额」同行进 `metrics_json`.

    存量 68,584 行里带 rank_ic + 年化超额的 1,755 条记录，`direction` / `*_source` 都是 0 条
    ⇒ 修复前这条信息在入库时就被 `_compact_metrics` 的白名单和 `_safe_float` 一起滤掉了。
    """
    from alphaagent.factor.mining.memory.schema import SchemaMixin

    flat = SchemaMixin._flatten_backtest_metrics(
        {},
        {
            "quantile_portfolio": {
                "top_group_annualized_excess_return": 0.05,
                "top_group_annualized_return": 0.12,
                "direction": -1,
                "direction_source": "in_sample_ic",
                "direction_ric": -0.031,
                "direction_ric_days": 480,
                "long_side": "Q1",
            }
        },
    )
    assert flat["annualized_excess_return_source"] == "quantile_top_group"
    assert flat["annualized_excess_return_direction_source"] == "in_sample_ic"
    assert flat["excess_annual_quantile_direction_ric"] == pytest.approx(-0.031)

    compact = SchemaMixin._compact_metrics(flat)
    assert compact["excess_annual_quantile_direction_source"] == "in_sample_ic"
    assert compact["annualized_excess_return_direction_source"] == "in_sample_ic"
    assert compact["excess_annual_quantile_direction_ric"] == pytest.approx(-0.031)
    assert compact["excess_annual_quantile_direction_days"] == pytest.approx(480)


def test_engine_gate_source_does_not_get_quantile_direction_label():
    """规范键落在 engine_gate 档时，不许挂十分位口径的方向来源（同名量必须同源）。"""
    from alphaagent.factor.mining.memory.schema import SchemaMixin

    flat = SchemaMixin._flatten_backtest_metrics(
        # 缺陷 KW（§70.194）：引擎那一档在 `engine_gate` 里，扁平 `excess_annual` 不算。
        {"engine_gate": {"excess_annual": 0.21}},
        {"quantile_portfolio": {"top_group_annualized_excess_return": 0.05,
                                "direction_source": "in_sample_ic",
                                "direction_ric": 0.02,
                                "direction_ric_days": 480}},
    )
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert "annualized_excess_return_direction_source" not in flat
    # 但十分位自己那一路的来源照旧留着（两把尺子的来源各记各的）
    assert flat["excess_annual_quantile_direction_source"] == "in_sample_ic"
