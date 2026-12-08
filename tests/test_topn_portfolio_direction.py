# -*- coding: utf-8 -*-
"""`topn_portfolio` 的建仓方向来源（缺陷 KR 第二处 / docs §70.189）。

`EvaluationContext` 没有 train/val 概念，插件拿到的 panel 就是**被报告的那个窗口**，
旧实现用该窗口自身的 IC 符号挑建仓方向 ⇒ 符号不稳的因子会被自动翻成正号
（selection on sign）。本条不改读数（改动一眼可见地改变存量研究总结），只做两件事：

1. 允许调用方传 ``direction`` 显式指定（有 train 窗口的链路应当传）；
2. 把 ``direction_source`` / ``direction_ic`` 随读数一起返回。

本文件只验这两件事，不跑引擎（合成面板缺引擎列 ⇒ 走 ``_unavailable`` 分支，
该分支同样必须带标签）。
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from alphaagent.factor.evaluation.context import EvaluationContext
from alphaagent.factor.evaluation.plugins import topn_portfolio
from alphaagent.factor.evaluation.profile import EvaluationProfile

REPO = Path(__file__).resolve().parents[1]
PLUGINS = REPO / "alphaagent" / "factor" / "evaluation" / "plugins.py"


def _panel(sign: float = 1.0, n_days: int = 12, n_inst: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    insts = [f"S{i:03d}" for i in range(n_inst)]
    index = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    x = rng.normal(size=(n_days, n_inst))
    y = sign * x + rng.normal(0, 0.05, (n_days, n_inst))
    return pd.DataFrame({"x": x.ravel(), "label": y.ravel()}, index=index)


def _ctx(panel: pd.DataFrame) -> EvaluationContext:
    return EvaluationContext(
        panel=panel,
        factor=pd.Series(panel["x"].to_numpy(float), index=panel.index, name="x"),
        label=pd.Series(panel["label"].to_numpy(float), index=panel.index, name="label"),
        profile=EvaluationProfile("test", "val"),
        factor_name="x",
    )


def test_in_sample_sign_is_labelled():
    out = topn_portfolio(_ctx(_panel(+1.0)), {})
    assert out["direction"] == 1
    assert out["direction_source"] == "in_sample_ic"
    assert out["direction_ic"] > 0


def test_in_sample_negative_sign():
    out = topn_portfolio(_ctx(_panel(-1.0)), {})
    assert out["direction"] == -1
    assert out["direction_source"] == "in_sample_ic"
    assert out["direction_ic"] < 0


def test_explicit_direction_overrides_and_is_labelled_as_override():
    """反号面板 + 显式 direction=+1 ⇒ 不许被窗口 IC 改写，且来源标成 override。"""
    out = topn_portfolio(_ctx(_panel(-1.0)), {"direction": 1})
    assert out["direction"] == 1
    assert out["direction_source"] == "override"
    assert out["direction_ic"] is None


def test_success_payload_also_carries_direction_source():
    """AST 守卫：成功返回的字典里也必须带 direction_source（不能只在错误分支有）。"""
    src = inspect.getsource(topn_portfolio)
    tree = ast.parse(src)
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
    assert {"direction", "direction_source", "direction_ic"} <= keys, (
        f"topn_portfolio 的返回字典缺方向来源标签，现有键：{sorted(keys)}"
    )
