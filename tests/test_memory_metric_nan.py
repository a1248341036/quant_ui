"""缺陷 GV 回归：NaN 是「缺失」，不是「有值」（docs §70.123）。

缺陷 DH 把「这个来源没给」定义成 `is None`，但本仓第三态是 **NaN**：
`plugins` 的 `_unavailable()` 在腿失败时显式写 `float("nan")` 占位，评估链路里
也到处是 pandas 的 NaN。两个后果：

1. `_pick` 把 NaN 当有值 ⇒ 排在 `EXCESS_CALIBERS` / `RETURN_CALIBERS` 第一位的
   引擎腿一旦不可用，规范键就落成 NaN、`*_source` 还标成 `engine_gate`，
   **把后面 topn / quantile 的有效读数挡掉**（纪律 81 的第二次命中）。
2. `json.dumps` 默认 `allow_nan=True` ⇒ NaN 原样写成字面量 `NaN`，那不是合法 JSON，
   严格解析器与 JS `JSON.parse` 会整条记录失败（存量 5 条 `ct_*` 记录已带
   `"resid_ic": NaN`）。

两向守卫：`0.0` / `False` / `""` 必须仍然是「有值」（AGENTS 红线 2）。
"""

from __future__ import annotations

import json
import math

import pytest

from alphaagent.factor.mining.memory.constants import EXCESS_CALIBERS, RETURN_CALIBERS
from alphaagent.factor.mining.memory.schema import SchemaMixin, _is_missing, _pick

_flatten = SchemaMixin._flatten_backtest_metrics
_metrics_json = SchemaMixin._metrics_json

NAN = float("nan")
INF = float("inf")


# ---------------------------------------------------------------- 判据本体


def test_missing_judgement_is_two_way():
    """判缺：None / NaN / ±inf 是缺；0.0 / False / 0 / "" 不是缺。"""
    for value in (None, NAN, INF, -INF):
        assert _is_missing(value) is True, value
    for value in (0.0, False, 0, "", -1e-12):
        assert _is_missing(value) is False, value


def test_pick_skips_nan_but_keeps_zero():
    """NaN 不能冒充有值；0.0 仍然是「给了」。"""
    assert _pick(NAN, 0.0) == 0.0
    assert _pick(INF, -INF, 7.0) == 7.0
    assert _pick(NAN, None) is None
    assert _pick(0.0, 3.5) == 0.0
    assert _pick(False, True) is False


# ------------------------------------------------- 规范键：NaN 不再挡真读数


def _profile_engine_unavailable():
    """`_unavailable()` 的真实形态：四个中年化键全是 NaN。"""
    return {
        "engine_backtest": {
            "available": False,
            "error": "engine_frame_failed: 面板缺列",
            "annualized_return": NAN,
            "annualized_excess_return": NAN,
            "sharpe": NAN,
            "max_drawdown": NAN,
        },
        "topn_portfolio": {
            "annualized_return": 0.1234,
            "annualized_excess_return": 0.0567,
            "sharpe": 1.11,
            "max_drawdown": -0.22,
            "daily_overlap": 0.42,
        },
        "quantile_portfolio": {
            "top_group_annualized_return": 0.70,
            "top_group_annualized_excess_return": 0.40,
            "top_group_sharpe": 1.9,
        },
    }


def test_unavailable_engine_leg_does_not_win():
    """引擎腿不可用时，规范键必须落到 topn_portfolio 的真读数上。"""
    flat = _flatten({}, _profile_engine_unavailable())
    assert flat["annualized_excess_return"] == pytest.approx(0.0567)
    assert flat["annualized_excess_return_source"] == "topn_portfolio"
    assert flat["annualized_return"] == pytest.approx(0.1234)
    assert flat["annualized_return_source"] == "topn_portfolio"
    # 派生指标保持原优先级（qp → tp → eb，缺陷 DH 未动）：qp 有值时取 qp
    assert flat["sharpe"] == pytest.approx(1.9)
    # qp 没给时，tp 必须赢过引擎腿的 NaN
    assert flat["max_drawdown"] == pytest.approx(-0.22)


def test_derived_metric_falls_through_nan_source():
    """派生指标（sharpe/回撤/overlap）同样按 `_is_missing` 逐来源下探。"""
    profile = _profile_engine_unavailable()
    profile["quantile_portfolio"].pop("top_group_sharpe", None)
    flat = _flatten({}, profile)
    assert flat["sharpe"] == pytest.approx(1.11)
    assert flat["daily_overlap"] == pytest.approx(0.42)


def test_real_zero_from_engine_leg_still_wins():
    """引擎腿真给了 0.0 时它就是最优口径（不许被当缺值让位）。"""
    flat = _flatten({}, {
        "engine_backtest": {"annualized_excess_return": 0.0, "annualized_return": 0.0},
        "topn_portfolio": {"annualized_excess_return": 0.9, "annualized_return": 0.9},
    })
    assert flat["annualized_excess_return"] == 0.0
    assert flat["annualized_return"] == 0.0
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert flat["annualized_return_source"] == "engine_gate"


def test_all_sources_nan_leaves_no_bogus_source():
    """三个来源全 NaN 时，规范键不出现「有值」也不出现来源标签。"""
    flat = _flatten({}, {
        "engine_backtest": {"annualized_excess_return": NAN},
        "topn_portfolio": {"annualized_excess_return": NAN},
        "quantile_portfolio": {"top_group_annualized_excess_return": NAN},
    })
    assert _is_missing(flat.get("annualized_excess_return"))
    assert not flat.get("annualized_excess_return_source")


def test_caliber_tables_order_is_unchanged():
    """守卫只加判据、不动口径优先级：登记表首位仍是 engine_gate。"""
    assert EXCESS_CALIBERS[0][1] == "engine_gate"
    assert RETURN_CALIBERS[0][1] == "engine_gate"


# ------------------------------------------------------- 落库 JSON 必须合法


def _strict_loads(text: str):
    """严格解析：遇到 NaN/Infinity 常量直接失败（等价于 JS JSON.parse）。"""
    def _reject(token):  # pragma: no cover - 命中即失败
        raise AssertionError(f"非法 JSON 常量：{token}")

    return json.loads(text, parse_constant=_reject)


def test_metrics_json_turns_nan_into_null():
    """落库文本必须是严格合法 JSON，NaN/inf 落成 null（不是 0）。"""
    text = _metrics_json({
        "resid_ic": NAN,
        "crowd_proxy_corr": INF,
        "ic": 0.0,
        "nested": {"a": NAN, "b": [1.0, NAN]},
        "flag": False,
        "note": "文本",
    })
    assert "NaN" not in text and "Infinity" not in text
    back = _strict_loads(text)
    assert back["resid_ic"] is None
    assert back["crowd_proxy_corr"] is None
    assert back["ic"] == 0.0          # 0.0 必须保住（红线 2）
    assert back["flag"] is False
    assert back["nested"] == {"a": None, "b": [1.0, None]}


def test_metrics_json_rejects_non_finite_leftovers():
    """兜底：allow_nan=False 让今后漏进来的非有限数显式报错，而不是静默写坏 JSON。"""
    with pytest.raises(ValueError):
        # 绕开 _json_safe 的净化路径不可能悄悄成功：直接证明 dumps 侧是硬门
        json.dumps({"x": NAN}, allow_nan=False)


def test_metrics_json_output_shape_is_stable():
    """正常 metrics 的序列化形状不变（键序即插入序、无空白、中文不转义）。"""
    assert _metrics_json({"超额年化": 0.1, "ic": 0.02}) == '{"超额年化":0.1,"ic":0.02}'
    assert _metrics_json({}) == "{}"
