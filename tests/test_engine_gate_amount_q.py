"""engine_gate.amount_q 配置链路（2026-12-03，docs 12.14/12.15）。

缺陷 M 的回归护栏：`amount_q` 此前根本没有渠道进入 `run_engine_gate`——
`EngineGateCriteria` 无此字段，而 `DeliveryCriteria.from_spec` 的 `_fill` 只放行
dataclass 已声明字段，所以 research_spec 里写 `amount_q` 也会被静默丢弃，
门禁一直回落 `run_backtest` 的签名默认 0.3（配置中心写 0.2、注释写 0.2、
ML 链路要求 0——四个值）。

这里锁四件事：
1. 裸默认是 None（沿用引擎默认，向后兼容，不改存量行为）；
2. from_spec 能把它透传到 EngineGateCriteria（不再被 _fill 丢弃）；
3. 越界值被 research_spec 的 _bounded_number 拒绝；
4. run_engine_gate 在 policy 带键时真的把它塞进 run_backtest 的 kwargs。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _toy_panel() -> pd.DataFrame:
    dates = pd.date_range("2023-01-02", periods=6, freq="D")
    codes = ["000001", "000002", "000003"]
    idx = pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"])
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "am20": 1e8,
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0,
            "amount": 1e8,
            "turnover_rate": 1.0,
            "volume": 1e6,
        },
        index=idx,
    )


def test_amount_q_default_is_none():
    """裸构造默认 None = 沿用引擎默认（0.3），不改旧行为。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria

    assert EngineGateCriteria().amount_q is None


def test_amount_q_flows_through_from_spec():
    """spec 里的 amount_q 必须活着到达 EngineGateCriteria（此前被 _fill 丢弃）。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
    from alphaagent.factor.mining.research_spec import default_research_spec

    spec = default_research_spec("technical")
    eg = spec["delivery_policy"]["production"]["engine_gate"]
    eg["amount_q"] = 0.0
    obj = DeliveryCriteria.from_spec(spec)
    assert obj.engine_gate.amount_q == pytest.approx(0.0)

    # 反向：未配置时保持 None，不被默认值覆盖成某个具体数字
    spec2 = default_research_spec("technical")
    assert DeliveryCriteria.from_spec(spec2).engine_gate.amount_q is None


@pytest.mark.parametrize("bad", [-0.1, 1.5, 2.0])
def test_amount_q_out_of_range_rejected(bad):
    """越界值必须报错，不能静默生效。"""
    from alphaagent.factor.mining.research_spec import build_run_research_spec

    spec = {
        "mode": "technical",
        "delivery_policy": {"production": {"engine_gate": {"amount_q": bad}}},
    }
    with pytest.raises(Exception):
        build_run_research_spec(spec)


def test_amount_q_reaches_run_backtest(monkeypatch):
    """policy 带 amount_q 时，run_engine_gate 必须把它传进 run_backtest。"""
    import core.engine as ce
    from alphaagent.factor.mining.delivery import engine_gate as eg_mod

    seen: dict = {}

    def _fake_backtest(*args, **kwargs):
        seen.update(kwargs)
        return {
            "metrics": {
                "总收益": 0.0, "年化收益": 0.0, "年化波动": 0.0, "夏普": 0.0,
                "最大回撤": 0.0, "卡玛": 0.0, "胜率": 0.0,
                "超额年化": 0.0, "超额夏普": 0.0,
            },
            "nav": pd.Series([1.0, 1.0]),
            "cash_history": [0.0, 0.0],
            "rejections": [],
            "trades": None,
        }

    monkeypatch.setattr(ce, "run_backtest", _fake_backtest)

    panel = _toy_panel()
    scores = np.arange(len(panel), dtype=np.float64)
    eg_mod.run_engine_gate(
        panel, scores,
        val_start="2023-01-02", val_end="2023-01-06",
        policy={"amount_q": 0.0, "capital": 100_000.0},
    )
    assert seen.get("amount_q") == pytest.approx(0.0)

    seen.clear()
    eg_mod.run_engine_gate(
        panel, scores,
        val_start="2023-01-02", val_end="2023-01-06",
        policy={"capital": 100_000.0},
    )
    # 缺键时不覆盖，交给引擎默认（向后兼容）
    assert "amount_q" not in seen
