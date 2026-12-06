"""场外基金单位净值的分红/份额折算跳空（缺陷 ES / §70.70）。

单位净值不含现金分红：除权当天净值跳空，而引擎把 ``shares × nav`` 当市值
⇒ 分红被记成真实亏损、永不回补。这里锁定三件事：

1. 孤立跳空被识别并按前复权对齐（净值连续、总回报不被吃掉）；
2. 真实暴跌（自身波动率同时抬高的日子）不被误当成分红；
3. 低于 10% 下限的小额分红不动手（已知局限，修完仍是下界）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.assets import (
    FUND_NAV_ADAPTER,
    FUND_PAYOUT_MIN_DROP,
    repair_fund_nav_payouts,
)


def _nav_frame(values: dict[str, list[float]]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(next(iter(values.values()))))
    return pd.DataFrame(values, index=idx)


def test_payout_jump_is_levelled_and_returns_survive(capsys):
    """1.50 → 1.00 的 -33% 大额分红不该被记成亏损。"""
    flat = [1.5] * 40 + [1.0]
    mat = _nav_frame({"000001": flat})
    fixed, n, worst = repair_fund_nav_payouts(mat)

    assert n == 1
    assert worst < -0.30
    # 除权日及之后整段按比例前复权：净值保持连续
    assert np.isclose(fixed["000001"].iloc[-1], 1.5)
    assert np.isclose(fixed["000001"].pct_change().abs().max(), 0.0)
    out = capsys.readouterr().out
    assert "净值跳空 1 次" in out and "缺陷 ES" in out


def test_post_payout_return_path_is_preserved():
    """除权后一天的真实涨跌必须保留，不能被修复造出反向跳空。"""
    # 40 天 1.5 → 分红除权到 1.0 → 次日真实 +10%
    mat = _nav_frame({"000001": [1.5] * 40 + [1.0, 1.1, 1.2]})
    fixed, n, _ = repair_fund_nav_payouts(mat)

    assert n == 1
    tail = fixed["000001"].iloc[-3:]
    assert np.allclose(tail.pct_change().dropna().to_numpy(), [0.10, 1.2 / 1.1 - 1])
    # 总回报 = 真实 1.2/1.5（除权前的涨幅被抹平，但不再是假的 -33%）
    assert np.isclose(fixed["000001"].iloc[-1], 1.5 * 1.2)


def test_real_crash_is_not_treated_as_payout():
    """自身波动率高的真实暴跌不触发修复（8σ 门槛）。"""
    rng = np.random.default_rng(7)
    noisy = list(1.0 * np.cumprod(1 + rng.choice([0.03, -0.03], 80)))
    noisy.append(noisy[-1] * (1 - 0.12))  # -12% 真实下跌
    mat = _nav_frame({"000001": noisy})
    fixed, n, _ = repair_fund_nav_payouts(mat)

    assert n == 0
    assert np.isclose(fixed["000001"].iloc[-1], noisy[-1])


def test_small_dividend_is_left_alone():
    """已知局限：低于下限的小额分红识别不出来，必须原样保留而不误报。"""
    mat = _nav_frame({"000001": [1.5] * 40 + [1.5 * (1 - FUND_PAYOUT_MIN_DROP / 2)]})
    fixed, n, _ = repair_fund_nav_payouts(mat)

    assert n == 0
    assert np.isclose(fixed["000001"].iloc[-1], mat["000001"].iloc[-1])


def test_adapter_panel_uses_repaired_nav(capsys):
    """端到端：build_panel 出的 close 是修过的净值，且打可见告警。"""
    dates = pd.date_range("2024-01-01", periods=45)
    navs = [1.5] * 40 + [1.0, 1.05, 1.06, 1.07, 1.08]
    data = pd.DataFrame(
        {"date": dates, "code": "000001", "nav": navs}
    )
    panel = FUND_NAV_ADAPTER.build_panel(data)

    assert set(panel["code"].astype(str)) == {"000001"}
    series = panel.set_index("date")["close"]
    assert np.isclose(series.iloc[0], 1.5)
    # 分红后净值不再掉到 1.0 附近，而是从 1.5 继续
    assert series.iloc[-1] > 1.5
    assert "缺陷 ES" in capsys.readouterr().out


def test_adapter_panel_without_payout_has_no_warning(capsys):
    dates = pd.date_range("2024-01-01", periods=45)
    data = pd.DataFrame(
        {"date": dates, "code": "000002", "nav": np.linspace(1.0, 1.1, 45)}
    )
    panel = FUND_NAV_ADAPTER.build_panel(data)

    assert np.allclose(
        panel.sort_values("date")["close"].to_numpy(), np.linspace(1.0, 1.1, 45)
    )
    assert "缺陷 ES" not in capsys.readouterr().out
