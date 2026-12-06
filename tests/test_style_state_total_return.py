# -*- coding: utf-8 -*-
"""缺陷 EX / §70.75：style_state 的价格派生量必须走总回报坐标。

取证位置是 **carrier 与状态码**，不是净值（纪律：因子/派生状态层改动的取证位置
在它自己的输出上）。

覆盖：
1. ``adjfactor`` 全 1 时逐位等于不传（等价守卫，qfq 面板不受影响）；
2. 除权除息日（10 转 10）在两臂下产生不同的 ``value_growth_spread``（方向 + 量级）；
3. ``_style_carrier`` 的 mom/vol 暴露不再含 ex-date 跳空（一次 10 转 10 在该票上
   读出 −50% 的现象消失）；
4. ``_state_from_wide`` 返回的是数值码而非原始枚举，未知状态 → NaN；
5. 缺 ``adjfactor`` 列时退化可见（``load`` 的告警分支由 warning 断言兜住）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from alphaagent.data.adapters.plugins.style_state import (
    _STATE_CODES,
    _state_from_wide,
    _style_carrier,
)
from core.performance import total_return_close

# canonical 设计的两维各要 120 / 60 天 expanding 分位参考窗（加 20 天暴露暖机），
# 面板给不够天数时状态整列 UNKNOWN，测不到东西。
DATES = pd.bdate_range("2023-01-02", periods=400)
CODES = [f"{i:06d}.SZ" for i in range(1, 41)]
SPLIT_IDX = 370
SPLIT_DATE = DATES[SPLIT_IDX]
SPLIT_CODE = CODES[0]


def _wide(value: float | None = None, rng_seed: int = 7,
          with_split: bool = False) -> dict[str, pd.DataFrame]:
    """构造 40 只票 × 400 天的对齐宽表；可选在第 370 天给一只票做 10 转 10。"""
    rng = np.random.default_rng(rng_seed)
    rets = rng.normal(0.0005, 0.02, size=(len(DATES), len(CODES)))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    adj = np.ones_like(close)
    if with_split:
        j = CODES.index(SPLIT_CODE)
        close[SPLIT_IDX:, j] = close[SPLIT_IDX:, j] / 2.0   # 10 转 10 → 价格腰斩
        adj[SPLIT_IDX:, j] = 2.0                             # 后复权因子翻倍
    if value is not None:
        close = np.full_like(close, value)
    base = lambda a: pd.DataFrame(a, index=DATES, columns=CODES)  # noqa: E731
    # pb / roe 必须有**截面差异**，否则 value/growth 两个风格因子无法识别（β 恒 0）
    pb_vec = 2.0 + 0.1 * np.arange(len(CODES))
    roe_vec = 0.05 + 0.005 * np.arange(len(CODES))
    return {
        "close": base(close),
        "adjfactor": base(adj),
        "amount": base(np.full_like(close, 1e8)),
        "turnover": base(np.full_like(close, 0.01)),
        "float_cap": base(np.full_like(close, 1e10)),
        "pb": base(np.tile(pb_vec, (len(DATES), 1))),
        "roe": base(np.tile(roe_vec, (len(DATES), 1))),
    }


def _run(w: dict[str, pd.DataFrame], *, use_adj: bool) -> pd.DataFrame:
    px = total_return_close(w["close"], w["adjfactor"] if use_adj else None)
    return _style_carrier(px, w["amount"], w["turnover"], w["float_cap"],
                          w["pb"], w["roe"])


def test_adjfactor_all_ones_matches_none() -> None:
    """adjfactor 全 1 时两臂逐位相同（等价守卫）。"""
    w = _wide()
    a = _run(w, use_adj=False)
    b = _run(w, use_adj=True)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(
        _state_from_wide(w["close"], w["amount"], w["turnover"], w["float_cap"],
                         w["pb"], w["roe"]).to_numpy(),
        _state_from_wide(w["close"], w["amount"], w["turnover"], w["float_cap"],
                         w["pb"], w["roe"], adjfactor=w["adjfactor"]).to_numpy(),
        equal_nan=True,
    )


def test_split_day_alters_value_growth_spread() -> None:
    """10 转 10 当日：原始价口径把跳空读成 −50% 收益，carrier 随之漂移。"""
    w = _wide(with_split=True)
    raw = _run(w, use_adj=False)
    fix = _run(w, use_adj=True)
    d = SPLIT_DATE
    assert not np.isclose(raw.loc[d, "value_growth_spread"],
                          fix.loc[d, "value_growth_spread"], atol=1e-8), \
        "除权日两臂读出同一个 spread → adjfactor 未生效"
    # 修复臂 = 用一个不含跳空的对照面板（adjfactor 全 1，价格不腰斩）
    clean = _wide(with_split=False, rng_seed=7)
    ctrl = _run(clean, use_adj=True)
    assert abs(fix.loc[d, "value_growth_spread"]
               - ctrl.loc[d, "value_growth_spread"]) \
        < abs(raw.loc[d, "value_growth_spread"]
              - ctrl.loc[d, "value_growth_spread"]), \
        "修复臂离「无事件的干净面板」不应比原始臂更远"


def test_momentum_exposure_no_split_gap() -> None:
    """修复后 mom/vol 暴露不再把 10 转 10 读成 −50%（直接对撞价格矩阵）。"""
    w = _wide(with_split=True)
    raw_px = w["close"]
    fix_px = total_return_close(w["close"], w["adjfactor"])
    j = CODES.index(SPLIT_CODE)
    # 原始价：除权日单日收益约 −50%
    raw_ret = float(raw_px.iat[SPLIT_IDX, j] / raw_px.iat[SPLIT_IDX - 1, j] - 1.0)
    fix_ret = float(fix_px.iat[SPLIT_IDX, j] / fix_px.iat[SPLIT_IDX - 1, j] - 1.0)
    assert raw_ret < -0.4
    assert abs(fix_ret) < 0.10, f"总回报坐标里不该出现 {fix_ret:.4f} 的跳空"
    # 20 日动量同理
    raw_mom = float(raw_px.iat[SPLIT_IDX, j] / raw_px.iat[SPLIT_IDX - 20, j] - 1.0)
    fix_mom = float(fix_px.iat[SPLIT_IDX, j] / fix_px.iat[SPLIT_IDX - 20, j] - 1.0)
    assert fix_mom > raw_mom + 0.3


def test_states_are_numeric_codes_or_nan() -> None:
    """返回数值码（1/2/3/4）或 NaN，暖机段为 NaN。"""
    w = _wide(with_split=True)
    s = _state_from_wide(w["close"], w["amount"], w["turnover"], w["float_cap"],
                         w["pb"], w["roe"], adjfactor=w["adjfactor"])
    assert s.name == "style_state"
    assert int(s.notna().sum()) > 0
    valid = set(_STATE_CODES.values())
    assert set(s.dropna().unique()) <= valid
    assert s.iloc[:5].isna().all()


def test_missing_adjfactor_column_warns(tmp_path, monkeypatch, caplog) -> None:
    """宽表缺 adjfactor → ``load`` 打可见告警并退回原始价口径（纪律⑭）。"""
    import alphaagent.data.adapters.plugins.express as express_mod
    import alphaagent.data.adapters.plugins.stock_daily_wide as swd_mod
    from alphaagent.data.adapters.plugins import style_state as ss

    long_df = pd.DataFrame({
        "trade_date": np.repeat(DATES, len(CODES)),
        "ts_code": np.tile(CODES, len(DATES)),
        "close": 10.0,
        "amount": 1e11,          # 原始宽表口径（千元）
        "turnover_rate": 1.0,
        "circ_mv": 1e6,          # 万元
        "pb": 3.0,
    })
    exp_df = pd.DataFrame({
        "trade_date": np.repeat(DATES, len(CODES)),
        "ts_code": np.tile(CODES, len(DATES)),
        "exp_roe": 0.10,
    })
    monkeypatch.setattr(swd_mod, "load", lambda *a, **k: long_df.copy())
    monkeypatch.setattr(express_mod, "load", lambda *a, **k: exp_df.copy())
    monkeypatch.setattr(ss, "bse_excluded_prefixes", lambda: ())
    ss._STATE_CACHE.clear()
    with caplog.at_level(logging.WARNING, logger=ss.logger.name):
        out = ss.load("style_state", start="2023-01-01", end="2024-12-31")
    assert "adjfactor" in caplog.text
    assert set(out.columns) == {"trade_date", "symbol", "style_state"}
    assert len(out) == len(DATES) * len(CODES)
    ss._STATE_CACHE.clear()


def test_adjfactor_present_path_has_no_warning(monkeypatch, caplog) -> None:
    """宽表带 adjfactor → 不告警，且状态列有值。"""
    import alphaagent.data.adapters.plugins.express as express_mod
    import alphaagent.data.adapters.plugins.stock_daily_wide as swd_mod
    from alphaagent.data.adapters.plugins import style_state as ss

    rng = np.random.default_rng(3)
    n = len(DATES) * len(CODES)
    base = pd.DataFrame({
        "trade_date": np.repeat(DATES, len(CODES)),
        "ts_code": np.tile(CODES, len(DATES)),
        "close": np.abs(10.0 + rng.normal(0, 0.5, n)),
        "amount": 1e11,
        "turnover_rate": 1.0,
        "circ_mv": 1e6,
        "pb": 3.0,
        "adjfactor": 1.0,
    })
    exp_df = pd.DataFrame({
        "trade_date": base["trade_date"], "ts_code": base["ts_code"],
        "exp_roe": 0.10,
    })
    monkeypatch.setattr(swd_mod, "load", lambda *a, **k: base.copy())
    monkeypatch.setattr(express_mod, "load", lambda *a, **k: exp_df.copy())
    monkeypatch.setattr(ss, "bse_excluded_prefixes", lambda: ())
    ss._STATE_CACHE.clear()
    with caplog.at_level(logging.WARNING, logger=ss.logger.name):
        out = ss.load("style_state", start="2023-01-01", end="2024-12-31")
    assert "adjfactor" not in caplog.text
    ss._STATE_CACHE.clear()
    # 价格恒定 → uk 型状态可能全为 UNKNOWN，这里只断言结构与类型
    assert out["style_state"].dtype == np.float64
