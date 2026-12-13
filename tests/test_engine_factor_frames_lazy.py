"""`factor="pred"` 懒构建技术因子帧（缺陷 KA / 审计 §1.14）的回归测试。

背景：`_build_factor_matrix` 无条件 `builder(close, am20, turn20)` 把 20 余个
技术因子帧（rolling mean/std/max …）全算一遍，而 `factor="pred"` 的读数只取
`factors["pred"]` 一格（由 `_inject_pred_factor` 从外部分数注入），其余帧**算完
就地丢掉**。实测 4 个月 × 4,983 列面板上这块占 `run_backtest` 的 **54 %**
（1.841s → 0.847s，2.17×，见 `.temp/time_lazy.py`）。

本测试钉住四件事：
  1. 懒构建与全量构建 **净值逐位相同**、指标逐项相同（等价性，不是近似）；
  2. `factor="pred"` 时技术因子帧**一次都不构建**（monkeypatch 成"一调就炸"）；
  3. 四条「真的会读其它帧」的支路（`factor_weights` / `use_screener` /
     `risk_neutral` / 自定义 `factor_builder`）**仍然构建**——省成本不许省错对象；
  4. 源码结构锁：四条支路任一从条件里消失即红（防止以后被"顺手简化"掉）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest
from core.engine import factor_matrix as fm
from core.engine.factors import build_factor_frames

CODES = ["600000.SH", "600004.SH", "600009.SH"]


def _panel(days: int = 45) -> pd.DataFrame:
    """三只票、逐日缓慢上行的合成面板（不触发涨跌停，成交额充裕）。"""
    dates = pd.bdate_range("2024-01-02", periods=days)
    rows = []
    for j, code in enumerate(CODES):
        px = 10.0 * (1.0 + 0.004 * j) * np.cumprod(np.full(days, 1.0015))
        rows.append(pd.DataFrame({
            "date": dates,
            "code": code,
            "open": px,
            "high": px * 1.01,
            "low": px * 0.99,
            "close": px,
            "turnover": np.full(days, 0.05),
            "amount": np.full(days, 1e9),
            "am20": np.full(days, 1e9),
            "turn20": np.full(days, 0.05),
        }))
    return pd.concat(rows, ignore_index=True)


def _scores(frame: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    # 逐日轮转名次，让组合真的会换手（否则"等价"是平凡成立的）
    arr = np.array([[float((i + k) % 3) for k in range(len(CODES))]
                    for i in range(len(dates))], dtype=float)
    return pd.DataFrame(arr, index=dates, columns=CODES)


def _run(frame: pd.DataFrame, **extra):
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return run_backtest(
        frame,
        codes=CODES,
        factor="pred",
        ascending=False,
        start=dates[0].date().isoformat(),
        end=dates[-1].date().isoformat(),
        capital=100_000.0,
        top_n=2,
        freq="daily",
        warmup_days=25,
        external_scores=_scores(frame),
        slippage_bps=0.0,
        **extra,
    )


def test_lazy_nav_bit_identical() -> None:
    """懒构建 vs 显式全量构建：净值逐位相同、指标逐项相同。"""
    frame = _panel()
    lazy = _run(frame)
    full = _run(frame, factor_builder=build_factor_frames)
    a = np.asarray(lazy["nav"], dtype=float)
    b = np.asarray(full["nav"], dtype=float)
    assert len(a) > 5, "夹具必须真的走出净值序列"
    assert np.array_equal(a, b)
    ma, mb = lazy["metrics"], full["metrics"]
    assert set(ma) == set(mb)
    for k in ma:
        assert ma[k] == mb[k], f"指标 {k} 不一致: {ma[k]} vs {mb[k]}"


def test_pred_never_builds_technical_frames(monkeypatch) -> None:
    """`factor="pred"` 且无多帧消费者 ⇒ 技术因子帧一次都不构建。"""
    def _boom(*a, **k):
        raise AssertionError("factor='pred' 不该构建技术因子帧（缺陷 KA）")

    monkeypatch.setattr(fm, "build_factor_frames", _boom)
    res = _run(_panel())          # 不炸即通过
    assert len(res["nav"]) > 5


@pytest.mark.parametrize("extra", [
    {"factor_weights": {"mom20": 1.0, "vol20": 1.0}},
    {"risk_neutral": True,
     "industry_map": {c: "银行" for c in CODES}},
])
def test_multi_frame_consumers_still_build(monkeypatch, extra) -> None:
    """多因子合成 / 风险中性化仍要技术因子帧 ⇒ 保持全量构建。"""
    calls = {"n": 0}
    real = build_factor_frames

    def _counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(fm, "build_factor_frames", _counting)
    _run(_panel(), **extra)
    # 多因子合成支路会再构建一次（`build_composite_factor` 复用 builder）⇒ 只要求 ≥1
    assert calls["n"] >= 1, f"这条支路必须构建因子帧，实际调用 {calls['n']} 次"


def test_custom_builder_is_never_skipped() -> None:
    """自定义 `factor_builder` 行为未知 ⇒ 必须被调用（不许被懒构建绕过）。"""
    calls = {"n": 0}

    def _builder(c, a, t):
        calls["n"] += 1
        return build_factor_frames(c, a, t)

    _run(_panel(), factor_builder=_builder)
    assert calls["n"] == 1


def test_source_structure_lock() -> None:
    """四条支路与 factor 名必须在懒构建条件里显式出现（结构锁）。"""
    import inspect

    src = inspect.getsource(fm._build_factor_matrix)
    block = src.split("lazy_pred_only = (", 1)[1].split("\n    )", 1)[0]
    for token in ("factor_builder is None", "not factor_weights",
                  'use_screener', "not risk_neutral", 'factor == "pred"'):
        assert token in block, f"懒构建条件缺少 {token}"
