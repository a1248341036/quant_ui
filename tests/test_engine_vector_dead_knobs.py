"""权重向量支路上「有值但不生效」的功能旋钮必须留痕（缺陷 GE，§70.107）。

修前这一族在 `cash_mode=False` / `long_short=True` 的向量支路上**改了等于没改**：

| 旋钮 | 现金支路（`use_cash`） | 权重向量支路（修前） |
|---|---|---|
| `chandelier_mult` | `simulate.py` 调 `execute_stop_losses` 真卖 | `stop_mat` 算了但没人读 |
| `regime_adx` / `regime_scale` | `build_targets` 里按市场 ADX 缩目标 | 只走了 `gate` / `rank_select` |
| `vol_target_annual` 等 | `build_targets` 里按 σ_p 缩目标 | 同上 |
| `max_swaps` | `build_targets(max_swaps=...)` | `build_targets` 根本没被调 |

修前是**无声空转**：无异常、无日志、净值逐位不变。这正是纪律 63「参数有值 ≠ 生效」
最坏的一种——用户以为在测「加止损/加 regime 降仓/加波动率目标/限换手」，实际跑的是
满仓等权，而且没有任何迹象。

修法：单一来源清单 `simulate._VECTOR_DEAD_KNOBS` + 一次可见告警（只报**被显式请求**的，
即值 ≠ 默认）。本文件的第 2/3 条测试是那次修复的判据——**同时**要求「净值逐位不变」
（确实不生效）与「必须打出告警」（不再静默）；旋钮哪天真的实现了，第一条立刻翻红，
强制把它从清单里删掉。
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest
from core.engine.config import BacktestConfig
from core.engine.simulate import _VECTOR_DEAD_KNOBS

CODES = [f"60000{i}.SH" for i in range(8)]
CAPITAL = 1_000_000.0
PX0 = np.array([3.5, 8.2, 15.0, 27.6, 63.0, 158.0, 412.0, 1800.0])
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"

# 先涨后跌的合成路径：跌段足够深，Chandelier 在现金支路上一定会触发
# （否则「阳性对照」会误判成「这个旋钮本来就没用」）。
DEAD_NAMES = tuple(name for name, _, _ in _VECTOR_DEAD_KNOBS)


def _frame(levels: np.ndarray, dates) -> pd.DataFrame:
    out = []
    for i, c in enumerate(CODES):
        lv = levels[:, i]
        out.append(pd.DataFrame({
            "date": dates, "code": c,
            # high/low 要真比 close 宽，否则 ATR=0、止损线恒等于当日最高价，
            # 现金支路的阳性对照永远不触发。
            "open": lv, "high": lv * 1.02, "low": lv * 0.98, "close": lv,
            "turnover": np.full(len(dates), 0.05),
            "amount": np.full(len(dates), 1e9),
            "am20": np.full(len(dates), 1e9),
            "turn20": np.full(len(dates), 0.05),
            "adjfactor": np.ones(len(dates)),
            "is_st": np.zeros(len(dates)),
        }))
    return pd.concat(out, ignore_index=True)


def _scores(dates) -> pd.DataFrame:
    return pd.DataFrame(
        {c: [float(-((j + i) % len(CODES))) for i in range(len(dates))]
         for j, c in enumerate(CODES)},
        index=pd.DatetimeIndex(dates),
    )


def _run(levels, dates, *, cash_mode: bool, long_short: bool = False, **knobs) -> dict:
    return run_backtest(
        _frame(levels, dates), codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=CAPITAL, top_n=4, freq="daily", warmup_days=0,
        external_scores=_scores(dates),
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0, selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False,
        cash_mode=cash_mode, long_short=long_short, short_n=2,
        limit_flags=False,
        min_commission=0.0, spread_bps=0.0, slippage_bps=0.0,
        **knobs,
    )


def _nav(res: dict) -> np.ndarray:
    return np.asarray(res["nav"], dtype=np.float64)


@pytest.fixture(scope="module")
def dates():
    return pd.bdate_range("2024-01-02", periods=45)


@pytest.fixture(scope="module")
def levels(dates):
    """25 天 +1%/日 的上涨，之后 20 天 −4%/日 的下跌（合成，无随机）。"""
    n = len(dates)
    drift = np.concatenate([np.full(25, 0.010), np.full(n - 25, -0.040)])
    return PX0[None, :] * np.cumprod(1.0 + drift)[:, None]


# ── 清单本身的结构约束 ────────────────────────────────────────────────


def test_dead_knob_list_is_single_source_and_named_after_real_fields():
    """清单里的名字必须是 `BacktestConfig` 真实字段——改名会立刻炸，不会静默失效。"""
    fields = {f.name for f in dataclasses.fields(BacktestConfig)}
    assert DEAD_NAMES, "清单不能是空的"
    missing = [n for n in DEAD_NAMES if n not in fields]
    assert not missing, f"清单里有不存在的字段: {missing}"
    # 每个旋钮都要有一句人话说明（告警直接拿它渲染）
    assert all(note.strip() for _, _, note in _VECTOR_DEAD_KNOBS)


def test_dead_knob_list_excludes_knobs_the_vector_branch_honors():
    """守门：已经生效的旋钮不许留在清单里（否则告警就成了噪声）。"""
    for name in ("position_scale", "no_trade_band", "buffer_ratio",
                 "amount_q", "industry_cap", "top_n"):
        assert name not in DEAD_NAMES, f"{name} 在权重支路是生效的"


# ── 判据：不生效 + 必须告警（成对，缺一不可）────────────────────────────


@pytest.mark.parametrize("name,value", [
    ("chandelier_mult", 2.0),
    ("regime_adx", 5.0),
    ("vol_target_annual", 0.20),
    ("max_swaps", 1),
])
def test_dead_knob_is_inert_in_vector_branch(levels, dates, name, value):
    """权重支路：把旋钮从默认改成请求值，净值必须**逐位不变**（确实没人读）。"""
    base = _run(levels, dates, cash_mode=False)
    arm = _run(levels, dates, cash_mode=False, **{name: value})
    assert np.array_equal(_nav(base), _nav(arm)), (
        f"{name} 在权重支路上已经生效了 —— 从 _VECTOR_DEAD_KNOBS 里删掉它")


@pytest.mark.parametrize("name,value", [
    ("chandelier_mult", 2.0),
    ("regime_adx", 5.0),
    ("vol_target_annual", 0.20),
    ("max_swaps", 1),
])
def test_dead_knob_warns_in_vector_branch(levels, dates, name, value, capsys):
    """权重支路：请求了就必须在 stderr 上看到它（修前是完全静默）。"""
    capsys.readouterr()
    _run(levels, dates, cash_mode=False, **{name: value})
    err = capsys.readouterr().err
    assert "缺陷 GE" in err, err
    assert name in err, err


def test_vector_branch_is_quiet_when_no_dead_knob_requested(levels, dates, capsys):
    """没人碰这些旋钮时不许刷屏（默认值不是缺陷）。"""
    capsys.readouterr()
    _run(levels, dates, cash_mode=False)
    err = capsys.readouterr().err
    assert "缺陷 GE" not in err, err


def test_cash_branch_never_reports_dead_knobs(levels, dates, capsys):
    """现金支路是真的会执行这些旋钮，不许误报「本支路没有实现」。"""
    capsys.readouterr()
    _run(levels, dates, cash_mode=True, chandelier_mult=2.0,
         adx_filter=1.0, regime_adx=5.0, vol_target_annual=0.20, max_swaps=1)
    err = capsys.readouterr().err
    assert "向量化支路" not in err, err


# ── 阳性对照：旋钮本身是真的有用，只是这条支路没有实现 ──────────────────


def test_cash_branch_chandelier_really_changes_nav(levels, dates):
    """现金支路上 `chandelier_mult` 必须真的改净值，否则上面那条测试没有意义。"""
    off = _run(levels, dates, cash_mode=True)
    on = _run(levels, dates, cash_mode=True, chandelier_mult=2.0)
    assert not np.array_equal(_nav(off), _nav(on)), (
        "Chandelier 在现金支路上也没生效 —— 合成路径的跌段不够深，阳性对照失效")


def test_cash_branch_regime_scale_really_changes_nav(levels, dates):
    """现金支路上 `regime_adx` 必须真的改净值（阈值拉高 ⇒ 每天判弱市 ⇒ 目标×0.5）。

    前提：ADX 矩阵只在 `adx_filter>0` 时才算，故这里同时传 `adx_filter=1.0`
    （只提供矩阵、不筛股）。只设 `regime_adx` 的那种情形由下一条测试覆盖。
    """
    off = _run(levels, dates, cash_mode=True, adx_filter=1.0)
    on = _run(levels, dates, cash_mode=True, adx_filter=1.0, regime_adx=100.0)
    assert not np.array_equal(_nav(off), _nav(on)), (
        "regime 降仓在现金支路上也没生效 —— 阳性对照失效")


def test_regime_adx_without_adx_filter_is_inert_but_warns(levels, dates, capsys):
    """`regime_adx` 缺 `adx_filter` 时矩阵不存在 ⇒ 静默完全失效（必须告警）。"""
    capsys.readouterr()
    base = _run(levels, dates, cash_mode=True)
    capsys.readouterr()
    arm = _run(levels, dates, cash_mode=True, regime_adx=100.0)
    err = capsys.readouterr().err
    assert np.array_equal(_nav(base), _nav(arm)), "矩阵缺失时 regime 居然生效了"
    assert "缺陷 GE" in err and "adx_filter" in err, err


def test_vector_branch_still_honors_position_scale(levels, dates):
    """反向守门：真正生效的旋钮（`position_scale`）在权重支路必须改净值。"""
    full = _run(levels, dates, cash_mode=False)
    half = _run(levels, dates, cash_mode=False, position_scale=0.5)
    assert not np.array_equal(_nav(full), _nav(half)), (
        "position_scale 在权重支路失效了 —— 这是 AGENTS 代码红线 1")


# ── 结构守卫 ─────────────────────────────────────────────────────────


def test_structural_guard_dead_knobs_go_through_single_source():
    """清单必须只有一处、且告警从它派生（禁止在告警里手写字段名）。"""
    src = SIMULATE.read_text(encoding="utf-8")
    assert re.search(r"_VECTOR_DEAD_KNOBS\s*:\s*tuple", src)
    assert "_requested_dead_knobs(cfg)" in src
    assert src.count("缺陷 GE") >= 2  # 表头注释 + 告警正文
    # 告警正文里不许再出现手写旋钮名（那样就又变成手挑字段了）
    warn_block = src[src.index("_dead = _requested_dead_knobs(cfg)"):]
    warn_block = warn_block[:warn_block.index("for t in range(1, T)")]
    for name in DEAD_NAMES:
        assert name not in warn_block, f"告警里手写了 {name}，应只从清单派生"
