# -*- coding: utf-8 -*-
"""缺陷 GS（§70.120）：换手读数在「出口」丢口径标签，跨 freq 比较没有共同刻度。

GR（§70.119）修了引擎门禁与 `stacking_service`，但同一批 legacy 键在**出口**还按
「换手」直读，一跨频率就变成拿两种刻度同表：

    同一份分数 / 同一 val 窗口（`artifacts/_tmp/probe_gr_turnover.py`）
    freq     legacy/次    per_day/日   跨 freq 读 legacy 的口径
    daily     0.1615      0.1615       —
    weekly    0.5336      0.1110       legacy 说「周频费 3.30 倍」，日频口径是 0.69 倍

方向相反 —— 这不是「哪个数更好看」，是两列量纲不同（缺陷 91/94 同族）。

本回归锁三件事：
① `turnover_fields()` 原样取三档 + 口径标签，缺值留 None、0.0 不被吃、不拿相邻口径顶替；
② 四个出口（全池落盘 / 训练头条 / 执行参数选择 / α158 对比）都改走它；
③ `analyze_overlap_slippage` 里「每次调仓换手 × 年调仓次数」本来就配套，**不许**被
   后来者改成日频键（那会低估年成本 244/n_yr 倍）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from alphaagent.factor.mining.memory.constants import LEGACY_ENGINE_TURNOVER_KEY

ROOT = Path(__file__).resolve().parent.parent


def _helper():
    from alphaagent.factor.mining.delivery.engine_gate import turnover_fields

    return turnover_fields


# ── ① 读出口本身 ────────────────────────────────────────────────────────


def test_reads_all_three_verbatim():
    """三档原值照搬，不做任何重算或四舍五入。"""
    diag = {
        "avg_daily_side_turnover": 0.1110,
        "avg_rebalance_side_turnover": 0.5550,
        LEGACY_ENGINE_TURNOVER_KEY: 0.5336,
        "n_trading_days": 125,
        "n_rebalances": 25,
    }
    out = _helper()(diag)
    assert out["avg_daily_side_turnover"] == 0.1110
    assert out["avg_rebalance_side_turnover"] == 0.5550
    assert out[LEGACY_ENGINE_TURNOVER_KEY] == 0.5336
    assert out["turnover_caliber"] == "per_trading_day"


def test_legacy_only_diag_is_labelled_legacy():
    """存量 run 只有 legacy 键 ⇒ 必须自己招认口径，不能冒充日均（纪律 95）。"""
    out = _helper()({LEGACY_ENGINE_TURNOVER_KEY: 0.2454})
    assert out["avg_daily_side_turnover"] is None
    assert out["avg_rebalance_side_turnover"] is None
    assert out[LEGACY_ENGINE_TURNOVER_KEY] == 0.2454
    assert out["turnover_caliber"] == "per_rebalance_legacy"


def test_zero_turnover_is_a_value_not_missing():
    """0.0 是「真的没换手」，不许被 `or <默认>` 吃成缺值（AGENTS 红线 2）。"""
    out = _helper()({"avg_daily_side_turnover": 0.0, LEGACY_ENGINE_TURNOVER_KEY: 0.0})
    assert out["avg_daily_side_turnover"] == 0.0
    assert out["turnover_caliber"] == "per_trading_day"


@pytest.mark.parametrize("diag", [None, {}, "not-a-dict", 3.14])
def test_degenerate_input_leaves_everything_empty(diag):
    out = _helper()(diag)
    assert out["avg_daily_side_turnover"] is None
    assert out["avg_rebalance_side_turnover"] is None
    assert out[LEGACY_ENGINE_TURNOVER_KEY] is None
    assert out["turnover_caliber"] == "unavailable"


def test_output_keeps_legacy_key_for_old_readers():
    """新读数并入旧字符串键集合时，老读者仍能拿到 legacy 键（向后兼容）。"""
    rec = {"factor": "f1", "excess_annual": 0.1}
    rec.update(_helper()({"avg_daily_side_turnover": 0.2,
                          "avg_rebalance_side_turnover": 0.4,
                          LEGACY_ENGINE_TURNOVER_KEY: 0.35}))
    assert rec["avg_daily_side_turnover"] == 0.2
    assert rec[LEGACY_ENGINE_TURNOVER_KEY] == 0.35
    assert rec["turnover_caliber"] == "per_trading_day"


def test_exported_through_compat_shim():
    """`alphaagent.factor.mining.engine_gate` 是老 import 路径，四个脚本还在用。"""
    from alphaagent.factor.mining.engine_gate import turnover_fields

    assert turnover_fields({"avg_daily_side_turnover": 0.3})["avg_daily_side_turnover"] == 0.3


# ── ② 端到端：真跑门禁，出口拿到的是日频口径 ────────────────────────────

from conftest import CODES, END, START  # noqa: E402


def _engine_frame(panel):
    import numpy as np

    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    mom20 = mi["close"].groupby(level="instrument").transform(lambda s: s.pct_change(20))
    return mi, mom20.to_numpy(dtype=np.float64)


def _gate(mi, factor_values):
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    return run_engine_gate(
        mi,
        factor_values,
        val_start=START,
        val_end=END,
        direction=1,
        policy={
            "enabled": True,
            "selection_mode": "top_n",
            "top_n": 2,
            "freq": "monthly",
            "capital": 1_000_000,
            "min_excess_annual": -1.0,
            "min_excess_sharpe": -1.0,
            "max_drawdown": 1.0,
            "min_daily_overlap": 0.0,
            "min_invested_ratio": 0.0,
            "enforce_turnover_gate": True,
            "max_avg_daily_turnover": 10.0,
        },
    )


def test_gate_diagnostics_feed_helper_end_to_end(panel):
    """门禁诊断 → 出口读数的这条链路，日频口径必须真的到得了出口。"""
    mi, fv = _engine_frame(panel)
    diag = _gate(mi, fv)["diagnostics"]
    out = _helper()(diag)

    assert out["turnover_caliber"] == "per_trading_day"
    assert out["avg_daily_side_turnover"] == diag["avg_daily_side_turnover"]
    assert out["avg_rebalance_side_turnover"] == diag["avg_rebalance_side_turnover"]
    # 低频档（monthly）legacy 明显大于日频口径 —— 出口若读 legacy 就是量纲错
    assert out["avg_daily_side_turnover"] < out[LEGACY_ENGINE_TURNOVER_KEY]


# ── ③ 出口源码守卫（四个脚本不许再按「换手」直读 legacy） ─────────────────


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_full_pool_outlet_uses_helper():
    src = _src("scripts/engine_gate_full_pool.py")
    assert "**turnover_fields(d)" in src
    assert '"avg_daily_turnover": d.get(' not in src
    assert "import run_engine_gate, turnover_fields" in src


def test_train_headline_prints_both_calibers():
    src = _src("scripts/train_ml_composite.py")
    assert "turnover_fields(" in src
    assert "turnover_per_day=" in src
    assert "turnover_per_rebalance=" in src


def test_exec_params_records_caliber():
    src = _src("scripts/select_ml_exec_params.py")
    assert "**turnover_fields(gd)" in src
    assert "turnover_fields  # noqa" in src or ", turnover_fields" in src


def test_compare_table_has_caliber_column():
    src = _src("scripts/compare_alpha158_vs_selfmining.py")
    assert '"turnover": r.get("avg_daily_side_turnover")' in src
    assert '"turnover_caliber"' in src


def test_slippage_script_keeps_per_rebalance_times_rebalances():
    """每次调仓换手 × 年调仓次数是配套的：改日频键会让年成本低估 244/n_yr 倍。"""
    src = _src("scripts/analyze_overlap_slippage.py")
    assert 'r["avg_daily_turnover"]' in src
    assert "avg_daily_side_turnover" not in src.replace('`avg_daily_side_turnover`', "")
    assert "n_yr" in src and "* 2.0 * slip" in src
