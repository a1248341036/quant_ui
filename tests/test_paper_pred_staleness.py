"""缺陷 QA（2026-12-16）：调仓日「信号整行缺失」不允许被记成「策略决定空仓」。

三个分支必须分开：
1. 分数正常 → 走原口径（`proceed`），不留痕；
2. 尾部停更超阈值 → **保持原持仓**（`hold`）+ 可见告警 + 计数进 trades；
3. 完全没有分数文件 → 仍抛 `ValueError`（不许静默空仓）。

第三条不在本文件测（那是 `_inject_pred_factor` 的既有行为，见
`tests/test_pred_edge_coverage.py`）；这里测 1/2 与动作判据本身。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import trading_config
from core.engine.stale_signal import (
    ACTION_HOLD,
    ACTION_PROCEED,
    SIGNAL_STATES,
    STATE_EMPTY,
    STATE_OK,
    STATE_UNKNOWN,
    signal_row_state,
    stale_hold_decision,
    summarize_holds,
    warn_if_stale,
)

DAYS = pd.bdate_range("2026-11-02", periods=30)


def _fmat(live_rows: slice, n_codes: int = 4) -> np.ndarray:
    """构造 fmat：只有 live_rows 指定的行有分数，其余整行 NaN。"""
    arr = np.full((len(DAYS), n_codes), np.nan)
    arr[live_rows] = 0.5
    return arr


# ── 1. 三态读数 ────────────────────────────────────────────────


def test_row_with_scores_is_ok() -> None:
    st = signal_row_state(_fmat(slice(0, 30)), 10, DAYS)
    assert st.state == STATE_OK
    assert st.score_count == 4
    assert st.gap_days == 0
    assert st.is_empty is False


def test_empty_row_reports_gap_in_trading_days() -> None:
    # 最后一份有效分数在第 19 行（2026-11-27），信号日第 20 行（11-30）
    st = signal_row_state(_fmat(slice(0, 20)), 20, DAYS)
    assert st.state == STATE_EMPTY
    assert st.score_count == 0
    assert st.gap_days == 1
    assert st.last_covered == DAYS[19]
    assert "整行无分数" in st.reason


def test_gap_counts_only_backward_not_forward() -> None:
    """尾部缺口不许把「以后才会有的分数」算成当前有分数（那是前视）。"""
    arr = np.full((len(DAYS), 3), np.nan)
    arr[25] = 0.9          # 未来某一行有分数
    st = signal_row_state(arr, 20, DAYS)
    assert st.state == STATE_EMPTY
    assert st.last_covered is None
    assert st.gap_days is None      # 信号日**之前**从未有过分数
    assert "此前从未有过分数" in st.reason


def test_unknown_states_are_enumerated() -> None:
    assert signal_row_state(None, 0, DAYS).state == STATE_UNKNOWN
    out = signal_row_state(_fmat(slice(0, 30)), 999, DAYS)
    assert out.state == STATE_UNKNOWN
    assert "越界" in out.reason
    assert set(SIGNAL_STATES) == {STATE_OK, STATE_EMPTY, STATE_UNKNOWN}


# ── 2. 动作判据 ───────────────────────────────────────────────


def test_fresh_scores_proceed_without_message() -> None:
    st = signal_row_state(_fmat(slice(0, 30)), 29, DAYS)
    action, msg = stale_hold_decision(st, has_positions=True)
    assert action == ACTION_PROCEED
    assert msg == ""


def test_stale_with_positions_holds_and_warns() -> None:
    st = signal_row_state(_fmat(slice(0, 20)), 29, DAYS)   # 尾部缺 10 行
    action, msg = stale_hold_decision(st, has_positions=True)
    assert action == ACTION_HOLD
    assert "保持原持仓不变" in msg
    assert "缺陷 QA" in msg
    # 阈值 10 天、缺口 10 天 ⇒ 升级成「错误」
    assert msg.startswith("错误")


def test_stale_below_threshold_is_warning_only_but_still_holds() -> None:
    """阈值只决定告警级别，**不决定动作**：偶发一天缺分也必须保持持仓。"""
    st = signal_row_state(_fmat(slice(0, 29)), 29, DAYS)   # 尾部缺 1 行
    action, msg = stale_hold_decision(st, has_positions=True, max_gap_days=10)
    assert action == ACTION_HOLD
    assert msg.startswith("警告")
    assert "1 个交易日" in msg


def test_no_positions_means_proceed() -> None:
    """没有持仓时「保持」与「清仓」是同一件事，不该报停更。"""
    st = signal_row_state(_fmat(slice(0, 20)), 29, DAYS)
    action, msg = stale_hold_decision(st, has_positions=False)
    assert action == ACTION_PROCEED
    assert "无仓位可保" in msg


def test_hold_switch_off_reproduces_old_caliber() -> None:
    st = signal_row_state(_fmat(slice(0, 20)), 29, DAYS)
    action, msg = stale_hold_decision(st, has_positions=True, hold=False)
    assert action == ACTION_PROCEED
    assert "旧口径" in msg


def test_default_threshold_comes_from_config_center() -> None:
    """阈值不许硬编码在守卫里（配置中心纪律）。"""
    assert trading_config.STALE_SIGNAL_MAX_GAP_DAYS == 10
    assert trading_config.STALE_SIGNAL_HOLD is True
    st = signal_row_state(_fmat(slice(0, 20)), 29, DAYS)   # 缺口 10
    assert stale_hold_decision(st, True)[1].startswith("错误")
    assert stale_hold_decision(st, True, max_gap_days=11)[1].startswith("警告")


# ── 3. 告警与画像 ─────────────────────────────────────────────


def test_warn_only_once_per_run(capsys) -> None:
    st = signal_row_state(_fmat(slice(0, 20)), 29, DAYS)
    _a, msg = stale_hold_decision(st, True)
    flag = [False]
    for _ in range(5):
        warn_if_stale(st, ACTION_HOLD, msg, once_flag=flag)
    err = capsys.readouterr().err
    assert err.count("保持原持仓不变") == 1


def test_summarize_distinguishes_not_applied_from_zero() -> None:
    empty = summarize_holds([])
    assert empty["applied"] is False
    assert empty["hold_days"] == 0
    got = summarize_holds([
        {"date": "2026-12-01", "gap_days": 1},
        {"date": "2026-12-02", "gap_days": 2},
    ])
    assert got["applied"] is True
    assert got["hold_days"] == 2
    assert got["max_gap_days"] == 2
    assert got["first_date"] == "2026-12-01"
    assert got["last_date"] == "2026-12-02"


def test_engine_result_carries_stale_signal_block() -> None:
    """引擎必须把画像随读数交出去，否则「连续 N 天」在盘上数不出来。"""
    src = (trading_config.__file__ or "")
    assert src.endswith("trading_config.py")
    from core.engine import simulate as sim_mod
    import inspect
    body = inspect.getsource(sim_mod._simulate)
    assert '"stale_signal"' in body
    assert '"stale_signal_hold"' in body
    # 两条支路都必须有守卫（现金支路 + 权重支路）
    assert body.count("signal_row_state(") >= 2
    assert body.count("stale_hold_decision(") >= 2
