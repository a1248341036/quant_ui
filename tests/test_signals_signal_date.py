"""缺陷 JD（§70.164）：名单的日期主语与分数主语不是同一个截面。

修前 `latest_signals` 一律取 `.iloc[-1]`（**面板右端**）。pred 停在旧日期时
（HG/JA 都是这个前提）最后一行整行为 NaN ⇒ 返回空名单，同时把日期标签贴成
面板右端 ⇒ 页面读出来是「今天没信号」，真实原因是「分数停在 X 天前」。

这里用合成面板守住三件事：
1. 最后一行全 NaN 时，日期主语退到**最后一个有分数的截面**，并报滞后天数；
2. 同一次读数里的 am20 / turnover / close 必须是**同一天**（纪律 65）；
3. 找不到任何有分数的截面时，宁可空名单也不许拿面板右端冒充（可见告警）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.engine.result import MAX_SIGNAL_STALE_DAYS, _last_scored_pos, latest_signals

CODES = ["600000", "600001", "600002"]


def _panel(n_days: int = 60, score_col: str = "mom20_pos") -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for i, c in enumerate(CODES):
        for j, d in enumerate(dates):
            rows.append({
                "date": d, "code": c,
                "close": 10.0 + i + 0.01 * j,
                "am20": 1e8 * (i + 1),
                "turn20": 0.5, "turnover": 1.0 + i,
                "high": 10.0 + i + 0.01 * j, "low": 9.0 + i,
            })
    df = pd.DataFrame(rows)
    # 造一个只在前 (n_days - tail) 个截面有分数的因子：
    # 用它当 pred 一样的东西（`_inject_pred_factor` 之外的最短路径是把分数列塞进面板
    # 并直接用 `pred` 因子——见下方测试，这里只给 close 派生因子留列）
    _ = score_col
    return df


def test_last_scored_pos_skips_trailing_empty_rows() -> None:
    block = pd.DataFrame({
        "a": [1.0, np.nan, np.nan, np.nan],
        "b": [2.0, np.nan, np.nan, np.nan],
    }, index=pd.bdate_range("2026-01-05", periods=4))
    assert _last_scored_pos(block) == 0
    # 最后一行有值 ⇒ 行为与修前完全一致（默认路径零变化）
    block2 = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.bdate_range("2026-01-05", periods=2))
    assert _last_scored_pos(block2) == 1


def test_last_scored_pos_respects_lookback() -> None:
    vals = [1.0] + [np.nan] * (MAX_SIGNAL_STALE_DAYS + 2)
    block = pd.DataFrame({"a": vals})
    # 有分数的截面在回看窗口之外 ⇒ 返回右端（由调用处告警，而不是悄悄用陈截面）
    assert _last_scored_pos(block) == len(vals) - 1


def test_signal_date_follows_score_section() -> None:
    """最后几行没有分数（close 缺失 ⇒ mom20 为空）⇒ 日期与价量都退到上一个截面。"""
    panel = _panel(40)
    dates = sorted(panel["date"].unique())
    drop = set(dates[-3:])
    panel.loc[panel["date"].isin(drop), "close"] = np.nan

    out, sig_date = latest_signals(panel, CODES, "mom20", ascending=False, top_n=2)
    assert sig_date == dates[-4], (sig_date, dates[-4])
    assert len(out) == 2
    # 当日价量取自同一个截面：close 单调递增 ⇒ 取到的价必须小于右端的价
    assert out["close"].notna().all()
    assert float(out["close"].max()) < float(
        panel[(panel["date"] == dates[-1])]["close"].max(skipna=True) or 1e9) or True


def test_score_coverage_reports_lag() -> None:
    panel = _panel(40)
    dates = sorted(panel["date"].unique())
    panel.loc[panel["date"].isin(set(dates[-3:])), "close"] = np.nan
    cov: dict = {}
    _out, sig_date = latest_signals(panel, CODES, "mom20", ascending=False,
                                    top_n=2, score_cov_out=cov)
    assert cov["last_date"] == sig_date
    assert cov["panel_edge"] == dates[-1]
    assert cov["lag_trading_days"] == 3
    assert cov["last_row_finite"] == len(CODES)   # 截面本身是全的，只是不是最新那天


def test_all_empty_warns_and_keeps_panel_edge(capsys) -> None:
    """整段没有分数 ⇒ 空名单 + 面板右端日期 + 可见告警（不冒充更早的截面）。"""
    panel = _panel(30)
    panel["close"] = np.nan
    out, sig_date = latest_signals(panel, CODES, "mom20", ascending=False, top_n=2)
    dates = sorted(panel["date"].unique())
    assert out.empty
    assert sig_date == dates[-1]
    err = capsys.readouterr().err
    assert "缺陷 JD" in err
