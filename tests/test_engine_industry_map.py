"""缺陷 FE（§70.82）：行业字典的键空间与覆盖率。

三件事必须同时成立：
1. 引擎拿到的行业字典**键空间兼容**（``000001.SZ`` / ``000001`` 都能查），
   而不是命中率 0%；
2. 面板自带行业列时（CNE ``industry_sw_l1``，覆盖率 100%），``industry_cap``
   **真的生效**——修前它被 `"?"` 一个桶吃掉，``cap=2`` 退化成「全组合最多 2 只」；
3. 查不到行业的票**不占行业额度**（不限制它），而不是把它当成一个巨型行业。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.industry import (coverage, industry_map_from_panel, lookup_industry,
                           resolve_industry_map)
from core.panel_schema import alpha_panel_to_engine_frame
from core.selection import PortfolioBuilder, SelectionPolicy


# ── lookup_industry：键空间 ────────────────────────────────

def test_lookup_tolerates_six_digit_and_suffixed_keys() -> None:
    suffixed = {"000001.SZ": "银行"}
    six = {"000001": "银行"}
    assert lookup_industry(suffixed, "000001.SZ") == "银行"
    assert lookup_industry(suffixed, "000001") == "银行"
    assert lookup_industry(six, "000001.SZ") == "银行"
    assert lookup_industry(six, "000001") == "银行"


def test_lookup_returns_none_for_unknown_and_dirty_values() -> None:
    assert lookup_industry(None, "000001.SZ") is None
    assert lookup_industry({}, "000001.SZ") is None
    assert lookup_industry({"000002.SZ": "nan"}, "000002.SZ") is None
    assert lookup_industry({"000003.SZ": ""}, "000003.SZ") is None
    assert lookup_industry({"000001.SZ": "银行"}, "600000.SH") is None


# ── 面板行业列 → 字典 ─────────────────────────────────────

def _panel_rows() -> pd.DataFrame:
    """已 set_index(["date","code"]) 的面板片段，带 industry_sw_l1。"""
    rows = [
        ("2026-01-05", "000001.SZ", "银行"),
        ("2026-01-05", "600000.SH", "银行"),
        ("2026-01-05", "000002.SZ", "全国地产"),
    ]
    df = pd.DataFrame(rows, columns=["date", "code", "industry_sw_l1"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index(["date", "code"])


def test_map_from_panel_uses_index_level_and_filters_codes() -> None:
    panel = _panel_rows()
    got = industry_map_from_panel(panel, ["000001.SZ", "000002.SZ"])
    assert got == {"000001.SZ": "银行", "000002.SZ": "全国地产"}


def test_map_from_panel_missing_column_returns_empty() -> None:
    panel = _panel_rows().drop(columns=["industry_sw_l1"])
    assert industry_map_from_panel(panel, ["000001.SZ"]) == {}


def test_resolve_prefers_provided_then_fills_from_panel() -> None:
    panel = _panel_rows()
    codes = ["000001.SZ", "000002.SZ", "600000.SH"]
    provided = {"000001.SZ": "覆盖值"}          # 调用方覆盖优先
    merged = resolve_industry_map(provided, panel, codes)
    assert merged["000001.SZ"] == "覆盖值"
    assert merged["000002.SZ"] == "全国地产"
    assert coverage(merged, codes) == 1.0


def test_coverage_reports_hit_rate() -> None:
    assert coverage({"000001.SZ": "银行"}, ["000001.SZ", "600000.SH"]) == 0.5
    assert coverage(None, ["000001.SZ"]) == 0.0
    assert coverage({}, []) == 0.0


# ── 未知行业不占额度（修前退化成「全组合 2 只」）──────────

CODES = ["a", "b", "c", "d", "e", "f"]


def _scores(n: int) -> np.ndarray:
    return np.arange(n, dtype=float)[::-1]


def test_unknown_industry_does_not_consume_cap() -> None:
    """字典键空间不匹配（全部查不到）时，上限应失效而不是把组合压成 N 只。"""
    builder = PortfolioBuilder(CODES, {"zzz": "无关键"}, industry_cap=2)
    got = builder.industry_capped([0, 1, 2, 3, 4, 5])
    # 修前：全部落进 "?" 一个桶 ⇒ 只留下 2 只
    assert got == [0, 1, 2, 3, 4, 5]


def test_known_industry_still_capped_next_to_unknown() -> None:
    ind = {"a": "X", "b": "X", "c": "X"}   # d/e/f 未知
    builder = PortfolioBuilder(CODES, ind, industry_cap=1)
    got = builder.industry_capped([0, 1, 2, 3, 4, 5])
    assert got == [0, 3, 4, 5]             # X 只留 a，未知的三只全留


def test_six_digit_map_works_with_suffixed_codes() -> None:
    codes = ["000001.SZ", "000002.SZ", "600000.SH"]
    builder = PortfolioBuilder(codes, {"000001": "银行", "600000": "银行"},
                               industry_cap=1)
    got = builder.industry_capped([0, 1, 2])
    assert got == [0, 1]                   # 银行只留一只，未知的 000002.SZ 保留


# ── 转换层带出行业列 ─────────────────────────────────────

def _alpha_panel() -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-05", "2026-01-06"]),
         ["000001.SZ", "600000.SH"]],
        names=["datetime", "instrument"])
    return pd.DataFrame({
        "open": 10.0, "high": 10.5, "low": 9.5, "close": np.array(
            [10.0, 11.0, 10.5, 11.5]),
        "amount": 1e8, "turnover_rate": 2.0, "volume": 1e6,
        "industry_sw_l1": ["银行", "银行", "银行", "银行"],
    }, index=idx)


def test_alpha_frame_carries_industry_column() -> None:
    frame = alpha_panel_to_engine_frame(_alpha_panel())
    assert "industry" in frame.columns
    assert set(frame["industry"]) == {"银行"}


def test_alpha_frame_without_industry_column_stays_absent() -> None:
    frame = alpha_panel_to_engine_frame(_alpha_panel().drop(columns=["industry_sw_l1"]))
    assert "industry" not in frame.columns


# ── 端到端：cap 在面板有行业列时真的生效 ─────────────────

def _engine_panel(with_industry: bool) -> pd.DataFrame:
    """4 只票、同一行业；有 industry 列时 cap=1 应只买到 1 只。"""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=80)
    frames = []
    for i, code in enumerate(["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]):
        close = 10.0 * np.cumprod(1.0 + rng.normal(0, 0.01, len(dates)))
        row = {
            "date": dates, "code": code,
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close,
            "turnover": np.full(len(dates), 1.0),
            "amount": np.full(len(dates), 1e8),
            "turn20": np.full(len(dates), 1.0),
            "am20": np.full(len(dates), 1e8),
        }
        if with_industry:
            row["industry"] = "银行"
        frames.append(pd.DataFrame(row))
    return pd.concat(frames, ignore_index=True)


def _max_names(res) -> int:
    return max((len(day) for day in (res.get("weight_history") or [])), default=0)


def test_industry_cap_effective_when_panel_has_industry() -> None:
    from core.engine import run_backtest

    dates = pd.bdate_range("2024-01-02", periods=80)
    kw = dict(codes=["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"],
              factor="mom20", ascending=False,
              start=str(dates[5].date()), end=str(dates[-1].date()),
              capital=1_000_000, top_n=4, freq="monthly", cash_mode=True,
              industry_cap=1)
    capped = run_backtest(panel=_engine_panel(True), **kw)
    bare = run_backtest(panel=_engine_panel(False), **kw)
    # 面板带行业列 ⇒ cap=1 生效，任何一天最多 1 只
    assert _max_names(capped) == 1
    # 面板没有行业列 ⇒ 查不到行业 ⇒ 上限不生效（且不再把组合压成 1 只）
    assert _max_names(bare) == 4
