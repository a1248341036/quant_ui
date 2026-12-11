"""回归：运营总览「最新名单」的价格/一手金额/可负担三态（缺陷 OL / docs §70.276）。

修前三病（都在这一个函数里）：
①`load_panel_from_cne(start=last, end=last)` 只求分数日那一天 ⇒ 面板数据只要比 pred 晚一天
  就整份取空（真实语料 pred 2026-11-27 / 面板 2026-11-25 ⇒ 10 只全部无价）；
②`total_lot_amount = top["lot_amount"].fillna(0).sum()` ⇒ 缺价读成 **0 元**（缺价 ≠ 免费），
  部分缺价时静默少算且不给分母；
③`affordable_700` 对 NaN 走 `bool(... and ...)` ⇒ **False** ⇒「不知道价」印成「买不起一手」。

这里全部用合成面板 + monkeypatch 的加载器，**绝不真加载面板**（重型操作，见 AGENTS 内存红线）。
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from backend import stacking_ops_service as ops
from core import trading_config as tc


# ── 构造合成面板 ────────────────────────────────────────────────────────────
def _panel(days, prices, *, is_st=None):
    """days × codes 的面板（MultiIndex: datetime/instrument），只造 close/is_st/is_trade。"""
    rows = []
    for d in days:
        for code, px in prices.items():
            rows.append({
                "datetime": pd.Timestamp(d),
                "instrument": code,
                "close": px if not isinstance(px, dict) else px.get(d),
                "is_st": bool((is_st or {}).get(code, False)),
                "is_trade": True,
            })
    df = pd.DataFrame(rows).set_index(["datetime", "instrument"])
    return df


def _score_df(day, scores):
    return pd.DataFrame({
        "date": [pd.Timestamp(day)] * len(scores),
        "code": list(scores.keys()),
        "score": list(scores.values()),
    })


@pytest.fixture(autouse=True)
def _stub_loader(monkeypatch):
    """默认把加载器打成一个「永远返回空面板」的桩，单个用例再各自覆盖。"""
    import alphaagent.data.adapters.cnequity as ce

    calls = {}

    def fake(**kwargs):
        calls.update(kwargs)
        raise RuntimeError("no panel in this test")

    monkeypatch.setattr(ce, "load_panel_from_cne", fake)
    return calls


# ── `_price_day`：窗口取「≤ 分数日的最后一个交易日」 ────────────────────────
def test_price_day_picks_last_trading_day_not_exact_day():
    """面板止于 11-25、分数日是 11-27 ⇒ 取 11-25 并把那一天回传（修前 `xs` 抛 KeyError）。"""
    panel = _panel(["2026-11-24", "2026-11-25"], {"600000": 10.0})
    pday, price_date = ops._price_day(panel, pd.Timestamp("2026-11-27"))
    assert price_date == pd.Timestamp("2026-11-25")
    assert pday is not None and len(pday) == 1
    assert pday["close"].iloc[0] == 10.0


def test_price_day_exact_day_when_available():
    panel = _panel(["2026-11-25", "2026-11-27"], {"600000": 10.0})
    _, price_date = ops._price_day(panel, pd.Timestamp("2026-11-27"))
    assert price_date == pd.Timestamp("2026-11-27")


def test_price_day_returns_none_when_panel_has_nothing_before_day():
    """面板全部晚于分数日 ⇒ 没有可用截面（回传 None，由调用方写进 caliber）。"""
    panel = _panel(["2026-11-30"], {"600000": 10.0})
    pday, price_date = ops._price_day(panel, pd.Timestamp("2026-11-27"))
    assert pday is None and price_date is None


def test_price_day_normalizes_and_dedups_index():
    panel = _panel(["2026-11-27"], {"600000.SH": 10.0})
    pday, _ = ops._price_day(panel, pd.Timestamp("2026-11-27"))
    assert list(pday.index) == ["600000"]


# ── `_lot_block`：一手金额 / 合计分母 / 可负担三态 ──────────────────────────
def _top(codes):
    return pd.DataFrame({"code": codes, "score": [0.5] * len(codes)})


def test_lot_block_full_coverage_sums_normally():
    close = pd.Series([6.23, 7.38], index=["600000", "600001"])
    rows, agg = ops._lot_block(_top(["600000", "600001"]), close, 100, 700.0)
    assert [r["lot_amount"] for r in rows] == [623.0, 738.0]
    assert agg["total_lot_amount"] == 1361.0
    assert agg["lot_amount_priced"] == 2 and agg["lot_amount_unknown"] == 0
    assert agg["close_coverage"] == 1.0
    assert rows[0]["affordable_lot"] is True and rows[1]["affordable_lot"] is False


def test_lot_block_zero_priced_is_none_not_zero():
    """修前这里印「top10 一手合计 0 元」——缺价不是免费。"""
    rows, agg = ops._lot_block(_top(["600000", "600001"]), pd.Series(dtype=float), 100, 700.0)
    assert agg["total_lot_amount"] is None
    assert agg["lot_amount_priced"] == 0 and agg["lot_amount_unknown"] == 2
    assert agg["close_coverage"] == 0.0
    assert [r["lot_amount"] for r in rows] == [None, None]
    assert [r["affordable_lot"] for r in rows] == [None, None]


def test_lot_block_partial_coverage_sums_priced_only_and_reports_denominator():
    close = pd.Series([6.23], index=["600000"])
    rows, agg = ops._lot_block(_top(["600000", "600002"]), close, 100, 700.0)
    assert agg["total_lot_amount"] == 623.0          # 只加有价那 1 只
    assert agg["lot_amount_priced"] == 1 and agg["lot_amount_unknown"] == 1
    assert agg["close_coverage"] == 0.5              # 分母随读数下发
    assert rows[1]["affordable_lot"] is None         # 不知道价 ≠ 买不起


def test_lot_block_budget_none_disables_affordability():
    """预算读不出时不许给 True/False（三态里只有 None）。"""
    close = pd.Series([6.23], index=["600000"])
    rows, agg = ops._lot_block(_top(["600000"]), close, 100, None)
    assert rows[0]["affordable_lot"] is None
    assert agg["lot_budget"] is None
    assert agg["total_lot_amount"] == 623.0          # 合计与预算无关，照给


def test_lot_block_uses_lot_size_not_hardcoded_100():
    close = pd.Series([6.0], index=["600000"])
    rows, agg = ops._lot_block(_top(["600000"]), close, 200, 700.0)
    assert rows[0]["lot_amount"] == 1200.0 and rows[0]["affordable_lot"] is False
    assert agg["lot_size"] == 200


# ── 预算唯一真源 ────────────────────────────────────────────────────────────
def test_budget_default_comes_from_trading_config():
    assert ops._watchlist_lot_budget() == float(tc.WATCHLIST_LOT_BUDGET_YUAN) == 700.0


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None, "x"])
def test_budget_invalid_values_become_none(monkeypatch, bad):
    monkeypatch.setattr(tc, "WATCHLIST_LOT_BUDGET_YUAN", bad, raising=False)
    assert ops._watchlist_lot_budget() is None


def test_budget_missing_attribute_becomes_none(monkeypatch):
    monkeypatch.delattr(tc, "WATCHLIST_LOT_BUDGET_YUAN", raising=False)
    assert ops._watchlist_lot_budget() is None


# ── 端到端：`_latest_watchlist` 的请求窗口与三态读数 ────────────────────────
def _fake_loader(panel):
    def fake(**kwargs):
        fake.kwargs = kwargs
        return panel
    return fake


def test_latest_watchlist_requests_window_not_single_day(monkeypatch):
    """窗口必须向前留出 lookback（修前 start=end=分数日），且 keep_columns 只取两列。"""
    import alphaagent.data.adapters.cnequity as ce

    panel = _panel(["2026-11-25"], {"600000": 6.23})
    fake = _fake_loader(panel)
    monkeypatch.setattr(ce, "load_panel_from_cne", fake)

    out = ops._latest_watchlist(_score_df("2026-11-27", {"600000": 0.9}))
    assert fake.kwargs["end"] == "2026-11-27"
    assert fake.kwargs["start"] < "2026-11-27"
    assert fake.kwargs["keep_columns"] == ("close", "is_st")
    assert fake.kwargs["include_fundamentals"] is False
    # 用了哪一天必须随读数下发（纪律 364）
    assert out["price_date"] == "2026-11-25"
    assert out["score_date"] == "2026-11-27"
    assert out["price_note"] and "2026-11-25" in out["price_note"]
    assert out["items"][0]["close"] == 6.23
    assert out["total_lot_amount"] == 623.0


def test_latest_watchlist_reports_unknown_price_in_caliber(monkeypatch):
    """一只都没价：合计 None + 明写原因，不再印 0 元。"""
    import alphaagent.data.adapters.cnequity as ce

    panel = _panel(["2026-11-30"], {"600000": 6.23})   # 全部晚于分数日
    monkeypatch.setattr(ce, "load_panel_from_cne", _fake_loader(panel))

    out = ops._latest_watchlist(_score_df("2026-11-27", {"600000": 0.9}))
    assert out["price_date"] is None and out["price_note"] is None
    assert out["total_lot_amount"] is None
    assert out["items"][0]["close"] is None
    assert out["items"][0]["affordable_lot"] is None
    notes = " ".join(out["caliber"]["not_delivered"])
    assert "close" in notes and "没有数据" in notes


def test_latest_watchlist_loader_failure_names_the_exception(monkeypatch):
    out = ops._latest_watchlist(_score_df("2026-11-27", {"600000": 0.9}))
    notes = " ".join(out["caliber"]["not_delivered"])
    assert "面板加载失败" in notes and "RuntimeError" in notes
    assert out["total_lot_amount"] is None


def test_latest_watchlist_partial_price_coverage_note(monkeypatch):
    import alphaagent.data.adapters.cnequity as ce

    # 600002 在面板里没有价 ⇒ 部分覆盖
    panel = _panel(["2026-11-25"], {"600000": 6.23})
    monkeypatch.setattr(ce, "load_panel_from_cne", _fake_loader(panel))

    out = ops._latest_watchlist(_score_df("2026-11-27", {"600000": 0.9, "600002": 0.8}))
    assert out["lot_amount_priced"] == 1 and out["lot_amount_unknown"] == 1
    assert out["close_coverage"] == 0.5
    assert "1/2" in " ".join(out["caliber"]["not_delivered"])


def test_latest_watchlist_budget_unavailable_goes_to_caliber(monkeypatch):
    import alphaagent.data.adapters.cnequity as ce

    monkeypatch.setattr(tc, "WATCHLIST_LOT_BUDGET_YUAN", None, raising=False)
    panel = _panel(["2026-11-25"], {"600000": 6.23})
    monkeypatch.setattr(ce, "load_panel_from_cne", _fake_loader(panel))

    out = ops._latest_watchlist(_score_df("2026-11-27", {"600000": 0.9}))
    assert out["lot_budget"] is None
    assert out["items"][0]["affordable_lot"] is None
    assert "lot_budget" in " ".join(out["caliber"]["not_delivered"])


def test_latest_watchlist_still_filters_st(monkeypatch):
    """掩码没被这次改动带坏：ST 名字不进名单（缺陷 KO 的口径）。"""
    import alphaagent.data.adapters.cnequity as ce

    panel = _panel(["2026-11-25"], {"600000": 6.23, "600001": 5.0}, is_st={"600001": True})
    monkeypatch.setattr(ce, "load_panel_from_cne", _fake_loader(panel))

    out = ops._latest_watchlist(
        _score_df("2026-11-27", {"600000": 0.9, "600001": 0.95}))
    assert [it["code"] for it in out["items"]] == ["600000"]


# ── 结构锁：魔法数不许回到判定里 ────────────────────────────────────────────
def test_no_hardcoded_lot_budget_in_service():
    import inspect

    src = inspect.getsource(ops._latest_watchlist)
    assert "affordable_700" not in src
    assert "fillna(0)" not in src
    assert "700" not in src


def test_frontend_helper_is_the_only_read_side_impl():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    vue = (root / "static" / "src" / "components" / "alphaagent" / "MlOpsPanel.vue").read_text(
        encoding="utf-8")
    assert "affordable_700" not in vue
    assert "affordableLotCell" in vue and "watchlistLotText" in vue
    js = (root / "static" / "src" / "utils" / "format.js").read_text(encoding="utf-8")
    assert "export function watchlistLotText" in js
    assert "export function affordableLotCell" in js


def test_three_state_is_not_collapsed_in_helper_module():
    """`_lot_block` 的三态必须是 `None/True/False` 三值，不能退化成布尔。"""
    close = pd.Series([6.23], index=["600000"])
    rows, _ = ops._lot_block(_top(["600000", "600009"]), close, 100, 700.0)
    kinds = {type(r["affordable_lot"]).__name__ for r in rows}
    assert kinds == {"bool", "NoneType"}
    assert not any(isinstance(r["affordable_lot"], float) for r in rows)


def test_total_is_finite_when_priced():
    close = pd.Series([6.23, 7.38], index=["600000", "600001"])
    _, agg = ops._lot_block(_top(["600000", "600001"]), close, 100, 700.0)
    assert math.isfinite(agg["total_lot_amount"])
