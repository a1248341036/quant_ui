"""回归：运营总览「低价过滤」判定（缺陷 OM / docs §70.277）。

修前三病：
①`load_panel_from_cne(start=last, end=last)` + `p.xs(last)` 只求分数日那一天 ⇒ 面板比 pred
  晚一天就整份取空，`KeyError` 被 `except` 吞成「不可判定」——真实语料（pred 2026-11-27 /
  面板 2026-11-25）这一格**从未**给出过读数；
②上界 `10.0` 写死在判定里，而唯一真源是 `core.trading_config.GATE_PRICE_CEILING`；
③读数没有日期主语（用了哪一天的价格）。

全部合成面板 + monkeypatch 加载器，**绝不真加载面板**（重型操作，见 AGENTS 内存红线）。
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from backend import stacking_ops_service as ops
from core import trading_config as tc

LAST = pd.Timestamp("2026-11-27")
PREV = pd.Timestamp("2026-11-25")


def _panel(days, prices):
    """days × codes 的面板（MultiIndex: datetime/instrument），只造 close。"""
    rows = []
    for d in days:
        for code, px in prices.items():
            rows.append({
                "datetime": pd.Timestamp(d),
                "instrument": code,
                "close": px if not isinstance(px, dict) else px.get(d),
            })
    return pd.DataFrame(rows).set_index(["datetime", "instrument"])


def _score_df(scores, day=LAST):
    return pd.DataFrame({
        "date": [pd.Timestamp(day)] * len(scores),
        "code": list(scores.keys()),
        "score": list(scores.values()),
    })


@pytest.fixture()
def stub(monkeypatch, tmp_path):
    """把 pred 文件、加载器都换成测试替身；返回一个可改 `panel` 的盒子。"""
    import alphaagent.data.adapters.cnequity as ce
    import core.store as store

    pred = tmp_path / "pred_demo.parquet"
    pred.write_bytes(b"stub")
    monkeypatch.setattr(store, "pred_file", lambda channel=None: pred)

    box = {"panel": _panel([PREV], {"600000": 5.0}), "calls": {}, "exc": None}

    def fake(**kwargs):
        box["calls"].update(kwargs)
        if box["exc"] is not None:
            raise box["exc"]
        return box["panel"]

    monkeypatch.setattr(ce, "load_panel_from_cne", fake)
    return box


# ── 上界：唯一真源在配置中心 ────────────────────────────────────────────────
def test_ceiling_default_comes_from_trading_config():
    assert ops._low_price_ceiling() == float(tc.GATE_PRICE_CEILING) == 10.0


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_ceiling_invalid_values_become_none(monkeypatch, bad):
    monkeypatch.setattr(tc, "GATE_PRICE_CEILING", bad, raising=False)
    assert ops._low_price_ceiling() is None


def test_ceiling_missing_attribute_becomes_none(monkeypatch):
    monkeypatch.delattr(tc, "GATE_PRICE_CEILING", raising=False)
    assert ops._low_price_ceiling() is None


# ── 价格窗口：唯一实现 ─────────────────────────────────────────────────────
def test_price_slice_requests_window_not_single_day(stub):
    pday, price_date, err = ops._load_price_slice(LAST)
    assert err is None
    assert stub["calls"]["start"] < stub["calls"]["end"]
    assert stub["calls"]["end"] == "2026-11-27"
    assert stub["calls"]["keep_columns"] == ("close",)
    assert stub["calls"]["include_fundamentals"] is False
    assert price_date == pd.Timestamp(PREV)


def test_price_slice_merges_extra_columns_without_duplicates(stub):
    ops._load_price_slice(LAST, ("is_st",))
    assert stub["calls"]["keep_columns"] == ("close", "is_st")
    ops._load_price_slice(LAST, ("close", "is_st"))
    assert stub["calls"]["keep_columns"] == ("close", "is_st")


def test_price_slice_names_loader_exception(stub):
    stub["exc"] = RuntimeError("boom")
    pday, price_date, err = ops._load_price_slice(LAST)
    assert pday is None and price_date is None
    assert err.startswith("RuntimeError") and "boom" in err


def test_price_slice_empty_panel_is_not_an_error(stub):
    stub["panel"] = _panel([pd.Timestamp("2026-11-01")], {"600000": 5.0})
    pday, price_date, err = ops._load_price_slice(pd.Timestamp("2026-10-01"))
    assert (pday, price_date, err) == (None, None, None)


# ── 判定：三态 + 分母 + 日期主语 ────────────────────────────────────────────
def test_verdict_all_below_ceiling_is_true(stub):
    stub["panel"] = _panel([PREV], {"600000": 5.0, "600001": 9.9})
    out = ops._score_overview(_score_df({"600000": 1.0, "600001": 2.0}))
    assert out["filter_low_price"] is True
    assert out["filter_low_price_priced"] is True
    assert out["filter_low_price_share"] == 1.0
    assert out["latest_day_priced"] == out["latest_day_codes"] == 2


def test_verdict_one_name_above_ceiling_is_false_with_share(stub):
    stub["panel"] = _panel([PREV], {"600000": 5.0, "600001": 12.5})
    out = ops._score_overview(_score_df({"600000": 1.0, "600001": 2.0}))
    assert out["filter_low_price"] is False
    assert out["filter_low_price_share"] == 0.5


def test_price_date_and_note_when_panel_lags(stub):
    """面板比分数日晚一天时不许取空（修前这里整格 KeyError）。"""
    stub["panel"] = _panel([PREV], {"600000": 5.0})
    out = ops._score_overview(_score_df({"600000": 1.0}))
    assert out["filter_low_price"] is True
    assert out["filter_price_date"] == "2026-11-25"
    assert out["filter_price_note"] and "2026-11-25" in out["filter_price_note"]
    assert stub["calls"]["end"] == "2026-11-27"


def test_no_price_note_when_panel_has_score_day(stub):
    stub["panel"] = _panel([LAST], {"600000": 5.0})
    out = ops._score_overview(_score_df({"600000": 1.0}))
    assert out["filter_price_date"] == "2026-11-27"
    assert out["filter_price_note"] == ""


def test_partial_coverage_refuses_to_conclude(stub):
    stub["panel"] = _panel([PREV], {"600000": 5.0})
    scores = {f"60000{i}": float(i) for i in range(4)}
    out = ops._score_overview(_score_df(scores))
    assert out["filter_low_price"] is None
    assert out["filter_low_price_priced"] is True   # 有价子集读数照给
    assert out["filter_low_price_coverage"] == 0.25
    assert "不可下结论" in out["filter_check_error"]


def test_no_price_at_all_is_unknown_with_wording(stub):
    # 面板里只有分数日**之后**的数据（真实加载器不会返回窗口外的行，这里直接给空）
    stub["panel"] = _panel([pd.Timestamp("2026-12-01")], {"600000": 5.0})
    out = ops._score_overview(_score_df({"600000": 1.0}))
    assert out["filter_low_price"] is None
    assert out["filter_low_price_priced"] is None
    assert out["filter_low_price_share"] is None
    assert "没有收盘价" in out["filter_check_error"]


def test_ceiling_unreadable_disables_verdict(stub, monkeypatch):
    monkeypatch.setattr(tc, "GATE_PRICE_CEILING", 0.0, raising=False)
    stub["panel"] = _panel([PREV], {"600000": 5.0, "600001": 12.5})
    out = ops._score_overview(_score_df({"600000": 1.0, "600001": 2.0}))
    assert out["filter_low_price"] is None
    assert out["filter_low_price_priced"] is None
    assert out["filter_low_price_threshold"] is None
    assert "GATE_PRICE_CEILING" in out["filter_check_error"]


def test_loader_failure_is_reported_as_failure(stub):
    stub["exc"] = RuntimeError("panel down")
    out = ops._score_overview(_score_df({"600000": 1.0}))
    assert out["filter_low_price"] is None
    assert out["filter_check_error"].startswith("面板加载失败")


def test_threshold_is_published_even_when_unknown(stub):
    stub["exc"] = RuntimeError("panel down")
    out = ops._score_overview(_score_df({"600000": 1.0}))
    assert out["filter_low_price_threshold"] == 10.0


# ── 结构锁 ─────────────────────────────────────────────────────────────────
def _src():
    import inspect
    return inspect.getsource(ops)


def test_score_overview_no_single_day_request():
    src = _src()
    body = src.split("def _score_overview", 1)[1].split("def _watchlist_lot_budget", 1)[0]
    assert "start=str(last.date())" not in body
    assert ".xs(last" not in body
    assert "_load_price_slice(" in body
    assert "filter_price_date" in body and "filter_low_price_threshold" in body


def test_no_hardcoded_low_price_ceiling_in_service():
    src = _src()
    body = src.split("def _score_overview", 1)[1].split("def _watchlist_lot_budget", 1)[0]
    assert "<= 10.0" not in body and "<= 10 " not in body
    assert "_low_price_ceiling()" in body


def test_both_consumers_share_one_price_loader():
    """名单与低价过滤都只走 `_load_price_slice`，不许各自写一遍加载器调用。"""
    code_lines = [ln for ln in _src().splitlines() if not ln.lstrip().startswith("#")]
    code = "\n".join(code_lines)
    assert code.count("load_panel_from_cne(") == 1     # 只在 `_load_price_slice` 里
    watch = code.split("def _latest_watchlist", 1)[1]
    assert "_load_price_slice(" in watch
    assert "load_panel_from_cne" not in watch


def test_frontend_helper_is_the_only_read_side_impl():
    from pathlib import Path

    js = Path("static/src/utils/format.js").read_text(encoding="utf-8")
    vue = Path("static/src/components/alphaagent/MlOpsPanel.vue").read_text(encoding="utf-8")
    assert "export function lowPriceFilterText" in js
    assert "lowPriceFilterText" in vue and "lowPrice()" in vue
    # 阈值/分母/文案都不许再写死在组件里
    assert "≤10 元" not in vue
    assert "filter_low_price === true" not in vue
    assert "filter_low_price_coverage ?? 0" not in vue
