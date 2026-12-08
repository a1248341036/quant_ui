"""缺陷 JF（§70.166）：名单链路的行情源是陈面板，且没有任何新鲜度校验。

`load_signal_panel` 的 duck 分支读 `data/stock/panel.parquet`（每日刷新产物）。
刷新一停这份文件就静止：实测停在 **2026-08-24**，而本地日线湖已到 **2026-12-04**
（落后 102 个自然日 / 约 70 个交易日）⇒ 页面上的「最新名单」实际是三个月前的名单。

更糟的是它**不可见**：缺陷 JD 的 `lag_trading_days` 是相对「信号面板自己的右端」算的，
面板自己落后 ⇒ 滞后恒读 0，页面从此看不出名单是旧的。

守卫三层：
1. 结构：`load_signal_panel` 必须过新鲜度校验（`_prefer_fresh_signal_panel`）；
2. 功能：预计算面板落后 > 阈值时真的改读日线湖，并把告警打到 stderr；
3. 保守：湖读取失败 / 湖也不新 / 落后在阈值内 ⇒ 原样返回预计算面板（不改现有行为）。
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd

from core.data import panel as P


def _stale_panel(edge: str = "2026-08-24") -> pd.DataFrame:
    dates = pd.bdate_range(end=edge, periods=5)
    return pd.DataFrame({"date": list(dates) * 2,
                         "code": ["600000"] * 5 + ["000001"] * 5,
                         "close": 10.0, "amount": 1e8, "turnover": 1.0,
                         "turn20": 1.0, "am20": 1e8, "volume": 1e6})


def test_signal_panel_goes_through_freshness_guard() -> None:
    src = Path(P.__file__).read_text(encoding="utf-8")
    body = src[src.index("def load_signal_panel"):]
    assert "_prefer_fresh_signal_panel(" in body
    assert "SIGNAL_PANEL_STALE_DAYS" in inspect.getsource(P)


def test_stale_precomputed_panel_switches_to_lake(monkeypatch, capsys) -> None:
    calls = {}

    def fake_pg(start=None, end=None, codes=None, adj="raw"):
        calls["start"], calls["end"], calls["codes"] = start, end, codes
        return _stale_panel("2026-12-04")

    monkeypatch.setattr(P, "_pg_parquet_end", lambda: "2026-12-04")
    monkeypatch.setattr(P, "_load_panel_pg_parquet", fake_pg)

    out = P._prefer_fresh_signal_panel(_stale_panel(), "2024-05-31", None, ["600000"])
    assert pd.to_datetime(out["date"]).max() == pd.Timestamp("2026-12-04")
    assert calls["codes"] == ["600000"]
    err = capsys.readouterr().err
    assert "缺陷 JF" in err and "2026-08-24" in err and "2026-12-04" in err


def test_fresh_panel_is_returned_untouched(monkeypatch, capsys) -> None:
    """落后在阈值内 ⇒ 一个字节都不改（默认路径零变化）。"""
    monkeypatch.setattr(P, "_pg_parquet_end", lambda: "2026-08-26")
    monkeypatch.setattr(P, "_load_panel_pg_parquet",
                        lambda **k: (_ for _ in ()).throw(AssertionError("不该换源")))
    src = _stale_panel()
    out = P._prefer_fresh_signal_panel(src, None, None, ["600000"])
    assert out is src
    assert capsys.readouterr().err == ""


def test_lake_failure_falls_back_with_warning(monkeypatch, capsys) -> None:
    monkeypatch.setattr(P, "_pg_parquet_end", lambda: "2026-12-04")

    def boom(**kwargs):
        raise RuntimeError("湖读不了")

    monkeypatch.setattr(P, "_load_panel_pg_parquet", boom)
    src = _stale_panel()
    out = P._prefer_fresh_signal_panel(src, None, None, ["600000"])
    assert out is src                     # 退回旧面板，不抛
    err = capsys.readouterr().err
    assert "缺陷 JF" in err and "湖读不了" in err


def test_lake_edge_unavailable_still_warns(monkeypatch, capsys) -> None:
    monkeypatch.setattr(P, "_pg_parquet_end",
                        lambda: (_ for _ in ()).throw(RuntimeError("无年度文件")))
    src = _stale_panel()
    assert P._prefer_fresh_signal_panel(src, None, None, ["600000"]) is src
    err = capsys.readouterr().err
    assert "缺陷 JF" in err and "新鲜度校验失败" in err


def test_threshold_is_configurable() -> None:
    assert P.SIGNAL_PANEL_STALE_DAYS >= 0
