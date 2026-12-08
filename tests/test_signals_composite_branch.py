"""缺陷 JE（§70.164）：`POST /api/signals` 带 `composite_weights` 必 500。

`_compute_signals` 里 `strat = None if is_composite else _resolve_strategy(...)`，
紧接着却**无条件** `strat.get("long_short", False)` ⇒ 组合分支（`strat is None`）
抛 `AttributeError`。前端 `Composite.vue` 的「按当前组合刷新」正好走这条路
（body 只带 `composite_weights` / `composite_directions`，`long_short` 缺省 None），
所以「组合因子 → 出名单」整条链路不可用。

守卫两层：结构（不许再出现裸 `strat.get`）+ 功能（组合请求真的能返回名单，
且默认纯多头、`short_n` 不被悄悄补成 `top_n`）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import backend.routers.backtest as bt


def _router_src() -> str:
    return Path(bt.__file__).read_text(encoding="utf-8")


def test_no_bare_strat_get_in_compute_signals() -> None:
    src = _router_src()
    assert 'long_short = strat.get("long_short", False)' not in src
    assert 'short_n = strat.get("short_n")' not in src


def _panel() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-01", periods=40)
    rows = []
    for code, slope, base in (("600000", 0.03, 10.0), ("300001", 0.02, 20.0)):
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code,
                         "close": base * (1 + slope * i),
                         "amount": 5e8, "turnover": 1.0})
    return pd.DataFrame(rows)


def _fake(monkeypatch) -> dict:
    calls: dict = {}

    monkeypatch.setattr(bt.services, "build_codes",
                        lambda universe, exclude_kechuang, panel=None:
                        ["600000", "300001"])
    monkeypatch.setattr(bt, "load_signal_panel", lambda codes: _panel())

    def fake_latest(panel, codes, factor, ascending, **kw):
        calls.update(kw)
        calls["factor"] = factor
        calls["ascending"] = ascending
        df = pd.DataFrame([{"code": c, "score": 1.0 - i / 10, "close": 10.0,
                            "turnover": 1.0, "side": "多"}
                           for i, c in enumerate(codes)])
        return df, pd.Timestamp("2026-02-27")

    monkeypatch.setattr(bt, "latest_signals", fake_latest)
    monkeypatch.setattr(bt.services, "get_name_map", lambda: {})
    return calls


def test_composite_signals_do_not_crash(monkeypatch) -> None:
    """组合分支没有策略字典，也要能出名单（修前这里 AttributeError）。"""
    calls = _fake(monkeypatch)
    data, err = bt._compute_signals("科技TMT", "组合策略", 2,
                                    composite_weights={"mom20": 1.0},
                                    composite_directions={"mom20": False},
                                    exclude_st=False, amount_q=0.0)
    assert err is None, err
    assert data["items"], data
    assert calls["factor"] == "composite"
    assert calls["ascending"] is False
    # 组合口径没有策略字典 ⇒ 默认纯多头、不给空腿（`short_n` 保持 None）
    assert calls["long_short"] is False
    assert calls["short_n"] is None


def test_composite_can_still_ask_for_long_short(monkeypatch) -> None:
    calls = _fake(monkeypatch)
    data, err = bt._compute_signals("科技TMT", "组合策略", 2,
                                    composite_weights={"mom20": 1.0},
                                    composite_directions={"mom20": False},
                                    long_short=True, short_n=0,
                                    exclude_st=False, amount_q=0.0)
    assert err is None, err
    assert calls["long_short"] is True
    assert calls["short_n"] == 0          # 显式 0 必须原样生效（纪律 92）
    assert data["items"]


def test_strategy_branch_defaults_still_come_from_strategy(monkeypatch) -> None:
    """策略分支的行为必须逐位不变：多空腿仍取策略字典里的值。"""
    calls = _fake(monkeypatch)
    strat = bt._resolve_strategy("低换手冷门")
    data, err = bt._compute_signals("科技TMT", "低换手冷门", 2,
                                    exclude_st=False, amount_q=0.0)
    assert err is None, err
    assert calls["long_short"] is bool((strat or {}).get("long_short", False))
    assert calls["short_n"] == (strat or {}).get("short_n")
