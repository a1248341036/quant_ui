"""缺陷 JL（§70.167）：名单链路缺可买集合的第三个开关 `price_ceiling`。

生产推分（`predict_ml_composite --low-price-floor`，默认 10 元）与回测页/交付门禁
（`trading_config.GATE_PRICE_CEILING`）都只留「当日 close ≤ 上界」的票；`latest_signals`
修前**没有这个形参**，于是：

* `GET/POST /api/signals` 的名单落在回测候选域之外（实测科技TMT top10 有 7~9 只 >10 元，
  两臂名单重合只有 1~3/10）；
* `POST /api/signals/orders` 把这些票直接变成「买入 N 股」的隔夜单。

守卫四层：①引擎掩码语义（掩分数再排序，会由下一名补位）；②`0` = 不过滤且读数逐位不变；
③口径画像随名单交出去；④路由族四个入口（GET/POST/orders + 请求模型）都带这个字段。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

import backend.routers.backtest as bt
from core import trading_config as tc
from core.engine.result import latest_signals


# ── 引擎层：掩码语义 ──────────────────────────────────────────────────────
def _panel() -> pd.DataFrame:
    """5 只票、40 个交易日；mom20 按代码序**递减**（600001 最高），收盘价 50/40/5/4/3。"""
    dates = pd.bdate_range("2026-01-05", periods=40)
    rows = []
    for i, (code, close) in enumerate(zip(("600001", "600002", "600003",
                                           "600004", "600005"),
                                          (50.0, 40.0, 5.0, 4.0, 3.0))):
        slope = 0.002 * (5 - i)          # 越大 ⇒ mom20 越大 ⇒ 降序排名越靠前
        for d, day in enumerate(dates):
            rows.append({"date": day, "code": code,
                         "close": close * (1 + slope * d),
                         "am20": 5e8 + 1e7 * i, "turn20": 1.0 + 0.1 * i,
                         "turnover": 2.0 + i})
    return pd.DataFrame(rows)


CODES = ["600001", "600002", "600003", "600004", "600005"]


def test_ceiling_masks_before_ranking_and_refills() -> None:
    """上界把「贵而分数高」的两只剔掉后，必须由下一名补位（不是事后截断）。"""
    kw = dict(factor="mom20", ascending=False, top_n=2)
    free, _ = latest_signals(_panel(), CODES, **kw, price_ceiling=0.0)
    capped, _ = latest_signals(_panel(), CODES, **kw, price_ceiling=10.0)

    # 不设上界：分数最高的是 600001/600002，而它们的收盘价 50/40 元都越过 10 元。
    assert list(free["code"]) == ["600001", "600002"], free
    assert (free["close"] > 10).all()

    # 设上界：贵票不出现，且**名数仍然是 2**（掩分数→重排，而不是留下空位）
    assert list(capped["code"]) == ["600003", "600004"], capped
    assert (capped["close"] <= 10.0).all()
    assert len(capped) == 2


def test_ceiling_zero_is_bit_identical() -> None:
    """`0` = 不过滤（纪律 92）：与不传逐位相同，这是「不传不改变旧读数」的守卫。"""
    kw = dict(factor="mom20", ascending=False, top_n=3)
    a, da = latest_signals(_panel(), CODES, **kw)
    b, db = latest_signals(_panel(), CODES, **kw, price_ceiling=0.0)
    c, dc = latest_signals(_panel(), CODES, **kw, price_ceiling=-1.0)
    assert da == db == dc
    for left, right in ((a, b), (a, c)):
        assert list(left["code"]) == list(right["code"])
        assert list(left["score"]) == list(right["score"])
        assert list(left["close"]) == list(right["close"])


def test_caliber_reports_what_the_ceiling_removed() -> None:
    """纪律 190：收窄了什么必须随名单交出去，且「缺键」与「未生效」要可区分。"""
    cal: dict = {}
    latest_signals(_panel(), CODES, "mom20", False, top_n=2,
                   price_ceiling=10.0, caliber_out=cal)
    assert cal["price_ceiling"] == 10.0
    assert cal["price_ceiling_applied"] is True
    assert cal["price_ceiling_dropped"] == 2        # 50 / 40 元两只
    # 不设上界时键仍然存在（缺键 vs 未生效）
    cal0: dict = {}
    latest_signals(_panel(), CODES, "mom20", False, top_n=2, caliber_out=cal0)
    assert cal0["price_ceiling"] == 0.0
    assert cal0["price_ceiling_applied"] is False
    assert cal0["price_ceiling_dropped"] == 0


def test_ceiling_above_pool_max_warns_visibly(capsys) -> None:
    """上界比全池最高价还高 = 这条掩码空转，必须让人看见（纪律 63）。"""
    cal: dict = {}
    latest_signals(_panel(), CODES, "mom20", False, top_n=2,
                   price_ceiling=1000.0, caliber_out=cal)
    assert cal["price_ceiling_dropped"] == 0
    err = capsys.readouterr().err
    assert "缺陷 JL" in err and "高于全池最高价" in err


# ── 路由层：字段与透传 ────────────────────────────────────────────────────
def test_request_models_carry_price_ceiling() -> None:
    for model in (bt.SignalsRequest, bt.SignalOrderRequest):
        assert "price_ceiling" in model.model_fields, model
        assert model.model_fields["price_ceiling"].default == tc.GATE_PRICE_CEILING


def _fake_router(monkeypatch) -> dict:
    calls: dict = {}
    monkeypatch.setattr(bt.services, "build_codes",
                        lambda universe, exclude_kechuang, panel=None: ["600000"])
    monkeypatch.setattr(bt, "load_signal_panel", lambda codes: _panel())
    monkeypatch.setattr(bt, "_load_panel_for",
                        lambda universe, codes=None: _panel())

    def fake_latest(panel, codes, factor, ascending, **kw):
        calls.update(kw)
        return pd.DataFrame([{"code": "600000", "score": 1.0, "close": 5.0,
                              "turnover": 1.0, "side": "多"}]), pd.Timestamp("2026-02-27")

    monkeypatch.setattr(bt, "latest_signals", fake_latest)
    monkeypatch.setattr(bt.services, "get_name_map", lambda: {})
    return calls


def test_compute_signals_defaults_ceiling_from_config(monkeypatch) -> None:
    """不传 ⇒ 配置中心默认（与回测页/门禁同口径，纪律 76）。"""
    calls = _fake_router(monkeypatch)
    data, err = bt._compute_signals("科技TMT", "低换手冷门", 1,
                                    exclude_st=False, amount_q=0.0)
    assert err is None, err
    assert calls["price_ceiling"] == tc.GATE_PRICE_CEILING
    assert data["caliber"]["used"] is True


def test_compute_signals_passes_explicit_ceiling(monkeypatch) -> None:
    calls = _fake_router(monkeypatch)
    _, err = bt._compute_signals("科技TMT", "低换手冷门", 1, exclude_st=False,
                                 amount_q=0.0, price_ceiling=7.5)
    assert err is None, err
    assert calls["price_ceiling"] == 7.5


def test_etf_and_fund_legs_force_zero_ceiling(monkeypatch) -> None:
    """股票低价池语义在基金/ETF 上不成立（close 是净值/场内价），恒传 0.0。"""
    calls = _fake_router(monkeypatch)
    monkeypatch.setattr(bt, "_is_etf", lambda universe: True)
    monkeypatch.setattr(bt, "_is_fund", lambda universe: False)
    _, err = bt._compute_signals("ETF", "低换手冷门", 1, exclude_st=False,
                                 amount_q=0.0, price_ceiling=10.0)
    assert err is None, err
    assert calls["price_ceiling"] == 0.0


def test_route_family_all_pass_price_ceiling() -> None:
    """纪律 61/122：同一路由族的每个入口都要带，不能只修一个（AST 结构守卫）。"""
    tree = ast.parse(Path(bt.__file__).read_text(encoding="utf-8"))
    targets = {"signals", "signals_post", "signal_orders"}
    seen: dict[str, bool] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in targets:
            continue
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                    and sub.func.id == "_compute_signals"):
                seen[node.name] = any(k.arg == "price_ceiling" for k in sub.keywords)
    assert set(seen) == targets, f"少了入口: {targets - set(seen)}"
    missing = [name for name, ok in seen.items() if not ok]
    assert not missing, f"这些入口没透传 price_ceiling: {missing}"
