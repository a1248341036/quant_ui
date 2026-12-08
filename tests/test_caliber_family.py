"""缺陷 KC / docs §70.178：口径画像在**整个路由族**里必须是同一个形状。

背景：JZ 给 `/backtest` 装了 `caliber`（`rules`/`forced`/`unsupported`(字符串)/`branch`），
KA 把它复制到 `/backtest/compare`，而同一路由族另外两个入口各说各话：

  - `/backtest/quantstats` 拿**同一份请求模型**造**同一份 `engine_kw`**，却**一个字段都不带**
    —— 口径只漏进了文件名里的 `tag` 与标题里那几个数，机器侧（前端/脚本）读不到
    「ETF 腿把 ST 剔除关掉了」这类事实（纪律 79）；
  - `/backtest/attribution` 自己长了一套：`applied` + `unsupported` 的值是
    `{engine, reason}` dict，而 `/backtest` 是 `rules`/`forced` + 字符串 ⇒ 同一个页面族的
    四个读数要四套渲染器（纪律 61/100/104）。

本文件的守卫：
1. **形状**：四个读入口都带 `caliber`，且共用同一套键 + `schema`；`unsupported` 的值一律
   是字符串（类型不一致比缺字段更难发现——渲染器会静默把 dict 印成 `[object]`）。
2. **同源**：同一份请求交给 `/backtest` 与 `/backtest/quantstats`，两个入口报的 `leg` /
   `branch` / 同名规则的生效值必须**逐项相同**（两个入口跑的是同一份 `engine_kw`，
   画像不许漂移）。
3. **单一构造点**：源码里只有 `_backtest_caliber` 一个函数产出 `schema`，`_event_leg_caliber`
   必须委托给它，不许再有第二套私有键形状（纪律 66/100）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# QuantStats 画图会拉 matplotlib；默认后端在测试进程里会落到 TkAgg，退出时
# `Tcl_AsyncDelete: async handler deleted by the wrong thread` 把 pytest 的退出码打成 1
# （断言全过却让 CI 判红）。渲染器与口径无关，固定 Agg。
try:  # pragma: no cover - 环境无 matplotlib 时 quantstats 本就不可用
    import matplotlib

    matplotlib.use("Agg")
except Exception:  # noqa: BLE001
    pass

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"

# 画像的信封：四个入口必须都齐这一套（`engine_only` 允许事件腿为空 dict）。
ENVELOPE_KEYS = {
    "schema", "universe", "leg", "leg_label", "branch", "rules", "forced",
    "unsupported", "not_delivered", "engine_only", "route", "n_rules", "n_explicit",
}

STOCK_PAYLOAD = {
    "universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
    "top_n": 3, "freq": "weekly", "capital": 100000,
    "strategy": "低换手冷门",
}

EVENT_CODE = '''
from core.event_engine.context import EventStrategy


class BuyTwo(EventStrategy):
    max_weight = 0.40

    def on_bar(self, ctx, bar):
        held = {c for c, s in ctx.positions.items() if s > 0}
        tradable = [c for c in bar.tradable if c not in held]
        for code in sorted(tradable)[: max(0, 2 - len(held))]:
            ctx.order_target_pct(code, self.max_weight)


EVENT_STRATEGIES = {"buy_two": BuyTwo}
'''


def _client():
    from fastapi.testclient import TestClient

    from backend.main import app

    return TestClient(app)


def _post(path: str, payload: dict) -> dict:
    resp = _client().post(path, json=payload)
    assert resp.status_code == 200, f"{path} {resp.status_code}: {resp.text[:400]}"
    return resp.json()


@pytest.fixture(scope="module")
def backtest_body():
    return _post("/api/backtest", STOCK_PAYLOAD)


@pytest.fixture(scope="module")
def quantstats_body():
    return _post("/api/backtest/quantstats", STOCK_PAYLOAD)


@pytest.fixture(scope="module")
def compare_body():
    return _post("/api/backtest/compare", {
        **{k: v for k, v in STOCK_PAYLOAD.items() if k != "strategy"},
        "strategies": ["低换手冷门"],
    })


@pytest.fixture(scope="module")
def attribution_body():
    return _post("/api/backtest/attribution", {
        "code": EVENT_CODE, "strategy": "buy_two",
        "universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
        "capital": 100000, "max_weight": None,
    })


def _calibers(backtest_body, quantstats_body, compare_body, attribution_body):
    assert "error" not in backtest_body, backtest_body.get("error")
    assert "error" not in quantstats_body, quantstats_body.get("error")
    assert "error" not in compare_body, compare_body.get("error")
    assert "error" not in attribution_body, attribution_body.get("error")
    return {
        "/backtest": backtest_body["caliber"],
        "/backtest/quantstats": quantstats_body["caliber"],
        "/backtest/compare": compare_body["items"][0]["caliber"],
        "/backtest/attribution": attribution_body["caliber"],
    }


# ── 1. 形状 ────────────────────────────────────────────────────
def test_every_reading_route_carries_caliber(
    backtest_body, quantstats_body, compare_body, attribution_body
):
    from backend.routers import backtest as bt

    for route, cal in _calibers(backtest_body, quantstats_body,
                                compare_body, attribution_body).items():
        missing = ENVELOPE_KEYS - set(cal)
        assert not missing, f"{route} 的 caliber 少了 {sorted(missing)}（缺陷 KC）"
        assert cal["schema"] == bt.CALIBER_SCHEMA, route
        assert cal["leg"] in bt._CALIBER_LEG_LABELS, (route, cal["leg"])
        assert cal["leg_label"] == bt._CALIBER_LEG_LABELS[cal["leg"]], route
        assert cal["n_rules"] == len(cal["rules"]) > 0, route


def test_unsupported_reasons_are_strings_everywhere(
    backtest_body, quantstats_body, compare_body, attribution_body
):
    """`unsupported` 的值必须是字符串：dict 值会让渲染器静默印成 `[object]`。"""
    for route, cal in _calibers(backtest_body, quantstats_body,
                                compare_body, attribution_body).items():
        for name, reason in cal["unsupported"].items():
            assert isinstance(reason, str) and reason.strip(), (route, name)


def test_rules_are_triples_everywhere(
    backtest_body, quantstats_body, compare_body, attribution_body
):
    for route, cal in _calibers(backtest_body, quantstats_body,
                                compare_body, attribution_body).items():
        for name, rule in cal["rules"].items():
            assert set(rule) == {"value", "explicit", "delivered"}, (route, name)
            if not rule["delivered"]:
                assert rule["value"] is None, (route, name)


def test_event_leg_caliber_has_no_private_shape(attribution_body):
    """事件腿不许再有自己的 `applied` 键（那正是 KC 修掉的那套形状）。"""
    cal = attribution_body["caliber"]
    assert "applied" not in cal
    assert cal["leg"] == "event"
    assert cal["branch"] == "cash"  # 事件引擎只有现金账本一条撮合路
    # 事件腿不吃 `run_backtest` 那套旋钮 ⇒ 不许把五十来个 dataclass 默认值列成「生效」
    assert cal["engine_only"] == {}
    assert set(cal["unsupported"]) >= {"amount_q", "affordable", "cash_mode"}


# ── 2. 同源（同一份 engine_kw，画像不许漂移）────────────────────
def test_quantstats_and_backtest_report_the_same_rules(backtest_body, quantstats_body):
    assert "error" not in backtest_body and "error" not in quantstats_body
    a, b = backtest_body["caliber"], quantstats_body["caliber"]
    assert a["leg"] == b["leg"] == "stock"
    assert a["branch"] == b["branch"]
    shared = set(a["rules"]) & set(b["rules"])
    assert shared, "两个入口没有一条同名规则，口径无法对账"
    diff = {name: (a["rules"][name]["value"], b["rules"][name]["value"])
            for name in shared if a["rules"][name]["value"] != b["rules"][name]["value"]}
    assert not diff, f"同一份请求在两个入口报出不同的生效值（缺陷 KC）：{diff}"
    # 腿级改写也必须一致（ETF 腿那五项 forced 就是靠这个对齐的）
    assert set(a["forced"]) == set(b["forced"])


# ── 3. 基金腿：四格从 kwargs 反推，不另写一份清单 ────────────────
def test_fund_leg_derives_four_slots_from_engine_kwargs():
    """基金腿跑一次要 ~100 秒，这里只验「kwargs → 画像」这段机械派生。

    `delivered` 必须等于**真进了 kwargs 的引擎字段**：请求模型里那一堆股票专用旋钮
    基金腿根本没有形参，画像要把它们报成 `delivered=False`（纪律 63）。
    """
    from backend.routers import backtest as bt

    req = bt.BacktestRequest(start="2025-01-01", end="2025-06-30",
                             universe="场外基金", top_n=3)
    engine_kw = {
        "capital": req.capital, "top_n": 3, "lot_size": 1, "limit_flags": False,
        "buy_cost": bt.trading_config.FUND_BUY_COST,
        "sell_cost": bt.trading_config.FUND_SELL_COST,
    }
    four = bt._leg_caliber_kwargs(req, engine_kw, leg="fund")
    expected = {k for k in engine_kw if k in bt._ENGINE_FIELDS}
    assert set(four["delivered"]) == expected
    assert all(isinstance(v, str) and v for v in four["unsupported"].values())

    cal = bt._backtest_caliber(req, universe="场外基金", leg="fund", branch=None, **four)
    assert cal["leg"] == "fund" and cal["leg_label"] == "场外基金腿"
    assert cal["branch"] is None  # 场外基金只有一条申赎路，不存在支路分叉
    assert "lot_size" in cal["rules"] and cal["rules"]["lot_size"]["delivered"] is True
    # 股票专用旋钮必须如实报「没到引擎」，而不是印出请求里的值
    assert "max_swaps" in cal["not_delivered"]
    assert cal["rules"]["max_swaps"]["value"] is None
    # forced 只记录「真的改掉了」的项，且必须带理由（纪律 73）
    for name, item in cal["forced"].items():
        assert item["requested"] != item["applied"], name
        assert isinstance(item["reason"], str) and item["reason"].strip(), name


# ── 4. 单一构造点（结构守卫）──────────────────────────────────
def _tree():
    return ast.parse(ROUTER.read_text(encoding="utf-8"))


def test_only_one_caliber_builder_emits_schema():
    producers = []
    for node in _tree().body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict)):
                keys = {k.value for k in sub.value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                if "schema" in keys:
                    producers.append(node.name)
    assert producers == ["_backtest_caliber"], (
        f"口径形状有第二个构造点：{producers}（纪律 66/100：形状只能有一处）")


def test_event_leg_caliber_delegates_to_the_shared_builder():
    src = ast.get_source_segment(
        ROUTER.read_text(encoding="utf-8"),
        next(n for n in _tree().body
             if isinstance(n, ast.FunctionDef) and n.name == "_event_leg_caliber"),
    )
    assert "_backtest_caliber(" in src, "事件腿必须委托给共享构造器（缺陷 KC）"
    assert '"applied"' not in src and "'applied'" not in src
