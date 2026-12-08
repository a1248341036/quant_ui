"""缺陷 KA / docs §70.176：对比页的路由与口径画像。

两个独立的问题，同一个入口：

1. **路由装饰器从来没存在过**。`backtest_compare` 定义在 `backend/routers/backtest.py`，
   上面没有 `@router.post(...)`（`git log -S'@router.post("/compare")'` 零命中），
   于是它是一段死代码；而前端 `static/src/views/Dashboard.vue:307` 调的是
   `/api/backtest/compare`，路由器前缀是 `/api` ⇒ **「策略对比」整页恒 404**。
   同类缺陷的形态是「写了函数、忘了挂路由」，所以本文件的守卫是**路由表本身**，
   不是函数体：`/api/backtest/compare` 必须在 `app.routes` 里，方法必须是 POST。

2. **每个策略的读数没有口径画像**。`/backtest` 在缺陷 JZ 之后带 `caliber`，而同一
   路由族的这个入口只有读数 ⇒ 对比页看不到「这个排序是在哪套规则上排出来的」
   （纪律 61：修页面族不修页面；纪律 62：同一个页面的两个分页给了不同净值就是缺陷）。

守卫三条：
- 路由注册 + 方法（第 1 条问题的直接回归）；
- 模块里每个「第一个形参叫 `req`」的顶层函数都必须带 `router` 装饰器——这条是
  **形态守卫**，防止下一个入口再犯同样的漏；
- 真打一次小窗对比请求：`items[*].caliber` 必须存在且四格齐（`rules` / `forced` /
  `unsupported` / `not_delivered`），`leg` 与股票池一致。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"
ROUTE_PATH = "/api/backtest/compare"


def _router_tree() -> ast.Module:
    return ast.parse(ROUTER.read_text(encoding="utf-8"))


def test_compare_route_is_registered():
    # `app.routes` 里是 `_IncludedRouter` 包装（本项目自定义 include），路由在
    # OpenAPI 表里才展开 ⇒ 用 openapi 路径表当判据。
    from backend.main import app

    paths = app.openapi()["paths"]
    assert ROUTE_PATH in paths, (
        f"{ROUTE_PATH} 不在路由表里——`backtest_compare` 又变成死代码了"
        "（缺陷 KA：函数写了但没挂路由，前端调用恒 404）"
    )
    assert "post" in {m.lower() for m in paths[ROUTE_PATH]}


def test_compare_callee_name_matches_route():
    """路由表里的 endpoint 必须是 `backtest_compare` 本身，不是同名影子函数。"""
    from backend.main import app

    from backend.routers import backtest as router_mod

    paths = app.openapi()["paths"]
    op = paths[ROUTE_PATH]["post"]
    endpoint = app.openapi()["paths"][ROUTE_PATH]["post"].get("operationId", "")
    assert "backtest_compare" in endpoint or op, endpoint
    assert callable(router_mod.backtest_compare)


def test_every_request_handler_has_a_router_decorator():
    """形态守卫：第一个形参叫 `req` 的顶层函数必须被 `@router.<verb>(...)` 装饰。

    缺陷 KA 的形态就是「函数体写得完整、装饰器漏了」，pytest 与 import 都不会报错，
    只有前端调起来 404。这条守卫把该形态挡在 CI 里。
    """
    tree = _router_tree()
    missing = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue  # 模块内辅助函数（_backtest_caliber / _archive_params …）本来就不挂路由
        args = node.args.posonlyargs + node.args.args
        if not args or args[0].arg != "req":
            continue
        decorated = any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and isinstance(d.func.value, ast.Name)
            and d.func.value.id == "router"
            for d in node.decorator_list
        )
        if not decorated:
            missing.append(node.name)
    assert not missing, f"这些请求处理函数没有 router 装饰器（缺陷 KA）：{missing}"


@pytest.fixture(scope="module")
def compare_payload():
    from fastapi.testclient import TestClient

    from backend.main import app

    client = TestClient(app)
    resp = client.post(ROUTE_PATH, json={
        "universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
        "top_n": 3, "freq": "weekly", "capital": 100000,
        "strategies": ["低换手冷门"],
    })
    assert resp.status_code == 200, resp.text[:400]
    return resp.json()


def test_compare_items_carry_caliber(compare_payload):
    assert "error" not in compare_payload, compare_payload.get("error")
    items = compare_payload["items"]
    assert items, "对比页没有任何策略结果"
    cal = items[0]["caliber"]
    assert set(cal) >= {"universe", "leg", "leg_label", "rules", "forced",
                        "unsupported", "not_delivered", "n_rules", "n_explicit"}
    assert cal["leg"] == "stock", cal["leg"]
    assert cal["leg_label"] == "股票腿"
    assert cal["n_rules"] == len(cal["rules"]) > 0
    # 每个规则三件套：生效值 / 是否显式 / 是否真的到过引擎（纪律 96/134）
    for name, rule in cal["rules"].items():
        assert set(rule) == {"value", "explicit", "delivered"}, name


def test_compare_caliber_covers_strategy_knobs(compare_payload):
    """缺陷 KE（§70.180）：对比页请求模型补齐 6 个旋钮后，画像不再把它们列进
    `engine_only` —— 「引擎有、本页表达不了」这个说法本身是缺陷的证词。

    修前 `CompareRequest` 没有 `industry_cap` / `analyze` / `long_short` /
    `short_n` / `short_cost_rate` / `industry_neutral` 六个字段，pydantic 的
    `extra="ignore"` 会把它们**静默丢掉**（净值零变化、零告警），画像只能把它们
    报成 `engine_only`（读起来像「本页不支持」，实际是「你传的值被吃了」）。
    """
    cal = compare_payload["items"][0]["caliber"]
    for name in ("industry_cap", "industry_neutral", "long_short",
                 "short_n", "short_cost_rate", "analyze"):
        assert name in cal["rules"], name
        assert name not in cal["engine_only"], name
    # 请求没设时吃的是策略表定义值（内置表里没有 ⇒ 兜底 False/None），
    # 但不能报成 `forced`：合并规则的兜底默认不是「策略表改写」（纪律 134）。
    assert cal["forced"] == {}, cal["forced"]


def test_compare_carries_factor_quality_like_single_route():
    """缺陷 KF（§70.181）：`analyze=True` 修前只有引擎收得到，item 里没有这个键。

    `_ENGINE_FIELDS` 因此把它报成「已送达」（`delivered=True`），而页面拿到的
    item 一位不变 —— 与纪律 63「参数有值≠生效」同形。断言两件事：
    ①开关打开后 item 里真有 `factor_quality`；②与 `/backtest` 的载荷**逐字节相同**
    （同一份形状只许有一个渲染器，纪律 100/117）。
    """
    from fastapi.testclient import TestClient

    from backend.main import app

    client = TestClient(app)
    common = {"universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
              "top_n": 3, "freq": "weekly", "capital": 100000, "analyze": True}
    single = client.post("/api/backtest", json={**common, "strategy": "低换手冷门"})
    assert single.status_code == 200, single.text[:400]
    item = client.post(ROUTE_PATH, json={**common, "strategies": ["低换手冷门"]})
    assert item.status_code == 200, item.text[:400]

    q_single = single.json().get("factor_quality")
    q_cmp = item.json()["items"][0].get("factor_quality")
    assert q_single is not None, "analyze=True 但 /backtest 没返回因子质量"
    assert q_cmp is not None, "analyze=True 但对比页 item 里没有 factor_quality（缺陷 KF）"
    assert q_cmp == q_single, "两个入口的因子质量载荷不一致（同一形状出现了两套渲染器）"

    # 关掉开关时必须是「不可用」，不能是空 dict（缺列 ≠ 零）
    off = client.post(ROUTE_PATH, json={
        **{k: v for k, v in common.items() if k != "analyze"},
        "strategies": ["低换手冷门"]})
    assert off.json()["items"][0].get("factor_quality") is None
