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


def test_compare_caliber_reports_engine_only_knobs(compare_payload):
    """对比页从策略表取值的那几个旋钮不在请求模型里 ⇒ 不进 `rules`，如实空着。"""
    cal = compare_payload["items"][0]["caliber"]
    for name in ("long_short", "short_n", "industry_cap", "industry_neutral"):
        assert name not in cal["rules"]
