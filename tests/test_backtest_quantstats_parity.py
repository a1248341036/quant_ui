"""缺陷 FL / docs §70.90：「QuantStats 绩效报告」跑的是另一套回测。

背景：`/api/backtest`（页面主入口）与 `/api/backtest/quantstats`（报告按钮）共用一个
请求模型，但实现是两份：

* 后端 `backtest_quantstats` 只认单策略 —— `composite_weights` 只参与校验、从不进引擎
  （股票腿连 `factor_weights` 都没传；基金腿传了 weights 但 `factor` 仍取单策略名，
  引擎因此不切 composite 路径），AlphaAgent 因子模式下 `strat` 解析不到直接返回
  「未知策略:」，`spread_bps`/`min_commission`/`impact_coef`/`impact_vol` 四项执行成本
  **一个都没传**（股票腿），`analyze`/`min_score`/`external_scores`/`screener_*` 同缺；
  基金腿的 `buy_cost`/`sell_cost` 又被写死成基金默认费率；
* 前端 `genReport()` 自己拼了一个 18 键白名单 payload，`min_score`/`analyze` 与
  AlphaAgent 三件套（`alpha_factor_id`/`alpha_library`/`alpha_ascending`）全被丢掉
  ⇒ 因子模式下页面跑 AlphaAgent 因子、报告跑 `bt.strategy` 那条单策略。

⇒ 同一页面相邻两个按钮给出两套信号、两套成本，且报告文件名 `strategy_start_end` 不含
口径，后一次覆盖前一次，打开的报告看不出是哪套参数跑出来的。本文件的守卫：

1. 两个入口传给引擎的 kwarg **集合必须相同**（结构守卫，将来任一侧漏传会直接红）；
2. 传给引擎的 kwarg 必须都在引擎签名里（防止照着股票腿抄参数到基金腿）；
3. 复合模式下 `factor=="composite"` 且 `factor_weights` 真的传下去、`ascending=False`；
4. AlphaAgent 因子模式下 `factor=="pred"` 且 `external_scores` 真的算出来并传下去；
5. 报告文件名带口径指纹（不同 top_n 不互相覆盖）；
6. 前端两个按钮共用同一份请求体。

注：`composite_weights` 在回测页两份 payload 里都没有（复合模式是 `Composite.vue`
的独立入口，只调 `/api/backtest`），所以「报告漏 composite」在 UI 层不存在，
缺口在 **API 层**——本文件的 fixture 用例直接打 API 覆盖它。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"
VUE = Path(__file__).resolve().parents[1] / "static" / "src" / "views" / "Backtest.vue"

ENGINE_CALLS = {"run_backtest", "run_fund_backtest"}


def _dict_literal_keys(node: ast.AST) -> set[str] | None:
    """`dict(a=1, b=2)` / `{"a": 1}` 的键集合；其它形状返回 None。"""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict":
        return {kw.arg for kw in node.keywords if kw.arg}
    if isinstance(node, ast.Dict):
        return {k.value for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return None


def _spread_source(tree: ast.AST, node: ast.Call) -> tuple[ast.AST | None, str | None]:
    """`f(**engine_kw)` 的展开来源：(dict 字面量节点, 变量名)。

    2026-12-06 起 QuantStats 的两个引擎调用改成先落 `engine_kw = dict(...)` 再
    `f(**engine_kw)`（缺陷 FM / §70.91：口径指纹必须由真实入参生成），AST 里因此
    看不到 keyword，得顺着 `**Name` 找回那份字面量——否则结构守卫会看到一个空集合，
    「逐键对齐」变成空转。
    """
    for kw in node.keywords:
        if kw.arg is None and isinstance(kw.value, ast.Name):
            name = kw.value.id
            assigns = [
                a for a in ast.walk(tree)
                if isinstance(a, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in a.targets)
                and a.lineno < node.lineno
            ]
            if not assigns:
                return None, name
            return max(assigns, key=lambda a: a.lineno).value, name
    return None, None


def _kwargs_of(tree: ast.AST, node: ast.Call) -> set[str]:
    names = {kw.arg for kw in node.keywords if kw.arg}
    literal, _ = _spread_source(tree, node)
    if literal is not None:
        names |= (_dict_literal_keys(literal) or set())
    return names


def _engine_calls(source: str) -> dict[int, tuple[str, set[str]]]:
    tree = ast.parse(source)
    out: dict[int, tuple[str, set[str]]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name in ENGINE_CALLS:
            out[node.lineno] = (name, _kwargs_of(tree, node))
    return out


def _stock_calls() -> dict[int, set[str]]:
    calls = _engine_calls(ROUTER.read_text(encoding="utf-8"))
    return {ln: kws for ln, (name, kws) in calls.items() if name == "run_backtest"}


def _enclosing_funcs(tree: ast.AST) -> dict[int, str]:
    """每个 Call 节点所在的外层函数名（按 lineno 索引）。

    不能用「按序号取第 N 处调用」选站点：任何一处调用补齐参数集都会让序号漂移，
    守卫会去比错的对象（FO 补齐对比页时正是这样把本文件弄红的）。
    """
    out: dict[int, str] = {}

    def walk(node: ast.AST, func: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            name = func
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = child.name
            elif isinstance(child, ast.Call):
                out[child.lineno] = func or "<module>"
            walk(child, name)

    walk(tree, None)
    return out


def _stock_calls_by_func() -> dict[str, set[str]]:
    """按外层函数名索引的股票腿调用（同名函数出现多次时合并 kwarg 集）。"""
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    owners = _enclosing_funcs(tree)
    out: dict[str, set[str]] = {}
    for ln, (name, kws) in _engine_calls(src).items():
        if name != "run_backtest":
            continue
        owner = owners.get(ln, "<module>")
        out[owner] = out.get(owner, set()) | kws
    return out


def test_quantstats_forwards_exactly_the_same_kwargs_as_main_backtest():
    """结构守卫：主回测入口与报告入口的引擎调用必须逐键对齐（缺陷 FL）。

    `compare` 入口是第三条腿：FO（§70.93）之后它已补齐 12 个引擎旋钮，剩下的差集只应
    是结构性参数（多空 / 复合 / analyze / external_scores 等只有单策略端点才有），
    那一层由 `tests/test_compare_router_knobs.py` 守住，这里只比主回测与报告入口。
    """
    stock = _stock_calls_by_func()
    for name in ("backtest", "backtest_quantstats"):
        assert name in stock, f"没找到 {name} 里的股票腿引擎调用：{sorted(stock)}"
    main, report = stock["backtest"], stock["backtest_quantstats"]
    missing = main ^ report
    assert not missing, f"两个入口的引擎 kwarg 不一致：{sorted(missing)}"

    # 缺陷 GX 同族（`assert len(main) == 68` 那行的教训）：写死计数会红在「数字变了」而不是
    # 「口径分叉」——55 → 68（FY）→ 69（GG 补 `exclude_st`）每一轮都要回来改这个字面量，而
    # 真正该守的是「请求模型里所有引擎认得的旋钮都被转发」。改成从真源派生：
    # `BacktestRequest` 的字段 ∩ `run_backtest` 的形参 = 页面能调、引擎认、因此必须传的集合。
    import inspect

    import core.engine as stock_engine
    from backend.routers.backtest import BacktestRequest

    required = set(BacktestRequest.model_fields) & set(
        inspect.signature(stock_engine.run_backtest).parameters)
    assert len(required) >= 50, (
        f"派生的必传集合只有 {len(required)} 个键，先确认请求模型/引擎签名没被改名"
        "（派生集合塌了，下面两条断言就会空转）")
    for name, kws in (("backtest", main), ("backtest_quantstats", report)):
        dropped = required - kws
        assert not dropped, f"{name} 漏传引擎旋钮：{sorted(dropped)}"



def test_engine_calls_only_pass_kwargs_the_engine_accepts():
    """结构守卫：路由里传给引擎的 kwarg 必须都在函数签名里（否则运行期 TypeError）。

    这条守卫是「对齐两个入口」的安全网：照着股票腿把参数抄到基金腿，只要基金腿签名没跟上
    就会当场炸，而且只在基金 universe 上炸。典型例子是缺陷 GF（§70.108）修前的
    `spread_bps` / `min_commission` —— `run_fund_backtest` 那时没有这两个形参，
    调用方因此**整组不传**，结果是参数被静默丢弃（不是这次爆炸，而是悄悄不生效）。
    """
    import inspect

    import core.fund_engine as fund_engine
    import core.engine as stock_engine

    sigs = {
        "run_backtest": set(inspect.signature(stock_engine.run_backtest).parameters),
        "run_fund_backtest": set(inspect.signature(fund_engine.run_fund_backtest).parameters),
    }
    for ln, (name, kws) in _engine_calls(ROUTER.read_text(encoding="utf-8")).items():
        unknown = kws - sigs[name]
        assert not unknown, f"{ROUTER.name}:{ln} 传给 {name} 的未支持参数：{sorted(unknown)}"


def test_fund_legs_honour_custom_buy_and_sell_cost():
    """基金腿的费率必须认请求值（缺陷 FL 第二处：修前无条件吃基金默认费率）。"""
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (getattr(n.func, "id", None) or getattr(n.func, "attr", None)) == "run_fund_backtest"
    ]
    assert len(calls) == 3, f"预期 3 处基金腿调用，实际 {len(calls)}"
    for node in calls:
        literal, _ = _spread_source(tree, node)
        text = ast.get_source_segment(src, literal if literal is not None else node) or ""
        assert "FUND_BUY_COST if fund_cost else req.buy_cost" in text, (
            f"run_fund_backtest@{node.lineno} 没按 fund_cost 判定费率，自定义成本会静默不生效"
        )
        assert "FUND_SELL_COST if fund_cost else req.sell_cost" in text


def test_quantstats_passes_execution_cost_four():
    """四项执行成本此前一个都没传（研判：报告与页面成本口径不同）。"""
    stock = _stock_calls()
    full = [kws for kws in stock.values() if "impact_coef" in kws]
    assert full, "没有任何股票腿调用传 impact_coef"
    for kws in full:
        for name in ("spread_bps", "min_commission", "impact_coef", "impact_vol"):
            assert name in kws, f"缺执行成本参数 {name}"


def test_frontend_report_button_reuses_the_backtest_payload():
    """前端守卫：报告按钮不许再手写白名单（漏字段是这条缺陷的源头）。"""
    src = VUE.read_text(encoding="utf-8")
    assert src.count("buildBacktestPayload") >= 3, "缺少共享的请求体构造器"
    start = src.index("async genReport()")
    body = src[start:start + 900]
    assert "buildBacktestPayload()" in body, "genReport 没复用共享请求体"
    assert "start: this.bt.start" not in body, "genReport 仍在手写白名单字段"


def _fake_res(nav_index: int = 3) -> dict:
    idx = pd.date_range("2024-01-02", periods=nav_index, freq="B")
    return {
        "nav": pd.Series([1.0, 1.01, 1.02][:nav_index], index=idx),
        "bench": pd.Series([1.0, 1.0, 1.01][:nav_index], index=idx),
    }


@pytest.fixture()
def router(monkeypatch, tmp_path):
    """把外部依赖挡掉，只观察传给引擎的 kwarg。"""
    from backend.routers import backtest as mod

    captured: dict = {}

    def fake_run_backtest(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return _fake_res()

    def fake_run_fund_backtest(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return _fake_res()

    def fake_quantstats_html(nav, bench, title=None, out_path=None):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("<html>ok</html>", encoding="utf-8")
        captured["__title__"] = title
        captured["__out_path__"] = str(out_path)
        return out_path

    monkeypatch.setattr(mod, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(mod, "run_fund_backtest", fake_run_fund_backtest)
    monkeypatch.setattr(mod, "quantstats_html", fake_quantstats_html)
    monkeypatch.setattr(mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(mod.services, "load_data",
                        lambda **kw: {"fund_nav": pd.DataFrame()})
    monkeypatch.setattr(mod.services, "build_codes", lambda *a, **k: ["000001.SZ"])
    monkeypatch.setattr(mod.services, "get_industry_map", lambda: {})
    monkeypatch.setattr(mod, "_load_panel_for", lambda *a, **k: pd.DataFrame())
    return mod, captured


def test_composite_mode_actually_runs_the_composite(router):
    """复合模式下 `factor` 必须是 composite，weights/directions 必须真的传下去。"""
    mod, captured = router
    req = mod.BacktestRequest(
        universe="科技TMT", strategy="低换手冷门", start="2024-01-02",
        end="2024-03-01", top_n=10,
        composite_weights={"ROC20": 0.6, "VOL20": 0.4},
        composite_directions={"ROC20": True, "VOL20": False},
    )
    out = mod.backtest_quantstats(req)
    assert out.get("error") is None, out
    assert captured["factor"] == "composite", "复合因子被忽略了（缺陷 FL 本体）"
    assert captured["ascending"] is False, "composite 必须按降序选，不能沿用策略方向"
    assert captured["factor_weights"] == {"ROC20": 0.6, "VOL20": 0.4}
    assert captured["factor_directions"] == {"ROC20": True, "VOL20": False}


def test_alpha_mode_runs_the_alpha_factor(router, monkeypatch):
    """AlphaAgent 因子模式此前直接「未知策略」，修后必须走 pred + external_scores。"""
    mod, captured = router
    scores = pd.DataFrame({"000001.SZ": [0.1, 0.2]},
                          index=pd.date_range("2024-01-02", periods=2, freq="B"))
    monkeypatch.setattr(mod, "_eval_alpha_factor",
                        lambda fid, lib, panel, start, end: scores)
    req = mod.BacktestRequest(
        universe="科技TMT", strategy="", start="2024-01-02", end="2024-03-01",
        alpha_factor_id="roc20_z", alpha_library="production",
        alpha_ascending=True,
    )
    out = mod.backtest_quantstats(req)
    assert out.get("error") is None, out
    assert captured["factor"] == "pred"
    assert captured["ascending"] is True
    assert captured["external_scores"] is scores


def test_report_filename_carries_caliber_tag(router):
    """同区间不同 top_n 不许写到同一个文件（修前会静默互相覆盖）。"""
    mod, captured = router
    paths, titles = [], []
    for top_n in (10, 20):
        req = mod.BacktestRequest(
            universe="科技TMT", strategy="低换手冷门", start="2024-01-02",
            end="2024-03-01", top_n=top_n,
        )
        out = mod.backtest_quantstats(req)
        assert out.get("error") is None, out
        paths.append(captured["__out_path__"])
        titles.append(captured["__title__"])
    assert paths[0] != paths[1], "不同口径写到了同一个报告文件"
    assert "top10" in titles[0], "报告标题不含口径"
    assert "top20" in titles[1], "报告标题不含口径"
