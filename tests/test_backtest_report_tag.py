"""缺陷 FM / docs §70.91：报告文件名的「口径指纹」漏掉大部分引擎入参。

修前指纹是一份 **18 键手写 dict**（`factor/top_n/capital/freq/start/end/band/buffer/
slippage/spread/min_comm/impact/buy_cost/sell_cost/scale/swaps`），而同一个函数里的两个
引擎调用点分别传了 **50 / 31** 个 kwarg ⇒ 下面这些全部在指纹之外：

* `universe`（换股票池）；`amount_q`（流动性分位，0 vs 0.2 是 ML 门禁的头号旋钮）；
  `limit_flags`（涨跌停判定开关）；`cash_mode`；`affordable`；`max_participation`；
  `max_weight`；`lot_size`；`industry_cap` / `industry_neutral` / `risk_neutral`；
  `long_short` / `short_n` / `short_cost_rate`；`regime_adx` / `regime_scale`；
  `screener_*` / `use_screener`；`sell_down_to_target` / `weight_band` / `reject_fallback`；
  `adx_filter` / `min_score` / `chandelier_*`；`analyze`。

⇒ 换个股票池、改个流动性分位、开关涨跌停跑同一个策略，文件名**逐字相同**，
后一次静默覆盖前一次；打开的报告连标题都看不出区别。这与 FL 同族：**参数有值、不进标签**。

本文件的守卫：

1. `_report_tag(engine_kw, ...)` 的入参必须就是 `f(**engine_kw)` 展开的那个 dict
   （结构守卫：将来若回退成「另拼一份手写 dict」，AST 检查直接红）；
2. 逐键敏感性：AST 里两份 `engine_kw = dict(...)` 的**每一个**键，单独改值都必须让
   指纹变化 —— 新增 kwarg 自动纳入指纹，不需要再维护白名单；
3. 只有两张查表（`fund_names` / `industry_map`）不进指纹：它们的内容由数据源决定，
   不是口径旋钮，否则指纹会随库内容漂移、同一口径反复生成新文件；
4. 已知边界：DataFrame / ndarray 类入参只留形状指纹（内容由「哪个因子/哪个资产」决定，
   已体现在 label 与 universe 里）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"
SOURCE = ROUTER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _engine_kw_literals() -> dict[int, set[str]]:
    """`engine_kw = dict(...)` 的两份字面量：行号 → 键集合。"""
    out: dict[int, set[str]] = {}
    for node in ast.walk(TREE):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "engine_kw" for t in node.targets):
            continue
        value = node.value
        if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
            out[node.lineno] = {kw.arg for kw in value.keywords if kw.arg}
    return out


KW_LITERALS = _engine_kw_literals()
ALL_KW_NAMES = sorted({name for keys in KW_LITERALS.values() for name in keys})


def _tag(base: dict, **over) -> str:
    """在基准 kwargs 上覆盖若干键后算指纹。"""
    from backend.routers.backtest import _report_tag

    return _report_tag({**base, **over}, label="低换手冷门", universe="科技TMT",
                       start="2024-01-02", end="2024-03-01")


BASE = {name: 0 for name in ALL_KW_NAMES}


def _dict_literal_before(name: str, before: int) -> set[str] | None:
    """`<name> = dict(...)` / `<name> = {...}` 的键集合（取 `before` 之前最近一次赋值）。"""
    assigns = [
        a for a in ast.walk(TREE)
        if isinstance(a, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in a.targets)
        and a.lineno < before
    ]
    if not assigns:
        return None
    value = max(assigns, key=lambda a: a.lineno).value
    if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
        return {kw.arg for kw in value.keywords if kw.arg}
    if isinstance(value, ast.Dict):
        return {k.value for k in value.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return None


def test_quantstats_engine_kwargs_are_materialised_in_a_dict():
    """结构守卫：两个引擎调用点都必须是 `f(**engine_kw)`，指纹与实参同源（缺陷 FM）。"""
    assert len(KW_LITERALS) == 2, (
        f"预期 QuantStats 的股票腿/基金腿各一份 engine_kw 字面量，实际 {sorted(KW_LITERALS)}"
    )
    counts = sorted(len(v) for v in KW_LITERALS.values())
    assert counts[0] >= 25 and counts[1] >= 50, f"引擎入参数量异常：{counts}"

    calls = [
        n for n in ast.walk(TREE)
        if isinstance(n, ast.Call)
        and (getattr(n.func, "id", None) or getattr(n.func, "attr", None))
        in {"run_backtest", "run_fund_backtest"}
        and any(kw.arg is None for kw in n.keywords)
    ]
    assert calls, "没有任何 `f(**字典)` 形式的引擎调用（结构被改回去了？）"
    for node in calls:
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        targets = [kw.value.id for kw in node.keywords
                   if kw.arg is None and isinstance(kw.value, ast.Name)]
        assert targets, f"{name} 的引擎调用没有展开具名字典：{ast.dump(node)[:120]}"
        # 缺陷 GX 同族（原写 `assert "engine_kw" in targets`）：主回测页的基金腿叫 `fund_kw`，
        # 只有 QuantStats 那两份叫 `engine_kw` —— 拿变量**名字**当结构判据，只要谁改个名字就
        # 红，而真正该守的是「展开的是同一函数内、调用之前赋值的字典字面量」，这样指纹才与
        # 真实入参同源（缺陷 FM 的要害）。
        resolved = {t: _dict_literal_before(t, node.lineno) for t in targets}
        assert all(v is not None for v in resolved.values()), (
            f"{name} 展开的不是同函数内先赋值的字典字面量，口径指纹会退化成手写白名单："
            f"{resolved}")

    tags = [
        n for n in ast.walk(TREE)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", None) == "_report_tag"
    ]
    assert len(tags) == 1, f"预期只有一处 _report_tag 调用，实际 {len(tags)}"
    first = tags[0].args[0]
    assert isinstance(first, ast.Name) and first.id == "engine_kw", (
        "报告指纹没有由引擎实参生成 —— 又回到手写白名单了"
    )


def test_every_engine_kwarg_changes_the_tag():
    """逐键敏感性：任何一项引擎入参变化都必须换一个新指纹（新增旋钮自动纳入）。"""
    assert len(ALL_KW_NAMES) >= 50, f"扫到的引擎入参太少：{len(ALL_KW_NAMES)}"
    from backend.routers.backtest import _TAG_IGNORE_KWARGS

    baseline = _tag(BASE)
    knobs = [n for n in ALL_KW_NAMES if n not in _TAG_IGNORE_KWARGS]
    unchanged = [name for name in knobs if _tag(BASE, **{name: 1}) == baseline]
    assert not unchanged, f"这些引擎入参改了但指纹不变（会静默互相覆盖）：{unchanged}"
    assert set(ALL_KW_NAMES) - set(knobs) == set(_TAG_IGNORE_KWARGS) & set(ALL_KW_NAMES), (
        "被排除出敏感性检查的键必须恰好是两张查表"
    )


def test_tag_covers_pool_liquidity_and_limits_explicitly():
    """缺陷本体的三条复现路径：换池 / 换流动性分位 / 开关涨跌停。"""
    from backend.routers.backtest import _report_tag

    assert _tag(BASE, amount_q=0.0) != _tag(BASE, amount_q=0.2)
    assert _tag(BASE, limit_flags=False) != _tag(BASE, limit_flags=True)
    assert _tag(BASE, cash_mode=True) != _tag(BASE, cash_mode=False)
    assert _tag(BASE, industry_cap=2) != _tag(BASE, industry_cap=None)
    a = _report_tag(BASE, label="低换手冷门", universe="科技TMT",
                    start="2024-01-02", end="2024-03-01")
    b = _report_tag(BASE, label="低换手冷门", universe="沪深300",
                    start="2024-01-02", end="2024-03-01")
    c = _report_tag(BASE, label="低换手冷门", universe="科技TMT",
                    start="2024-01-02", end="2024-06-28")
    assert a != b, "换股票池没有换指纹"
    assert a != c, "换区间没有换指纹"


def test_lookup_tables_do_not_enter_the_tag():
    """查表（基金名映射 / 行业映射）由数据源决定，不该让指纹随库内容漂移。"""
    from backend.routers.backtest import _TAG_IGNORE_KWARGS

    a = _tag(BASE, fund_names={"000001": "甲"})
    b = _tag(BASE, fund_names={"000002": "乙", "000003": "丙"})
    c = _tag(BASE, industry_map={"甲": "电子"})
    assert a == b == c, "查表进了指纹：库内容一变，同一口径就会生成新文件"
    assert _TAG_IGNORE_KWARGS == frozenset({"fund_names", "industry_map"}), (
        "忽略名单变了要一并改注释与文档"
    )


def test_tag_is_stable_across_dict_and_set_ordering():
    """同一口径必须给同一个指纹（dict/set 顺序不许影响）。"""
    import pandas as pd

    a = _tag(BASE, factor_weights={"ROC20": 0.6, "VOL20": 0.4},
             screener_factors={"a", "b", "c"})
    b = _tag(BASE, factor_weights={"VOL20": 0.4, "ROC20": 0.6},
             screener_factors={"c", "a", "b"})
    assert a == b
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    shape_only_1 = _tag(BASE, external_scores=frame)
    shape_only_2 = _tag(BASE, external_scores=frame * 2)
    assert shape_only_1 == shape_only_2, "DataFrame 应在指纹里只留形状（已记边界）"
