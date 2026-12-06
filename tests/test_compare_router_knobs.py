"""缺陷 FO / docs §70.93：对比页必须与单策略页共用同一套引擎旋钮。

背景：`CompareRequest` 修前只有 30 个字段，`BacktestRequest` 有 54 个 ⇒ 下面 12 个
**引擎口径旋钮**在对比页根本没有入口，一律吃 `core/engine/config.py` 的 dataclass 默认：

    position_scale=1.0 / max_swaps=0 / reject_fallback=False / min_score=None /
    impact_coef=0.0 / impact_vol=0.02 / risk_neutral=False / use_financial=False /
    use_screener=False / screener_lookback=10 / screener_min_ic=0.02 / screener_max_corr=0.7

两页的差别在**默认值下恰好为零**（请求默认 == 引擎默认，逐项相同），所以这不是一个
"读数现在就是错的"缺陷，而是**决策面不可比**：对比页是判断「哪个策略好」的地方，
一旦用户在单策略页动过降仓位 / 换手上限 / 冲击成本 / 分数门槛，对比页给出的排序
就是在另一套交易规则上排出来的，而页面上没有任何提示。
最要紧的是 AGENTS 红线 3 的三件套（`position_scale` + `reject_fallback` + 核对实际仓位）
——修前对比页**无法表达降仓位**，那条研究线在对比页整条不可用。

本文件的守卫：
1. 两个请求模型在「引擎旋钮」上不许再有分叉（漏第 N+1 个是本缺陷族的固定复发形态）；
2. 对比页的默认值必须与引擎 dataclass 默认**逐项相同**（这是"改完行为不变"的证明）；
3. 12 个旋钮在两条腿（股票 / 基金）上都必须真的透传（只加字段不传参 = 空转，
   缺陷 FB 纪律 59）；
4. 对比页与单策略页的引擎 kwarg 差集只允许是复合因子 / AlphaAgent / 附加分析那几项
   （对比页没有这两条信号来源，属于结构性不支持）。
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"

# 对比页新增的 12 个引擎旋钮（缺陷 FO）
FO_KNOBS = (
    "position_scale", "max_swaps", "reject_fallback", "min_score",
    "impact_coef", "impact_vol", "risk_neutral", "use_financial",
    "use_screener", "screener_lookback", "screener_min_ic", "screener_max_corr",
)

# 对比页结构性不支持、允许缺席的字段：复合因子 / AlphaAgent / 附加分析 / 策略表取值
ALLOWED_ABSENT = {
    "strategy",            # 对比页用 strategies 列表
    "strategies",          # 反向：只在 CompareRequest 里
    "alpha_factor_id", "alpha_library", "alpha_ascending",
    "composite_name", "composite_weights", "composite_directions",
    "analyze",             # 对比页不返回 factor_quality / brinson / 归因块
    "industry_cap", "industry_neutral", "long_short", "short_n", "short_cost_rate",
}


def _engine_calls() -> dict[tuple[str, str], dict[str, str]]:
    """{(所在函数, 被调函数): {kwarg: 源码片段}}，`f(**engine_kw)` 的字面量也展开。

    按**所在函数**定位调用点，而不是按出现顺序：QuantStats 那两处是把 kwargs 落成 dict
    再展开的，展开后也"有 kwarg"，按序号取会取错入口（本文件第一版就这么错了）。
    """
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    out: dict[tuple[str, str], dict[str, str]] = {}
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in ("run_backtest", "run_fund_backtest"):
                continue
            kws = {kw.arg: ast.get_source_segment(src, kw.value)
                   for kw in node.keywords if kw.arg}
            for kw in node.keywords:
                if kw.arg is not None or not isinstance(kw.value, ast.Name):
                    continue
                assigns = [
                    a for a in ast.walk(tree)
                    if isinstance(a, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == kw.value.id
                            for t in a.targets)
                    and a.lineno < node.lineno
                ]
                if not assigns:
                    continue
                value = max(assigns, key=lambda a: a.lineno).value
                if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
                    kws |= {k.arg: ast.get_source_segment(src, k.value)
                            for k in value.keywords if k.arg}
            out[(fn.name, name)] = kws
    return out


def test_compare_request_has_no_missing_engine_knob():
    """请求模型的分叉必须只剩下"结构性不支持"的那几项。"""
    from backend.routers.backtest import BacktestRequest, CompareRequest

    bt = set(BacktestRequest.model_fields)
    cp = set(CompareRequest.model_fields)
    unexpected = (bt - cp) - ALLOWED_ABSENT
    assert not unexpected, (
        f"CompareRequest 又漏了引擎旋钮（缺陷 FO 复发）: {sorted(unexpected)}"
    )
    extra = cp - bt
    assert extra == {"strategies"}, f"对比页不该有别的独有字段: {sorted(extra)}"


def test_compare_defaults_match_engine_dataclass():
    """改完行为不变的证明：新增字段的默认值必须与引擎 dataclass 逐项相同。

    引擎 `BacktestConfig` 的默认是**双口径的另一半**（探针 / 历史脚本靠它逐位复现旧读数），
    这里不能改引擎，只能保证"不传参时"两条链路拿到的是同一个值。
    """
    from backend.routers.backtest import CompareRequest
    from core.engine.config import BacktestConfig

    eng = {f.name: f.default for f in dataclasses.fields(BacktestConfig)}
    cp = CompareRequest.model_fields
    for name in FO_KNOBS:
        assert name in cp, f"CompareRequest 缺旋钮入口: {name}"
        assert cp[name].default == eng[name], (
            f"{name}: 请求默认 {cp[name].default!r} != 引擎默认 {eng[name]!r}"
            "（默认不同 ⇒ 对比页与单策略页在缺省请求下就会给出不同净值）"
        )


def test_compare_stock_leg_forwards_every_knob():
    """股票腿：12 个旋钮必须按请求值透传（源码片段逐项比对，不认"有同名字符串"）。"""
    kws = _engine_calls()[("backtest_compare", "run_backtest")]
    for name in FO_KNOBS:
        assert kws.get(name) == f"req.{name}", (
            f"对比页股票腿的 {name} 没按请求值透传（实际: {kws.get(name)!r}）"
        )


def test_compare_fund_leg_forwards_rule_trio():
    """基金腿：风险承诺三件套必须透传（其余 9 项在基金腿结构性不支持）。"""
    kws = _engine_calls()[("backtest_compare", "run_fund_backtest")]
    for name in ("position_scale", "max_swaps", "reject_fallback"):
        assert kws.get(name) == f"req.{name}", (
            f"对比页基金腿的 {name} 没按请求值透传（实际: {kws.get(name)!r}）"
        )


def test_compare_vs_main_kwarg_gap_is_structural_only():
    """两个入口的 kwarg 差集只允许是复合因子 / AlphaAgent / 附加分析。"""
    calls = _engine_calls()
    structural = {
        "analyze",              # 对比页不产出 factor_quality / brinson
        "external_scores",      # AlphaAgent 因子（对比页没有 alpha_factor_id）
        "factor_weights", "factor_directions", "screener_factors",  # 复合因子
    }
    for engine in ("run_backtest", "run_fund_backtest"):
        main = calls[("backtest", engine)]
        cmpr = calls[("backtest_compare", engine)]
        gap = set(main) - set(cmpr)
        assert gap <= structural, (
            f"{engine}: 对比页比主入口少传了非结构性 kwarg {sorted(gap - structural)}"
        )
        assert not (set(cmpr) - set(main)), (
            f"{engine}: 对比页多传了主入口没有的 kwarg {sorted(set(cmpr) - set(main))}"
        )


def test_compare_rejects_etf_risk_neutral():
    """ETF 没有成分行业映射 ⇒ 风险中性化必须前置拒绝，而不是静默退化成市场中性。"""
    from backend.routers.backtest import CompareRequest, backtest_compare

    req = CompareRequest(universe="ETF", strategies=["低波动"],
                         start="2024-01-01", end="2024-03-01", risk_neutral=True)
    out = backtest_compare(req)
    assert "风险中性" in out.get("error", ""), out


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
