"""四路旋钮对齐的结构守卫（缺陷 HU/HV 的机械化版，docs §70.144–§70.145）。

纪律 102「手挑字段必然漏第 N+1 个」→ 这里不再靠人眼清点，而是把
**`BacktestRequest`（页面）× `run_backtest`（引擎）× `core/paper/rebalance.py`（模拟盘）**
三方求交，逐个要求「要么有入口，要么在 `PAGE_ONLY` 里写明为什么不需要」。

新增任何页面旋钮而忘了给模拟盘入口 ⇒ 本测试失败，附带该旋钮的名字。
``PAGE_ONLY`` 里的条目一旦被真的接进模拟盘 ⇒ 也会失败（防陈旧登记）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.routers.backtest import BacktestRequest
from core.engine.config import run_backtest

ROOT = Path(__file__).resolve().parents[1]
REBALANCE = ROOT / "core" / "paper" / "rebalance.py"

# 页面有入口、模拟盘刻意不接 —— 每一项都要能说出「为什么」。
# 允许的三种理由：①模拟盘只做多/只跑因子表达式（结构性没有对应物）；
# ②研究侧开关（筛选器/中性化/择时腿，AGENTS 已把 36 条择时方向全部证伪）；
# ③只影响展示或会计分账，不改持仓集合。
PAGE_ONLY: dict[str, str] = {
    # ① 结构性：无券源 / 模拟盘不做空
    "long_short": "无券源，模拟盘只做多（§70.35 已定论）",
    "short_n": "同上，融券腿不存在",
    "short_cost_rate": "同上，融券费只在融券臂里有意义",
    # ① 结构性：模拟盘回放的是**因子表达式/外部分数**，不是页面选股器
    "selection_mode": "模拟盘固定 top_n 网格；另两种模式由回测页专用",
    "selection_pct": "同上（selection_mode 的伴随字段，模拟盘不选模式）",
    "min_positions": "模拟盘名数由 top_n + 资金决定，不设下限",
    "max_positions": "页面侧重仓上限，模拟盘名数固定 top_n",
    "min_score": "分数阈值属页面交互筛选，模拟盘直接取全序前 top_n",
    "weight_mode": "模拟盘恒等权（weight_band 之外没有加权实现）",
    # ① 结构性：缺少依赖列（industry_map）⇒ 上限无法执行，登记为不支持
    "industry_cap": "模拟盘不传 industry_map，单行业上限无法执行（FD 同族残余）",
    "industry_neutral": "行业中性化需要 industry_map，模拟盘不传",
    "risk_neutral": "中性化需要风格/行业暴露矩阵，属研究侧",
    "use_financial": "财报因子开关，模拟盘分数在**上游**已生成",
    # ② 研究侧开关
    "use_screener": "因子筛选器是研究/页面交互能力",
    "screener_lookback": "同上（筛选器回看窗口）",
    "screener_min_ic": "同上（筛选器最低 IC）",
    "screener_max_corr": "同上（筛选器相关性上限）",
    "analyze": "只控制响应里的诊断段，不改撮合",
    # ③ 展示/会计
    "statutory_stamp_duty": "只影响费用分账展示（印花税是否单列）",
    "statutory_fee_split": "同上（规费拆分口径）",
    "impact_coef": "冲击成本模型；量产口径走 max_participation（0.0 默认）",
    "impact_vol": "同上（冲击波动率参数）",
    "affordable": "恒 True：模拟盘只有现金账本一条撮合路（买不起就顺延/跳过）",
}


def _paper_kwargs() -> set[str]:
    src = REBALANCE.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            label = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if label == "run_backtest":
                return {kw.arg for kw in node.keywords if kw.arg}
    raise AssertionError("rebalance.py 里没找到 run_backtest 调用")


def _page_knobs() -> set[str]:
    engine_params = set(run_backtest.__code__.co_varnames[: run_backtest.__code__.co_argcount])
    engine_params |= set(run_backtest.__code__.co_kwonlyargcount and () or ())
    # 用签名更稳（co_varnames 会带上局部变量）
    import inspect

    sig = inspect.signature(run_backtest)
    engine_params = {p for p, v in sig.parameters.items() if v.kind in (v.POSITIONAL_OR_KEYWORD, v.KEYWORD_ONLY)}
    return set(BacktestRequest.model_fields) & engine_params


def test_every_page_knob_is_wired_or_documented() -> None:
    uncovered = _page_knobs() - _paper_kwargs()
    missing = sorted(uncovered - set(PAGE_ONLY))
    assert not missing, (
        "页面有入口、模拟盘没入口且没有登记理由（缺陷 HU/HV 同族）：\n  "
        + "\n  ".join(missing)
    )


def test_registry_has_no_stale_entries() -> None:
    """已接进模拟盘的旋钮不许继续留在 PAGE_ONLY（防陈旧登记，纪律 102 的反向）。"""
    wired = _paper_kwargs()
    stale = sorted(set(PAGE_ONLY) & wired)
    assert not stale, f"已接进模拟盘却仍登记为 PAGE_ONLY：{stale}"


def test_registry_entries_are_page_knobs() -> None:
    """登记表只许收「页面 × 引擎」真实存在的旋钮，拼错名字要炸。"""
    bogus = sorted(set(PAGE_ONLY) - _page_knobs())
    assert not bogus, f"PAGE_ONLY 里有不存在的旋钮名：{bogus}"


def test_registry_reasons_are_specific() -> None:
    """每条理由必须长到能表达原因（防止后续加条目时写 `TODO`）。"""
    thin = {k: v for k, v in PAGE_ONLY.items() if len(v) < 6}
    assert not thin, thin


@pytest.mark.parametrize(
    "knob",
    # 已实证「会改读数」的旋钮（每一条在 docs 里都有 A/B）：
    # max_swaps §70.39 / price_ceiling §70.143 / exclude_st §70.109 /
    # buffer_ratio+no_trade_band §70.79
    ["max_swaps", "price_ceiling", "exclude_st", "buffer_ratio", "no_trade_band"],
)
def test_result_affecting_knobs_are_wired(knob: str) -> None:
    """有 A/B 实证会改读数的旋钮，模拟盘必须有入口。"""
    assert knob in _paper_kwargs(), f"{knob} 会改读数，模拟盘却拿不到"
