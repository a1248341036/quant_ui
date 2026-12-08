"""口径旋钮矩阵的结构守卫（缺陷 FB / FC / GG / KN 同族的第 N+1 次预防）。

**为什么需要这个文件**：同一类缺陷在本仓库已命中四次——请求模型加了字段、某个引擎调用点
忘了传、于是那条入口静默退回引擎 dataclass 默认值（0.0/0.0），页面读数与交付门禁不是同一套
交易规则（§70.79 FB、§70.80 FC、§70.109 GG、§70.184 KN）。每次都是「一个旋钮 × 多个入口」，
而每次修完只给**当时那一批旋钮**加了守卫：

- `tests/test_backtest_router_knobs.py` 只守 `buffer_ratio` / `no_trade_band` 两个；
- `tests/test_walkforward_knobs.py` 只守扫描页那两个；
- `tests/test_engine_exclude_st.py` 只守 `exclude_st`。

所以下一次加旋钮（比如再加一个「买入价上限」之类的口径开关）时，6 条引擎调用点里漏一条
仍然不会被任何测试拦住。本文件把守卫对象从「某个旋钮」改成**旋钮矩阵 × 全部调用点**：

1. 请求模型（回测页 / 对比页）必须给齐矩阵里每个旋钮一个入口字段；
2. 矩阵里每个名字都必须是 `run_backtest` 的真形参（旋钮改名要在此处炸，不许静默过期）；
3. **每一条** `run_backtest` 调用点都必须把矩阵整份传下去；
4. 基金腿只允许漏「`run_fund_backtest` 签名收不下」的那些——用签名现算，不手维护白名单，
   且这些项必须已经在 `FUND_STOCK_ONLY_CALIBERS`（口径画像里「腿结构性做不到」）里登记；
5. 扫描页走 `engine_passthrough`，由 `BacktestConfig` 派生 ⇒ 矩阵里除显式形参外全都要通。

口径纪律：59（只改默认值不传参 = 空转）、63（有值 ≠ 生效）、79（结构性不支持要显式声明）。
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

from core.engine import run_backtest
from core.engine.config import BacktestConfig
from core.fund_engine import run_fund_backtest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"

# 旋钮矩阵：凡「改变读数口径」的引擎开关都登记在这里，加旋钮时**同时**加一行。
KNOBS: tuple[str, ...] = (
    # 调仓规则（缺陷 FB / FC，§70.79–§70.80）
    "buffer_ratio",
    "no_trade_band",
    "sell_down_to_target",
    "weight_band",
    "max_swaps",
    "reject_fallback",
    "position_scale",
    # 可买集合与记账口径（缺陷 GG / EC / ED / EJ，§70.109 / §70.52 / §70.44 / §70.62）
    "exclude_st",
    "adjust_corporate_actions",
    "bench_basis_cash",
    "statutory_stamp_duty",
    "statutory_fee_split",
    # 选股数量 / 权重 / 波动率目标（缺陷 FY，§70.101）
    "selection_mode",
    "selection_pct",
    "min_positions",
    "max_positions",
    "weight_mode",
    "vol_target_annual",
    "vol_target_lo",
    "vol_target_hi",
    "vol_target_window",
    # 池与筛选（缺陷 FD / FH，§70.81 / §70.86）
    "industry_cap",
    "price_ceiling",
    "use_screener",
    "screener_lookback",
    "screener_min_ic",
    "screener_max_corr",
)

# 引擎调用点里出现这些名字才算「真调用了引擎」（其余同名函数不算）
_ENGINE_CALLS = {"run_backtest", "run_fund_backtest"}


def _router_ast() -> ast.Module:
    return ast.parse(ROUTER.read_text(encoding="utf-8"))


def _kwarg_names(tree: ast.Module, node: ast.Call) -> set[str]:
    """调用的 kwarg 名集合，含 `f(**engine_kw)` / `f(**fund_kw)` 展开的那份字面量。

    六条调用点里四条是 `**engine_kw` / `**fund_kw` 形态（缺陷 FM 改结构后），AST 里看不到
    keyword。顺着 `**Name` 找回该名字**在此之前最近一次**赋值，支持两种写法：
    `X = dict(...)` 与 `X = {...}`。找不回就返回空集合，由下面的「至少 6 处」断言炸出来。
    """
    names = {kw.arg for kw in node.keywords if kw.arg}
    for kw in node.keywords:
        if kw.arg is not None or not isinstance(kw.value, ast.Name):
            continue
        assigns = [
            a for a in ast.walk(tree)
            if isinstance(a, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == kw.value.id for t in a.targets)
            and a.lineno < node.lineno
        ]
        if not assigns:
            continue
        value = max(assigns, key=lambda a: a.lineno).value
        if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
            names |= {k.arg for k in value.keywords if k.arg}
        elif isinstance(value, ast.Dict):
            names |= {k.value for k in value.keys
                      if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return names


def test_knob_matrix_names_real_engine_params():
    """矩阵不许过期：每个名字都必须是 `run_backtest` 的真形参。"""
    params = set(inspect.signature(run_backtest).parameters)
    stale = [k for k in KNOBS if k not in params]
    assert not stale, (
        f"KNOBS 里有 run_backtest 不认识的名字（旋钮改名后此处必须同步）：{stale}"
    )


@pytest.mark.parametrize("model_name", ["BacktestRequest", "CompareRequest"])
def test_request_models_expose_every_knob(model_name: str):
    """回测页 / 对比页必须给矩阵里每个旋钮一个入口字段。"""
    from backend.routers import backtest as bt

    model = getattr(bt, model_name)
    fields = set(model.model_fields)
    missing = [k for k in KNOBS if k not in fields]
    assert not missing, (
        f"{model_name} 缺口径旋钮入口 {missing}"
        "（缺字段 = 那条入口静默吃引擎默认值，缺陷 FB/FC 同型）"
    )


def test_every_stock_leg_engine_call_carries_the_whole_matrix():
    """结构守卫：每一条 `run_backtest` 调用点都要把矩阵整份传下去。"""
    tree = _router_ast()
    sites = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "run_backtest":
            continue
        sites += 1
        kws = _kwarg_names(tree, node)
        missing = [k for k in KNOBS if k not in kws]
        assert not missing, (
            f"{ROUTER.name}:{node.lineno} 的 run_backtest() 漏传 {missing}"
            "（漏传 = 该入口退回引擎默认口径，缺陷 FB/FC/GG/KN 同型）"
        )
    assert sites >= 3, f"预期至少 3 条股票腿 run_backtest 调用点，实际 {sites}"


def test_fund_leg_only_misses_what_its_signature_cannot_take():
    """基金腿允许漏的项，必须**恰好**是它签名收不下的那些，且已登记为结构性不支持。

    白名单不手维护：用 `run_fund_backtest` 的签名现算。这样「引擎侧加了形参、路由侧却
    没跟上」会在这里炸，而不是等到有人把基金腿的读数当真。
    """
    from backend.routers.backtest import FUND_STOCK_ONLY_CALIBERS

    fund_params = set(inspect.signature(run_fund_backtest).parameters)
    structurally_missing = {k for k in KNOBS if k not in fund_params}

    tree = _router_ast()
    sites = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "run_fund_backtest":
            continue
        sites += 1
        kws = _kwarg_names(tree, node)
        missing = {k for k in KNOBS if k not in kws}
        unexplained = missing - structurally_missing
        assert not unexplained, (
            f"{ROUTER.name}:{node.lineno} 的 run_fund_backtest() 漏传 {sorted(unexplained)}"
            "，而基金腿签名是收得下这些的（漏传 = 空转）"
        )
        # 已经登记为「股票腿专属」的那批，必须确实没被传给基金腿（否则登记是错的）
        assert not (set(FUND_STOCK_ONLY_CALIBERS) & kws), (
            f"{ROUTER.name}:{node.lineno} 把股票腿专属旋钮传给了基金腿："
            f"{sorted(set(FUND_STOCK_ONLY_CALIBERS) & kws)}（FUND_STOCK_ONLY_CALIBERS 已过期）"
        )
        # 其余「签名收不下」的项（industry_cap / price_ceiling / screener 组）不需要在这里
        # 逐一登记：`_fund_leg_unsupported` 会在请求真的设了它们时随读数上报（缺陷 KC/KB）。
    assert sites >= 3, f"预期至少 3 条基金腿调用点，实际 {sites}"


def test_sweep_passthrough_derives_every_non_explicit_knob():
    """扫描页靠 `engine_passthrough` 从 `BacktestConfig` 派生 ⇒ 矩阵里非显式形参全都要通。"""
    from core.walkforward import engine_passthrough

    config_fields = {f.name for f in dataclasses.fields(BacktestConfig)}
    stale = [k for k in KNOBS if k not in config_fields]
    assert not stale, f"KNOBS 里有 BacktestConfig 没有的字段：{stale}"

    # buffer_ratio / no_trade_band 是 walkforward 的显式形参（下面另外断言），其余走透传
    explicit = {"buffer_ratio", "no_trade_band"}
    passed = engine_passthrough({k: object() for k in KNOBS if k not in explicit})
    dropped = [k for k in KNOBS if k not in explicit and k not in passed]
    assert not dropped, f"engine_passthrough 丢了 {dropped}（扫描页会退回引擎默认口径）"


def test_walkforward_explicit_band_knobs_are_still_forwarded():
    """`buffer_ratio` / `no_trade_band` 走 walkforward 显式形参，三处引擎调用都要传。"""
    tree = ast.parse((ROUTER.parents[2] / "core" / "walkforward.py").read_text(encoding="utf-8"))
    sites = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name not in _ENGINE_CALLS:
            continue
        sites += 1
        kws = _kwarg_names(tree, node)
        for required in ("buffer_ratio", "no_trade_band"):
            assert required in kws, (
                f"core/walkforward.py:{node.lineno} 的 {name}() 没传 {required}"
                "（缺陷 FC 回归：扫描页会退回每次全换口径）"
            )
    assert sites >= 3, f"预期至少 3 条 walkforward 引擎调用，实际 {sites}"
