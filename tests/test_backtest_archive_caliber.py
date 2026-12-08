"""回测归档必须记下「执行口径」，且字段集必须由请求模型派生（缺陷 FG / FN）。

为什么需要这组测试
------------------
修前 `backtest_archive.save_run(params=...)` 只记**选股输入**
（universe / top_n / freq / start / end / amount_q …），而真正决定净值的
执行口径（`buffer_ratio` / `no_trade_band` / `limit_flags` / `slippage_bps` /
成本四件套 …）一个都没记。后果不是「少了个字段」：

* 两条净值差十几个点的 run 在记录表里带**同一个 params**；
* 存量记录无法判断是「哪套交易规则」跑出来的（FB/FC 改默认值之后尤其致命）；
* 想复现某条历史读数，必须去翻当时的 git 提交。

FG 的修法是补一份手挑清单 `_CALIBER_FIELDS`（20 名），而这正是 FN 的病根：
`BacktestRequest` 有 54 个字段，其中 14 个**真的进了引擎、真的改净值**
（`impact_coef` / `impact_vol` / `composite_directions` / `adx_filter` /
`min_score` / `chandelier_mult` / `chandelier_period` / `regime_adx` /
`regime_scale` / `alpha_ascending` / `use_screener` / `screener_lookback` /
`screener_min_ic` / `screener_max_corr`）却一个都不在清单里 —— 只改因子方向的两条
run 在记录表里逐字相同。手挑清单与真实字段集之间没有结构联系，第 N+1 个必然漏。

所以这里的守卫全部是**结构性的**：字段集来自 `model_fields`、每个字段都必须能
改变归档、每处 `save_run` 展开的必须是同一请求对象的快照。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.routers import backtest as bt


ROUTER = Path(bt.__file__)

# FN 之前漏掉的 14 个「真旋钮」（写死在测试里：退化成手挑清单时它会立刻红）。
FN_MISSED = {
    "impact_coef", "impact_vol", "composite_directions", "adx_filter",
    "min_score", "chandelier_mult", "chandelier_period", "regime_adx",
    "regime_scale", "alpha_ascending", "use_screener", "screener_lookback",
    "screener_min_ic", "screener_max_corr",
}


def _params_parts(node: ast.Call) -> tuple[set[str], list[str]]:
    """解析 `save_run(params=...)`：返回（字面键集合, `_archive_params(req)` 的参数名）。

    两种合法形态都要认：整份快照 `params=_archive_params(req)`，以及
    「可读键 + 快照」 `params={"mode": ..., **_archive_params(req)}`。
    """
    params = None
    for kw in node.keywords:
        if kw.arg == "params":
            params = kw.value
    keys: set[str] = set()
    snapshots: list[str] = []

    def _spread(value: ast.expr) -> None:
        if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "_archive_params":
            snapshots.append(getattr(value.args[0], "id", "") if value.args else "")

    if isinstance(params, ast.Call):
        _spread(params)
        return keys, snapshots
    assert isinstance(params, ast.Dict), "params 必须是字面 dict 或 _archive_params(...)"
    for k, v in zip(params.keys, params.values):
        if k is None:  # `**xxx`
            _spread(v)
        else:
            keys.add(getattr(k, "value", ""))
    return keys, snapshots


def _params_keys(node: ast.Call) -> tuple[set[str], list[str]]:
    """向后兼容旧签名（键集合 + 展开列表）。"""
    return _params_parts(node)


def _save_run_calls() -> list[tuple[int, ast.Call]]:
    tree = ast.parse(ROUTER.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name == "save_run":
                out.append((node.lineno, node))
    return out


def _archive_spreads(node: ast.Call) -> list[str]:
    """`save_run(params=...)` 里 `_archive_params(req, ...)` 的参数名列表。"""
    return _params_parts(node)[1]


def _mutate(value):
    """给字段造一个「明显不同」的值（逐字段敏感性测试用）。"""
    if value is None:
        return "MUTATED"
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, str):
        return value + "_mut"
    if isinstance(value, list):
        return [*value, "MUT"]
    if isinstance(value, dict):
        return {**value, "__mut__": 1.0}
    return "MUTATED"


# ── 结构：字段集必须由模型派生 ───────────────────────────────────────────
@pytest.mark.parametrize("model_name, req_kwargs", [
    ("BacktestRequest", {"start": "2024-01-02", "end": "2024-06-28"}),
    ("CompareRequest", {"start": "2024-01-02", "end": "2024-06-28"}),
    ("SweepRequest", {"start": "2024-01-02", "end": "2024-06-28"}),
])
def test_archive_params_covers_every_request_field(model_name, req_kwargs):
    """归档键集合必须**包含模型声明的全部字段**（新增字段自动进来）。"""
    model = getattr(bt, model_name)
    params = bt._archive_params(model(**req_kwargs))
    missing = set(model.model_fields) - set(params)
    assert not missing, f"{model_name} 有字段没进归档: {sorted(missing)}"


def test_fn_missed_knobs_are_archived_with_real_values():
    """FN 之前漏掉的 14 个真旋钮必须真的在归档里，且取的是真实值。"""
    req = bt.BacktestRequest(start="2024-01-02", end="2024-06-28",
                             adx_filter=23.0, min_score=0.7,
                             screener_lookback=7, regime_scale=0.9)
    params = bt._archive_params(req)
    for name in sorted(FN_MISSED):
        assert name in params, f"{name} 没进归档（FN 回归）"
    assert params["adx_filter"] == 23.0
    assert params["min_score"] == 0.7
    assert params["screener_lookback"] == 7
    assert params["regime_scale"] == 0.9


def test_every_archived_field_tracks_the_request():
    """逐字段敏感性：任一请求字段改了，归档必须跟着变（漏字段 = 不可复现）。"""
    base = bt.BacktestRequest(start="2024-01-02", end="2024-06-28")
    base_params = bt._archive_params(base)
    blind = []
    for name in bt.BacktestRequest.model_fields:
        mutated = base.model_copy(update={name: _mutate(getattr(base, name))})
        params = bt._archive_params(mutated)
        if params.get(name) == base_params.get(name):
            blind.append(name)
    assert not blind, f"这些字段改了归档不变: {sorted(blind)}"


def test_archive_params_records_effective_values_over_request_values():
    """`**derived` 必须能覆盖请求值：归档记的是**生效值**（策略表合并后）。"""
    req = bt.BacktestRequest(start="2024-01-02", end="2024-06-28")
    assert req.adx_filter is None  # 请求没给
    params = bt._archive_params(req, adx_filter=18.0, min_score=0.35,
                                factor="mom20", ascending=False)
    assert params["adx_filter"] == 18.0  # 策略表给的值落进归档
    assert params["min_score"] == 0.35
    assert params["factor"] == "mom20"
    # 请求自己的字段仍在（不是被覆盖掉）
    assert params["universe"] == req.universe


# 对比端点真正「结构性不支持」的字段 —— 只有这 7 个，全部属于**单策略端点专有**的
# 输入形态，不是漏补的引擎旋钮（缺陷 KE / KF 已把 `long_short` / `short_n` /
# `short_cost_rate` / `analyze` 补进 `CompareRequest`；FO 补了 12 个引擎旋钮）。
#
# 修前这条守卫拿 `long_short` 当「缺字段」的代表 ⇒ KE 一落地它就红，而红的原因不是
# 代码退化、是断言把旧规格固化了。**手写清单必然漏掉第 N+1 个**（纪律 66/100），所以
# 这里改写成「结构推导 + 一份显式白名单」：差集必须**恰好**等于这 7 个，多一个少一个都红
# —— 少一个说明有人把只属于单策略端点的字段塞进了对比端点，多一个说明对比端点漏了字段。
_COMPARE_STRUCTURAL_ABSENT = frozenset({
    "strategy",        # 单策略端点按名字取策略表（对比端点用 `strategies` 列表）
    "alpha_factor_id", "alpha_library", "alpha_ascending",   # alpha 因子库三件套
    "composite_name", "composite_weights", "composite_directions",  # 复合策略
})


def test_absent_field_means_unsupported():
    """字段是模型自己声明的：「端点没有」= 键不存在（不再塞哨兵字符串）。

    「缺字段」只允许是**结构性**差异 —— 差集必须恰好等于
    `_COMPARE_STRUCTURAL_ABSENT`（见上）。引擎旋钮在对比端点上缺一个就是缺陷
    （FO/KE/KF 都是这类），不能再拿它们当「不支持的例子」，否则断言会
    把缺陷当成规格固定住。
    """
    absent = (set(bt.BacktestRequest.model_fields)
              - set(bt.CompareRequest.model_fields))
    assert absent == set(_COMPARE_STRUCTURAL_ABSENT), (
        f"对比端点缺失字段变了：多出 {sorted(absent - _COMPARE_STRUCTURAL_ABSENT)}、"
        f"少了 {sorted(_COMPARE_STRUCTURAL_ABSENT - absent)}")

    params = bt._archive_params(bt.CompareRequest(
        start="2024-01-02", end="2024-06-28"))
    # 归档 = 请求模型的全部字段，一个不多一个不少（FN 的结构锁）
    assert set(params) == set(bt.CompareRequest.model_fields)
    for name in _COMPARE_STRUCTURAL_ABSENT:
        assert name not in params, f"{name} 是单策略端点专有字段，不该进对比归档"
    # None 是合法取值，与「不支持」不是一回事
    assert params["max_weight"] is None


def test_fo_compare_knobs_are_archived_with_real_values():
    """FO 回归：对比端点的 12 个引擎旋钮必须进归档，且取真实值（不是默认壳）。

    FN 已让 `_archive_params` 枚举 `type(req).model_fields`，所以这条守卫同时确认
    「FO 补的是模型字段」而不是「只在调用点写死 kwarg」——后者归档不可复现。
    """
    req = bt.CompareRequest(
        start="2024-01-02", end="2024-06-28",
        position_scale=0.6, max_swaps=2, reject_fallback=True, min_score=0.7,
        impact_coef=0.5, impact_vol=0.05, risk_neutral=True,
        use_financial=True, use_screener=True, screener_lookback=7,
        screener_min_ic=0.03, screener_max_corr=0.6,
    )
    params = bt._archive_params(req)
    expected = {
        "position_scale": 0.6, "max_swaps": 2, "reject_fallback": True,
        "min_score": 0.7, "impact_coef": 0.5, "impact_vol": 0.05,
        "risk_neutral": True, "use_financial": True, "use_screener": True,
        "screener_lookback": 7, "screener_min_ic": 0.03,
        "screener_max_corr": 0.6,
    }
    for name, value in expected.items():
        assert name in params, f"{name} 没进对比端点归档（FO 回归）"
        assert params[name] == value, f"{name} 归档值不是请求值（{params[name]!r}）"


# ── 结构：每处 save_run 展开的必须是同一请求的快照 ───────────────────────
def test_every_save_run_archives_request_snapshot():
    """每一处 `save_run` 的 params 都必须 `**_archive_params(req …)`。"""
    calls = _save_run_calls()
    assert len(calls) >= 5, f"预期至少 5 处 save_run，实际 {len(calls)}"
    bad = []
    for lineno, node in calls:
        names = _archive_spreads(node)
        if "req" not in names:
            bad.append((lineno, "params 里没有 **_archive_params(req)"))
    assert not bad, f"以下 save_run 未归档请求快照: {bad}"


def test_full_model_sites_need_no_hand_written_dict():
    """backtest / compare 两个「单请求」站点必须整份用快照，不再手写字段清单。

    手写清单正是 FG→FN 的退化路径：只要有人在 `params={...}` 里继续手工列字段，
    下一个新字段就又会漏。sweep 四个分支例外（保留 `mode` 等可读键便于表里辨认）。
    """
    bad = []
    for lineno, node in _save_run_calls():
        keys, _ = _params_keys(node)
        names = _archive_spreads(node)
        if "req" not in names:
            continue
        # 只有一个 `**` 展开、没有字面键 ⇒ 不会漏字段
        only_snapshot = not keys and len(_archive_spreads(node)) == 1
        if not only_snapshot and "mode" not in keys:
            bad.append((lineno, sorted(keys)))
    assert not bad, (
        "这些站点仍在手写 params 字段（应整份交给 _archive_params）: "
        f"{bad}")


def test_backtest_site_archives_merged_effective_knobs():
    """backtest 端点必须记策略表合并后的**生效值**，不是 `req.xxx`。"""
    seg = None
    src = ROUTER.read_text(encoding="utf-8")
    for lineno, node in _save_run_calls():
        for kw in node.keywords:
            if kw.arg == "kind" and getattr(kw.value, "value", "") == "backtest":
                seg = ast.get_source_segment(src, node) or ""
    assert seg, "没找到 kind=backtest 的 save_run"
    for name in ("adx_filter", "min_score", "long_short", "short_n",
                 "short_cost_rate", "industry_neutral", "ascending", "factor",
                 "composite"):
        assert f"{name}=" in seg, f"归档缺生效值 {name}"
        assert f"{name}=req." not in seg, (
            f"{name} 记成了请求值，策略表合并后的生效值才是口径")
    # 守卫有效性旁证：这些值在函数里确实是合并后的局部变量
    assert "adx_filter = merged[\"adx_filter\"]" in src
    assert "min_score = merged[\"min_score\"]" in src


def test_sweep_save_run_archives_pool_and_warmup():
    """sweep 四个分支的 params 必须带池 / 预热天数（缺陷 FF 新增字段）。"""
    sweep_modes = set()
    for lineno, node in _save_run_calls():
        keys, _ = _params_keys(node)
        if "mode" not in keys:  # 不是 sweep
            continue
        for k in ("universe", "warmup_days", "exclude_kechuang"):
            assert k in keys, f"第 {lineno} 行 sweep params 缺 {k}"
        mode = ""
        for kw in node.keywords:
            if kw.arg == "params" and isinstance(kw.value, ast.Dict):
                for kk, vv in zip(kw.value.keys, kw.value.values):
                    if getattr(kk, "value", None) == "mode":
                        mode = getattr(vv, "value", "")
        sweep_modes.add(mode)
    assert sweep_modes == {"event", "rolling_event", "rolling", "factor"}, sweep_modes
