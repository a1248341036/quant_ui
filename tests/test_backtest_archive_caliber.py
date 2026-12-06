"""回测归档必须记下「执行口径」（缺陷 FG）。

为什么需要这组测试
------------------
修前 `backtest_archive.save_run(params=...)` 只记**选股输入**
（universe / top_n / freq / start / end / amount_q …），而真正决定净值的
执行口径（`buffer_ratio` / `no_trade_band` / `limit_flags` / `slippage_bps` /
成本四件套 …）一个都没记。后果不是「少了个字段」：

* 两条净值差十几个点的 run 在记录表里带**同一个 params**；
* 存量记录无法判断是「哪套交易规则」跑出来的（FB/FC 改默认值之后尤其致命）；
* 想复现某条历史读数，必须去翻当时的 git 提交。

这与 CQ/CY/DL 是同一类问题（口径不落库 ⇒ 读数不可追溯），所以用结构测试
把它钉住：**新增一个 `save_run`、或新增一个进引擎的旋钮，都必须同步落到归档**。
"""

from __future__ import annotations

import ast
from pathlib import Path

from backend.routers import backtest as bt


ROUTER = Path(bt.__file__)


def _params_keys(node: ast.Call) -> tuple[set[str], bool]:
    """取 `save_run(params={...})` 的字面键集合 + 是否有 `**kwargs` 展开。"""
    params = None
    for kw in node.keywords:
        if kw.arg == "params":
            params = kw.value
    assert isinstance(params, ast.Dict), "params 必须是字面 dict"
    keys: set[str] = set()
    has_star = False
    for k in params.keys:
        if k is None:  # `**xxx`
            has_star = True
        else:
            keys.add(getattr(k, "value", ""))
    return keys, has_star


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


def test_archive_caliber_marks_unsupported_fields():
    """端点没有的字段要显式标「端点不支持」，不能写成 None。"""
    req = bt.CompareRequest(start="2024-01-02", end="2024-06-28")
    caliber = bt._archive_caliber(req)
    # CompareRequest 没有这三个旋钮
    assert caliber["position_scale"] == bt._CALIBER_UNSUPPORTED
    assert caliber["max_swaps"] == bt._CALIBER_UNSUPPORTED
    assert caliber["reject_fallback"] == bt._CALIBER_UNSUPPORTED
    # 有的字段必须取真实值，不能一律填充
    assert caliber["buffer_ratio"] == req.buffer_ratio
    assert caliber["no_trade_band"] == req.no_trade_band


def test_archive_caliber_none_is_a_real_value_not_missing():
    """`max_weight=None` 是「不设上限」，与「端点不支持」必须区分开。"""
    req = bt.BacktestRequest(start="2024-01-02", end="2024-06-28")
    caliber = bt._archive_caliber(req)
    assert caliber["max_weight"] is None
    assert caliber["max_weight"] != bt._CALIBER_UNSUPPORTED
    # 同一份快照里不应出现「真值被标记顶掉」的字段
    assert caliber["buffer_ratio"] != bt._CALIBER_UNSUPPORTED


def test_caliber_fields_cover_engine_knobs():
    """清单必须覆盖 FB/FC 引入的调仓旋钮与成交/成本口径。"""
    required = {
        "buffer_ratio", "no_trade_band", "sell_down_to_target", "weight_band",
        "max_swaps", "reject_fallback", "position_scale",
        "limit_flags", "slippage_bps", "max_participation", "lot_size",
        "buy_cost", "sell_cost", "spread_bps", "min_commission",
    }
    missing = required - set(bt._CALIBER_FIELDS)
    assert not missing, f"归档口径清单缺字段: {sorted(missing)}"
    # 这些在 BacktestRequest 上是真字段（不是靠标记兜底）
    assert required <= set(bt.BacktestRequest.model_fields)


def test_every_save_run_archives_caliber():
    """每一处 `save_run` 的 params 都必须展开执行口径快照。"""
    calls = _save_run_calls()
    assert len(calls) >= 5, f"预期至少 5 处 save_run，实际 {len(calls)}"
    bad = []
    for lineno, node in calls:
        keys, has_star = _params_keys(node)
        if not has_star:
            bad.append((lineno, "params 里没有 **_archive_caliber(req)"))
    assert not bad, f"以下 save_run 未归档执行口径: {bad}"


def test_sweep_save_run_archives_pool_and_warmup():
    """sweep 四个分支的 params 必须带池 / 预热天数（缺陷 FF 新增字段）。"""
    tree = ast.parse(ROUTER.read_text(encoding="utf-8"))
    sweep_modes = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (getattr(fn, "id", None) or getattr(fn, "attr", None)) != "save_run":
            continue
        keys, _ = _params_keys(node)
        if "mode" not in keys:  # 不是 sweep
            continue
        for k in ("universe", "warmup_days", "exclude_kechuang"):
            assert k in keys, f"第 {node.lineno} 行 sweep params 缺 {k}"
        mode = ""
        for kw in node.keywords:
            if kw.arg == "params" and isinstance(kw.value, ast.Dict):
                for kk, vv in zip(kw.value.keys, kw.value.values):
                    if getattr(kk, "value", None) == "mode":
                        mode = getattr(vv, "value", "")
        sweep_modes.add(mode)
    assert sweep_modes == {"event", "rolling_event", "rolling", "factor"}, sweep_modes
