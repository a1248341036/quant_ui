"""缺陷 FH / docs §70.86：代码面板的参数副本必须有真实消费者。

背景：`core/trading_config_store.EDITABLE_KEYS` 曾列 9 个键，而聚宽（代码 tab）回测
只有 4 个能到引擎（`warmup_days/buy_cost/sell_cost/slippage_bps`）：
`core/event_engine/jq/entry.py` 把 `max_participation=0.0, lot_size=100,
limit_flags=True` **写死**在 `run_event_backtest` 调用处，`run_jq_backtest` 连参数都没有
⇒ 面板上「单笔参与率 ≤」「整手股数」「涨跌停限制」输入框存得进、回读得出、净值一位不变。
另外 `amount_q` / `min_am20_yuan` 在整个事件引擎里没有实现（分位过滤只在主引擎
`core/engine/simulate.py:195`），属于「有值 ≠ 生效」。

本文件的守卫（四条，分别对应修法的四个面）：
1. 白名单里每个键都必须在 `_jq_config_kwargs` 里被读出来（新增键不加 = 又一次空转）；
2. `_jq_config_kwargs` 的每个键都必须是 `run_jq_backtest` 的形参（改名/删参即报错）；
3. `run_jq_backtest` 必须把三个执行旋钮**透传**给 `run_event_backtest`（AST 守卫，
   防回退成字面量）；
4. 不可实现的键必须真的从白名单消失（诚实优先于假旋钮），且面板副本里残留的旧值
   不会让 `effective()` 变脸。
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "core" / "event_engine" / "jq" / "entry.py"
ROUTER = ROOT / "backend" / "routers" / "code.py"

# 聚宽引擎真正支持的执行旋钮（能改变成交/净值的那三个）
ENGINE_KNOBS = ("lot_size", "max_participation", "limit_flags")


def test_editable_keys_all_consumed_by_jq_router():
    """白名单 → 请求侧展开，一个都不能漏（纪律 63：有值 ≠ 生效）。"""
    from backend.routers.code import _jq_config_kwargs
    from core import trading_config_store as store

    knobs = _jq_config_kwargs(store.effective())
    missing = [k for k in store.EDITABLE_KEYS if k not in knobs]
    assert not missing, f"EDITABLE_KEYS 里这些键没进引擎参数: {missing}"


def test_jq_kwargs_match_entry_signature():
    """参数名对不上就会 TypeError 或静默忽略——两边必须同一套名字。"""
    from backend.routers.code import _jq_config_kwargs
    from core import trading_config_store as store
    from core.event_engine.jq.entry import run_jq_backtest

    params = set(inspect.signature(run_jq_backtest).parameters)
    knobs = _jq_config_kwargs(store.effective())
    assert set(knobs) <= params, f"run_jq_backtest 缺形参: {set(knobs) - params}"
    for name in ENGINE_KNOBS:
        assert name in params, f"run_jq_backtest 没有 {name} 形参 ⇒ 面板值不可能流进来"


def test_entry_forwards_engine_knobs_not_literals():
    """AST 守卫：三个旋钮必须是**传参**，不能再写死成 0.0/100/True。"""
    tree = ast.parse(ENTRY.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_event_backtest"
    ]
    assert calls, "entry.py 里找不到 run_event_backtest 调用"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg}
        for name in ENGINE_KNOBS:
            assert name in kw, f"run_event_backtest 调用缺 {name} 透传"
            src = ast.unparse(kw[name])
            assert name in src, (
                f"{name} 被写死成 {src!r}：面板值到不了引擎（缺陷 FH 的原样回退）")


def test_inapplicable_keys_removed_from_whitelist():
    """事件引擎没有 am20 分位过滤/绝对金额下限 ⇒ 不许留在白名单当旋钮。"""
    from core import trading_config, trading_config_store as store

    assert "amount_q" not in store.EDITABLE_KEYS
    assert "min_am20_yuan" not in store.EDITABLE_KEYS
    # 全局常量保留（口径可查），但注释必须说明它没有引擎消费者
    assert trading_config.AMOUNT_Q == pytest.approx(0.2)
    assert isinstance(trading_config.MIN_AM20_YUAN, float)


def test_stale_override_file_key_is_ignored(tmp_path, monkeypatch):
    """旧版本存过 amount_q 的面板副本不能让 effective() 变脸或抛错。"""
    from core import trading_config_store as store

    stale = tmp_path / "code_tab_config.json"
    stale.write_text(json.dumps({"amount_q": 0.9, "min_am20_yuan": 1.0,
                                 "lot_size": 200}, ensure_ascii=False),
                     encoding="utf-8")
    monkeypatch.setattr(store, "OVERRIDE_FILE", stale)
    eff = store.effective()
    assert eff["lot_size"] == 200           # 有效键仍然生效
    assert "amount_q" not in eff            # 失效键被静默丢弃
    assert "min_am20_yuan" not in eff


def test_save_overrides_surfaces_ignored_keys(tmp_path, monkeypatch, capsys):
    """旧前端 bundle 还提交 amount_q 时，保存不能「提示成功但什么都不做」且不留痕。"""
    from core import trading_config_store as store

    monkeypatch.setattr(store, "OVERRIDE_FILE", tmp_path / "cfg.json")
    eff = store.save_overrides({"amount_q": 0.9, "lot_size": 300})
    assert eff["lot_size"] == 300 and "amount_q" not in eff
    err = capsys.readouterr().err
    assert "amount_q" in err and "缺陷 FH" in err, "被丢弃的键必须留可见告警"

    from backend.routers.code import save_code_config

    resp = save_code_config({"config": {"min_am20_yuan": 1.0, "lot_size": 400}})
    assert resp["ok"] is True and resp["ignored"] == ["min_am20_yuan"]
    assert resp["config"]["lot_size"] == 400


def test_warmup_request_field_no_longer_shadows_panel():
    """`JQRunRequest.warmup_days` 曾是 `int = 60`，前端又从不传 ⇒ 面板『预热天数』空转。"""
    from backend.routers.code import JQRunRequest

    field = JQRunRequest.model_fields["warmup_days"]
    assert field.default is None, (
        "默认必须是 None（回落到面板值），显式数字才覆盖；"
        "默认 60 会无条件盖掉面板值")


def test_router_call_sites_use_single_expansion():
    """两处 `run_jq_backtest` 调用都必须走同一个展开函数（防再次各写一份）。"""
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_jq_backtest"
    ]
    assert len(calls) == 2, f"预期两处调用（同步 + 异步 worker），实际 {len(calls)}"
    for call in calls:
        assert any(k.arg is None for k in call.keywords), (
            "调用必须用 **knobs 展开，不能逐个手写键（手写就会漂）")


def test_set_option_order_volume_ratio_warns_visibly():
    """`set_option('order_volume_ratio')` 修前是静默 no-op ⇒ 必须留一行可见告警。"""
    from core.event_engine.jq.api import settings
    from core.event_engine.jq.objects import _Log

    class _RT:
        def __init__(self):
            self.log = _Log()
            self.avoid_future_data = False

    rt = _RT()
    ns: dict = {}
    settings.install(ns, rt)

    ns["set_option"]("order_volume_ratio", 0.1)
    ns["set_option"]("order_volume_ratio", 0.2)     # 只警告一次
    warns = [line for line in rt.log.buffer if "order_volume_ratio" in line]
    assert len(warns) == 1, f"预期恰好一条告警，实际 {warns}"

    ns["set_option"]("avoid_future_data", True)     # 原有真生效分支不受影响
    assert rt.avoid_future_data is True


def test_event_engine_amount_q_guard_is_visible():
    """事件引擎不做 am20 分位剔除 ⇒ 传非 0 值必须留可见告警，不能静默吞掉。"""
    src = (ROOT / "core" / "event_engine" / "runner.py").read_text(encoding="utf-8")
    assert "_AMOUNT_Q_WARNED" in src, "缺少一次性告警去重标志"
    assert "不生效" in src and "缺陷 FH" in src, (
        "runner 必须显式声明 amount_q 在事件引擎里不生效（缺陷 FH）")
    assert "stderr" in src


if __name__ == "__main__":   # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
