"""`/backtest/sweep` 的事件类模式必须报出「这次读数不含哪些旋钮」。

缺陷 KN / §70.184：`SweepRequest` 有 26 个字段，`event` / `rolling_event` 两个模式
只把 `short_list` / `long_list` / `folds` / `top_n` / `capital` 传给事件网格，其余
**16 个字段有值、被 `save_run(params=...)` 原样记下、一次都没进过引擎**，而响应里
连口径画像都没有 ⇒ 归档说「剔 ST + 价格上界 10 元 + 免调带 0.25」，读数却来自
未掩码、每次重排的事件网格（纪律 59/63/79）。

本文件守三件事：
1. 「做不到的清单」由请求字段**机械派生**，不是手写第二份（新增字段自动出现）；
2. 每个关键旋钮有**自己的理由**，兜底文案只给没单独解释的字段；
3. 路由真的把 `caliber` 随读数返回、也真的写进了归档 params —— 并且
   `golden_cross_sweep` / `rolling_train_test_event` 的调用点**没有**偷偷传这些旋钮
   （否则画像会说谎，A/B 也会漂）。
"""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import pandas as pd
import pytest

from backend.routers import backtest as bt


ROUTER_PATH = Path(bt.__file__)


def _router_src() -> str:
    return ROUTER_PATH.read_text(encoding="utf-8")


def _sweep_fn() -> ast.FunctionDef:
    tree = ast.parse(_router_src())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "sweep":
            return node
    raise AssertionError("找不到 sweep()")


def _branch_calls(fn_name: str, call_name: str) -> list[ast.Call]:
    """取 `if req.mode == fn_name:` 分支体内的 `call_name(...)` 调用。"""
    fn = _sweep_fn()
    calls: list[ast.Call] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Attribute)
                and test.left.attr == "mode"
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == fn_name):
            continue
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == call_name):
                    calls.append(sub)
    return calls


def _request(**kw) -> bt.SweepRequest:
    return bt.SweepRequest(start="2025-01-06", end="2025-06-30", **kw)


# ── 1. 派生完整性 ────────────────────────────────────────────────

def test_caliber_covers_every_request_field_exactly_once():
    req = _request()
    fields = set(bt._request_field_names(req))
    applied = set(bt.SWEEP_EVENT_LEG_APPLIED)
    caliber = bt._sweep_event_caliber(req)

    assert applied.issubset(fields), "生效集里出现了请求模型没有的字段"
    dropped = fields - applied
    assert set(caliber["unsupported"]) == dropped
    assert set(caliber["not_delivered"]) == dropped
    # 两个集合必须互斥且并起来就是全部字段（多一个/少一个都说明有字段的下场没人管）
    assert applied & dropped == set()
    assert applied | dropped == fields


def test_event_leg_keeps_only_the_grid_knobs():
    """事件网格真实形参：short/long 列表、folds、top_n、capital（+池与区间）。"""
    req = _request()
    applied = set(bt.SWEEP_EVENT_LEG_APPLIED)
    assert applied == {
        "mode", "start", "end", "universe", "exclude_kechuang",
        "capital", "folds", "short_list", "long_list", "top_n",
    }
    # 池开关确实生效（codes 由此构建），所以不能进 unsupported
    assert "exclude_kechuang" in applied
    assert "universe" in applied


# ── 2. 逐项理由 ─────────────────────────────────────────────────

@pytest.mark.parametrize("knob", [
    "exclude_st", "price_ceiling", "buffer_ratio", "no_trade_band",
    "engine_overrides", "strategy", "warmup_days", "industry_cap",
])
def test_key_knobs_have_their_own_reason(knob: str):
    caliber = bt._sweep_event_caliber(_request())
    reason = caliber["unsupported"][knob]
    assert reason and reason != bt._SWEEP_EVENT_UNSUPPORTED_FALLBACK
    assert "不生效" in reason or "部分生效" in reason


def test_reasons_are_utf8_clean():
    caliber = bt._sweep_event_caliber(_request())
    for reason in caliber["unsupported"].values():
        assert "\ufffd" not in reason
        assert reason.strip() == reason


def test_engine_overrides_reason_says_it_is_only_validated():
    """`engine_overrides` 最坑：非法键会报错，合法键却被丢掉 ⇒ 读起来像已生效。"""
    caliber = bt._sweep_event_caliber(
        _request(engine_overrides={"position_scale": 0.6}))
    reason = caliber["unsupported"]["engine_overrides"]
    assert "engine_passthrough" in reason
    assert "校验" in reason


# ── 3. 画像本身不自相矛盾 ────────────────────────────────────────

def test_mask_and_rebalance_knobs_are_not_delivered():
    caliber = bt._sweep_event_caliber(_request())
    for knob in ("exclude_st", "price_ceiling", "buffer_ratio",
                 "no_trade_band", "warmup_days"):
        rule = caliber["rules"][knob]
        assert rule["delivered"] is False
        assert rule["value"] is None, "没进引擎的旋钮不能报出「生效值」"
    for knob in ("capital", "top_n"):
        assert caliber["rules"][knob]["delivered"] is True


def test_caliber_uses_shared_event_leg_shape():
    caliber = bt._sweep_event_caliber(_request())
    assert caliber["schema"] == bt.CALIBER_SCHEMA
    assert caliber["leg"] == "event"
    assert caliber["leg_label"] == bt._CALIBER_LEG_LABELS["event"]
    assert caliber["branch"] == "cash"
    assert caliber["engine_only"] == {}, "事件腿不该列出主引擎的 dataclass 默认值"
    assert caliber["n_rules"] == len(caliber["rules"])
    assert caliber["n_explicit"] == sum(
        1 for v in caliber["rules"].values() if v["explicit"])


def test_caliber_is_json_serializable():
    import json
    caliber = bt._sweep_event_caliber(_request(exclude_st=False))
    json.dumps(caliber)  # 进 save_run / 响应体，序列化失败就是 500


# ── 4. 显式设了做不到的旋钮要有可见告警（纪律 79）────────────────

def test_explicit_dropped_knob_warns_on_stderr(capsys):
    req = bt.SweepRequest(start="2025-01-06", end="2025-06-30",
                          exclude_st=True, no_trade_band=0.25)
    bt._sweep_event_caliber(req)
    err = capsys.readouterr().err
    assert "缺陷 KN" in err
    assert "exclude_st" in err and "no_trade_band" in err


def test_no_warning_when_nothing_was_explicitly_set(capsys):
    bt._sweep_event_caliber(_request())
    assert "缺陷 KN" not in capsys.readouterr().err


# ── 5. 路由真的带上了 caliber，也没有偷偷传这些旋钮 ──────────────

def _fake_panel() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-01-06", "2025-01-07"]),
        "code": ["000001.SZ", "000001.SZ"],
        "close": [10.0, 10.1],
        "open": [10.0, 10.0],
    })


@pytest.fixture()
def stub_io(monkeypatch):
    """拦住面板加载/落盘，只验路由的口径传递。"""
    saved: dict = {}

    def fake_load_data(**kw):
        return {"panel": _fake_panel(), "etf_panel": _fake_panel()}

    def fake_save_run(**kw):
        saved.update(kw)
        return "RUN-TEST"

    monkeypatch.setattr(bt.services, "load_data", fake_load_data)
    monkeypatch.setattr(bt.services, "build_codes",
                        lambda universe, exclude_kechuang: ["000001.SZ"])
    monkeypatch.setattr(bt.backtest_archive, "save_run", fake_save_run)
    return saved


def _empty_windows() -> pd.DataFrame:
    return pd.DataFrame(columns=["fold", "start", "end", "total", "annual",
                                 "sharpe", "mdd"])


def test_event_branch_returns_caliber_and_archives_it(stub_io, monkeypatch):
    import core.walkforward as wf

    def fake_sweep(panel, codes, start, end, capital, short_list, long_list,
                   n_folds=4, top_n=3, **_kw):
        summary = pd.DataFrame([{"short": 5, "long": 20, "mean_sharpe": 0.1}])
        heatmap = pd.DataFrame([[0.1]], index=[5], columns=[20])
        return summary, heatmap, _empty_windows()

    monkeypatch.setattr(wf, "golden_cross_sweep", fake_sweep)
    req = bt.SweepRequest(mode="event", start="2025-01-06", end="2025-06-30",
                          exclude_st=True, price_ceiling=10.0)
    out = bt.sweep(req)

    assert out["mode"] == "event"
    caliber = out["caliber"]
    assert caliber["unsupported"]["exclude_st"]
    assert caliber["unsupported"]["price_ceiling"]
    # 归档必须带口径：否则「按 params 复现」复现的是另一套东西
    assert stub_io["params"]["caliber"]["unsupported"]["exclude_st"]
    assert stub_io["params"]["exclude_st"] is True  # 请求值仍在（标签与读数分开）


def test_rolling_event_branch_returns_caliber(stub_io, monkeypatch):
    import core.walkforward as wf

    def fake_rolling(panel, codes, start, end, capital, short_list, long_list,
                     n_folds=4, top_n=3, **_kw):
        return _empty_windows(), pd.DataFrame([{"n_windows": 0}]), pd.DataFrame()

    monkeypatch.setattr(wf, "rolling_train_test_event", fake_rolling)
    req = bt.SweepRequest(mode="rolling_event", start="2025-01-06",
                          end="2025-06-30", buffer_ratio=0.5,
                          no_trade_band=0.25, engine_overrides={"position_scale": 0.6})
    out = bt.sweep(req)
    assert out["mode"] == "rolling_event"
    for knob in ("buffer_ratio", "no_trade_band", "engine_overrides"):
        assert knob in out["caliber"]["unsupported"]
    assert stub_io["params"]["caliber"]["not_delivered"]


@pytest.mark.parametrize("mode,call_name", [
    ("event", "golden_cross_sweep"),
    ("rolling_event", "rolling_train_test_event"),
])
def test_event_grid_calls_do_not_pass_dropped_knobs(mode: str, call_name: str):
    """画像说「做不到」的前提是调用点真没传；有人补传了这个测试会红。"""
    calls = _branch_calls(mode, call_name)
    assert calls, f"{mode} 分支里找不到 {call_name} 调用"
    allowed_kw = {"short_list", "long_list", "n_folds", "top_n"}
    for call in calls:
        passed = {kw.arg for kw in call.keywords if kw.arg}
        assert not (passed & set(bt._SWEEP_EVENT_UNSUPPORTED_REASONS)), (
            f"{call_name} 收到了事件腿做不到的旋钮："
            f"{sorted(passed & set(bt._SWEEP_EVENT_UNSUPPORTED_REASONS))}"
            " —— 那就把它从 unsupported 里摘掉，别让画像说谎"
        )
        assert passed <= allowed_kw, f"未知 kwarg：{sorted(passed - allowed_kw)}"


def _branch_return_keys(mode: str) -> set[str]:
    fn = _sweep_fn()
    keys: set[str] = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Attribute)
                and test.left.attr == "mode"
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == mode):
            continue
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    keys.update(k.value for k in sub.value.keys
                                if isinstance(k, ast.Constant))
    return keys


@pytest.mark.parametrize("mode", ["event", "rolling_event"])
def test_both_event_branches_return_caliber_key(mode: str):
    keys = _branch_return_keys(mode)
    assert keys, f"{mode} 分支没有 dict 返回"
    assert "caliber" in keys
    assert "run_id" in keys


def test_sweep_event_caliber_is_reachable_from_route_module():
    """画像构造点只有一处（纪律 104）：路由里不许再手写一份 unsupported。"""
    src = inspect.getsource(bt.sweep)
    assert src.count("_sweep_event_caliber(req)") == 2
    assert "_SWEEP_EVENT_UNSUPPORTED_REASONS" not in src
    assert "unsupported" not in src
