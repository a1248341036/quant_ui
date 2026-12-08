"""缺陷 KL / docs §70.182：「参数稳健性」分页跑的不是主回测页那条策略。

`/sweep` 的 `factor` / `rolling` 两个模式走 `core/walkforward.py`，而修前那条链路
**从不调用 `_merge_strategy_params`**：`SweepRequest` 里连
`long_short / short_n / short_cost_rate / industry_neutral / industry_cap` 五个字段
都没有（pydantic `extra=ignore` ⇒ 传了也静默丢弃），调用点只塞了
`exclude_st` / `price_ceiling` 两个键。

后果不是「读数差一点」，是**同名策略是另一个组合**：策略表里 `多空动量 20 日`
定义的是 `long_short=True / short_n=3 / short_cost_rate=0.086`（向量化多空支路），
扫描页跑它时引擎收到默认 `long_short=False`（纯多头现金支路）。实测两折
`annual` −34.5% vs −88.5%、`end_nav` 0.804 vs 0.336（`probe_kl_sweep_table.py`），
而修后路由口径 `max|C−B| = 0.0`、`max|C−A| > 0`（`probe_kl_sweep_fixed.py`）。

同族纪律：61（页面族 ≠ 页面）、62（同页相邻分页不同净值 = 缺陷）、63（参数有值 ≠ 生效）、
66（合并规则只许有一份）、122（请求模型字段全集必须覆盖引擎旋钮）。
"""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"
KNOBS = ("industry_cap", "industry_neutral", "long_short", "short_n",
         "short_cost_rate", "adx_filter", "min_score")


def _fake_req(**kw) -> types.SimpleNamespace:
    """`_merge_strategy_params` 直接读 7 个属性（不是 getattr）⇒ 必须全部给齐。"""
    base = dict(long_short=None, short_n=None, short_cost_rate=None,
                industry_neutral=None, industry_cap=None,
                adx_filter=None, min_score=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_sweep_request_declares_strategy_knobs():
    """请求模型必须能表达策略表旋钮（缺字段 = pydantic 静默丢弃，零告警）。"""
    from backend.routers.backtest import SweepRequest

    fields = set(SweepRequest.model_fields)
    missing = [k for k in KNOBS if k not in fields]
    assert not missing, (
        f"SweepRequest 缺策略表旋钮 {missing} —— 扫描页又跑不回主回测页那条策略"
        "（缺陷 KL：缺字段 = 静默丢弃，纪律 122）"
    )
    # 默认必须是 None（「让策略表说话」），不能抄 BacktestRequest 的兜底默认
    for k in KNOBS:
        assert SweepRequest.model_fields[k].default is None, (
            f"{k} 的默认值必须是 None：给了值就等于「请求压过策略表」，"
            "内置策略表将整体失效"
        )


def test_strategy_table_overrides_carries_table_values():
    from backend.routers.backtest import _strategy_table_overrides

    strat = {"long_short": True, "short_n": 3, "short_cost_rate": 0.086}
    out = _strategy_table_overrides(_fake_req(), strat)
    assert out == {"long_short": True, "short_n": 3, "short_cost_rate": 0.086}
    # `industry_cap` 没在策略表里 ⇒ None ⇒ 不进通道（引擎的 None 与「没传」语义不同）
    assert "industry_cap" not in out


def test_strategy_table_overrides_request_wins():
    from backend.routers.backtest import _strategy_table_overrides

    strat = {"industry_cap": 1, "long_short": True, "short_n": 3,
             "short_cost_rate": 0.086}
    out = _strategy_table_overrides(
        _fake_req(industry_cap=2, long_short=False), strat)
    assert out["industry_cap"] == 2          # 请求压过策略表
    assert out["long_short"] is False        # False 是值，不是缺值（红线 2）
    assert out["short_n"] == 3               # 请求没给 ⇒ 策略表说话
    assert set(out) <= (set(out) & set(KNOBS))


def test_strategy_table_overrides_empty_strategy_is_noop():
    from backend.routers.backtest import _strategy_table_overrides

    assert _strategy_table_overrides(_fake_req(), None) == {}
    assert _strategy_table_overrides(_fake_req(), {}) == {}


def test_sweep_passes_strategy_knobs_to_walkforward():
    """形态守卫：`sweep()` 里两处 `engine_overrides=` 都必须展开策略表旋钮。

    修前的形态就是「字典里只有两个键」，pytest 不会报错、页面也不报错，只是读数不同。
    """
    src = ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "sweep")

    splats = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "engine_overrides" and isinstance(kw.value, ast.Dict):
                # `**x` 在 AST 里是 key=None、value=Name('x')；普通键是常量字面量
                seq = []
                for k, v in zip(kw.value.keys, kw.value.values):
                    if k is None:
                        seq.append(("splat", v.id if isinstance(v, ast.Name) else None))
                    else:
                        seq.append(("key", getattr(k, "value", getattr(k, "id", None))))
                splats.append(seq)
    assert len(splats) == 2, f"预期 2 处 engine_overrides（rolling / factor），实得 {len(splats)}"
    for seq in splats:
        assert ("splat", "table_overrides") in seq, (
            "engine_overrides 里没有 `**table_overrides` —— 策略表定义又进不了引擎"
            "（缺陷 KL / §70.182）"
        )
        # 且策略表旋钮必须排在显式 override 之前（用户显式值最后胜出）
        assert seq[0] == ("splat", "table_overrides"), "`**table_overrides` 必须排最前"
    assert src.count("_strategy_table_overrides(req, strat)") == 2


def test_walkforward_passthrough_accepts_strategy_knobs():
    """透传白名单从 `BacktestConfig` 派生，策略表旋钮必须都在里面（FC/GG 的红利）。"""
    from core.engine.config import BacktestConfig
    from core.walkforward import engine_passthrough

    fields = {f.name for f in __import__("dataclasses").fields(BacktestConfig)}
    missing = [k for k in KNOBS if k not in fields]
    assert not missing, f"BacktestConfig 缺 {missing}"
    passed = engine_passthrough({"long_short": True, "short_n": 3,
                                 "short_cost_rate": 0.086})
    assert set(passed) >= {"long_short", "short_n", "short_cost_rate"}
    # 未知键必须显式报错（不静默丢弃）——这是 FC/GG 那条透传通道的既有契约
    with pytest.raises(ValueError):
        engine_passthrough({"definitely_not_a_knob": 1})


def test_sweep_response_reports_strategy_overrides():
    """纪律 79：策略表替你改了哪些口径要随读数返回，否则「设了没反应」无从判读。"""
    src = ROUTER.read_text(encoding="utf-8")
    # 两处 `save_run(params={...})` + 两个模式的返回值各一处
    assert src.count('"strategy_overrides": table_overrides') == 4
