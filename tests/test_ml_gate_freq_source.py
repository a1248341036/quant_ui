# -*- coding: utf-8 -*-
"""锁住「ML 门禁的频率来自哪里」（缺陷 DV，docs §70.25）。

`train_ml_composite.py` 的门禁口径取自
`default_research_spec(args.modes[0])["delivery_policy"]["production"]["engine_gate"]`，
而标准命令 `--modes technical fundamental` 取 modes[0]="technical" ⇒ **freq=daily**，
静默覆盖 `trading_config.GATE_FREQ="weekly"`。

这两个事实都不该靠人记：
- 若有人把 research spec 的 technical.freq 改成 weekly，本测试红 ⇒ 必须同步
  改写 docs §70.25 里的 DV 读数（那批 daily/weekly 分层数字的前提就变了）；
- 若有人把 `trading_config.GATE_FREQ` 改成 daily，本测试也红 ⇒ 提醒「那个默认值
  对 ML 链路无效，改它不会有任何效果」。

测试只读配置中心，不碰机器本地 research_specs 目录（见 `default_research_spec`
与 `effective_research_spec` 的区别）。
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.research_spec import default_research_spec
from core import trading_config


def _eg(mode: str) -> dict:
    return default_research_spec(mode)["delivery_policy"]["production"]["engine_gate"]


@pytest.mark.parametrize(
    ("mode", "freq"),
    [("technical", "daily"), ("technical_weekly", "weekly"), ("fundamental", "monthly")],
)
def test_engine_gate_freq_per_mode(mode: str, freq: str) -> None:
    """按模式钉住 freq —— 这就是 ML 门禁实际调仓的频率。"""
    assert _eg(mode).get("freq") == freq, (
        f"{mode} 的 engine_gate.freq 变了。docs §70.25 的 DV 读数"
        "（daily 52 run 超额 −17.4% vs weekly 32 run +12.3%）以 technical=daily 为前提，"
        "改口径必须同步文档与测试。"
    )


def test_global_gate_freq_is_weekly_but_dead_for_ml() -> None:
    """`GATE_FREQ` 仍是 weekly，但它对 ML 链路无效（被 research spec 覆盖）。

    这条断言的作用是**记录分叉**，并不主张 weekly 本身更好：只要
    `test_engine_gate_freq_per_mode[technical]` 仍然是 daily，把 GATE_FREQ 改成什么
    都不会影响 `train_ml_composite` 的门禁。要改 ML 门禁频率请用 `--gate-freq`
    （2026-12-05 新增）或改 research spec。
    """
    assert trading_config.GATE_FREQ == "weekly"
    assert _eg("technical").get("freq") != trading_config.GATE_FREQ


def test_gate_nav_thresholds_stay_degraded() -> None:
    """顺手锁 DQ 的处置：三个净值门在 research spec 里必须是 None（只记录不裁决）。"""
    eg = _eg("technical")
    for key in ("min_excess_annual", "min_excess_sharpe", "max_drawdown"):
        assert eg.get(key) is None, f"{key} 又被装回去了：先看 docs §70.21~§70.22"
