# -*- coding: utf-8 -*-
"""代码面板专属参数副本 —— 设置中心只影响代码 tab, 不动全局 trading_config。

优先级: 代码面板副本(data/code_tab_config.json) > core/trading_config.py 默认值。
全局回测/模拟盘/门禁页面的行为完全不受本文件影响。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from core.store import DATA_DIR

OVERRIDE_FILE = DATA_DIR / "code_tab_config.json"

EDITABLE_KEYS_NOTE = """白名单必须与「真能被消费的旋钮」一致（缺陷 FH，docs §70.86）。

聚宽（代码 tab）回测走 `core/event_engine`，它的执行层只有三个可调项：
`lot_size` / `max_participation` / `limit_flags`，加上成本三项与 `warmup_days`。
`amount_q`（am20 分位剔除）与 `min_am20_yuan`（日均成交额绝对下限）在事件引擎里
**根本没有实现**：分位过滤只在主引擎 `core/engine/simulate.py` 里做，绝对金额下限
全仓没有消费者（`trading_config.MIN_AM20_YUAN` 连一个引用都没有）。
它们此前挂在本白名单里 ⇒ 面板能存、能回读、能"恢复默认"，净值一位不变 = 假旋钮。
两条出路：实现（会改所有聚宽读数，且聚宽语义本无此概念）或显式删除（采纳）。
要恢复成真旋钮，先实现事件引擎里的逐日 `nanquantile(am20, amount_q)` 过滤，
再把它加回白名单并在 `backend/routers/code.py::_jq_config_kwargs` 里透传。
"""

# 代码面板可调参数白名单（每一项都必须有真实消费者，见 EDITABLE_KEYS_NOTE）
EDITABLE_KEYS = (
    "buy_cost", "sell_cost", "slippage_bps", "max_participation",
    "lot_size", "warmup_days", "limit_flags",
)

_NUM_KEYS = {"buy_cost", "sell_cost", "slippage_bps", "max_participation"}
_INT_KEYS = {"lot_size", "warmup_days"}
_BOOL_KEYS = {"limit_flags"}


def load_overrides() -> dict:
    if not OVERRIDE_FILE.exists():
        return {}
    try:
        data = json.loads(OVERRIDE_FILE.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if k in EDITABLE_KEYS}
    except (json.JSONDecodeError, OSError):
        return {}


def _cast(key: str, v):
    if key in _BOOL_KEYS:
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    if key in _INT_KEYS:
        return int(float(v))
    if key in _NUM_KEYS:
        return float(v)
    return v


def effective() -> dict:
    """代码面板当前生效参数 = trading_config 默认 + 面板副本覆盖。"""
    from core import trading_config as tc
    base = tc.defaults()
    out = {k: base[k] for k in EDITABLE_KEYS if k in base}
    for k, v in load_overrides().items():
        out[k] = v
    return out


def save_overrides(patch: dict) -> dict:
    """校验并写入面板副本, 返回合并后的生效值。

    白名单之外的键（典型：旧前端 bundle 还在提交 `amount_q` / `min_am20_yuan`）
    **不静默吞掉**——逐个打可见告警，并在返回值里留 `ignored` 痕迹（缺陷 FH）。
    """
    clean: dict = {}
    ignored: list[str] = []
    for k, v in (patch or {}).items():
        if k not in EDITABLE_KEYS:
            ignored.append(str(k))
            continue
        try:
            clean[k] = _cast(k, v)
        except (TypeError, ValueError):
            ignored.append(str(k))
    if ignored:
        print(f"[code_tab_config] 忽略不可编辑的键 {ignored}：这些参数在聚宽引擎里"
              f"没有消费者，存下来也不会改变任何读数（缺陷 FH，docs §70.86）",
              file=sys.stderr)
    merged = {**load_overrides(), **clean}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OVERRIDE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(OVERRIDE_FILE)
    return effective()


def reset_overrides() -> dict:
    """恢复全局默认(删除面板副本)。"""
    if OVERRIDE_FILE.exists():
        OVERRIDE_FILE.unlink()
    return effective()
