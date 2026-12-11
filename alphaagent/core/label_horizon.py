"""持有周期（`label_days`）的唯一读数实现。

**为什么单开一个模块**：同一个数今天有四处消费点——组合因子库的入库判定与指纹
（`backend/composite_factor_service.py`）、训练列表的展示（`backend/stacking_service.py`）、
前端两张表（`format.js::compositeIcText` / `trainHorizonText`）。它决定「这个 IC 是按几日
标签算的」，也就是**两个数能不能同表比**。以前每个消费点各写一遍
`float(...)` 或 `raw or 5`，同一份残缺值在不同页面上被判成不同东西
（缺陷 OH §70.273 / OI §70.274）。判据只能有一份。

**三态语义**（纪律 301/307 家族）：

- `int`：读得出且是正交易日数 ⇒ 这个 IC 的口径已知；
- `None`：**没测到 / 读不出**（缺键、`None`、布尔、非数值字符串、`NaN`、`inf`、
  `0`、负数）⇒ 口径未知，**不是** 0 日、**更不是** 默认 5 日；
- 真 `0` 不保留：`label_days=0` 没有含义（前向收益至少要 1 日），归 `None`。

模块刻意保持零依赖（不 import numpy/pandas）并放在 `alphaagent/core/`：`alphaagent.core`
包的 `__init__` 只拉 `paths`/`types`，所以它能被 FastAPI 服务热路径顶层引用；放进
`alphaagent.factor.stacking/` 会连带把该包的 `__init__`（dataset → numba/pandas）拖进来，
而服务层对 stacking 的东西一律是函数内懒导入。
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["HORIZON_KEY", "horizon_of", "horizon_token"]


HORIZON_KEY = "label_days"


def _to_days(value: Any) -> int | None:
    """``label_days`` 原值 → 正交易日数；读不出/非有限/非正整数 ⇒ ``None``。

    只在这里判一次（`horizon_of` 与 `horizon_token` 都是薄包装），否则两份判据迟早漂开。
    布尔先挡（`int(True) == 1` 会变成「1 日」）；非整数不截断（`1.5` 日不是 2 日也不是 1 日）。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    days = int(val)
    if days < 1 or days != val:
        return None
    return days


def horizon_token(value: Any) -> str:
    """指纹/缓存键用：``label_days`` → 稳定短串。读不出 ⇒ ``""``（不猜、不回落默认）。"""
    days = _to_days(value)
    return "" if days is None else str(days)


def horizon_of(caliber: Any) -> int | None:
    """从口径块（或裸值）里取持有周期：读不出/非有限/非正 ⇒ ``None``（第三态，不是 0）。"""
    if isinstance(caliber, dict):
        return _to_days(caliber.get(HORIZON_KEY))
    return _to_days(caliber)
