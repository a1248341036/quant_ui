"""序列化边界上的单元格解析与渲染：**唯一真源**。

为什么单独成模块（缺陷 MQ / §70.227，以及缺陷 MU / §70.231）：
读数从内存 → JSON / CSV → 汇总表这条路上，**同一个量会换三种壳**：
`0.9577`（float）、`"0.9577"`（CSV 字符串）、`None` / 缺失键 / 空串（真缺值）。
处处各写一遍守卫，就会出现两个方向的假读数：

* 只认 `isinstance(v, (int, float))` ⇒ 字符串一律判缺值，整列印 `—`（MQ）；
* `v or 0.0` / `.get(k, 0)` ⇒ 缺值一律印 0，`None * 100` 还会直接抛异常（MU）。

口径规则（纪律 243/263/265）：
1. **数值就是数值**：`0.0` 是读数，不是缺值；
2. `bool` 不算数（`float(True) == 1.0` 会把「有这个开关」印成「测到 1」）；
3. 空串 / 非数值串 / `None` / 缺失键 ⇒ `None`，由渲染层印 `—`；
4. 渲染层**只接收 `None` 表示缺值**，不许再自己写 `or 0`。
"""
from __future__ import annotations

from typing import Any

#: 缺值在报表里的统一字形（纪律 218：缺值要看得见，不许印成 0）。
MISSING_CELL = "—"


def cell_num(v: Any) -> float | None:
    """单元格 → 数值；缺值 / 非数值 / `bool` 一律 `None`。

    台账是 CSV，`csv.DictReader` 交回来的**每个值都是 `str`**（`"0.0"`、`"0.9577"`、
    空串代表缺值）。只认 `(int, float)` 的守卫会把**全部**行判成缺值——实测真实台账
    8/8 行两列都印 `—`（缺陷 MQ / §70.227，纪律 263），读起来像「一次都没测过」，
    而 CSV 里明明写着 `0.95`。
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def cell_text(v: Any, digits: int = 2, suffix: str = "", missing: str = MISSING_CELL) -> str:
    """单元格 → 定宽数字文本；缺值印 `missing`（默认 `—`），**绝不印成 0**。"""
    n = cell_num(v)
    if n is None:
        return missing
    return f"{n:.{digits}f}{suffix}"


def cell_pct(v: Any, digits: int = 1, missing: str = MISSING_CELL) -> str:
    """`0.5` 这种比例 → `50.0%`；缺值印 `missing`。"""
    n = cell_num(v)
    if n is None:
        return missing
    return f"{n * 100:.{digits}f}%"
