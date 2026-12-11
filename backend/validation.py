"""请求体数值形参的入口守卫（缺陷 NO，§70.254）。

pydantic v2 对 `float` 的默认口径是 **放行 `NaN` / `inf`**（`allow_inf_nan=True`）。
实测（`testtmp/probe_no_inbound_nan.py`）`BacktestRequest` 的 20 个裸 `float` 形参
`capital=nan` / `capital=inf` 一路通过校验，全仓 14 个请求模型共 **83 个** 裸 `float`
形参都是这样（`testtmp/probe_no_field_inventory.py`：63 个字段组合实跑被接受）。

放进引擎之后有两条后果，都不好读：

1. **崩**：`capital=nan` → `ValueError: cannot convert float NaN to integer`（整手取整），
   `amount_q=nan` → `ValueError: Quantiles must be in the range [0, 1]` ⇒ 整条请求 500，
   而报错信息指不回是哪个字段传了 NaN。
2. **静默失效**（更危险）：`price_ceiling` / `max_participation` / `position_scale` /
   `no_trade_band` / `selection_pct` 传 `nan` 时**跑通，且净值与不设约束时逐位相同**——
   `x > nan` 恒 `False` ⇒ 阈值判断失效，风险旋钮空转，读数上看不出异常
   （同族：缺陷 NM 的下单表 NaN 价格、纪律 305）。

收口方式：**一个基类 + 每个模型继承**（`model_config = ConfigDict(allow_inf_nan=False)`）。
不逐个字段加 `Field(allow_inf_nan=False)`——那要改 83 处，漏一处就等于没修（纪律 309）；
继承基类还留下一条结构锁：`tests/test_request_finite_guard.py` 断言 backend 里所有请求模型
都必须继承本基类，新增模型漏继承会立刻红。

边界（写清楚，别指望它挡住全部）：本守卫只管**请求体**。查询串/表单里的 `?capital=nan`
由 FastAPI 自己按 `float(str)` 解析，同样会得到 `nan`——那条路目前没有被这里覆盖，
需要的话在每个路由的 `Query(...)` 上加同样的约束；引擎侧另有 `core.engine.config.
require_finite_params`（`run_backtest_config` 入口）兜住所有调用方，包括 CLI 脚本。
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictRequestModel(BaseModel):
    """请求体基类：任何数值字段都不接受 `NaN` / `inf`。

    `allow_inf_nan=False` 在模型级生效，覆盖 `float`、`float | None`、`list[float]`、
    嵌套模型里的 `float`，无需逐字段声明。
    """

    model_config = ConfigDict(allow_inf_nan=False)
