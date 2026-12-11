"""API 出口的 JSON 响应类（缺陷 NN / §70.253）。

`FastAPI(default_response_class=SafeJSONResponse)` ⇒ **全部路由**（本仓 138 条，
无一条自己指定 `response_class`）在渲染前过一遍 `json_safe`，于是「响应体里
出现 `NaN`/`inf`」这类问题在出口被统一转成 `null`，而不是 500。

**边界（必须写在代码里，否则下一个人会以为它是万能的）**：
`jsonable_encoder` 在**本类之前**就已经跑过了（FastAPI 的 `serialize_response`
先编码再构造 response），所以**它挡不住 `np.int64`/`np.float32`**
——那类必须在产生数据的地方挡住（走 `core.jsonutil.json_safe` 或
`backend.services.clean_records`）。本类只兜住「编码器放行、`json.dumps` 拒绝」
这一档，也就是实测里唯一会在真实数据上出现的 `NaN`/`inf`。
"""
from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse

from core.jsonutil import json_safe


class SafeJSONResponse(JSONResponse):
    """渲染前统一清洗响应体：非有限浮点 ⇒ `null`，其余走 `json_safe`。"""

    def render(self, content: Any) -> bytes:
        return super().render(json_safe(content))
