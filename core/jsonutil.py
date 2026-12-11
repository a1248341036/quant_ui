"""响应体/JSON 出界的唯一清洗实现（缺陷 NN / §70.253）。

**为什么要有这个模块**：Starlette 的 `JSONResponse.render` 走
`json.dumps(..., allow_nan=False)`，**响应体里只要有一个 `NaN`/`inf` 就抛
`ValueError` ⇒ 整条请求 500**；而 `numpy` 标量（`np.int64` / `np.float32`）更早
就在 `jsonable_encoder` 里抛。这两件事在展示层都是**应该显示「没有读数」**，
不是「服务端崩了」。

修前仓里对同一件事有 **4 份实现**（`backend/services/common.py::clean_records`、
`core/paper/storage.py::_jsonable`、`core/strategy_types.py::_jsonable`、
`backend/alphaagent_service.py::_safe_float`），且两份残缺：
`clean_records` 只看**顶层 `float`**（嵌套 `dict`/`list` 里的 `NaN`、`np.float32`
一律漏过），`_jsonable` 则会漏 `pd.NA`。这里收口成一份，其余三处只保留名字。

**语义（三态）**：看得懂的数值原样返回（真 `0` 就是 `0`），**缺值一律 `None`**
——`None` 在 JSON 里是 `null`，前端 `fmt` 显示 `-`，与 Part 243「没测过 ≠ 零」
同一条纪律。**本模块不判断「这个数该不该存在」**，只保证「它进得了 JSON」。
"""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any


def _numpy():
    try:  # pragma: no cover - 依赖存在性是环境事实，不是逻辑分支
        import numpy as np
        return np
    except Exception:  # pragma: no cover
        return None


def _pandas():
    try:  # pragma: no cover
        import pandas as pd
        return pd
    except Exception:  # pragma: no cover
        return None


def json_safe(obj: Any) -> Any:
    """把任意对象转成「一定能被 `json.dumps(allow_nan=False)` 接受」的原生类型。

    覆盖：`dict`/`list`/`tuple`/`set`（递归）、`float`（非有限 ⇒ `None`）、
    `np.bool_`/`np.integer`/`np.floating`/`np.ndarray`、`pd.Timestamp`/`NaT`/`NA`、
    `datetime`/`date`（⇒ isoformat）。其余对象原样返回——**不吞异常、不改语义**，
    认不出来的类型仍旧会按原来的方式报错（那说明是另一类缺陷，不该在这里被静默）。
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in obj]
    # `pd.NaT` 是 `datetime` 的子类 ⇒ 必须在 datetime 分支之前判，否则会印成
    # 字符串 "NaT"（看起来像真读数）。`pd.NA` 同理先于「有 isoformat 就转」那条。
    pd = _pandas()
    if pd is not None and (obj is pd.NaT or obj is pd.NA):
        return None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()

    np = _numpy()
    if np is not None:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, np.ndarray):
            return [json_safe(v) for v in obj.tolist()]
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        return obj.isoformat()
    return obj
