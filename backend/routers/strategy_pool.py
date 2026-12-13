"""策略池 API：全量池 / 配置池 / 回收站。"""
from __future__ import annotations

import math

import numpy as np
from fastapi import APIRouter
from backend.validation import StrictRequestModel

from core import strategy_pool as sp
from core.sqldb import configured


router = APIRouter(prefix="/api/strategy-pool", tags=["strategy-pool"])


class NameReq(StrictRequestModel):
    name: str


class ReorderReq(StrictRequestModel):
    names: list[str]


def _clean_value(v):
    """把一个单元格值洗成 JSON 安全的值（缺陷 JU）。

    三个必须显式处理的类型，缺一个就会以「静默错值」或「整条响应 500」收场：

    - **numpy 标量**：`np.int64` / `np.int32` / `np.bool_` **不是** Python
      `int` / `bool` 的子类 ⇒ 原样返回会让 `json.dumps` 直接 `TypeError`
      （`np.float64` 恰好是 `float` 子类才侥幸能过）。走 `iterrows` 的行在
      「全数值列」时值的类型就是 numpy 标量；本仓三张表的行都带字符串列、
      行 dtype 退化成 object 才一直没炸 ⇒ 是 latent，不是活的。
    - **`pd.NaT`**：它有 `isoformat` ⇒ 旧实现返回**字符串 `"NaT"`**，
      前端「最近回测时间」就会印出 `NaT` 三个字母，而不是空白。
    - **字符串形态的数字**：旧实现对任何 `float()` 能解析的值做有限性检查，
      于是 `"nan"` / `"inf"` / `"NaN"` 这些**文本字段**被洗成 `null`。
      数值清洗只该作用在真正的数值类型上（`"600000"` 这类本身就该原样留着）。
    """
    if v is None:
        return None
    if isinstance(v, dict):
        return {k: _clean_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_value(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if not (v == v):  # NaT / 其它 NaN 语义的标量：`NaT == NaT` 是 False
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def _clean_df(df) -> list[dict]:
    if df is None or df.empty:
        return []
    return [{k: _clean_value(v) for k, v in r.items()} for _, r in df.iterrows()]


def _clean_pool_row(r: dict) -> dict:
    return {k: _clean_value(v) for k, v in r.items()}


@router.get("/full")
def full():
    if not configured():
        return {"items": [], "ok": False, "error": "PG 未配置"}
    return {"items": _clean_df(sp.full_pool()), "ok": True}


@router.get("")
def pooled():
    if not configured():
        return {"items": [], "ok": False, "error": "PG 未配置"}
    return {"items": _clean_df(sp.pool_rows()), "names": sp.pool_names(), "ok": True}


@router.get("/trash")
def trash():
    if not configured():
        return {"items": [], "ok": False, "error": "PG 未配置"}
    return {"items": _clean_df(sp.trash_rows()), "ok": True}


@router.post("/add")
def add(req: NameReq):
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    try:
        ok = sp.add_from_full(req.name)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not ok:
        return {"ok": False, "error": f"策略不存在或已在配置池: {req.name}"}
    return {"ok": True}


@router.post("/restore")
def restore(req: NameReq):
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    ok = sp.restore_from_trash(req.name)
    if not ok:
        return {"ok": False, "error": f"回收站中不存在: {req.name}"}
    return {"ok": True}


@router.post("/remove")
def remove(req: NameReq):
    """从配置池移除（只影响页面策略下拉，全量池保留）。"""
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    ok = sp.remove_from_pool(req.name)
    if not ok:
        return {"ok": False, "error": f"不在配置池: {req.name}", "moved_to_trash": False}
    return {"ok": True, "moved_to_trash": False}


@router.post("/full-delete")
def full_delete(req: NameReq):
    """从全量池删除进回收站；若在配置池则同步移除。"""
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    try:
        ok = sp.delete_from_full(req.name)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not ok:
        return {"ok": False, "error": f"全量池中不存在: {req.name}"}
    return {"ok": True, "moved_to_trash": True}


@router.post("/trash/purge")
def purge(req: NameReq):
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    ok = sp.purge_from_trash(req.name)
    if not ok:
        return {"ok": False, "error": f"回收站中不存在: {req.name}"}
    return {"ok": True}


@router.post("/trash/empty")
def empty():
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    return {"ok": True, "deleted": sp.empty_trash()}


@router.post("/reorder")
def reorder(req: ReorderReq):
    if not configured():
        return {"ok": False, "error": "PG 未配置"}
    sp.reorder_pool(req.names)
    return {"ok": True}
