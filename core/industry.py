"""行业字典的统一解析（缺陷 FE，§70.82）。

## 为什么需要这个模块

`industry_cap` / `industry_neutral` / `risk_neutral` / Brinson 归因都吃一个
``{code: 行业}`` 字典，而**建这个字典的人和查它的人用的是两套代码空间**：

* 引擎面板里 ``code`` 是 ``000001.SZ``（alphaagent CNE 面板原样）；
* ``backend.services.get_industry_map()`` 的键是 6 位 ``000001``（来自
  ``data/stock/tech.csv``，且只覆盖科技 TMT 池 185 只）。

两套空间直接 ``dict.get`` 的命中率实测 **0.0%**（2024H2 全样本），于是每个票都
落到 ``"?"`` 这一个桶里：

* ``industry_cap=2`` 退化成「全组合最多 2 只」（探针实测名数 9.94 → **2.00**，
  年化 −56.08pp）；
* ``industry_neutral`` 退化成「对全市场去均值」（市场中性，不是行业中性）。

这与缺陷 ED（`is_st` 在源面板里 100% 覆盖、转换层丢掉、引擎去求一个取不到的
替代源）、EQ（列覆盖 ≠ 值覆盖）是同一族：**别让调用方去猜字典的键空间**。

## 解析顺序

1. 调用方显式传入的 ``industry_map``（优先，向后兼容：它是"覆盖"而不是"唯一真源"）；
2. 面板自带的行业列（``industry_sw_l1`` / ``industry_l1`` / ``industry``），
   覆盖率实测 100%（31 个申万一级行业）；
3. 都没有 ⇒ 打一行可见告警（纪律①：``return None`` 式降级必须在调用处留痕）。

查找一律走 :func:`lookup_industry`，它同时尝试全码、前 6 位与 6 位补零三种形态，
调用方不需要知道自己拿到的是哪一套键空间。
"""

from __future__ import annotations

from typing import Iterable, Mapping

import pandas as pd

# 面板里行业列的候选名，按优先级排列（CNE 面板用第一个，其它数据源可能用后两个）。
INDUSTRY_COLUMN_CANDIDATES: tuple[str, ...] = (
    "industry_sw_l1", "industry_l1", "industry",
)

# 覆盖率的可见告警线：显式请求了行业约束、而字典只覆盖不足这个比例的可选池时告警。
# 这不是判定门槛（不改任何选股行为），只是一个"参数可能没生效"的可见提示，
# 与缺陷 FD 的纪律63（参数有值 ≠ 生效）配套。
INDUSTRY_COVERAGE_WARN = 0.95

# 未命中行业时使用的哨兵。选股与中性化的**语义**由消费方决定（见各调用点），
# 本模块只负责"查不到"这件事本身。
UNKNOWN_INDUSTRY = "?"


# 6 位索引缓存：把「字典键带后缀、查询给 6 位」这一方向也做成 O(1)。
# 字典对象不可弱引用，所以缓存**持有**字典引用（最多 8 份，超了整体清空）——
# 目的是避免每次查询都对 5000+ 条做一次 O(N) 扫描，不是为了长期驻留。
_SIX_INDEX_CACHE: dict[int, tuple[Mapping[str, str], dict[str, str]]] = {}
_SIX_INDEX_CACHE_MAX = 8

_BAD_VALUES = ("", "nan", "none", "null", "-")


def _clean_industry(value: object) -> str | None:
    """把字典值清成行业名；脏值一律当"查不到"。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in _BAD_VALUES:
        return None
    return text


def _six_digit_index(industry_map: Mapping[str, str]) -> dict[str, str]:
    """``{全码: 行业}`` → ``{前 6 位: 行业}``（同 6 位取先出现的键）。"""
    cached = _SIX_INDEX_CACHE.get(id(industry_map))
    if cached is not None and cached[0] is industry_map:
        return cached[1]
    index: dict[str, str] = {}
    try:
        items = list(industry_map.items())
    except AttributeError:      # 不是 Mapping
        return index
    for key, value in items:
        head = str(key).strip()[:6]
        if head and head not in index:
            index[head] = value
    if len(_SIX_INDEX_CACHE) >= _SIX_INDEX_CACHE_MAX:
        _SIX_INDEX_CACHE.clear()
    _SIX_INDEX_CACHE[id(industry_map)] = (industry_map, index)
    return index


def lookup_industry(industry_map: Mapping[str, str] | None,
                    code: object) -> str | None:
    """在 ``{code: 行业}`` 里查一个代码，容忍全码/6 位**两种方向**的键空间。

    * 字典键是全码、查询给 6 位 ⇒ 命中（走 6 位索引）；
    * 字典键是 6 位、查询给全码 ⇒ 命中（先截前 6 位）。

    返回 ``None`` 表示"确实查不到"（区别于 ``""``/``"nan"`` 这类脏值）。
    """
    if not industry_map:
        return None
    raw = str(code).strip()
    if not raw:
        return None
    candidates = [raw]
    head = raw[:6]
    if head and head != raw:
        candidates.append(head)
    if head.isdigit():
        candidates.append(head.zfill(6))
    for key in candidates:
        value = _clean_industry(industry_map.get(key))
        if value is not None:
            return value
    if head.isdigit():
        value = _clean_industry(_six_digit_index(industry_map).get(head.zfill(6)))
        if value is not None:
            return value
    return None


def industry_map_from_panel(panel: pd.DataFrame | None,
                            codes: Iterable[str] | None = None,
                            column_candidates: tuple[str, ...] = INDUSTRY_COLUMN_CANDIDATES
                            ) -> dict[str, str]:
    """从长表面板（含 ``code`` 与行业列）建 ``{code: 行业}``。

    * 只保留 ``codes`` 里的代码（给定时）；
    * 同一代码多个值（行业调整/多来源）取**最后一条非空**，与 ``aggfunc="last"``
      的时间语义一致；
    * 面板没有行业列 ⇒ 返回空字典（调用方负责告警，本函数不打印）。
    """
    if panel is None or getattr(panel, "empty", True):
        return {}
    column = next((c for c in column_candidates if c in panel.columns), None)
    if column is None:
        return {}
    frame = panel
    if "code" not in frame.columns:
        if "code" in getattr(frame.index, "names", []):
            frame = frame.reset_index()
        else:
            return {}
    sub = frame[["code", column]].copy()
    sub["code"] = sub["code"].astype(str)
    sub[column] = sub[column].astype("object")
    sub = sub[sub[column].notna()]
    if codes is not None:
        wanted = {str(c) for c in codes}
        sub = sub[sub["code"].isin(wanted) | sub["code"].str[:6].isin(
            {c[:6] for c in wanted})]
    if sub.empty:
        return {}
    sub["_ind"] = sub[column].map(lambda v: str(v).strip())
    sub = sub[~sub["_ind"].str.lower().isin(["", "nan", "none", "null", "-"])]
    if sub.empty:
        return {}
    last = sub.groupby("code", sort=False)["_ind"].last()
    return {str(k): str(v) for k, v in last.items()}


def resolve_industry_map(provided: Mapping[str, str] | None,
                         panel: pd.DataFrame | None = None,
                         codes: Iterable[str] | None = None) -> dict[str, str]:
    """合并「调用方字典 + 面板行业列」，返回**以 ``codes`` 全码为键**的字典。

    面板优先用于补齐调用方字典没覆盖的代码；调用方显式给了同一个代码时以调用方
    为准（这是"覆盖"语义，保证既有 A/B 探针与单测能钉死字典）。
    """
    code_list = [str(c) for c in codes] if codes is not None else []
    merged: dict[str, str] = {}
    if provided:
        merged.update({str(k): str(v) for k, v in provided.items() if v is not None})
    panel_map = industry_map_from_panel(panel, code_list or None)
    if panel_map and code_list:
        for code in code_list:
            if lookup_industry(merged, code) is not None:
                continue
            value = panel_map.get(code)
            if value is None:
                value = panel_map.get(code[:6])
            if value is not None:
                merged[code] = value
    elif panel_map and not code_list:
        merged.update(panel_map)
    return merged


def coverage(industry_map: Mapping[str, str] | None,
             codes: Iterable[str]) -> float:
    """可选池里能查到行业的比例（0.0~1.0）。"""
    code_list = [str(c) for c in codes]
    if not code_list:
        return 0.0
    hit = sum(1 for c in code_list if lookup_industry(industry_map, c) is not None)
    return hit / len(code_list)
