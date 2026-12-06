"""A 股板块前缀的**唯一真源**（缺陷 HC，docs §70.130）。

为什么要有这个模块：同一条「沪深主板」判据在仓库里曾经有 **四份手写副本**，
每份的前缀集合都略有出入，其中两份已经漏了名字：

  · `backend/stacking_ops_service.py`  `MAINBOARD_PREFIXES`（8 个前缀，正确）
  · `scripts/push_pred_scores.py`      `MB_PREFIX`（同上，注释里写了 302 却没进集合）
  · `backend/services/common.py`       `startswith(("300", "301", "688", "689"))`
                                        ⇒ **漏 302**（面板里真实存在 864 行）
  · `alphaagent/factor/mining/delivery/engine_gate.py`  —— **一个都没有**
                                        （`codes = [str(c) for c in wide.columns]`，
                                        门禁把全板池喂给引擎）

判定「哪些票能买」的口径分散在多处手写前缀上，必然出现「某处多了 302、某处少了
科创板」这种不同步。本模块只做一件事：把板块划分写成表，所有判据从这里派生。

板块枚举刻意只保留 A 股实际会遇到的四档：
`main` 沪深主板 / `chinext` 创业板 / `star` 科创板 / `bse` 北交所。

**改这里 = 改口径**：必须同步 `tests/test_boards.py` 与 docs。
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

# 沪深主板：沪 600/601/603/605 + 深 000/001/002/003。
# 排除 688/689（科创）、300/301/302（创业）、8x/4x/92（北交所）。
MAINBOARD_PREFIXES: tuple[str, ...] = (
    "600", "601", "603", "605", "000", "001", "002", "003",
)
# 创业板：300/301 是主流，302 是 2023 年启用的新段（面板里已有）。
CHINEXT_PREFIXES: tuple[str, ...] = ("300", "301", "302")
# 科创板：688 主板段 + 689 CDR。
STAR_PREFIXES: tuple[str, ...] = ("688", "689")
# 北交所（含原新三板精选层迁移段）。
BSE_PREFIXES: tuple[str, ...] = ("43", "83", "87", "92")

BOARD_PREFIXES: dict[str, tuple[str, ...]] = {
    "main": MAINBOARD_PREFIXES,
    "chinext": CHINEXT_PREFIXES,
    "star": STAR_PREFIXES,
    "bse": BSE_PREFIXES,
}
#: 前缀长度不统一的板块必须单独按 2 位前缀判（北交所）。
_TWO_CHAR_BOARDS: tuple[str, ...] = ("bse",)

ALL_BOARDS: tuple[str, ...] = ("main", "chinext", "star", "bse")

#: 常用组合。**名字即口径**，配置里只允许出现这几个键（见 `resolve_boards`）。
BOARD_SETS: dict[str, tuple[str, ...]] = {
    "main": ("main",),                      # 沪深主板（实盘名单口径）
    "main_chinext": ("main", "chinext"),    # 有创业板权限、无科创板权限
    "all": ALL_BOARDS,                      # 全板池（2026-12-09 之前的门禁口径）
}


def norm6(code: Any) -> str:
    """任意写法（`600519` / `600519.SH` / `600519.SH.1` / int）→ 6 位数字串。"""
    m = re.search(r"(\d{6})", str(code))
    return (m.group(1) if m else str(code)).zfill(6)


def board_of(code: Any) -> str | None:
    """单只股票的板块；无法判定返回 None（不猜）。"""
    c = norm6(code)
    for board, prefixes in BOARD_PREFIXES.items():
        width = 2 if board in _TWO_CHAR_BOARDS else 3
        if c[:width] in prefixes:
            return board
    return None


def is_mainboard(code: Any) -> bool:
    """沪深主板（实盘名单 / 交付口径）。"""
    return board_of(code) == "main"


def resolve_boards(boards: str | Sequence[str] | None) -> tuple[str, ...]:
    """把配置值解析成板块元组。

    接受 `BOARD_SETS` 里的组合名（`"main"` / `"main_chinext"` / `"all"`）或板块
    元组本身（如 `("main", "star")`）。`None` 视为 `"main"`——调用方要「不筛」
    必须显式写 `"all"`，这样缺键不会静默退回全板池（缺陷 HC/HD 的成因）。
    """
    if boards is None:
        return BOARD_SETS["main"]
    if isinstance(boards, str):
        key = boards.strip().lower()
        if key not in BOARD_SETS:
            raise ValueError(
                f"未知 board={boards!r}，只能是 {sorted(BOARD_SETS)} 之一"
            )
        return BOARD_SETS[key]
    out: list[str] = []
    for b in boards:
        key = str(b).strip().lower()
        if key not in BOARD_PREFIXES:
            raise ValueError(f"未知板块 {b!r}，只能是 {sorted(BOARD_PREFIXES)} 之一")
        out.append(key)
    if not out:
        raise ValueError("board 集合为空——要全板池请显式传 'all'")
    return tuple(out)


def allow(boards: str | Sequence[str] | None) -> tuple[str, ...]:
    """`resolve_boards` 的别名，读起来更顺（`allow("main")`）。"""
    return resolve_boards(boards)


def in_boards(code: Any, boards: str | Sequence[str] | None) -> bool:
    allowed = resolve_boards(boards)
    b = board_of(code)
    return b is not None and b in allowed


def filter_codes(codes: Iterable[Any], boards: str | Sequence[str] | None) -> list[str]:
    """保留指定板块的代码（保持入参顺序，不去重）。"""
    allowed = resolve_boards(boards)
    return [str(c) for c in codes if in_boards(c, allowed)]


def mainboard_mask(codes: Any) -> Any:
    """pandas Series/Index → 主板布尔掩码（`scripts/push_pred_scores` 的入口）。"""
    return codes.astype(str).str[:3].isin(MAINBOARD_PREFIXES)
