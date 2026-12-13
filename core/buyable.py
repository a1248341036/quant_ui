"""「可买集合」掩码的单一实现（缺陷 KM / KO，docs §70.183 / §70.185）。

同一个问题在本仓库被写过三遍：生产推分（`predict_ml_composite._apply_st_mask`）剔 ST 后
取名次、回测引擎（`core/engine/factor_matrix.py` 的 `exclude_st`）装配后置 NaN、
实时信号页（`backend/routers/backtest.py::_signal_universe_mask`）先掩码再取前 N 名。
少写一遍就是一次「同一批分数、两个名单」（纪律 76 已命中三次：GG / KM / KO）。

本模块只做一件事：把某一交易日的因子截面收窄到「买得到」的名字，并把**改了什么**
（各开关取值、剔除个数、做不到的项）随读数一起返回（纪律 79）。

顺序不可交换（缺陷 KM / §70.183）：**先掩码、再取前 N 名**。反过来会让「剔掉的名字」
永久吃掉名次，产出 7 只算 10 只的仓位。

不改动任何全局状态，不需要面板以外的输入；调用方负责把 `snap_panel` 的 index 对齐到
`snap.index`（不同来源的代码格式不同：`000001.SZ` / `000001` / `1`）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 披露体里 `dropped` 的键集合（顺序固定，便于前端渲染与快照对比）
SIGNAL_DROP_KEYS: tuple[str, ...] = ("st", "board", "halted", "price")


def _panel_col(snap_panel: pd.DataFrame | None, name: str, idx: pd.Index) -> pd.Series | None:
    """按 `snap.index` 取齐一列面板值；缺列返回 None（= 做不到，由调用方披露）。"""
    if snap_panel is None or name not in getattr(snap_panel, "columns", ()):
        return None
    col = pd.to_numeric(snap_panel[name], errors="coerce")
    return col.reindex(idx)


def signal_universe_mask(
    snap: pd.Series,
    snap_panel: pd.DataFrame,
    *,
    exclude_st: bool = True,
    boards: str = "main",
    price_ceiling: float = 0.0,
) -> tuple[pd.Series, dict]:
    """把某一交易日的因子截面收窄到「生产口径买得到」的名字。

    Parameters
    ----------
    snap
        `index` 是代码（`000001.SZ` / `600519.SH` 均可）、值是因子分的当日截面。
    snap_panel
        同一交易日的面板截面（`index` 与 `snap` 同一套代码），只用三列：
        `is_st` / `is_trade` / `close`；缺列即视为「做不到」，写进 `not_delivered`。
    exclude_st
        剔除 ST（与 `predict_ml_composite._apply_st_mask` 同语义：**移除**而非打标）。
    boards
        板块口径，交 `core.boards.resolve_boards` 解析（`main` / `main_chinext` / `all`）。
        非法值直接抛 `ValueError`——静默退回全板池就是这个缺陷的成因（纪律 78）。
    price_ceiling
        价格上界（元），`0` = 不启用。**只有低价池产品该传**（`GATE_PRICE_CEILING=10`
        是「低价池」的口径，不是「可买性」的口径），默认关闭避免把产品口径混进信号页。

    Returns
    -------
    (masked_snap, caliber)
        `masked_snap` 保持原排序；`caliber` 是「这次读数被改了什么」的披露体
        （纪律 79）：每个开关的取值、剔除个数、以及做不到的项。

        **两张剔除表，口径不同，都不可省**（缺陷 NX，§70.300）：

        · `dropped`：每个理由**各命中多少个名字**。四个理由**可重叠**——同一只票既可能是
          ST、又在双创、又超价格上限，于是在这里被数三次。真实面板单日实测：低价池口径
          （`boards=main` + `price_ceiling=10`）`n_raw=5108`、`sum(dropped)=5124`（**大于
          总名数**）而真被剔掉的是 **3530**（`price` 与 `board` 重叠 1560、`st` 与 `board`
          重叠 30）⇒ **把它加起来读「剔了多少只」会多算 45%**。
        · `dropped_exclusive`：按 `SIGNAL_DROP_KEYS` 的**固定顺序**首次归属，四者之和恒等于
          `n_dropped = n_raw − n_kept`；`drop_overlap = sum(dropped) − n_dropped` 就是重叠量。

        要「各类占比」读 `dropped`，要「一共少了多少 / 净影响」读 `dropped_exclusive`
        与 `n_dropped`（纪律 417：同名量的两套口径必须同时下发，且各自带分母）。
    """
    from core import boards as boards_mod

    idx = snap.index
    keep = np.ones(len(idx), dtype=bool)
    dropped = {k: 0 for k in SIGNAL_DROP_KEYS}
    dropped_exclusive = {k: 0 for k in SIGNAL_DROP_KEYS}
    not_delivered: list[str] = []

    def _drop(reason: str, hit) -> None:
        """记一次剔除：`dropped` 收命中数（可重叠），`dropped_exclusive` 收首次归属数。"""
        nonlocal keep
        hit = np.asarray(hit, dtype=bool)
        dropped[reason] = int(hit.sum())
        dropped_exclusive[reason] = int((hit & keep).sum())
        keep &= ~hit

    if exclude_st:
        st = _panel_col(snap_panel, "is_st", idx)
        if st is None:
            not_delivered.append("exclude_st（面板无 is_st 列）")
        else:
            # 缺格按非 ST 处理并计数披露：NaN 不等于 ST，静默当真会把名字全删掉
            _drop("st", (st.fillna(0.0) > 0.5).to_numpy())
        st_nan = None if st is None else int(st.isna().sum())
        if st_nan:
            not_delivered.append(f"exclude_st（is_st 缺格 {st_nan} 行按非 ST 处理）")

    trade = _panel_col(snap_panel, "is_trade", idx)
    if trade is None:
        not_delivered.append("halted（面板无 is_trade 列）")
    else:
        _drop("halted", (trade.fillna(1.0) < 0.5).to_numpy())

    allowed = boards_mod.resolve_boards(boards)
    off_board = np.array([not boards_mod.in_boards(c, allowed) for c in idx], dtype=bool)
    _drop("board", off_board)

    ceiling = float(price_ceiling or 0.0)
    if ceiling > 0.0:
        px = _panel_col(snap_panel, "close", idx)
        if px is None:
            not_delivered.append("price_ceiling（面板无 close 列）")
        else:
            _drop("price", (px > ceiling).to_numpy())
            px_nan = int(px.isna().sum())
            if px_nan:      # 缺价按「不超上限」放行：不静默，报出来（纪律 53/54）
                not_delivered.append(
                    f"price_ceiling（close 缺格 {px_nan} 行按不超上限处理）")

    n_raw = int(len(idx))
    n_kept = int(keep.sum())
    n_dropped = n_raw - n_kept
    caliber = {
        "universe": "signal",
        "exclude_st": bool(exclude_st),
        "boards": list(allowed),
        "board": str(boards),
        "price_ceiling": ceiling,
        "n_raw": n_raw,
        "n_kept": n_kept,
        "n_dropped": n_dropped,
        "dropped": {k: int(v) for k, v in dropped.items()},
        "dropped_exclusive": {k: int(v) for k, v in dropped_exclusive.items()},
        "drop_overlap": int(sum(dropped.values()) - n_dropped),
        "not_delivered": not_delivered,
    }
    return snap[keep], caliber
