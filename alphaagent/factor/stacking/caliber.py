# -*- coding: utf-8 -*-
"""引擎口径标签的**单一真源**（缺陷 LH，docs §70.204）。

## 为什么要有这个模块

「这条超额读数是什么口径下算出来的」在本仓库已经引发了一整族缺陷（GN → EC → EJ → ED →
KU → LA → LB → LC → LG），每一次的处置都是「在某处补一个标签 / 补一个判定」。但**判定
本身写了几份**：

| 消费方 | 定义位置 | 它认为「带标签」的判据 |
|---|---|---|
| `scripts/admit_ml_runs.py` | 本地 `CALIBER_KEYS` + `_caliber` | 复权键与基准键**同时**在 `gate.ruler` 里 |
| `scripts/recompute_resolution.py` | 本地 `CALIBER_KEYS` + `caliber_gate` | 同上两键**非 None** |
| `scripts/diff_run_caliber.py` | 本地 `CALIBER_SECTIONS` | 另按 `fee_caliber` 等 5 个「节」判 |

两个「带标签」的判据今天恰好一致（都是那两键），但它们是**两份手写清单**：一边多写进
`exclude_st` / `st_mask` / `amount_q` 三个仅供显示的键，另一边只写两键。这正是纪律 206 记
的形状（同一个量有两张以上登记表时，「只接了一张」= 没接）——任何一边新增一个真的改变读数
的口径键，另一边的「带标签」就会开始说谎，而说谎的方向是**把跨口径读数当成已知口径**。

## 本模块的契约

1. `ENGINE_CALIBER_KEYS` 是唯一的「能不能与另一条读数同表」判据（两键：复权 / 基准估值边界）。
   缺任一键 ⇒ `labeled=False`，**不按 run 日期推断、不按目录名推断**。
2. `POOL_CALIBER_KEYS` **只用于显示**（可买集合与流动性分位），不参与 `labeled`——它们改变
   读数水平（ED 6.0~14.5pp）但当前没有任何一条存量 run 落过，纳入硬门只会把门变成恒真拒绝。
3. 「键存在」= 键存在**且值非 None**。历史实现的 `k in ruler` 会把显式 None 读成「已标注」，
   这是 0/94 语料里唯一可能出现的假阳性形状。
4. 标签只做**压缩显示**（`CA/close/noST`），未知单独一档 `unknown`，不与任何口径混。

存量语料仍然不可回填（`gate.ruler` 非空的 8 个 run 都没有这两键，实测带标签 0/94）——
本模块只保证「以后每一处读到的都是同一个定义」。
"""
from __future__ import annotations

from typing import Any

#: 决定「两条超额读数能不能同表」的两键（写侧：`engine_gate` 的 `_ruler`，缺陷 GN/EJ/EC）。
#:   `adjust_corporate_actions` —— 是否把送转/分红注入股数（EC，§70.52）；
#:   `bench_basis_cash`         —— 基准的估值边界（EJ，§70.62，`close` = 收盘对收盘）。
ENGINE_CALIBER_KEYS: tuple[str, ...] = ("adjust_corporate_actions", "bench_basis_cash")

#: 只用于**显示**的口径标签（可买集合 / 流动性分位，缺陷 GG/HD/HS）。不参与 `labeled`。
POOL_CALIBER_KEYS: tuple[str, ...] = ("exclude_st", "st_mask", "amount_q")

#: 报表里逐条列出的口径键（先判定键、后显示键，顺序即输出顺序）。
DISPLAY_CALIBER_KEYS: tuple[str, ...] = ENGINE_CALIBER_KEYS + POOL_CALIBER_KEYS

#: §70.62 对账基线的口径（`docs/alphaagent_effect_diagnosis_20261203.md`）。
BASELINE_BENCH_BASIS = "close"
BASELINE_ADJUST_CA = True


def ruler_of(rep: dict[str, Any]) -> dict[str, Any]:
    """取 `report["gate"]["ruler"]`；缺失/非 dict 一律给空 dict（不抛、不猜）。"""
    gate = rep.get("gate") if isinstance(rep, dict) else None
    ruler = gate.get("ruler") if isinstance(gate, dict) else None
    return ruler if isinstance(ruler, dict) else {}


def engine_caliber(
    rep: dict[str, Any] | None, *, keys: tuple[str, ...] = DISPLAY_CALIBER_KEYS
) -> dict[str, Any]:
    """从 `gate.ruler` 取口径标签。

    返回 ``{<键>: 值, ..., "labeled": bool, "missing": [判定键...], "ruler_present": bool}``。
    缺键就留空——**不推断、不按 run 日期补、不按配置默认值补**（写侧默认值不等于这条 run 的
    实际值，纪律 212「换守卫输入口径 = 改判据」）。
    """
    ruler = ruler_of(rep or {})
    out: dict[str, Any] = {k: ruler[k] for k in keys if ruler.get(k) is not None}
    missing = [k for k in ENGINE_CALIBER_KEYS if ruler.get(k) is None]
    out["labeled"] = not missing
    out["missing"] = missing
    out["ruler_present"] = bool(ruler)
    return out


def caliber_label(cal: dict[str, Any] | None) -> str:
    """压成一行可比对的标签；口径未知单独一档，不与任何口径混。"""
    cal = cal or {}
    if not cal.get("labeled"):
        return "unknown"
    ca = "CA" if cal.get("adjust_corporate_actions") else "noCA"
    bb = str(cal.get("bench_basis_cash") or "-")
    ex = cal.get("exclude_st")
    st = "noST" if ex else ("ST" if ex is False else "ex?")
    return f"{ca}/{bb}/{st}"


def baseline_mismatch(cal: dict[str, Any] | None) -> list[str]:
    """与 §70.62 基线口径的差异项（空列表 = 可同表；含 `unknown` = 不可判）。

    只回答「能不能拿这张表比」，不改任何读数。判定只看 `ENGINE_CALIBER_KEYS`。
    """
    cal = cal or {}
    if not cal.get("labeled"):
        return ["unknown"]
    out: list[str] = []
    if cal.get("adjust_corporate_actions") != BASELINE_ADJUST_CA:
        out.append("adjust_corporate_actions")
    if cal.get("bench_basis_cash") != BASELINE_BENCH_BASIS:
        out.append("bench_basis_cash")
    return out
