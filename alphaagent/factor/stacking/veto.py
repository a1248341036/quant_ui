# -*- coding: utf-8 -*-
"""按 val 侧分位数剔除「底部」因子（缺陷 DT 的落地件，docs §70.24）。

为什么是「剔底部」而不是「挑顶部」（§70.24 一/二/三）：

- 151 条实测，**择优方向没有样本外依据**——按 val 超额年化/夏普/胜率排 top20，
  OOS 均值 10.7%~18.7%、置换 p=0.009~0.19，且 top10 反而低于 top20；
- **否决方向有**——同一排序的底 20%，OOS 均值 −6.80% 对全池 +7.30%（p=0.0005）；
  剔底后全池均值 +7.30% → +10.79%、正比例 62.9% → 69.4%；
- 否决力**只属 weekly**（底 20% −13.91%、p=0.026；weekly 均值 −0.47% → +2.61%），
  monthly 无效（+13.06% → +13.79%、被剔那批仍是 +9.98%）⇒ 默认只作用 weekly。
- 与缺陷 DS（跨窗同号为正）**交集 0**（DS 56 条 ∩ DT 11 条 = ∅），可叠加使用。

**必须用分位数，不用绝对阈值**：0.30 / 3% / 0.5 这类数字在 val 与 OOS 是不同的分位
（§70.14：同一个 0.30 在 val 是前 4%、在 OOS 是前 25%），跨窗没有稳定含义。

**输入池的口径必须与训练口径一致**（`amount_q` / `st_mask` / `materialize`）。
池子由 `scripts/engine_gate_full_pool.py` 产出，脚本里的 `caliber_diff` 会拒绝跨口径比对。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

#: 默认只剔底部 20%。改这个数 = 改口径，必须同步 docs 与测试。
VETO_KEEP_QUANTILE = 0.20

#: 默认只作用在周频因子（月频底部不坏，剔了是白丢，§70.24 七）。
VETO_FREQ = "weekly"

#: 排序用的 val 侧字段。用超额年化（而非夏普）是因为它的否决 p 最小（0.0005）。
VETO_FIELD = "excess_annual"


def load_pool(pool_path: str | Path) -> dict:
    """读 `engine_gate_full_pool.py` 产出的池子 JSON。"""
    path = Path(pool_path)
    if not path.is_file():
        raise FileNotFoundError(f"val 池不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_veto_set(
    pool: dict | Sequence[dict],
    *,
    keep_quantile: float = VETO_KEEP_QUANTILE,
    freq: str | None = VETO_FREQ,
    field: str = VETO_FIELD,
) -> set[str]:
    """返回「该剔掉的因子名」集合（按 ``field`` 升序取底部 ``keep_quantile``）。

    参数
    ----
    pool : 池子 dict（含 ``rows``）或 rows 列表。
    keep_quantile : 剔除比例，``0.20`` = 剔底 20%。``0`` / ``None`` ⇒ 空集合。
    freq : ``"weekly"`` 只剔周频；``None`` 不限频率（不建议，monthly 无依据）。
    field : 排序字段，缺该字段的行直接跳过（缺失 ≠ 差）。

    细节
    ----
    - 切点用 ``int(n * keep_quantile)``，**向下取整**：宁可少剔一个，也不因为四舍五入
      多剔一个；``n * q < 1`` 时至少剔 1 个（否则规则在小池上静默失效）。
    - 排序稳定（`sorted` 保序），并列值不会因输入顺序改动而换人，便于复现。
    """
    rows = pool.get("rows") if isinstance(pool, dict) else pool
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    if freq is not None:
        rows = [r for r in rows if str(r.get("freq") or "") == freq]
    rows = [r for r in rows if isinstance(r.get(field), (int, float)) and r.get("factor")]
    if keep_quantile is None or keep_quantile <= 0 or not rows:
        return set()
    if keep_quantile >= 1:
        return {str(r["factor"]) for r in rows}
    n_cut = max(1, int(len(rows) * float(keep_quantile)))
    ordered = sorted(rows, key=lambda r: float(r[field]))  # 稳定排序
    return {str(r["factor"]) for r in ordered[:n_cut]}


def apply_veto(
    entries: Iterable,
    veto: set[str],
    *,
    name_of=lambda e: getattr(e, "name", None),
):
    """按名字过滤条目，返回 ``(kept, dropped_names)``。

    名字对不上的一律保留——**宁可漏剔，不可错剔**：池子与因子库可能增量不同步，
    把「池子里没有」当「差」会静默砍掉新因子。
    """
    kept, dropped = [], []
    for entry in entries:
        name = name_of(entry)
        if name is not None and str(name) in veto:
            dropped.append(str(name))
        else:
            kept.append(entry)
    return kept, dropped
