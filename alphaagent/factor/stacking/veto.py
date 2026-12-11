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

## 缺陷 OB（§70.267）：切点是点估计排出来的，而「有没有读数」和「并列归谁」都没定义

修前三处病，全部落在同一条 `sorted(rows, key=lambda r: float(r[field]))[:n_cut]` 上：

1. **非有限值通过门槛**：门是 `isinstance(r.get(field), (int, float))`，而 `nan` / `inf`
   / `True` 都是 `float` / `int` 的实例 ⇒ 「缺失 ≠ 差」这条契约（本模块 docstring 原文）
   只在 `None` 上成立。上游真会给 `nan`：`core/metrics.py::compute_excess_metrics` 在
   净值与基准对齐点 < 2 时返回 **`np.nan`（不是 `None`）**，`engine_gate_full_pool.py:290`
   原样透传，`json.dump` 默认允许 `NaN` ⇒ 池子 JSON 里可以真的躺着 `NaN`。
2. **`nan` 进了 `sorted` 就等于把切点交给输入顺序**：`nan` 与任何值的比较恒 `False`
   ⇒ 排序结果不再由数值决定。构造取证（12 行、2 个 `nan`、`q=0.20`、`n_cut=2`）：
   同一个池子**只打乱输入顺序，20 次得到 10 个不同的剔除集合**，其中包含
   「剔掉最好的 0.25」+「放过最差的 −0.20」——正好是 docstring 里那句
   「宁可漏剔，不可错剔」的反面。同一批行、同一批数字，剔除名单不可复现。
3. **并列没有 tie-break**：`sorted` 是稳定排序，所以 `n_cut` 切开处的并列值由
   **输入顺序**决定（池子是并发跑出来的，行序不稳定）——docstring 把「稳定」
   写成了「可复现」，那是两件事。

处置：`_sortable_value` 做三态读值（有限数 → `float`；`nan`/`inf`/`bool`/`None`/
非数值 → `None` 并**留在 `missing` 里**），排序键改成 `(值, 因子名)` 让并列有名次，
新增 `veto_diagnostics` 让「池里有几行、几个没读数、切点值多少、切点并列几个」
随判定一起出去（`train_ml_composite` 打印并落 `report["veto"]`）。
`keep_quantile` / `freq` / `field` 三个默认值与剔除口径**一个都没动**。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

#: 默认只剔底部 20%。改这个数 = 改口径，必须同步 docs 与测试。
VETO_KEEP_QUANTILE = 0.20

#: 默认只作用在周频因子（月频底部不坏，剔了是白丢，§70.24 七）。
VETO_FREQ = "weekly"

#: 排序用的 val 侧字段。用超额年化（而非夏普）是因为它的否决 p 最小（0.0005）。
VETO_FIELD = "excess_annual"

#: 判定依据的名字（落 report 用，回答「这条被剔是按什么排出来的」）。
VETO_RULE = "val_excess_annual_bottom_quantile"


def _sortable_value(value) -> float | None:
    """三态读值：可比较的有限数 → `float`；其余一律 `None`（缺失 ≠ 差）。

    `bool` 是 `int` 的实例，`nan`/`inf` 是 `float` 的实例——这两种「形状像数」
    的值都不能参与排序：前者不是读数（`True` 会被当成 +100% 排到最好），
    后者让 `sorted` 的比较失去传递性。真 `0.0` 是**读数**，原样返回。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def load_pool(pool_path: str | Path) -> dict:
    """读 `engine_gate_full_pool.py` 产出的池子 JSON。"""
    path = Path(pool_path)
    if not path.is_file():
        raise FileNotFoundError(f"val 池不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def veto_diagnostics(
    pool: dict | Sequence[dict],
    *,
    keep_quantile: float = VETO_KEEP_QUANTILE,
    freq: str | None = VETO_FREQ,
    field: str = VETO_FIELD,
) -> dict:
    """算「该剔谁」并**同时**给出判定依据（唯一实现，`build_veto_set` 走它）。

    返回键：

    - `n_rows` / `n_freq`：池里 dict 行数 / 频率过滤后行数；
    - `n_usable` / `n_missing`：有有限读数的行 / 因为没读数被跳过的行
      （`missing_factors` 点名，满足纪律 317「统计量必须能回答母体」）；
    - `keep_quantile` / `n_cut`：实际生效的剔除比例 / 切出的名数；
    - `cut_value`：被剔那一侧**最后一个**的实际读数（没有可剔行时为 `None`），
      `tie_at_cut`：切点处与它并列的行数（>1 说明名次含并列，靠因子名 tie-break 定）；
    - `vetoed`：[{factor, value}]，按 (值, 因子名) 升序，**可复现**；
    - `rule`：判据名。
    """
    rows = pool.get("rows") if isinstance(pool, dict) else pool
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    n_rows = len(rows)
    if freq is not None:
        rows = [r for r in rows if str(r.get("freq") or "") == freq]
    n_freq = len(rows)

    usable: list[tuple[float, str]] = []
    missing: list[str] = []
    for r in rows:
        name = r.get("factor")
        value = _sortable_value(r.get(field))
        if value is None or not name:
            if name:
                missing.append(str(name))
            continue
        usable.append((value, str(name)))

    diag: dict = {
        "rule": VETO_RULE,
        "field": field,
        "freq": freq,
        "keep_quantile": None if keep_quantile is None else float(keep_quantile),
        "n_rows": n_rows,
        "n_freq": n_freq,
        "n_usable": len(usable),
        "n_missing": len(missing),
        "n_cut": 0,
        "cut_value": None,
        "tie_at_cut": 0,
        "missing_factors": missing,
        "vetoed": [],
    }
    if keep_quantile is None or keep_quantile <= 0 or not usable:
        return diag
    # 并列用因子名做 tie-break：名次不再由池子的行序决定（缺陷 OB）
    usable.sort(key=lambda t: (t[0], t[1]))
    if keep_quantile >= 1:
        n_cut = len(usable)
    else:
        n_cut = max(1, int(len(usable) * float(keep_quantile)))
    cut = usable[:n_cut]
    cut_value = cut[-1][0]
    diag.update({
        "n_cut": n_cut,
        "cut_value": cut_value,
        "tie_at_cut": sum(1 for v, _ in usable if v == cut_value),
        "vetoed": [{"factor": n, "value": v} for v, n in cut],
    })
    return diag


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
    field : 排序字段，**缺该字段或该字段不是有限数**的行直接跳过（缺失 ≠ 差）。

    细节
    ----
    - 切点用 ``int(n * keep_quantile)``，**向下取整**：宁可少剔一个，也不因为四舍五入
      多剔一个；``n * q < 1`` 时至少剔 1 个（否则规则在小池上静默失效）。
    - ``n`` 是**有读数**的行数（`nan`/`inf`/`bool`/`None` 都进 `missing`，不占名次）。
    - 名次用 ``(读数, 因子名)`` 定，同值不再看输入顺序 ⇒ 同一批数字给出同一个剔除集合。
    - 判定依据（母体、切点值、并列数、被剔名单）见 :func:`veto_diagnostics`。
    """
    diag = veto_diagnostics(pool, keep_quantile=keep_quantile, freq=freq, field=field)
    return {str(r["factor"]) for r in diag["vetoed"]}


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
