"""`oos_ic_blended` 块的**读侧唯一实现**：把落盘的 IC 读数变成可展示的显著性读数。

缺陷 ON（§70.278）。`dataset.ic_significance()`（§70.244 / 缺陷 NH）早已算出重叠感知的
HAC `z`，`scripts/train_ml_composite.py::_blended_oos_ic` 也早已把它连同 `z_iid` /
`variance_inflation` 一起写进 `report["oos_ic_blended"]`——**但两条展示链一个键都没搬**：

* `stacking_service.list_trainings` 只取 `ic_mean` / `ic_ir`；
* `composite_factor_service.list_composite_factors` 多取一个 `n_days`，仍然没有 `z`。

于是页面上「OOS IC / ICIR」两列是**裸读数**：读者唯一能自己算的显著性量是
``t = ic_ir·√n_days``，而那正是内部一致（iid）假设下被作废的 `z_iid`。`label_days>1` 时
日 IC 序列强自相关，`z_iid` 系统性偏大，实测（真实语料，两遍重算逐日截面 IC）：

===========  =======  =======  =========  =============
`label_days`  `z_iid`  `z_hac`  VIF 倍数   `n_eff_overlap`
===========  =======  =======  =========  =============
1            10.05    9.13     1.21×      468.0
3            12.42    8.33     2.22×      155.3
10           15.32    5.96     6.62×      45.9
20            9.86    2.63     14.09×     7.2
===========  =======  =======  =========  =============

即：10 日标签那份的 `z_iid` 是 `z_hac` 的 2.6 倍，20 日那份是 3.7 倍——**过不过 2 这条线
会翻转**。存量 97 份 report 里 `z` 一个都没有（都早于 §70.244），所以本模块的三态是：

``significant``  有 HAC `z`，且 ``|z| >= IC_MIN_ABS_Z``
``judged_flat``  有 HAC `z`，但落在噪声内（判不动）
``iid_only``     没有 `z`：只能给出反解的 `z_iid`，**不判读**（第三态，不许当成不显著）
``unmeasured``   连 `ic_ir` / `n_days` 都没有（未测 ≠ 0）

`z_iid` 在缺失时按 ``ic_ir·√n_days`` 反解并打 ``z_iid_derived=True``——这不是新算法，就是
`ic_significance` 自己用的那个式子（与落盘值逐位一致：`0.68228005·√124 = 7.60`），反解只为
让读侧能说清「这个数是哪把尺子」，判读仍然只认 `z`。
"""
from __future__ import annotations

import math
from typing import Any

#: 判读门槛。与 `alphaagent/factor/stacking/resolution.py::MIN_ABS_Z` 同值同义（两处都在
#: 判「这条读数离开 0 够不够远」），但**不 import**：`resolution` 在 stacking 包里，
#: 会拖 numba/pandas 进 FastAPI 热路径（§70.274 的教训）。
IC_MIN_ABS_Z = 2.0

#: 反解 `z_iid` 时用的键顺序：`n_days` 与 `ic_ir` 都必须读得出。
_IC_KEYS = ("ic_mean", "oos_ic")
_N_KEYS = ("n_days", "oos_ic_n_days")
_IR_KEYS = ("ic_ir", "oos_ic_ir")


def _finite(x: Any) -> float | None:
    """三态读数：读得出 ⇒ float；`None` / 空串 / 非数值 / `nan` / `inf` / 布尔 ⇒ ``None``。

    布尔必须先挡（``Number(True) == 1`` / ``float(True) == 1.0``），否则
    `z_iid: true` 会被当成「1.0 个标准差」（§70.267 的 `isinstance((int,float))` 同族）。
    """
    if isinstance(x, bool):
        return None
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _first(block: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        v = _finite(block.get(k))
        if v is not None:
            return v
    return None


def ic_significance_readout(blended: dict[str, Any] | None) -> dict[str, Any]:
    """把一份 `oos_ic_blended`（report 原块或库里 `metrics_json` 的子块）变成读侧读数块。

    返回的键**形状恒定**（缺测一律 ``None``，不用键是否存在表达状态）：
    `ic_mean` / `ic_ir` / `n_days` / `z` / `z_iid` / `z_iid_derived` / `z_method` /
    `z_lags` / `n_eff_overlap` / `variance_inflation` / `readable_ratio` /
    `horizon_days` / `verdict` / `judged` / `note`。
    """
    block = blended if isinstance(blended, dict) else {}
    ic = _first(block, _IC_KEYS)
    ir = _first(block, _IR_KEYS)
    n_days = _first(block, _N_KEYS)
    z = _finite(block.get("z"))
    z_iid = _finite(block.get("z_iid"))
    derived = False
    if z_iid is None and ir is not None and n_days is not None and n_days > 0:
        z_iid = ir * math.sqrt(n_days)
        derived = True
    out: dict[str, Any] = {
        "ic_mean": ic,
        "ic_ir": ir,
        "n_days": n_days,
        "z": z,
        "z_iid": z_iid,
        "z_iid_derived": derived,
        "z_method": block.get("z_method") if isinstance(block.get("z_method"), str) else None,
        "z_lags": _finite(block.get("z_lags")),
        "n_eff_overlap": _finite(block.get("n_eff_overlap")),
        "variance_inflation": _finite(block.get("variance_inflation")),
        "readable_ratio": _finite(block.get("readable_ratio")),
        "horizon_days": _finite(block.get("horizon_days")),
    }
    if z is not None:
        out["verdict"] = "significant" if abs(z) >= IC_MIN_ABS_Z else "judged_flat"
        out["judged"] = True
        out["note"] = "hac_z_available"
    elif z_iid is not None:
        out["verdict"] = "iid_only"
        out["judged"] = False
        out["note"] = "overlap_not_corrected"
    else:
        out["verdict"] = "unmeasured"
        out["judged"] = False
        out["note"] = "no_ic_significance_keys"
    return out
