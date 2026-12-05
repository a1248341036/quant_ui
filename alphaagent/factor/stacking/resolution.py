# -*- coding: utf-8 -*-
"""组合层「超额」读数的统计分辨率（缺陷 DQ 的组合层同型件，docs §70.21 / §70.25）。

读到 `excess_annual = -17.4%` 就下结论「效果太差」是本项目最贵的一次误读：这个数是从
**半年**净值年化来的，而 5~8 只票的组合年化波动 25%~77% ⇒ 年化超额的**标准误 20~150pp**。
86 个历史 run 实测：**84/86（98%）的 |z|<2**，即它们与 0 不可区分（§70.25）。

公式与 §70.21 同一套，只把「单因子净值」换成「组合净值」：

    T（年）    = 交易日数 / 244
    σ_ann      = annual_return / sharpe        （夏普定义反解；sharpe=0 不可用）
    SE(超额)   = σ_ann / sqrt(T)               （年化均值的标准误）
    z          = excess_annual / SE

判断：
- ``|z| < 2`` → 这条超额读数**没有分辨力**，不得用于「好/差」结论（可以记录、不可裁决）；
- ``|z| ≥ 2`` → 可判读，但仍受多重比较影响（跑得多，总会撞出几个）。

为什么不用 ``excess_sharpe`` 的 t：本项目 `excess_sharpe` 对偏度不敏感、且有解析上界
`t_max = √(2T)`（缺陷 CS/BC/BO），半年窗口下 t_max≈1.0 ⇒ 永远不可能显著。上式的 z
是本仓库唯一同时受「收益、波动、窗口长度」约束的读数。
"""
from __future__ import annotations

import math

#: 裁决线：|z| 低于此值视为「与 0 不可区分」。改它 = 改口径，必须同步 docs 与测试。
MIN_ABS_Z = 2.0

#: 一年交易日数（与 `excess_annual` 的分母同源，见缺陷 BB）。
TRADING_DAYS_PER_YEAR = 244.0


def resolution_stats(
    *,
    annual_return: float,
    sharpe: float,
    n_days: float,
    excess_annual: float | None = None,
) -> dict:
    """返回 ``{t_years, sigma_ann, se_excess, z, judged}``。

    参数
    ----
    annual_return : 年化收益（净值段，小数）。
    sharpe : 同段夏普（用它反解 σ_ann，避免再存一份波动）。
    n_days : 该段**交易日**数；也可传日历天数并自行换算，本函数只认交易日。
    excess_annual : 年化超额；``None`` 时只给 SE 不给 z。

    退化处理（不抛异常，交给调用方判读）：
    - ``sharpe == 0`` 或 ``n_days <= 0`` ⇒ ``sigma_ann/se_excess/z = None``；
    - ``se_excess == 0``（零波动）⇒ ``z = None``，``judged=False``。
    """
    out: dict = {"t_years": None, "sigma_ann": None, "se_excess": None, "z": None, "judged": False}
    if not n_days or n_days <= 0:
        return out
    t_years = float(n_days) / TRADING_DAYS_PER_YEAR
    out["t_years"] = t_years
    if not sharpe:
        return out
    sigma = abs(float(annual_return) / float(sharpe))
    se = sigma / math.sqrt(t_years) if t_years > 0 else None
    out["sigma_ann"] = sigma
    out["se_excess"] = se
    if se and excess_annual is not None:
        z = float(excess_annual) / se
        out["z"] = z
        out["judged"] = abs(z) >= MIN_ABS_Z
    return out


def format_line(stats: dict, *, label: str = "超额") -> str:
    """一行可读结论（报告里直接打印，禁止只给数字不给 z）。"""
    if stats.get("se_excess") is None:
        return f"{label}：分辨率不可算（缺夏普或窗口为空）"
    z = stats.get("z")
    z_txt = "  -  " if z is None else f"{z:+.2f}"
    verdict = "可判读" if stats.get("judged") else "无分辨力（|z|<2，只能记录不能裁决）"
    return (f"{label}：T={stats['t_years']:.2f}y  σ_ann={stats['sigma_ann']*100:.1f}%  "
            f"SE={stats['se_excess']*100:.1f}pp  z={z_txt}  ⇒ {verdict}")
