# -*- coding: utf-8 -*-
"""组合层「超额」读数的统计分辨率（缺陷 DQ 的组合层同型件，docs §70.21 / §70.25）。

读到 `excess_annual = -17.4%` 就下结论「效果太差」是本项目最贵的一次误读：这个数是从
**半年**净值年化来的，而 5~8 只票的组合年化波动 25%~77% ⇒ 年化超额的**标准误 20~150pp**。
86 个历史 run 实测：**84/86（98%）的 |z|<2**，即它们与 0 不可区分（§70.25）。

公式与 §70.21 同一套，只把「单因子净值」换成「组合净值」：

    T（年）    = 交易日数 / 244
    σ_ann      = 调用方给的年化波动（首选）；缺失时退回 annual_return / sharpe
    SE(超额)   = σ_ann / sqrt(T)               （年化均值的标准误）
    z          = excess_annual / SE

**口径告警（§70.57，2026-12-06）**：退回分支 `annual_return / sharpe` 是**分子分母不同源**
的混合口径——`annual_return` 是几何年化（复利），`sharpe` 是算术夏普（日收益均值/标准差）。
两者只在波动很小时接近；波动大、或几何与算术年化符号不一致时（例如 `ann=+1.82%` 而
`sharpe=+0.212`，反解出 **8.6%** 波动，而净值实际波动 **30.3%**），反解出的 σ 会差 3.5 倍，
SE 与 z 跟着整体失真（同一批 run 实测 SE 在 6.2pp~53.1pp 之间摆动，真值恒在 ~22pp）。
⇒ 有净值序列就**必须**用 `excess_sigma_ann()` 算真实波动再传进来；退回分支只为兼容旧调用，
输出里 `sigma_source="derived"` 标记出来。

**退回分支的 z 一律不可判读（缺陷 NZ，2026-12-12）**：上面那段告警只写在注释里，而
``judged`` 修前只看 ``|z| ≥ 2``、不看 σ 从哪来 ⇒ 一个由 ann/sharpe 反解出来的 σ 照样能
把 z 判成「可判读」，与本模块自己承认「差 3.5 倍」直接矛盾。现在 ``judged`` 额外要求
``sigma_source == "excess_series"``，另给 ``z_usable`` 表达同一件事（供读侧做三态）。

判断：
- ``|z| < 2`` → 这条超额读数**没有分辨力**，不得用于「好/差」结论（可以记录、不可裁决）；
- ``|z| ≥ 2`` → 可判读，但仍受多重比较影响（跑得多，总会撞出几个）；
- ``sigma_source == "derived"`` → **分母与分子不同源**，``z`` 只是记录量，
  ``judged`` 恒 ``False``、``z_usable`` 恒 ``False``（纪律㉞的判据落点）。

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


def excess_sigma_ann(nav, bench) -> float | None:
    """年化**超额**波动：日超额收益（``nav/bench`` 的日变化）样本标准差 × √244。

    这是 `z` 的分母来源。用超额序列而不是绝对净值序列，因为被检验的假设是
    「超额 ≠ 0」——绝对波动里含基准的 β，会把跟踪误差量成总风险。

    退化处理（一律返回 ``None``，不抛异常）：长度不等、少于 3 个有效点、基准出现
    非正/非有限值（未复权基准的 0 值会造出 ``inf``）。
    """
    try:
        navs = [float(v) for v in nav]
        bs = [float(v) for v in bench]
    except (TypeError, ValueError):
        return None
    if len(navs) != len(bs) or len(navs) < 4:
        return None
    rets: list[float] = []
    for i in range(1, len(navs)):
        a0, a1, b0, b1 = navs[i - 1], navs[i], bs[i - 1], bs[i]
        if not (math.isfinite(a0) and math.isfinite(a1) and math.isfinite(b0) and math.isfinite(b1)):
            continue
        if a0 <= 0 or b0 <= 0 or a1 <= 0 or b1 <= 0:
            continue
        rets.append((a1 / b1) / (a0 / b0) - 1.0)
    n = len(rets)
    if n < 3:
        return None
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / (n - 1)
    if not math.isfinite(var):
        return None
    sigma = math.sqrt(max(var, 0.0)) * math.sqrt(TRADING_DAYS_PER_YEAR)
    # 零波动（恒定超额）要判成「不可算」，否则 SE=0 会让下游 z=inf。浮点残差
    # （恒定序列的标准差实测约 2e-15）必须一起挡掉。
    if not math.isfinite(sigma) or sigma < 1e-12:
        return None
    return sigma


def resolution_stats(
    *,
    annual_return: float,
    sharpe: float,
    n_days: float,
    excess_annual: float | None = None,
    sigma_ann: float | None = None,
) -> dict:
    """返回 ``{t_years, sigma_ann, se_excess, z, judged, z_usable, sigma_source}``。

    参数
    ----
    annual_return : 年化收益（净值段，小数）。
    sharpe : 同段夏普（仅在没给 ``sigma_ann`` 时用它反解 σ_ann）。
    n_days : 该段**交易日**数；也可传日历天数并自行换算，本函数只认交易日。
    excess_annual : 年化超额；``None`` 时只给 SE 不给 z。
    sigma_ann : 年化波动（小数）。**优先用 ``excess_sigma_ann(nav, bench)`` 的真值**；
        不给才退回 ``annual_return / sharpe``（混合口径，见模块 docstring 的告警）。

    退化处理（不抛异常，交给调用方判读）：
    - ``sharpe == 0`` 且没给 ``sigma_ann``、或 ``n_days <= 0`` ⇒ ``sigma_ann/se_excess/z = None``；
    - ``se_excess == 0``（零波动）⇒ ``z = None``，``judged=False``。
    """
    out: dict = {
        "t_years": None,
        "sigma_ann": None,
        "se_excess": None,
        "z": None,
        "judged": False,
        "z_usable": False,
        "sigma_source": None,
    }
    if not n_days or n_days <= 0:
        return out
    t_years = float(n_days) / TRADING_DAYS_PER_YEAR
    out["t_years"] = t_years
    sigma: float | None = None
    source: str | None = None
    if sigma_ann is not None:
        try:
            cand = float(sigma_ann)
        except (TypeError, ValueError):
            cand = 0.0
        # 负数/NaN/0 都不接管：波动是尺度量，符号无意义但错值必须挡住，交给退回分支。
        if math.isfinite(cand) and cand > 0:
            sigma, source = cand, "excess_series"
    if sigma is None:
        if not sharpe:
            return out
        sigma, source = abs(float(annual_return) / float(sharpe)), "derived"
    se = sigma / math.sqrt(t_years) if t_years > 0 else None
    out["sigma_ann"] = sigma
    out["se_excess"] = se
    out["sigma_source"] = source
    if se and excess_annual is not None:
        z = float(excess_annual) / se
        out["z"] = z
        # 纪律㉞ 的落点：分子（超额年化）与分母（σ）必须同源于被检验的那条序列。
        # 反解口径下 z 只是记录量 —— 数字照给，判读权收回。
        out["z_usable"] = source == "excess_series"
        out["judged"] = out["z_usable"] and abs(z) >= MIN_ABS_Z
    return out


def format_line(stats: dict, *, label: str = "超额") -> str:
    """一行可读结论（报告里直接打印，禁止只给数字不给 z）。"""
    if stats.get("se_excess") is None:
        return f"{label}：分辨率不可算（缺夏普或窗口为空）"
    z = stats.get("z")
    z_txt = "  -  " if z is None else f"{z:+.2f}"
    src = stats.get("sigma_source")
    if stats.get("judged"):
        verdict = "可判读"
    elif src == "derived" and z is not None and abs(z) >= MIN_ABS_Z:
        verdict = "不可判读（σ 反解口径，|z| 再大也只能记录）"
    else:
        verdict = "无分辨力（|z|<2，只能记录不能裁决）"
    if src == "derived":
        src_txt = "σ 由 ann/sharpe 反解（混合口径，建议传净值序列）"
    elif src == "excess_series":
        src_txt = "σ 来自超额净值序列"
    else:
        src_txt = "σ 来源未知"
    return (f"{label}：T={stats['t_years']:.2f}y  σ_ann={stats['sigma_ann']*100:.1f}%  "
            f"SE={stats['se_excess']*100:.1f}pp  z={z_txt}  ⇒ {verdict}  [{src_txt}]")
