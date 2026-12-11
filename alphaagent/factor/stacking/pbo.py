# -*- coding: utf-8 -*-
"""PBO / CSCV：组合对称交叉验证，判「挑出来的那套参数是不是只在样本内最好」（缺陷 DW 第二半）。

`significance.py` 管**最大值**（E[max SR] 有多高、DSR 还剩多少），本模块管**排名稳定性**：
把回测期切成 S 段，取一半做 IS 挑最优、另一半做 OOS 看它排第几，重复所有分法，
统计「IS 最优在 OOS 掉到中位数以下」的频率 —— 这个频率就是 **PBO**（Probability of
Backtest Overfitting，Bailey/López de Prado/Borwein/Zhu 2017）。

    对每种分法 c：
        n*  = argmax_i  SR_i(IS_c)          在样本内挑出来的那套参数
        φ_c = n* 在 SR(·, OOS_c) 里的名次      1 = 最差，M = 最好（升序，λ≤0 才落在「中位以下」）
        λ_c = logit(ω_c)
    PBO = #{λ_c ≤ 0} / #c

判读：`PBO ≥ 0.5` ⇒ 这套「择优」流程比抛硬币还差（样本内最好的在样本外系统性落到中位以下）；
`PBO ≈ 0` ⇒ 排名稳定，挑出来的确实是好的。`< ~0.2` 才算有依据。

**但 PBO 自己的采样误差很大**（实测：T=256、M=8、S=8 纯噪声 40 个种子，均值 0.418、
极值 0.029~0.957，**20% 的种子给出 PBO<0.2**）⇒ 单次 `PBO<0.2` 不足以证明排名稳定，
必须同时报 `n_splits` 与 T。这也是为什么本模块把 `logits` 全量返回——要看的是整条分布，
不是一个点估计。

为什么这两个量不能互相替代：DSR 只看**一个**数的分布，PBO 看**整张排名表**的稳定性。
86 个 run 的实测里，DSR 已经判「全部不可读」，但那是用跨 run 的 σ_SR 算的；若以后有
同一窗口、同一 universe 的一批参数（`nav.parquet` 落盘之后就能凑），PBO 是比 DSR 更硬的
判据——它不需要假设试验独立，只需要同一批期间。

**数据现状（2026-12-05）**：`artifacts/alphaagent/stacking/*/nav.parquet` 一个都没有
（`nav_out_path` 是 §70.25 之后才加的，存量 86 个 run 全没落净值），所以本模块**暂无
真实输入**。它能跑的是合成矩阵与「以后落盘的那批」——这是刻意的：先有判据，再有数据，
总比有了数据再补判据便宜。
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

#: PBO 的判读线：≥ 此值视为「择优流程无效」。改它 = 改口径，须同步 docs 与测试。
PBO_MAX_ACCEPTABLE = 0.20

#: 默认分块数（Bailey 建议 16；必须是偶数，每块 T/S 期）。
DEFAULT_BLOCKS = 16

#: 年化换算用的每年期数（与全仓口径一致：日频 244 交易日，不是 252 也不是日历天）。
DEFAULT_PERIODS_PER_YEAR = 244.0

#: 最少期数：每块至少要 2 期，否则块内夏普的方差不可估。
MIN_PERIODS_PER_BLOCK = 2


def _sharpe_columns(block: np.ndarray) -> np.ndarray:
    """按列（策略）算每期夏普；零波动列给 -inf（样本内不会被选中，也不会拿第一）。"""
    mu = block.mean(axis=0)
    sd = block.std(axis=0, ddof=1)
    out = np.full(block.shape[1], -np.inf)
    ok = sd > 0
    out[ok] = mu[ok] / sd[ok]
    return out


def _split_blocks(n_periods: int, blocks: int) -> list[np.ndarray]:
    """把期数切成 `blocks` 个尽量等长的连续块，返回块下标数组。"""
    edges = np.linspace(0, n_periods, blocks + 1).round().astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(blocks)]


def cscv(
    perf: np.ndarray,
    *,
    blocks: int = DEFAULT_BLOCKS,
    metric=_sharpe_columns,
) -> dict:
    """PBO（组合对称交叉验证）。

    参数
    ----
    perf : ``(T, M)`` 每期表现矩阵（如日收益、或超额收益）；T 期、M 套候选参数。
    blocks : 分块数，必须偶数；默认 16。块数越多组合数 C(S,S/2) 增长越快（S=16 ⇒ 12870）。
    metric : ``(block) -> (M,)`` 越大越好的打分函数，默认每期夏普。

    返回 ``{pbo, n_splits, n_strategies, blocks, oos_rank_median, logits}``；
    输入不可用时 ``pbo=None``（不抛异常，交给调用方判读）：
    - ``M < 2``（没有「挑」这件事）或 ``T`` 不够切块（每块 < 2 期）；
    - 所有分法的 IS 打分全为 -inf（全部零波动）。

    复杂度：组合数 = C(S, S/2)；S=16、M 小的时候秒级，S=20（184756 组）会慢。
    """
    arr = np.asarray(perf, dtype=float)
    out: dict = {"pbo": None, "n_splits": 0, "n_strategies": 0, "blocks": int(blocks),
                 "oos_rank_median": None, "logits": None}
    if arr.ndim != 2:
        return out
    n_periods, n_strat = arr.shape
    out["n_strategies"] = int(n_strat)
    if n_strat < 2:
        return out
    if blocks < 2 or blocks % 2 != 0:
        return out
    if n_periods < blocks * MIN_PERIODS_PER_BLOCK:
        return out
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    idx = _split_blocks(n_periods, blocks)
    half = blocks // 2
    logits: list[float] = []
    ranks: list[int] = []
    for is_ids in combinations(range(blocks), half):
        is_set = set(is_ids)
        is_rows = np.concatenate([idx[b] for b in is_ids])
        oos_rows = np.concatenate([idx[b] for b in range(blocks) if b not in is_set])
        is_score = metric(arr[is_rows])
        oos_score = metric(arr[oos_rows])
        if not np.isfinite(is_score).any():
            continue
        n_star = int(np.argmax(is_score))
        # OOS 名次按**升序**（1 = 最差），这样 ω=pos/(M+1)、λ=logit(ω)：
        # λ ≤ 0 ⟺ ω ≤ 0.5 ⟺ 该策略落到 OOS 中位数以下，正是单侧检验要的那一侧。
        # （写反成「1=最好」会让「真有优势」的 PBO=1.0，方向完全相反。）
        order = np.argsort(oos_score, kind="stable")
        pos = int(np.where(order == n_star)[0][0]) + 1
        omega = pos / (n_strat + 1.0)
        ranks.append(n_strat + 1 - pos)   # 对外报告仍用 1 = 最好，便于读
        logits.append(math.log(omega / (1.0 - omega)))
    if not logits:
        return out
    arr_logits = np.asarray(logits, dtype=float)
    out["pbo"] = float((arr_logits <= 0).mean())
    out["n_splits"] = int(arr_logits.size)
    out["oos_rank_median"] = float(np.median(ranks))
    out["logits"] = arr_logits
    return out


def format_line(result: dict, *, label: str = "PBO") -> str:
    """一行可读结论（报告里直接打印，禁止只给频率不给判读）。"""
    pbo = result.get("pbo")
    if pbo is None:
        return f"{label}：不可算（需要 M≥2 套参数 × 足够期数，或输入不是二维矩阵）"
    verdict = "排名稳定" if pbo < PBO_MAX_ACCEPTABLE else "择优流程无效（≈抛硬币）"
    return (f"{label}={pbo:.3f}（{result['n_splits']} 种分法，M={result['n_strategies']}，"
            f"OOS 名次中位 {result['oos_rank_median']:.0f}）⇒ {verdict}")


# ---------------------------------------------------------------------------
# 超参敏感性表（缺陷 NE 之后的下一条：P0-5）
# ---------------------------------------------------------------------------


def _arm_stats(column: np.ndarray, periods_per_year: float) -> dict:
    """单臂的四个读数：总收益 / 年化 / 夏普 / 最大回撤。

    全部从**同一条收益序列**算（纪律㉞）：年化不是「总收益 / 年数」，夏普的分母就是这条
    序列的标准差，回撤在复利后的净值上取。`r <= -1` 视为爆仓（净值打到 0），
    `cumprod` 之后无法再谈年化 ⇒ 整体返回 `None` 读数并标 `bankrupt=True`。
    """
    r = np.asarray(column, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    blank = {"n_periods": n, "total_return": None, "annual_return": None,
             "sharpe": None, "max_drawdown": None, "bankrupt": False}
    if n == 0:
        return blank
    bankrupt = bool((r <= -1.0).any())
    growth = np.cumprod(1.0 + np.clip(r, -1.0, None))
    total = float(growth[-1] - 1.0) if not bankrupt else -1.0
    equity = np.concatenate([[1.0], growth])
    peak = np.maximum.accumulate(equity)
    mdd = float(np.min(equity / np.where(peak > 0, peak, 1.0) - 1.0))
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(r) / sd * math.sqrt(periods_per_year)) if sd > 0 else None
    annual = (float((1.0 + total) ** (periods_per_year / n) - 1.0)
              if (not bankrupt and total > -1.0) else None)
    return {"n_periods": n, "total_return": total, "annual_return": annual,
            "sharpe": sharpe, "max_drawdown": mdd, "bankrupt": bankrupt}


def sensitivity_table(
    perf: np.ndarray,
    params=None,
    *,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    pbo_result: dict | None = None,
    blocks: int = DEFAULT_BLOCKS,
    metric=_sharpe_columns,
) -> dict:
    """把 ``(T, M)`` 每期表现矩阵摊成「参数 × 读数」的敏感性表（P0-5）。

    这是 `cscv` 的**同源读侧**：同一个矩阵既要能算 PBO，也要能让人看见「换个参数会怎样」。
    以前这两件事分居两处（`scripts/probe_gate_matrix.py` 跑臂、`cscv` 判排名），于是同一批臂
    在报告里长成两份口径。本函数用 `pbo_result` 参数把两者**绑死在同一个 M 上**：

    - 传了 `pbo_result` 但它的 `n_strategies != M` ⇒ 直接 `ValueError`（宁可跑失败，
      不许出现「表里 10 臂、PBO 算的是 14 臂」这种两份矩阵）。
    - 不传时自己用 `cscv` 在同一矩阵上算一次，保证读数与 PBO 用的是同一批期数。

    参数
    ----
    perf : ``(T, M)`` 每期表现矩阵（**同一批期数**、每列一套参数）。日频收益或超额收益。
    params : 长度 M 的臂名/参数描述（可选）；给出时会做长度校验。
    periods_per_year : 年化换算，默认 244（与全仓口径一致）。
    pbo_result : 已有 `cscv` 结果，用于校验 M 一致并随表落盘。

    返回
    ----
    ``{n_arms, n_periods, periods_per_year, arms[], best, median, worst,
    sharpe_spread, sharpe_std, sharpe_best_minus_median, pbo, n_arms_matches_pbo,
    duplicate_arms, note}``

    `arms[]` 每项：``{arm, total_return, annual_return, sharpe, max_drawdown, sharpe_rank}``。
    **`sharpe_rank` 按夏普降序（1 = 最好）**——与 `cscv` 里 OOS 名次的内部升序是两回事，
    对外可读的那一列一律「1 = 最好」。

    **`duplicate_arms` 是「逐位相同的臂」分组**：参数网格里的两个点在落盘净值和逐位相同时
    （例：`no_trade_band` 是 `floor(band·top_n)` 阶梯，`0.20` 与 `0.25` 在 `top_n=10` 上同档），
    它们是同一条臂，只是名字不同。必须报出来，否则读者会把「两臂读数一模一样」当巧合，
    还会把复制品当成独立臂去数 M。

    **中位臂的定义写死**：按夏普升序取第 `(M+1)//2` 个（偶数臂时是**偏低**的那个中位），
    这样「中位臂」有唯一定义、可复现。若某臂夏普是 `None`（零波动），排序时排在**最后**
    并保持 `sharpe_rank=None`，它不会冒充中位。
    """
    arr = np.asarray(perf, dtype=float)
    out: dict = {"n_arms": 0, "n_periods": 0, "periods_per_year": float(periods_per_year),
                 "arms": [], "best": None, "median": None, "worst": None,
                 "sharpe_spread": None, "sharpe_std": None,
                 "sharpe_best_minus_median": None, "pbo": None,
                 "n_arms_matches_pbo": None, "duplicate_arms": [],
                 "note": "敏感性表与 PBO 必须来自同一个 (T, M) 矩阵；best 臂是 M 次取最大，"
                         "属选择偏差项，判读要用 DSR/PBO，不能当成期望收益。"}
    if arr.ndim != 2:
        return out
    n_periods, n_arms = arr.shape
    out["n_arms"] = int(n_arms)
    out["n_periods"] = int(n_periods)
    if n_arms < 1 or n_periods < 1:
        return out

    names = None
    if params is not None:
        names = [str(p) for p in params]
        if len(names) != n_arms:
            raise ValueError(
                f"sensitivity_table: params 给 {len(names)} 个、矩阵有 {n_arms} 列；"
                "臂名与列必须一一对应，否则表里的名字会指错臂"
            )
    names_of = names if names is not None else [f"arm{j}" for j in range(n_arms)]

    if pbo_result is not None:
        pbo_m = pbo_result.get("n_strategies")
        if pbo_m is not None and int(pbo_m) != n_arms:
            raise ValueError(
                f"sensitivity_table: 矩阵 {n_arms} 臂，而 PBO 结果是 {pbo_m} 臂——"
                "同一份报告只许有一个臂矩阵（P0-5 验收判据）"
            )
        out["pbo"] = pbo_result
        out["n_arms_matches_pbo"] = True
    else:
        computed = cscv(arr, blocks=blocks, metric=metric)
        out["pbo"] = computed
        # M<2 或期数不够时 cscv 的 pbo 是 None ⇒ 没有 PBO 可对账（不是「对上了」）。
        out["n_arms_matches_pbo"] = (
            None if computed.get("pbo") is None
            else bool(computed.get("n_strategies") == n_arms)
        )

    rows: list[dict] = []
    for j in range(n_arms):
        st = _arm_stats(arr[:, j], float(periods_per_year))
        st["arm"] = names_of[j]
        rows.append(st)
    # 夏普降序；None 排最后（不冒充中位）。稳定排序保证同名次时按列序。
    by_sharpe = sorted(
        range(n_arms),
        key=lambda j: (rows[j]["sharpe"] is None,
                       -(rows[j]["sharpe"] if rows[j]["sharpe"] is not None else 0.0), j),
    )
    for rank, j in enumerate(by_sharpe, start=1):
        rows[j]["sharpe_rank"] = rank if rows[j]["sharpe"] is not None else None

    vals = [r["sharpe"] for r in rows if r["sharpe"] is not None]
    out["arms"] = rows
    # 逐位相同的臂：**必须报出来**。真实语料首测就撞上（`no_trade_band` 是
    # `floor(band·top_n)` 阶梯，0.20 与 0.25 在 top_n=5/10 上落在同一档）⇒
    # 两个「不同参数」其实是同一条净值曲线。不报的话，读者会把「两臂读数一模一样」
    # 当巧合，还会把重复列算进 M 去抬高 PBO 的分法数（M 里有一对复制品）。
    dup_groups: list[list[str]] = []
    seen: list[int] = []
    for j in range(n_arms):
        for k in seen:
            if np.array_equal(arr[:, j], arr[:, k]):
                for grp in dup_groups:
                    if names_of[k] in grp:
                        grp.append(names_of[j])
                        break
                else:
                    dup_groups.append([names_of[k], names_of[j]])
                break
        else:
            seen.append(j)
    out["duplicate_arms"] = dup_groups
    if vals:
        out["sharpe_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out["sharpe_spread"] = float(max(vals) - min(vals))
    if len(by_sharpe) == n_arms:
        out["best"] = rows[by_sharpe[0]]
        out["worst"] = rows[by_sharpe[-1]]
        # `by_sharpe` 是**降序**，而中位定义在**升序**上取第 (M+1)//2 个（偶数时偏低）。
        # 两种序的换算写成一行算式，别在两处各写一遍（写错方向会让中位臂变成「偏高」那个）。
        median_desc_idx = n_arms - (n_arms + 1) // 2
        out["median"] = rows[by_sharpe[median_desc_idx]]
        b, m = out["best"]["sharpe"], out["median"]["sharpe"]
        if b is not None and m is not None:
            out["sharpe_best_minus_median"] = float(b - m)
    return out


def format_sensitivity_line(result: dict, *, label: str = "参数敏感性") -> str:
    """三行人话：最好臂 / 中位臂 / 最差臂 + 一句判读（禁止只给表不给结论）。"""
    n = result.get("n_arms") or 0
    if not n or not result.get("best"):
        return f"{label}：不可算（需要 M≥1 套参数 × 至少 1 期）"

    def _row(r: dict) -> str:
        if r is None:
            return "—"
        ann = "—" if r["annual_return"] is None else f"{r['annual_return'] * 100:+.2f}%"
        sharpe = "—" if r["sharpe"] is None else f"{r['sharpe']:.3f}"
        mdd = "—" if r["max_drawdown"] is None else f"{r['max_drawdown'] * 100:.2f}%"
        return f"{r['arm']}（年化 {ann} / 夏普 {sharpe} / 回撤 {mdd}）"

    pbo = result.get("pbo") or {}
    pbo_txt = (f"PBO={pbo['pbo']:.3f}（M={pbo['n_strategies']}、{pbo['n_splits']} 种分法）"
               if pbo.get("pbo") is not None else "PBO 不可算")
    spread = result.get("sharpe_spread")
    spread_txt = "—" if spread is None else f"{spread:.3f}"
    dups = result.get("duplicate_arms") or []
    dup_txt = ""
    if dups:
        groups = "；".join(" = ".join(g) for g in dups)
        dup_txt = (f"\n  注意：{groups} 逐位相同（参数落在同一档，实际只有 "
                   f"{n - sum(len(g) - 1 for g in dups)} 条独立净值）"
                   "——它们的名次差是并列取列的产物，不是参数差异。")
    return (
        f"{label}（{n} 臂 × {result.get('n_periods')} 期）：\n"
        f"  最好臂 = {_row(result['best'])}\n"
        f"  中位臂 = {_row(result['median'])}\n"
        f"  最差臂 = {_row(result['worst'])}\n"
        f"  ⇒ 夏普极差 {spread_txt}；{pbo_txt}。"
        "「最好臂」是 M 次取最大（选择偏差），要读它的超额必须同时看 PBO/DSR，"
        "别把最好臂当成期望值。" + dup_txt
    )

