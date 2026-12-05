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
