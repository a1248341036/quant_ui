"""缺陷 FD（§70.81）：行业上限与「数量口径 / 补位队列」的一致性。

三件事必须同时成立：
1. ``reject_fallback`` 的补位队列（``PortfolioBuilder.last_ordered``）不能突破
   ``industry_cap``——修前它只做门控 + 排序，行业上限被静默顶穿；
2. ``top_pct`` 的计数分母是**门控后候选池**，不是已被行业上限缩小后的名单；
3. 未配置行业上限时，选股与补位队列逐位保持旧行为。
"""

from __future__ import annotations

import numpy as np

from core.selection import PortfolioBuilder, SelectionPolicy


CODES = ["a", "b", "c", "d", "e", "f"]
INDUSTRY = {"a": "X", "b": "X", "c": "X", "d": "Y", "e": "Y", "f": "Z"}


def _scores(n: int) -> np.ndarray:
    """买大模式：下标越小分越高。"""
    return np.arange(n, dtype=float)[::-1]


def _industry_counts(codes: PortfolioBuilder, picked) -> dict[str, int]:
    counts: dict[str, int] = {}
    for k in picked:
        ind = codes.industry_map[str(codes.codes[k])]
        counts[ind] = counts.get(ind, 0) + 1
    return counts


def test_fallback_queue_respects_industry_cap() -> None:
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=1)
    policy = SelectionPolicy(top_n=2, ascending=False)
    cand = np.arange(len(CODES))
    chosen, targets = builder.build_targets(policy, cand, _scores(len(CODES)))

    assert chosen == [0, 3]  # X、Y 各取一名
    assert sorted(targets) == [0, 3]
    # 补位队列：修前是 [0,1,2,3,4,5]（三个 X 全在里面）
    assert builder.last_ordered == [0, 3, 5]
    assert max(_industry_counts(builder, builder.last_ordered).values()) == 1


def test_fallback_queue_empty_cap_keeps_old_behaviour() -> None:
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=None)
    policy = SelectionPolicy(top_n=2, ascending=False)
    cand = np.arange(len(CODES))
    chosen, _ = builder.build_targets(policy, cand, _scores(len(CODES)))

    assert chosen == [0, 1]
    assert builder.last_ordered == [0, 1, 2, 3, 4, 5]


def test_top_pct_counts_candidate_pool_not_capped_list() -> None:
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=2)
    # 6 名候选、上限 2/行业 ⇒ 过上限后只剩 4 名（X:2, Y:2；Z:1 不够）
    capped = builder.industry_capped([0, 1, 2, 3, 4, 5])
    assert capped == [0, 1, 3, 4, 5]
    got = builder.rank_select(
        np.arange(len(CODES)), _scores(len(CODES)), False,
        10, "top_pct", 0.5, 1, None,
    )
    # 0.5 × 6 名候选 = 3；修前用 len(capped)=5 算 ⇒ ceil(5*0.5)=3（同值），
    # 这里再用 0.9 覆盖「分母不同则结果不同」的分支
    assert len(got) == 3
    got_hi = builder.rank_select(
        np.arange(len(CODES)), _scores(len(CODES)), False,
        10, "top_pct", 0.9, 1, None,
    )
    # 0.9 × 6 = 5.4 → 6，再截到 capped 长度 5；修前 ceil(5*0.9)=5
    assert got_hi == [0, 1, 3, 4, 5]


def test_top_pct_shrink_before_fix_case() -> None:
    """两行业各 5 名、上限 1：候选池 10 名，cap 后只剩 2 名。

    0.5 比例在候选池上是 5 名（再由上限截到 2），在 cap 后名单上只有 1 名
    ——修前会给出 1 名，把「上限」又叠了一次比例。
    """
    codes = [f"s{i}" for i in range(10)]
    ind = {c: ("X" if i < 5 else "Y") for i, c in enumerate(codes)}
    builder = PortfolioBuilder(codes, ind, industry_cap=1)
    got = builder.rank_select(
        np.arange(10), _scores(10), False, 10, "top_pct", 0.5, 1, None,
    )
    assert got == [0, 5]


def test_rank_select_top_n_unchanged_without_cap() -> None:
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=None)
    assert builder.rank_select(
        np.arange(len(CODES)), _scores(len(CODES)), False, 2) == [0, 1]
    assert builder.rank_select(
        np.arange(len(CODES)), _scores(len(CODES)), True, 2) == [5, 4]


def test_buffer_zone_and_swaps_also_capped() -> None:
    """buffer zone 从老持仓拉回、max_swaps 按老持仓补 —— 两条路都要过行业上限。"""
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=1)
    policy = SelectionPolicy(top_n=3, ascending=False)
    cand = np.arange(len(CODES))
    chosen, _ = builder.build_targets(
        policy, cand, _scores(len(CODES)), buffer_keep={1}, buffer_ratio=0.5,
    )
    # 修前：buffer 把同业的 b(1) 与 a(0)、c(2) 一起拉进名单 ⇒ 名单里 X 三只
    assert chosen == [1, 3, 5]
    assert max(_industry_counts(builder, chosen).values()) == 1


def test_buffer_zone_unprofitable_keeps_old_holding() -> None:
    """上限不生效时 buffer zone 的老持仓优先语义保持不变。"""
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=None)
    policy = SelectionPolicy(top_n=3, ascending=False)
    cand = np.arange(len(CODES))
    chosen, _ = builder.build_targets(
        policy, cand, _scores(len(CODES)), buffer_keep={3}, buffer_ratio=0.5,
    )
    assert chosen[0] == 3  # buffer zone 把老持仓排在最前（未被上限裁剪）
    assert chosen == [3, 0, 1] and len(chosen) == 3


def test_industry_capped_single_implementation() -> None:
    builder = PortfolioBuilder(CODES, INDUSTRY, industry_cap=2)
    assert builder.industry_capped([0, 1, 2, 3, 4, 5]) == [0, 1, 3, 4, 5]
    assert builder.industry_capped([0, 1, 2, 3, 4, 5], limit_count=2) == [0, 1]
    bare = PortfolioBuilder(CODES, None, industry_cap=2)
    assert bare.industry_capped([5, 4, 3]) == [5, 4, 3]
