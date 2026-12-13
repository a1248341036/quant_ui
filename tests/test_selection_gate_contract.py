# -*- coding: utf-8 -*-
"""选股层三条契约缺陷的回归（§1.26）。

S1 非有限质量分永不过线（任何阈值下、任何排序方向）；
S2 同分按 code_idx 决胜负，与输入行序无关；
S3 门控走位置掩码，候选含重复 code_idx 不错配。
"""
from __future__ import annotations

import numpy as np

from core.selection import PortfolioBuilder, SelectionPolicy


def _builder(n: int) -> PortfolioBuilder:
    return PortfolioBuilder(codes=[f"{i:06d}.SZ" for i in range(n)])


def test_nan_never_selected_when_descending_without_min_score():
    """S1：降序 + 无 min_score 时 NaN 曾经被反转甩到首位并拿满权重。"""
    policy = SelectionPolicy(top_n=2, min_score=None)
    cand = np.array([100, 101, 102, 103])
    scores = np.array([0.1, np.nan, 0.3, 0.2])
    chosen, targets = _builder(4).build_targets(policy, cand, scores)
    assert 101 not in chosen, f"NaN 候选被选中: {chosen}"
    assert chosen == [102, 103]
    assert abs(sum(targets.values()) - 1.0) < 1e-12


def test_nan_never_selected_when_ascending_without_min_score():
    """S1 反向：升序（买小）时 NaN 曾经排在 stable sort 末尾被选中。"""
    policy = SelectionPolicy(top_n=1, min_score=None, ascending=True)
    cand = np.array([100, 101, 102])
    scores = np.array([0.2, 0.1, np.nan])
    chosen, _ = _builder(3).build_targets(policy, cand, scores)
    assert chosen == [101]


def test_all_scores_nan_yields_empty_targets():
    """S1 极端：整列 NaN 时应当空仓，而不是挑一只 NaN 权重 100%。"""
    policy = SelectionPolicy(top_n=3, min_score=None)
    cand = np.array([100, 101, 102])
    chosen, targets = _builder(3).build_targets(policy, cand, np.full(3, np.nan))
    assert chosen == [] and targets == {}


def test_ties_break_by_code_index_not_row_order():
    """S2：同分选择集不得随输入行序变化（修前取的是「行序最后 N 只」）。"""
    policy = SelectionPolicy(top_n=2, min_score=None)
    scores = np.array([0.5, 0.5, 0.5, 0.1])
    a = _builder(4).build_targets(policy, np.array([10, 11, 12, 13]), scores)[0]
    # 同一天换一种面板行序：候选数组与分数一起重排
    perm = np.array([2, 0, 3, 1])
    b = _builder(4).build_targets(policy, np.array([10, 11, 12, 13])[perm],
                                 scores[perm])[0]
    assert a == b == [10, 11], f"同分选择随行序漂移: {a} vs {b}"


def test_ties_ascending_also_deterministic():
    policy = SelectionPolicy(top_n=2, min_score=None, ascending=True)
    scores = np.array([0.3, 0.1, 0.1, 0.1])
    a = _builder(4).build_targets(policy, np.array([10, 11, 12, 13]), scores)[0]
    perm = np.array([3, 2, 1, 0])
    b = _builder(4).build_targets(policy, np.array([10, 11, 12, 13])[perm],
                                 scores[perm])[0]
    assert a == b == [11, 12]


def test_gate_with_duplicate_code_idx_does_not_mismatch():
    """S3：候选含重复 code_idx 时值掩码 `isin` 会错配（修前长度/取值都不对）。"""
    policy = SelectionPolicy(min_score=0.0)
    cand = np.array([7, 7, 8, 9])
    scores = np.array([0.5, -0.5, 0.2, -0.1])
    keep = policy.gate_mask(cand, scores)
    assert keep.tolist() == [True, False, True, False]
    gated = policy.gate(cand, scores)
    assert gated.tolist() == [7, 8]
    # 位置掩码与 gate 的取值掩码逐位一致（同一判据两种出口）
    assert np.array_equal(cand[keep], gated)


def test_order_by_quality_matches_sort_semantics():
    """order_by_quality 必须等价于「按质量分排序」，只多一条同分次键。"""
    pol = SelectionPolicy()
    cand = np.array([5, 3, 9, 1])
    scores = np.array([0.2, 0.9, 0.2, -1.0])
    desc = pol.order_by_quality(cand, scores, ascending=False)
    assert cand[desc].tolist() == [3, 5, 9, 1]

    asc = pol.order_by_quality(cand, scores, ascending=True)
    assert cand[asc].tolist() == [1, 5, 9, 3]
