# -*- coding: utf-8 -*-
"""max_swaps（硬换手上限）单元测试。

机制：每次调仓最多换入 k 只新标的，剩余名额强制留给「仍在候选池、当期排名最靠前」
的老持仓。与 buffer_ratio 的区别是**不看名次，只数个数**。

历史教训：首次实现误加在 `simulate.py` 的权重连续模型路径（默认 `cash_mode=True`
走另一条撮合路径），19 个变体结果逐位相同却看不出错——因此这里必须有直接调用
`PortfolioBuilder.build_targets` 的单测，锁住「换了哪几只」，不依赖回测间接验证。
"""
import numpy as np
import pytest

from core.selection import PortfolioBuilder, SelectionPolicy


def _mk_builder(n: int = 6) -> PortfolioBuilder:
    return PortfolioBuilder(codes=[f"c{i}" for i in range(n)])


def _policy(top_n: int = 3) -> SelectionPolicy:
    return SelectionPolicy(
        top_n=top_n, ascending=False,
        min_positions=top_n, max_positions=top_n,
    )


def test_max_swaps_zero_is_backward_compatible():
    """max_swaps=0（默认）必须与不传该参数逐位一致。"""
    b1, b2 = _mk_builder(), _mk_builder()
    pol = _policy()
    cand = np.arange(6)
    sc = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

    a, ta = b1.build_targets(pol, cand, sc, buffer_keep={3, 4}, max_swaps=0)
    b, tb = b2.build_targets(pol, cand, sc, buffer_keep={3, 4})
    assert a == b, f"max_swaps=0 应完全等价，got {a} vs {b}"
    assert ta == tb


def test_max_swaps_caps_new_entries():
    """top-3 全是新票、老持有 3 只排名靠后时，max_swaps=1 只允许 1 只新进。"""
    builder = _mk_builder()
    pol = _policy(top_n=3)
    cand = np.arange(6)
    # 排名：0 > 1 > 2 > 3 > 4 > 5
    sc = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

    # 老持仓是 3/4/5（全部不在 top-3）
    chosen, _ = builder.build_targets(
        pol, cand, sc, buffer_keep={3, 4, 5}, max_swaps=1)

    new_in = [c for c in chosen if c not in {3, 4, 5}]
    held = [c for c in chosen if c in {3, 4, 5}]
    assert len(chosen) == 3, f"应保持 top_n=3, got {chosen}"
    assert len(new_in) <= 1, f"新进应 ≤1 只, got {new_in}（chosen={chosen}）"
    assert len(held) >= 2, f"老持仓应 ≥2 只, got {held}"
    # 老持仓按当期排名择优：3 > 4 > 5
    assert held == [3, 4], f"应保留排名最好的老持仓 [3,4], got {held}"


def test_max_swaps_prefers_better_ranked_holdings():
    """名额不足时，老持仓按当期全序择优保留，而不是任意挑。"""
    builder = _mk_builder()
    pol = _policy(top_n=3)
    cand = np.arange(6)
    sc = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

    # 老持仓 {2, 4}；2 在 top-3 内、4 排名第 5
    chosen, _ = builder.build_targets(
        pol, cand, sc, buffer_keep={2, 4}, max_swaps=1)
    assert len(chosen) == 3, f"got {chosen}"
    # 2 本来就在 top-3（不算新进），所以新进名额给 0 或 1
    assert 2 in chosen, f"top-3 内的老持仓 2 应保留, got {chosen}"
    assert 4 in chosen, f"老持仓 4 应被保留（名额充裕）, got {chosen}"


def test_max_swaps_no_effect_when_swaps_below_cap():
    """自然换手已低于上限时，结果应与严格 top-N 一致。"""
    b1, b2 = _mk_builder(), _mk_builder()
    pol = _policy(top_n=3)
    cand = np.arange(6)
    sc = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

    # 老持仓 {0,1,2} 就是 top-3，新进 0 只
    a, _ = b1.build_targets(pol, cand, sc, buffer_keep={0, 1, 2}, max_swaps=1)
    b, _ = b2.build_targets(pol, cand, sc, buffer_keep={0, 1, 2})
    assert a == b == [0, 1, 2], f"无新进时不应改变选股, got {a} vs {b}"


def test_max_swaps_requires_buffer_keep():
    """未注入 buffer_keep 时无法识别老持仓，应退化为严格 top-N（不报错）。"""
    builder = _mk_builder()
    pol = _policy(top_n=3)
    cand = np.arange(6)
    sc = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    chosen, _ = builder.build_targets(pol, cand, sc, max_swaps=1)
    assert chosen == [0, 1, 2], f"无 buffer_keep 应退化为 top-3, got {chosen}"


def test_max_swaps_fills_shortfall_from_ranked_pool():
    """老持仓可用数不足（全部不在候选池）时，按全序补新票，长度仍为 top_n。"""
    builder = _mk_builder()
    pol = _policy(top_n=3)
    # 候选池只有 0/1/2，老持仓 4/5 不在池内
    cand = np.array([0, 1, 2])
    sc = np.array([3.0, 2.0, 1.0])
    chosen, _ = builder.build_targets(
        pol, cand, sc, buffer_keep={4, 5}, max_swaps=1)
    assert len(chosen) == 3, f"补足后长度应仍为 3, got {chosen}"
    assert set(chosen) <= {0, 1, 2}, f"不应引入池外标的, got {chosen}"


@pytest.mark.parametrize("k", [1, 2, 3])
def test_new_entries_never_exceed_k(k):
    """参数化：任意 k 下新进数量都不超过 k。"""
    builder = _mk_builder(n=8)
    pol = _policy(top_n=4)
    cand = np.arange(8)
    sc = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    old = {4, 5, 6, 7}
    chosen, _ = builder.build_targets(
        pol, cand, sc, buffer_keep=old, max_swaps=k)
    new_in = [c for c in chosen if c not in old]
    assert len(new_in) <= k, f"k={k} 时新进 {new_in} 超过上限"
    assert len(chosen) == 4
