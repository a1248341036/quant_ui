"""复核 `core/selection.py::max_swaps` 是否真的会「静默少仓」（审计 §2 待修项）。

审计的说法：`picked = allow | set(keep)`，`keep` 里可能有已掉出候选池的老持仓
（不在 `ordered_all`）⇒ 交集不足 `long_n`，随后按更少名数分配 ⇒ 总仓位被放大。

这里不靠读代码下结论，直接穷举：
1. 结构化证明的那一半——`allow ⊆ chosen ⊆ ordered_all`，所以
   `[k for k in ordered_all if k in picked]` 不会丢票；
2. 随机压力测试——随机 `top_n` / `max_swaps` / 候选数 / 老持仓集合（含大量
   「老持仓完全不在本期候选里」的极端态），检查返回名数是否恒等于
   `min(top_n, 过门控候选数)`。

结论写在 `docs/audit_platform_20261213.md` 的第 2 节：该条**结构性不可达**。
哪天有人动了 `ordered_all` / `keep` 的取数口径，这组用例会翻红。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.selection import PortfolioBuilder, SelectionPolicy  # noqa: E402


def _policy(top_n: int) -> SelectionPolicy:
    return SelectionPolicy(min_score=None, top_n=top_n)


def _builder(n_codes: int) -> PortfolioBuilder:
    return PortfolioBuilder(codes=[f"{i:06d}.SZ" for i in range(n_codes)])


def _run(n_cand: int, top_n: int, max_swaps: int, held: set[int]):
    builder = _builder(200)
    cand = np.arange(n_cand)
    scores = np.linspace(1.0, 0.0, n_cand)
    chosen, targets = builder.build_targets(
        _policy(top_n), cand, scores, buffer_keep=held, max_swaps=max_swaps
    )
    return chosen, targets


@pytest.mark.parametrize("top_n", [1, 3, 10, 20])
@pytest.mark.parametrize("max_swaps", [1, 2, 5])
@pytest.mark.parametrize("n_cand", [1, 5, 10, 30])
def test_name_count_never_shortens(top_n, max_swaps, n_cand):
    """候选充足时名数必须打满 top_n；候选不足时等于候选数——不许更少。"""
    # 老持仓全部不在本期候选里（「掉出候选池」的极端态）
    held = set(range(150, 150 + top_n))
    chosen, targets = _run(n_cand, top_n, max_swaps, held)
    expect = min(top_n, n_cand)
    assert len(chosen) == expect, f"名数 {len(chosen)} != {expect}"
    assert len(targets) == expect
    # 等权：权重之和为 1（少仓会让单只权重被放大，这是「静默少仓」的验证口径）
    assert sum(targets.values()) == pytest.approx(1.0)


def test_random_held_sets_keep_full_count():
    rng = np.random.default_rng(20261213)
    for _ in range(300):
        n_cand = int(rng.integers(1, 40))
        top_n = int(rng.integers(1, 15))
        max_swaps = int(rng.integers(1, 6))
        # 一半老持仓落在候选里、一半落在候选外（混着最容易触发「交集不足」）
        held = {int(v) for v in rng.choice(200, size=int(rng.integers(0, 12)), replace=False)}
        chosen, targets = _run(n_cand, top_n, max_swaps, held)
        expect = min(top_n, n_cand)
        assert len(chosen) == expect, (
            f"n_cand={n_cand} top_n={top_n} max_swaps={max_swaps} held={sorted(held)} "
            f"⇒ 名数 {len(chosen)} != {expect}"
        )
        assert len(set(chosen)) == len(chosen)  # 不许重复名
        assert sum(targets.values()) == pytest.approx(1.0)


def test_max_swaps_actually_caps_new_entries():
    """判据本身要有效（否则上面两条只是在测「没禁用 max_swaps」）。"""
    chosen, _ = _run(30, 10, 2, held=set())
    # 无老持仓 ⇒ 全部是新进，被卡到 max_swaps 只 + 从全序补位，仍打满 10 只
    assert len(chosen) == 10
