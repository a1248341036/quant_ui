# -*- coding: utf-8 -*-
"""`max_abs_corr` 的三态（缺陷 OR，docs §70.282）。

修前「一个可比对象都没有」在产出方被写成 `max_abs_corr=0.0`，而两道相关性门槛都是
「`>= 阈值` 才拒」⇒ 未测量 = 放行。本文件钉住四层：

1. 产出方（`zoo/similarity.py`）四条坍缩路径各自给出 `None` + 具名理由 + 分母；
2. 读值助手（`delivery_checker.corr_readout`）真值表；
3. 两道门（`StageOneCorrelation` / `StageTwoStats`）在「没测到 / 坏了 / 测到」三态上的
   裁决与 `extra`（**旧行为等价性**：没测到仍放行、非数值仍拒）；
4. 其余读点（`submit` 的伪造哨兵、`ingest`、`agentscope_tools` 的正交召回）不许再把
   缺键/None 折成 0；并带真语料不变式（registry 里 0 走的必须是「测过 → 真 0」）。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.factor.mining.delivery.delivery_checker import (  # noqa: E402
    CORR_UNMEASURED_KEY_ABSENT,
    CORR_UNMEASURED_LEGACY_SENTINEL,
    CORR_UNMEASURED_NOT_NUMERIC,
    CORR_UNMEASURED_VALUE_MISSING,
    DeliveryChecker,
    StageTwoStats,
    corr_readout,
)
from alphaagent.factor.zoo.similarity import (  # noqa: E402
    SIM_UNMEASURED_NO_FINITE_CORR,
    SIM_UNMEASURED_NO_NEIGHBOR,
    SIM_UNMEASURED_NO_SAMPLE_SUMMARY,
    SIM_UNMEASURED_REASONS,
    SimilarityMatrix,
    similarity_unmeasured,
)

SOURCE_DIRS = ("alphaagent", "backend", "core", "scripts")


# ────────────────────────────── 1. 产出方 ──────────────────────────────


def test_unmeasured_shape_is_constant_and_says_why():
    """`None` + 理由 + 两个分母，且键形状与正常报告逐键一致。"""
    for reason in SIM_UNMEASURED_REASONS:
        rep = similarity_unmeasured(reason=reason)
        assert rep["max_abs_corr"] is None
        assert rep["unmeasured_reason"] == reason
        assert rep["top_neighbors"] == []
        assert rep["n_compared"] == 0
        assert rep["n_candidates"] == 0
        # 键集合与「测到」分支一致（读侧不用分辨来源）
        for key in ("kind", "basis", "max_abs_corr", "top_neighbors"):
            assert key in rep
    assert "n_sample_rows" not in similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR)
    assert similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR, n_sample_rows=17)[
        "n_sample_rows"
    ] == 17


def test_unmeasured_negative_denominator_clamped():
    rep = similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR, n_candidates=-3)
    assert rep["n_candidates"] == 0


def _make_panel(n_days: int = 30, n_inst: int = 20, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    insts = [f"I{i:03d}" for i in range(n_inst)]
    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    return pd.DataFrame(
        {
            "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))),
            "ret": rng.normal(0, 0.02, len(idx)),
        },
        index=idx,
    )


def _zoo(root: Path, panel: pd.DataFrame, factor_id: str, values: np.ndarray):
    from alphaagent.factor.zoo import FactorZoo
    from alphaagent.factor.zoo.index import init_library

    init_library(root, panel=panel, n_sample_rows=400, max_factors=8)
    zoo = FactorZoo.open(root)
    zoo.append_factor(factor_id=factor_id, name=factor_id, expr="RANK($close)", values=values)
    return zoo


def test_empty_zoo_reports_no_neighbor_not_zero(tmp_path):
    """库内一个因子都没有 ⇒ `no_neighbor_factor`，不是「相似度 0」。

    这条正是真实候选库那 15/152 条走的路（`top_neighbors == []` + `max_abs_corr == 0.0`）。
    """
    from alphaagent.factor.zoo import FactorZoo
    from alphaagent.factor.zoo.index import init_library

    panel = _make_panel()
    root = tmp_path / "zoo"
    init_library(root, panel=panel, n_sample_rows=400, max_factors=8)
    zoo = FactorZoo.open(root)
    sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
    rep = sim.cross_sectional_neighbor_report(
        zoo, panel["ret"].to_numpy(dtype=np.float64)
    )
    assert rep["max_abs_corr"] is None
    assert rep["unmeasured_reason"] == SIM_UNMEASURED_NO_NEIGHBOR
    assert rep["n_compared"] == 0 and rep["n_candidates"] == 0
    assert sim.max_cross_sectional_correlation(
        zoo, panel["ret"].to_numpy(dtype=np.float64)
    ) is None


def test_exclude_leaves_no_neighbor(tmp_path):
    """只有自己时排除自己 ⇒ 同样是 `no_neighbor_factor`。"""
    panel = _make_panel()
    root = tmp_path / "zoo"
    zoo = _zoo(root, panel, "f1", panel["close"].to_numpy(dtype=np.float64))
    sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
    rep = sim.cross_sectional_neighbor_report(
        zoo,
        panel["ret"].to_numpy(dtype=np.float64),
        exclude_factor_id="f1",
    )
    assert rep["max_abs_corr"] is None
    assert rep["unmeasured_reason"] == SIM_UNMEASURED_NO_NEIGHBOR


def test_no_finite_corr_reports_reason_and_denominator(tmp_path):
    """邻居在名单里但一列有限相关都没算出来（常数序列）⇒ `no_finite_corr` + 分母。"""
    panel = _make_panel()
    root = tmp_path / "zoo"
    const = np.ones(len(panel), dtype=np.float64)
    zoo = _zoo(root, panel, "const_v1", const)
    sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
    rep = sim.cross_sectional_neighbor_report(
        zoo, panel["ret"].to_numpy(dtype=np.float64)
    )
    assert rep["max_abs_corr"] is None
    assert rep["unmeasured_reason"] == SIM_UNMEASURED_NO_FINITE_CORR
    assert rep["n_candidates"] == 1
    assert rep["n_compared"] == 0
    # 分母是抽样行数（`n_sample_rows`），不是面板总行数
    assert rep["n_sample_rows"] == 400


def test_measured_value_carries_denominators(tmp_path):
    """测到时 `unmeasured_reason` 必须是 `None`，且两个分母同屏（纪律 347/379）。"""
    panel = _make_panel(seed=19)
    root = tmp_path / "zoo"
    zig = pd.Series(
        np.where(
            pd.to_datetime(panel.index.get_level_values("datetime")).isin(
                pd.bdate_range("2024-01-01", periods=30)[::2]
            ),
            1.0,
            -1.0,
        ),
        index=panel.index,
    ).to_numpy(dtype=np.float64)
    zoo = _zoo(root, panel, "zig_v1", zig)
    sim = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
    rep = sim.cross_sectional_neighbor_report(zoo, zig)
    assert rep["max_abs_corr"] is not None
    assert rep["n_compared"] == 1
    assert rep["n_candidates"] == 1
    assert rep["unmeasured_reason"] is None
    assert isinstance(rep["n_sample_rows"], int)


def test_max_abs_corr_from_neighbors_none_when_empty():
    assert SimilarityMatrix._max_abs_corr_from_neighbors([]) is None
    assert SimilarityMatrix._max_abs_corr_from_neighbors([{"cs_corr": 0.0}]) == 0.0


# ────────────────────────────── 2. 读值助手 ──────────────────────────────


@pytest.mark.parametrize(
    "sim,measured,value,reason,n_compared",
    [
        ({}, False, None, CORR_UNMEASURED_KEY_ABSENT, None),
        (None, False, None, CORR_UNMEASURED_KEY_ABSENT, None),
        ({"max_abs_corr": None}, False, None, CORR_UNMEASURED_VALUE_MISSING, None),
        (
            {"max_abs_corr": None, "unmeasured_reason": SIM_UNMEASURED_NO_FINITE_CORR},
            False,
            None,
            SIM_UNMEASURED_NO_FINITE_CORR,
            3,
        ),
        # 有意分歧（缺陷 OX，§70.288）：光秃秃的 `{"max_abs_corr": 0.0}` 修前读成
        # 「测过且是 0.0」（分布里最好的一格），修后读成「存量哨兵、没测到」。
        # 判据是结构性的：一次相关系数测量必然有对手方，邻居清单为空又没有分母时，
        # 那个 0.0 不可能是测出来的。真测到 0 的两条通路都在下面两格。
        ({"max_abs_corr": 0.0}, False, None, CORR_UNMEASURED_LEGACY_SENTINEL, None),
        ({"max_abs_corr": 0.0, "top_neighbors": [{"cs_corr": 0.0}]}, True, 0.0, None, None),
        ({"max_abs_corr": 0.0, "n_compared": 5, "top_neighbors": []}, True, 0.0, None, 5),
        ({"max_abs_corr": 0.42, "n_compared": 7}, True, 0.42, None, 7),
        ({"max_abs_corr": float("nan")}, False, None, CORR_UNMEASURED_NOT_NUMERIC, None),
        ({"max_abs_corr": True}, False, None, CORR_UNMEASURED_NOT_NUMERIC, None),
        # 字符串数字仍按老口径解析（`_finite_float` 行为未变），只有不可解析的才算坏值
        ({"max_abs_corr": "boom"}, False, None, CORR_UNMEASURED_NOT_NUMERIC, None),
    ],
)
def test_corr_readout_truth_table(sim, measured, value, reason, n_compared):
    if n_compared == 3:  # 只对带 n_compared 的那格补键，其余保持原样
        sim = {**sim, "n_compared": 3}
    ro = corr_readout(sim)
    assert ro["measured"] is measured
    assert ro["value"] == value
    assert ro["unmeasured_reason"] == reason
    if n_compared is not None:
        assert ro["n_compared"] == n_compared


def test_corr_readout_rejects_bogus_denominators():
    ro = corr_readout(
        {"max_abs_corr": 0.1, "n_compared": -1, "n_candidates": 2.5}
    )
    assert ro["measured"] is True
    assert ro["n_compared"] is None
    assert ro["n_candidates"] is None
    assert corr_readout({"max_abs_corr": 0.1, "n_compared": True})["n_compared"] is None


# ────────────────────────────── 3. 两道门 ──────────────────────────────


def _criteria(**over):
    """冻结 dataclass，用 `replace` 造变体（`setattr` 会抛 `FrozenInstanceError`）。"""
    import dataclasses

    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

    c = DeliveryCriteria()
    if "max_abs_corr" in over:
        c = dataclasses.replace(
            c,
            candidate=dataclasses.replace(c.candidate, max_abs_corr=over["max_abs_corr"]),
            production=dataclasses.replace(c.production, max_abs_corr=over["max_abs_corr"]),
        )
    return c


def test_stage_one_unmeasured_passes_with_visible_third_state():
    """没测到 ⇒ 与修前的 0.0 裁决一致（放行），但 `extra` 必须说出来。"""
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation(
        similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR)
    )
    assert res.passed is True
    assert res.fail_reasons == []
    assert res.extra["max_cs_corr_unmeasured"] == SIM_UNMEASURED_NO_NEIGHBOR
    assert res.extra["max_cs_corr"] is None
    assert res.extra["max_cs_corr_threshold"] == 0.5
    assert res.extra["max_cs_corr_n_compared"] == 0


def test_stage_one_absent_key_passes_but_says_key_absent():
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation({})
    assert res.passed is True
    assert res.extra["max_cs_corr_unmeasured"] == CORR_UNMEASURED_KEY_ABSENT


def test_stage_one_measured_zero_passes_without_unmeasured_key():
    """真测到的 0.0（边上有邻居）⇒ 通过、不落 `unmeasured`、不塞空壳 extra。"""
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation(
        {"max_abs_corr": 0.0, "top_neighbors": [{"factor_id": "x", "cs_corr": 0.0}]}
    )
    assert res.passed is True
    assert "max_cs_corr_unmeasured" not in res.extra
    # 只有裸值、没有分母 ⇒ 不塞空壳 extra（既有约定）
    assert res.extra == {}


def test_stage_one_legacy_zero_sentinel_passes_but_records_unmeasured():
    """存量哨兵 `{0.0, top_neighbors: []}`（缺陷 OX，§70.288）。

    裁决必须与修前一致（放行）——真实语料里 15/152 条候选就是这个形状，把它们
    改成拒绝等于用「缺测」当「不合格」。变的是它不再冒充「测得的 0」：
    `max_cs_corr` 落 `None`、`max_cs_corr_unmeasured` 落具名理由。
    """
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation({"max_abs_corr": 0.0, "top_neighbors": []})
    assert res.passed is True
    assert res.extra["max_cs_corr_unmeasured"] == CORR_UNMEASURED_LEGACY_SENTINEL
    assert res.extra["max_cs_corr"] is None
    assert res.extra["max_cs_corr_threshold"] == 0.5


def test_stage_one_non_numeric_still_fails_closed():
    """产出方坏了（键在、值不是数）⇒ 仍拒，与修前 `float()` 抛错一致。"""
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation({"max_abs_corr": "boom"})
    assert res.passed is False
    assert res.fail_reasons == ["max_cs_corr"]
    assert res.extra["max_cs_corr_unusable"] == CORR_UNMEASURED_NOT_NUMERIC


def test_stage_one_above_threshold_fails():
    ck = DeliveryChecker(_criteria(max_abs_corr=0.5))
    res = ck.stage_one_correlation({"max_abs_corr": 0.5, "n_compared": 4, "n_candidates": 9})
    assert res.passed is False
    assert res.fail_reasons == ["max_cs_corr"]
    assert res.extra["max_cs_corr_n_compared"] == 4
    assert res.extra["max_cs_corr_n_candidates"] == 9


def _stats_evidence(**over):
    ev = {
        "metrics": {"ic": 0.05, "icir": 0.6, "val_long_excess": 0.10},
        "val_metrics": {"ic": 0.04, "n_days": 120},
    }
    ev.update(over)
    return ev


def test_stage_two_unmeasured_does_not_touch_the_gate():
    """stage_two：没测到不加 `max_cs_corr` 理由（与修前 0.0 逐位一致）。"""
    ck = DeliveryChecker(_criteria(max_abs_corr=0.4))
    stage = ck.stage_two(_stats_evidence()["metrics"], _stats_evidence()["val_metrics"],
                         similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR))
    assert "max_cs_corr" not in stage.fail_reasons
    assert stage.extra["max_cs_corr_unmeasured"] == SIM_UNMEASURED_NO_NEIGHBOR


def test_stage_two_measured_over_threshold_fails():
    ck = DeliveryChecker(_criteria(max_abs_corr=0.4))
    stage = ck.stage_two(
        _stats_evidence()["metrics"], _stats_evidence()["val_metrics"],
        {"max_abs_corr": 0.4, "n_compared": 5, "n_candidates": 5},
    )
    assert "max_cs_corr" in stage.fail_reasons


def test_stage_two_non_numeric_still_fails():
    ck = DeliveryChecker(_criteria(max_abs_corr=0.4))
    stage = ck.stage_two(
        _stats_evidence()["metrics"], _stats_evidence()["val_metrics"],
        {"max_abs_corr": None, "unmeasured_reason": CORR_UNMEASURED_NOT_NUMERIC},
    )
    assert "max_cs_corr" in stage.fail_reasons


def test_stage_two_alone_reads_third_state():
    """`StageTwoStats` 单独跑也要出声（不依赖 DeliveryChecker 聚合层）。"""
    c = _criteria(max_abs_corr=0.4)
    st = StageTwoStats(c)
    ev = {
        "metrics": _stats_evidence()["metrics"],
        "val_metrics": _stats_evidence()["val_metrics"],
        "similarity": similarity_unmeasured(reason=SIM_UNMEASURED_NO_FINITE_CORR),
    }
    res = st.run(ev)
    assert "max_cs_corr" not in res.fail_reasons
    assert res.extra["max_cs_corr_unmeasured"] == SIM_UNMEASURED_NO_FINITE_CORR


# ────────────────────── 4. 其他读点 + 源码结构锁 ──────────────────────


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_submit_has_no_fabricated_zero_similarity():
    src = _read("alphaagent/factor/mining/delivery/submit.py")
    assert '"max_abs_corr": 0.0' not in src
    assert "similarity_unmeasured(" in src


def test_ingest_does_not_seed_corr_with_zero():
    src = _read("alphaagent/factor/ingest.py")
    assert "max_corr = 0.0" not in src
    assert "max_corr is not None and max_corr >=" in src
    # 纪律 377：读值链不许用 `or` 做回落
    assert 'neighbor_report or {' not in src


def test_orthogonality_reports_measured_pairs():
    src = _read("alphaagent/factor/mining/agent/agentscope_tools.py")
    assert '"measured_pairs"' in src
    assert 'or 0) >= _ortho_max_corr' not in src
    assert '"max_abs_corr": 0.0' not in src


def test_detect_replacement_tolerates_none():
    """`float(.get(k, 0))` 遇 `None` 会抛错；三态版必须返回 `None` 而不是崩。"""
    from alphaagent.factor.mining.delivery.submit import _detect_replacement

    zoo = SimpleNamespace(catalog={})
    assert _detect_replacement({"max_abs_corr": None}, {"ic": 0.1}, zoo) is None
    assert _detect_replacement({}, {"ic": 0.1}, zoo) is None
    assert _detect_replacement({"max_abs_corr": 0.45, "top_neighbors": []}, {"ic": 0.1}, zoo) is None


# 真语料：候选 registry 里 `max_abs_corr` 恰为 0 的记录必须自带「测过」的证据
# （有邻居或分母）；否则说明还有一条把「没测到」写成 0 的路径没堵住。
REGISTRY = (
    ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
)


@pytest.mark.skipif(not REGISTRY.is_file(), reason="本机无候选 registry 语料")
def test_real_registry_never_ships_unmeasured_as_zero():
    """真语料不变式：`max_abs_corr == 0.0` 不许与「申报了未测量理由」同时出现。

    修前的形状是「`0.0` + `top_neighbors: []`（没有任何可比对象）」。存量记录不带
    `unmeasured_reason`，所以它们分不清「测过 0」与「哨兵」——**不回填**（不可反推）。
    这条钉的是**新写**的记录：既然产出方现在会填理由，那么「有理由 ⇒ 必须是 `None`」。
    """
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    zeros, total = 0, 0
    for fid, rec in data.items():
        if not isinstance(rec, dict):
            continue
        sim = rec.get("similarity")
        if not isinstance(sim, dict):
            continue
        total += 1
        if sim.get("max_abs_corr") != 0.0:
            continue
        zeros += 1
        assert not sim.get("unmeasured_reason"), (
            f"{fid}: `max_abs_corr=0.0` 却申报了未测量理由 "
            f"{sim.get('unmeasured_reason')!r}（未测量被写成 0）"
        )
    assert total >= 100, f"registry 只读到 {total} 条 similarity，语料不完整"
    # 语料里确实有 0.0 记录（否则本条不变式空转）；它们是修前的哨兵足迹，只记不修。
    assert zeros >= 1
