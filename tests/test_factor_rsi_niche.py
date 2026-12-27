"""RSI 行为生态位存档（MAP-Elites）测试：网格坐标 / 精英替换 / 采样多样性 / 持久化。"""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import pytest

from alphaagent.factor.mining.rsi.niche_archive import (
    NicheArchive,
    elite_score,
    feature_coords,
)


def _rec(expr: str = "CS_ZSCORE(close)", **kw) -> dict:
    base = {
        "expr": expr,
        "arm": "technical",
        "train_icir": 0.8,
        "label_days": 5,
        "coverage": 0.9,
        "winsor_decay": 0.02,
        "max_prod_corr": 0.1,
        "mean_rho": 0.1,
    }
    base.update(kw)
    return base


def _by_cell(cell_key: str, seed: int = 0, **kw) -> dict:
    h, cov, risk = cell_key.split("|")
    rec = _rec(
        expr=f"F_{seed}",
        arm="monthly" if h == "20d" else "technical",
        label_days=20 if h == "20d" else 5,
        coverage={"low": 0.5, "mid": 0.75, "high": 0.9, "unk": None}[cov],
        winsor_decay={"clean": 0.01, "mid": 0.10, "crowded": 0.30}[risk],
        max_prod_corr={"clean": 0.10, "mid": 0.35, "crowded": 0.55}[risk],
    )
    rec.update(kw)
    return rec


# --------------------------------------------------------------------------- coords
def test_feature_coords_horizon():
    assert feature_coords(_rec(label_days=5))[0] == "5d"
    assert feature_coords(_rec(label_days=15))[0] == "20d"
    assert feature_coords(_rec(label_days=20))[0] == "20d"
    for arm in ("monthly", "fundamental", "macro_expect", "event_driven"):
        rec = _rec(arm=arm, label_days=5)
        assert feature_coords(rec)[0] == "20d", arm
    assert feature_coords(_rec(arm="technical_daily", label_days=3))[0] == "5d"


def test_feature_coords_cov_bins():
    assert feature_coords(_rec(coverage=0.64))[1] == "low"
    assert feature_coords(_rec(coverage=0.65))[1] == "mid"
    assert feature_coords(_rec(coverage=0.84))[1] == "mid"
    assert feature_coords(_rec(coverage=0.85))[1] == "high"
    for bad in (None, float("nan"), float("inf"), "0.9", True):
        rec = _rec()
        rec["coverage"] = bad
        assert feature_coords(rec)[1] == "unk", bad
    rec = _rec()
    rec.pop("coverage")
    assert feature_coords(rec)[1] == "unk"


def test_feature_coords_risk_bins_and_defaults():
    assert feature_coords(_rec(winsor_decay=0.05, max_prod_corr=0.29))[2] == "clean"
    assert feature_coords(_rec(winsor_decay=0.06, max_prod_corr=0.10))[2] == "mid"
    assert feature_coords(_rec(winsor_decay=0.10, max_prod_corr=0.39))[2] == "mid"
    assert feature_coords(_rec(winsor_decay=0.15, max_prod_corr=0.40))[2] == "crowded"
    assert feature_coords(_rec(winsor_decay=0.20, max_prod_corr=0.10))[2] == "crowded"
    # missing/non-finite risk metrics fall back to safe defaults (0.0 -> clean)
    rec = _rec()
    rec.pop("winsor_decay")
    rec.pop("max_prod_corr")
    assert feature_coords(rec)[2] == "clean"
    assert feature_coords(_rec(winsor_decay=float("nan"), max_prod_corr=float("nan")))[2] == "clean"


def test_feature_coords_full_tuple():
    assert feature_coords(
        _rec(label_days=20, coverage=0.5, winsor_decay=0.3, max_prod_corr=0.5)
    ) == ("20d", "low", "crowded")


# --------------------------------------------------------------------------- score
def test_elite_score_formula_and_rejections():
    rec = _rec(
        train_icir=-0.8, max_prod_corr=0.2, winsor_decay=0.1, mean_rho=0.05, submit_ready=True
    )
    expected = 0.8 - 0.30 * 0.2 - 0.35 * 0.1 + 0.15 * 0.05 + 0.25
    assert math.isclose(elite_score(rec), expected, rel_tol=1e-12)
    assert elite_score(_rec(eval_error="boom")) == float("-inf")
    assert elite_score(_rec(eval_error=True)) == float("-inf")
    assert elite_score(_rec(train_icir=float("nan"))) == float("-inf")
    assert elite_score(_rec(train_icir=float("inf"))) == float("-inf")
    rec = _rec()
    rec.pop("train_icir")
    assert elite_score(rec) == float("-inf")


# --------------------------------------------------------------------------- add
def test_add_rejects_eval_error_and_empty_expr():
    arch = NicheArchive()
    res_err = arch.add(_rec(eval_error="parse failed", train_icir=3.0))
    assert res_err["accepted"] is False and res_err["replaced"] is False
    assert res_err["score"] == float("-inf")
    assert arch.add(_rec(expr="   "))["accepted"] is False
    rec = _rec()
    rec.pop("expr")
    assert arch.add(rec)["accepted"] is False
    assert arch.elites() == []
    assert arch.summary()["n_cells_filled"] == 0
    assert arch.summary()["total_seen"] == 3


def test_per_cell_elite_replacement():
    arch = NicheArchive()
    low = _rec(expr="low", train_icir=0.5)
    high = _rec(expr="high", train_icir=0.9)
    mid = _rec(expr="mid", train_icir=0.7)
    r1 = arch.add(low)
    assert r1["accepted"] and not r1["replaced"]
    r2 = arch.add(high)
    assert r2["accepted"] and r2["replaced"]
    assert r2["cell"] == r1["cell"]
    r3 = arch.add(mid)
    assert not r3["accepted"] and not r3["replaced"]
    elites = arch.elites()
    assert len(elites) == 1
    assert elites[0]["expr"] == "high"
    assert elites[0]["history_count"] == 3
    assert elites[0]["replaced_count"] == 1
    assert elites[0]["cell_id"] == r1["cell"]
    s = arch.summary()
    assert s["n_cells_filled"] == 1
    assert s["total_seen"] == 3
    assert s["cells"][r1["cell"]]["count"] == 3
    assert math.isclose(s["cells"][r1["cell"]]["best_score"], r2["score"])
    assert s["arms"] == {"technical": 1}


def test_bulk_add_counts():
    arch = NicheArchive()
    recs = [
        _rec(expr="a", train_icir=0.5),
        _rec(expr="b", train_icir=0.9),
        _rec(expr="bad", eval_error="err"),
    ]
    out = arch.bulk_add(recs)
    assert out == {"seen": 3, "accepted": 2, "replaced": 1, "rejected": 1}
    assert len(arch.elites()) == 1
    assert arch.elites()[0]["expr"] == "b"


# --------------------------------------------------------------------------- sampling
def test_sample_parents_diversifies_beyond_top_k():
    arch = NicheArchive()
    # Six high-score technical elites across distinct cells.
    top_cells = [
        "5d|low|clean", "5d|mid|clean", "5d|high|clean",
        "5d|low|mid", "5d|mid|mid", "5d|high|mid",
    ]
    for i, cell in enumerate(top_cells):
        arch.add(_by_cell(cell, seed=i, train_icir=1.0 - 0.01 * i))
    # Lower-score elites from a different arm in other cells.
    div_cells = ["20d|low|clean", "20d|mid|clean"]
    for i, cell in enumerate(div_cells):
        arch.add(_by_cell(cell, seed=10 + i, train_icir=0.4 - 0.01 * i, arm="fundamental"))
    pure_top4 = [r["expr"] for r in arch.elites()[:4]]
    picked = arch.sample_parents(4, exploit_ratio=0.5, seed=7)
    assert len(picked) == 4
    picked_arms = {r.get("arm") for r in picked}
    assert any(a != "technical" for a in picked_arms)
    assert len(set(picked_arms)) > len({r.get("arm") for r in arch.elites()[:4]})
    # deterministic under seed
    again = arch.sample_parents(4, exploit_ratio=0.5, seed=7)
    assert [r["expr"] for r in again] == [r["expr"] for r in picked]
    # exploit_ratio=1.0 -> pure top-k
    top = arch.sample_parents(4, exploit_ratio=1.0, seed=7)
    assert [r["expr"] for r in top] == pure_top4
    assert arch.sample_parents(0) == []


def test_sample_inspirations_hamming_adjacency():
    arch = NicheArchive()
    center = ("5d", "mid", "clean")
    for cell in [
        ("5d", "mid", "clean"),   # dist 0 -> excluded
        ("20d", "mid", "clean"),  # dist 1
        ("5d", "low", "clean"),   # dist 1
        ("5d", "high", "clean"),  # dist 1
        ("20d", "low", "clean"),  # dist 2
        ("20d", "high", "clean"), # dist 2
        ("20d", "low", "mid"),    # dist 3
    ]:
        rec = _by_cell("|".join(cell), seed=abs(hash(cell)) % 97, train_icir=0.5)
        # force distinct cells by coords anyway
        arch.add(rec)
    got = arch.sample_inspirations(center, k=3)
    assert len(got) == 3
    dists = []
    for r in got:
        c = r["cell_id"].split("|")
        dists.append(sum(1 for a, b in zip(center, c) if a != b))
    assert dists == [1, 1, 1]
    # string cell form and k beyond distance-1 supply
    got5 = arch.sample_inspirations("|".join(center), k=5)
    dists5 = [
        sum(1 for a, b in zip(center, r["cell_id"].split("|")) if a != b) for r in got5
    ]
    assert dists5[:3] == [1, 1, 1]
    assert dists5[3:] == [2, 2]
    assert arch.sample_inspirations(center, k=0) == []
    assert arch.sample_inspirations("bad", k=3) == []
    # non-adjacent cells never returned when closer ones saturate? k=6 -> includes dist3
    got6 = arch.sample_inspirations(center, k=6)
    dists6 = [
        sum(1 for a, b in zip(center, r["cell_id"].split("|")) if a != b) for r in got6
    ]
    assert dists6 == [1, 1, 1, 2, 2, 3]


# --------------------------------------------------------------------------- persistence
@pytest.fixture()
def workdir():
    path = Path(os.getcwd()) / "tests" / f".rsi_niche_{os.getpid()}_{id(object())}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_json_and_jsonl_persistence_roundtrip(workdir):
    records = [
        _by_cell("5d|mid|clean", seed=1, train_icir=0.6),
        _by_cell("5d|mid|clean", seed=2, train_icir=0.9),
        _by_cell("20d|high|crowded", seed=3, train_icir=0.7, arm="fundamental"),
        _rec(expr="bad", eval_error="x"),
    ]
    for name in ("archive.json", "archive.jsonl"):
        path = workdir / name
        arch = NicheArchive(path)
        arch.bulk_add(records)
        arch.save()
        assert path.exists()
        reloaded = NicheArchive(path)
        assert [r["expr"] for r in reloaded.elites()] == [r["expr"] for r in arch.elites()]
        s1, s2 = arch.summary(), reloaded.summary()
        assert s1["n_cells_filled"] == s2["n_cells_filled"] == 2
        assert s1["total_seen"] == s2["total_seen"] == 4
        assert s1["arms"] == s2["arms"]
        assert s1["cells"] == s2["cells"]
        elite = next(r for r in reloaded.elites() if r["cell_id"] == "5d|mid|clean")
        assert elite["history_count"] == 2
        assert elite["replaced_count"] == 1
        # further add on reloaded archive continues counts
        res = reloaded.add(_by_cell("5d|mid|clean", seed=4, train_icir=1.2))
        assert res["accepted"] and res["replaced"]
        assert reloaded.summary()["total_seen"] == 5
        assert reloaded.elites()[0]["history_count"] == 3
    # in-memory archive: save() is a no-op
    mem = NicheArchive()
    mem.bulk_add(records)
    mem.save()
    assert mem.summary()["total_seen"] == 4
    # load() reloads from disk after mutation
    path = workdir / "archive.json"
    arch2 = NicheArchive(path)
    arch2.add(_by_cell("5d|low|mid", seed=9, train_icir=0.3))
    assert arch2.summary()["n_cells_filled"] == 3
    arch2.load()
    assert arch2.summary()["n_cells_filled"] == 2


def test_sample_parents_min_cov_filters_sparse_elites():
    arch = NicheArchive()
    arch.add(_by_cell("20d|low|clean", seed=1, train_icir=1.5, coverage=0.17))
    arch.add(_by_cell("20d|high|clean", seed=2, train_icir=0.6, coverage=0.90))
    arch.add(_by_cell("5d|mid|clean", seed=3, train_icir=0.5, coverage=None))
    picked = arch.sample_parents(3, exploit_ratio=1.0, seed=1, min_cov=0.50)
    covs = [r.get("coverage") for r in picked]
    assert 0.17 not in covs
    assert 0.90 in covs and None in covs
    # Fallback when all elites fall below min_cov
    sparse_only = NicheArchive()
    sparse_only.add(_by_cell("20d|low|clean", seed=4, train_icir=0.8, coverage=0.17))
    assert len(sparse_only.sample_parents(2, min_cov=0.50)) == 1
