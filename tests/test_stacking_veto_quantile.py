# -*- coding: utf-8 -*-
"""缺陷 OB（docs §70.267）：DT 否决切点的三态与并列名次。

修前三处病：`nan`/`inf`/`bool` 通过 `isinstance((int, float))` 门槛、
`nan` 进 `sorted` 把切点交给输入顺序、并列值没有 tie-break。
这里把「哪些值是读数」「切点落在谁身上」「换顺序结果变不变」
和两处结构锁（不许复活裸 isinstance、判定依据必须随判定产出）都钉住。
"""
from __future__ import annotations

import ast
import math
import random
from pathlib import Path

import pytest

from alphaagent.factor.stacking import veto

ROOT = Path(__file__).resolve().parents[1]


def _rows(pairs, freq="weekly"):
    return [{"factor": name, "freq": freq, "excess_annual": value} for name, value in pairs]


def _base_pairs():
    """10 个真读数，从好到差；`ok9` 是最差的 −0.20。"""
    vals = [0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00, -0.05, -0.10, -0.20]
    return [(f"ok{i}", v) for i, v in enumerate(vals)]


# ── 一、三态读值 ────────────────────────────────────────────────────────


@pytest.mark.parametrize("value,expected", [
    (0.12, 0.12),
    (0.0, 0.0),          # 真零是读数，不是缺失
    (-0.2, -0.2),
    (3, 3.0),            # int 也是读数
    (float("nan"), None),
    (float("inf"), None),
    (-float("inf"), None),
    (None, None),
    (True, None),        # bool 是 int 的实例，但不是读数
    (False, None),
    ("0.1", None),
    ([], None),
])
def test_sortable_value_three_state(value, expected):
    got = veto._sortable_value(value)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)
        assert math.isfinite(got)


# ── 二、缺值不占名次（修前 nan 会挤进切点）────────────────────────────


def test_missing_values_never_take_a_slot():
    pairs = _base_pairs() + [("nanA", float("nan")), ("nanB", float("inf")), ("boolC", True)]
    diag = veto.veto_diagnostics({"rows": _rows(pairs)}, keep_quantile=0.20, freq="weekly")
    assert diag["n_rows"] == 13
    assert diag["n_freq"] == 13
    assert diag["n_usable"] == 10
    assert diag["n_missing"] == 3
    assert set(diag["missing_factors"]) == {"nanA", "nanB", "boolC"}
    # 切点只在有读数的 10 行里算 ⇒ 剔底 2 名，且必须是真读数最差的两名
    assert diag["n_cut"] == 2
    assert {r["factor"] for r in diag["vetoed"]} == {"ok8", "ok9"}
    assert diag["cut_value"] == pytest.approx(-0.10)


def test_build_veto_set_equals_worst_two_readings():
    pairs = _base_pairs() + [("nanA", float("nan"))]
    got = veto.build_veto_set({"rows": _rows(pairs)}, keep_quantile=0.20, freq="weekly")
    assert got == {"ok8", "ok9"}


# ── 三、与输入顺序无关（修前 20 次打乱给出 10 个不同集合）──────────────


def test_result_is_input_order_invariant():
    pairs = _base_pairs() + [("nanA", float("nan")), ("nanB", float("nan"))]
    seen = set()
    for seed in range(20):
        rows = _rows(pairs)
        random.Random(seed).shuffle(rows)
        seen.add(tuple(sorted(veto.build_veto_set({"rows": rows}, keep_quantile=0.20))))
    assert seen == {tuple(sorted({"ok8", "ok9"}))}


def test_ties_broken_by_factor_name():
    """5 个同值 0.10、q=0.40 ⇒ 剔 2 个，名次由因子名定，不由行序定。"""
    pairs = [(f"t{i}", 0.10) for i in range(5)]
    diag = veto.veto_diagnostics({"rows": _rows(pairs)}, keep_quantile=0.40, freq="weekly")
    assert diag["n_cut"] == 2
    assert diag["tie_at_cut"] == 5          # 切点并列行数必须报出来
    assert [r["factor"] for r in diag["vetoed"]] == ["t0", "t1"]
    for seed in range(10):
        rows = _rows(pairs)
        random.Random(seed).shuffle(rows)
        assert veto.build_veto_set({"rows": rows}, keep_quantile=0.40) == {"t0", "t1"}


# ── 四、既有口径一个都没动 ──────────────────────────────────────────────


def test_quantile_floor_and_clamp():
    pairs = [("a", 0.3), ("b", 0.2), ("c", 0.1)]
    # n*q < 1 时至少剔 1 个（规则不许在小池上静默失效）
    assert veto.build_veto_set({"rows": _rows(pairs)}, keep_quantile=0.20) == {"c"}
    # q >= 1 剔全部**有读数**的行，缺值行照样不剔
    rows = _rows(pairs + [("d", float("nan"))])
    assert veto.build_veto_set({"rows": rows}, keep_quantile=1.0) == {"a", "b", "c"}
    # q=0 / None ⇒ 空集，但母体读数照给
    diag = veto.veto_diagnostics({"rows": _rows(pairs)}, keep_quantile=0.0)
    assert diag["n_usable"] == 3 and diag["n_cut"] == 0 and diag["vetoed"] == []
    assert veto.build_veto_set({"rows": _rows(pairs)}, keep_quantile=None) == set()


def test_freq_filter_and_unnamed_rows():
    rows = _rows([("w1", 0.30), ("w2", -0.20)]) + _rows([("m1", -0.90)], freq="monthly")
    rows.append({"freq": "weekly", "excess_annual": -0.99})  # 没有 factor 名
    diag = veto.veto_diagnostics({"rows": rows}, keep_quantile=0.5, freq="weekly")
    assert diag["n_rows"] == 4
    assert diag["n_freq"] == 3          # monthly 不进母体
    assert diag["n_usable"] == 2        # 无名行不算读数
    assert veto.build_veto_set({"rows": rows}, keep_quantile=0.5) == {"w2"}
    # freq=None（--veto-freq all）会把 monthly 放进同一个母体：3 个读数 ⇒ n_cut=1，
    # 切点落在最差的 m1（−0.90），而不是 weekly 那一档的 w2（−0.20）
    assert veto.build_veto_set({"rows": rows}, keep_quantile=0.5, freq=None) == {"m1"}


def test_apply_veto_keeps_unknown_names():
    class E:
        def __init__(self, name):
            self.name = name

    kept, dropped = veto.apply_veto([E("a"), E("b"), E(None)], {"a"})
    assert dropped == ["a"]
    assert [e.name for e in kept] == ["b", None]


def test_finite_only_pool_matches_legacy_algorithm():
    """有限值池上，新旧算法必须给出同一个集合（回归等价性）。"""
    pairs = [(f"f{i}", (i - 7) / 100.0) for i in range(15)]
    rows = _rows(pairs)
    legacy = {r["factor"] for r in sorted(rows, key=lambda r: float(r["excess_annual"]))[:3]}
    assert veto.build_veto_set({"rows": rows}, keep_quantile=0.20) == legacy


# ── 五、结构锁 ──────────────────────────────────────────────────────────


def test_no_bare_isinstance_gate_left():
    """不许复活 `isinstance(r.get(field), (int, float))` 那种门槛（nan 会通过）。"""
    src = (ROOT / "alphaagent/factor/stacking/veto.py").read_text(encoding="utf-8")
    assert "(int, float)) and r.get" not in src
    assert "math.isfinite" in src
    tree = ast.parse(src)
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {"_sortable_value", "veto_diagnostics", "build_veto_set"} <= names


def test_build_veto_set_delegates_to_diagnostics():
    """判定只能有一份实现：`build_veto_set` 必须走 `veto_diagnostics`。"""
    src = (ROOT / "alphaagent/factor/stacking/veto.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "build_veto_set")
    called = {c.func.id for c in ast.walk(fn)
              if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert "veto_diagnostics" in called
    # 也不许在它里面自己再 sorted 一遍
    assert not any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                   and c.func.id == "sorted" for c in ast.walk(fn))


def test_training_script_records_veto_basis():
    """判定依据必须随 report 落盘（纪律 303），且不许自己重算名单。"""
    src = (ROOT / "scripts/train_ml_composite.py").read_text(encoding="utf-8")
    assert "veto_diagnostics(" in src
    assert src.count('"veto": _veto_diag') == 2      # split 与非 split 两条写盘路径
    assert "_veto.build_veto_set(" not in src
