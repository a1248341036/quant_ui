# -*- coding: utf-8 -*-
"""存量 similarity 体检：把「一条都没测到」与「全部测到且都是 0」分开（缺陷 PI，§70.299）。

`scripts/orthogonality_parity_audit.py` 的 `stored_similarity_audit` 修前三处病：

1. `all_zero` 用 `(v or 0) == 0` 读——`None` / 缺键 / `False` 全被折成 0 ⇒「一条都没测到」
   与「全部测到且都是 0」同形；空库更直接 `all([]) == True`。
2. `note` 是**硬编码结论**（「存量 similarity 恒 0 / 该判据对存量失效」），与读数无关地落盘：
   盘上三份报告 `all_zero=False`（n=3/35/35）都带着这句，真实候选库 137/152 测到正相关
   （p50 0.3573）也照样印。
3. 没有分母，读不出「几成存量可作 corr 判决依据」。

本文件钉住修后的四条：三态判决、结论随计数走（纪律 420）、分母必报、读点只走
`delivery_checker.corr_readout`（纪律 398）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "orthogonality_parity_audit.py"


def _load():
    spec = importlib.util.spec_from_file_location("_orthogonality_parity_audit", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


def _entry(value, *, basis="sample_row_ids", kind="cross_sectional_pearson_mean",
           neighbors=None, extra=None, n_compared=1000):
    """构造一条 similarity 记录。

    `n_compared` 缺省给 1000 ⇒ 这是**一次测量**（`0.0` 也合法）。传 `None` 表示
    产出方没留分母 ⇒ 若值恰是 `0.0` 且邻居清单为空，`corr_readout` 会把它判成
    存量哨兵（§70.288）。
    """
    sim = {"kind": kind, "basis": basis, "max_abs_corr": value,
           "top_neighbors": [] if neighbors is None else neighbors}
    if n_compared is not None:
        sim["n_compared"] = n_compared
    if extra:
        sim.update(extra)
    return {"factor_id": "x", "expr": "a+b", "similarity": sim}


# ─────────────────────── 1. 三态判决 ───────────────────────

def test_all_measured_zero_is_true(mod):
    reg = {f"f{i}": _entry(0.0) for i in range(3)}
    out = mod.stored_similarity_readout(reg)
    assert out["n"] == 3
    assert out["n_measured"] == 3
    assert out["measured_all_zero"] is True
    assert out["measured_min"] == 0.0 and out["measured_p50"] == 0.0


def test_any_positive_measured_is_false(mod):
    reg = {"a": _entry(0.0), "b": _entry(0.3125)}
    out = mod.stored_similarity_readout(reg)
    assert out["measured_all_zero"] is False
    assert out["measured_p50"] == pytest.approx(0.15625)


def test_nothing_measured_is_none_not_true(mod):
    """修前这里印 True（`None or 0 == 0`）——「一条都没测到」被印成「全是 0」。"""
    reg = {f"f{i}": _entry(None) for i in range(3)}
    out = mod.stored_similarity_readout(reg)
    assert out["n"] == 3
    assert out["n_measured"] == 0
    assert out["n_unmeasured"] == 3
    assert out["measured_all_zero"] is None
    assert out["measured_min"] is None and out["measured_p50"] is None


def test_empty_registry_is_none_not_true(mod):
    """空库：`all([]) == True` 曾把「没东西可看」印成「全是 0」。"""
    out = mod.stored_similarity_readout({})
    assert out["n"] == 0
    assert out["measured_all_zero"] is None
    assert out["declared_all_zero"] is True     # 旧口径的读数留档，不再当结论
    assert "空库" in out["note"]


def test_declared_all_zero_keeps_old_formula_for_traceability(mod):
    reg = {"a": _entry(0.0), "b": _entry(None, n_compared=None)}
    out = mod.stored_similarity_readout(reg)
    assert out["measured_all_zero"] is True     # 测到的那个是 0
    assert out["declared_all_zero"] is True     # 旧式仍折成 0，两者在这格一致
    reg2 = {"a": _entry(0.4), "b": _entry(None, n_compared=None)}
    out2 = mod.stored_similarity_readout(reg2)
    assert out2["measured_all_zero"] is False
    assert out2["declared_all_zero"] is False


def test_missing_similarity_dict_counts_as_unmeasured(mod):
    reg = {"a": {"factor_id": "a"}, "b": _entry(0.2)}
    out = mod.stored_similarity_readout(reg)
    assert out["n"] == 2 and out["n_measured"] == 1
    assert out["unmeasured_reasons"] == {"key_absent": 1}


def test_non_dict_entries_are_skipped(mod):
    out = mod.stored_similarity_readout({"a": _entry(0.1), "b": "broken"})
    assert out["n"] == 1


def test_legacy_zero_sentinel_is_unmeasured_not_zero(mod):
    """存量哨兵（键在、0.0、无分母、无邻居）不是一次测量（§70.288 / corr_readout）。"""
    reg = {"a": _entry(0.0, n_compared=None), "b": _entry(0.0, n_compared=None)}
    out = mod.stored_similarity_readout(reg)
    assert out["n_measured"] == 0
    assert out["measured_all_zero"] is None
    assert out["unmeasured_reasons"] == {"legacy_zero_sentinel_no_neighbor": 2}
    assert out["pairs"][0]["stored_max_abs_corr"] == 0.0     # 声明值留档
    assert out["pairs"][0]["stored_measured"] is False


def test_sentinel_with_denominator_is_a_real_measurement(mod):
    reg = {"a": _entry(0.0, extra={"n_compared": 85678})}
    out = mod.stored_similarity_readout(reg)
    assert out["n_measured"] == 1
    assert out["measured_all_zero"] is True


def test_bool_value_is_not_a_reading(mod):
    reg = {"a": _entry(True), "b": _entry(0.3)}
    out = mod.stored_similarity_readout(reg)
    assert out["n_measured"] == 1
    assert out["unmeasured_reasons"] == {"value_not_numeric": 1}


# ─────────────────────── 2. 结论随计数走（纪律 420）───────────────────────

def test_note_never_claims_all_zero_when_measured_positive(mod):
    """修前：无论读数如何，note 都写「存量 similarity 恒 0」。"""
    reg = {f"f{i}": _entry(0.3 + i * 0.01) for i in range(4)}
    note = mod.stored_similarity_readout(reg)["note"]
    assert "恒 0" not in note
    assert "可用" in note
    assert "4/4" in note


def test_note_states_unmeasured_reason_when_nothing_measured(mod):
    reg = {"a": _entry(None, n_compared=None), "b": {"factor_id": "b"}}
    note = mod.stored_similarity_readout(reg)["note"]
    assert "都没测到" in note
    assert "不能作为重筛" in note
    assert "value_missing=1" in note and "key_absent=1" in note


def test_note_reports_the_unmeasured_subset_not_everything(mod):
    reg = {"a": _entry(0.4), "b": _entry(None, n_compared=None)}
    out = mod.stored_similarity_readout(reg)
    assert out["n"] == 2 and out["n_measured"] == 1 and out["n_unmeasured"] == 1
    assert "1/2" in out["note"]
    assert "legacy" not in out["note"]      # 这里没有哨兵，别抄别人的理由


# ─────────────────────── 3. 分母与出处 ───────────────────────

def test_denominators_are_named(mod):
    out = mod.stored_similarity_readout({"a": _entry(0.1)})
    assert out["basis"] == mod.STORED_SIM_BASIS == "entries_in_registry"
    assert out["measured_basis"] == "entries_with_measured_max_abs_corr"
    assert out["n"] == out["n_measured"] + out["n_unmeasured"] == 1


def test_pairs_carry_per_record_provenance(mod):
    out = mod.stored_similarity_readout({"a": _entry(0.4012)})
    row = out["pairs"][0]
    assert row["factor_id"] == "a"
    assert row["stored_value"] == pytest.approx(0.4012)
    assert row["stored_measured"] is True
    assert row["stored_unmeasured_reason"] is None
    assert row["stored_basis"] == "sample_row_ids"


def test_bases_collected(mod):
    reg = {"a": _entry(0.1, basis="sample_row_ids"), "b": _entry(0.2, basis="other")}
    assert mod.stored_similarity_readout(reg)["bases"] == ["other", "sample_row_ids"]


# ─────────────────────── 4. 源码结构锁 ───────────────────────

def test_readout_delegates_to_single_implementation(mod):
    import inspect
    src = inspect.getsource(mod.stored_similarity_readout)
    assert "corr_readout" in src
    # 不许自己再判 0.0 / None（第二份实现就是第二套口径）
    assert "max_abs_corr" not in src.replace("stored_max_abs_corr", "")


def test_script_has_no_all_zero_boolean_any_more(mod):
    text = _SCRIPT.read_text(encoding="utf-8")
    assert '"all_zero"' not in text
    assert "measured_all_zero" in text


def test_hardcoded_note_is_gone(mod):
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "候选入库时正式库为空" not in text
    assert "该判据对存量失效" not in text.split("def _stored_note")[0]
