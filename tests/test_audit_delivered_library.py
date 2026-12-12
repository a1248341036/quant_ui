"""正式库体检工具的三处读侧（缺陷 OX，docs §70.288）。

`scripts/audit_delivered_library.py` 是 `max_abs_corr` 的**第三处读点**，也是
「撤销正式库成员」这个不可逆动作的唯一入口。修前它有两处硬病：

1. 相关性那一格直接 `entry["similarity"]`，把修前哨兵
   `{"max_abs_corr": 0.0, "top_neighbors": []}` 读成「测过、且是 0.0」——
   也就是分布里最好的一格。真实语料里 `m_comb_skew_std_kurt120_volg` 的正式库那份
   就是这个哨兵，而它的真值 **0.396096** 躺在候选池同一因子的记录里（离正式门
   0.40 只差 0.0039）。
2. 判据清单只有 8 行，`n_days` / `val_sign_flip` 一次都没查过，没有 §70.284 那种
   `_criteria_gap()` 一致性闸门，却照样印「结论：合格 N 个」。

这套测试钉住修后的四条：读数跨来源但自报出处、没测到不撤销、判据覆盖缺口拒跑、
保留比现算（纪律 384）。
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery.delivery_checker import STAGE_TWO_CRITERIA

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "audit_delivered_library.py"


def _load():
    spec = importlib.util.spec_from_file_location("_audit_delivered_library", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


@pytest.fixture(scope="module")
def prod():
    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

    return DeliveryCriteria.defaults().production


# 修前哨兵的形状（真实语料 15/152 条候选 + 1/2 条正式库成员就是这个）
_SENTINEL = {
    "kind": "cross_sectional_pearson_mean",
    "basis": "sample_row_ids",
    "max_abs_corr": 0.0,
    "top_neighbors": [],
}
_MEASURED = {
    "kind": "cross_sectional_pearson_mean",
    "basis": "sample_row_ids",
    "max_abs_corr": 0.39609629791842216,
    "top_neighbors": [{"factor_id": "funda_ocfps_x_price_blend3p_cd5_ema3"}],
    "n_sample_rows": 85678,
}


def _metrics(**over):
    """一条「除了相关性以外全部达标」的指标块。"""
    m = {
        "train_ic": 0.067045,
        "train_icir": 0.876519,
        "val_ic": 0.044051,
        "val_long_excess": 0.10,
        "winsorized_abs_ic_decay": 0.10,
        "mls_fmb": {"mean_rho": 0.33},
        "quantile_portfolio": {"tradable_depth_excess": {"k20": 0.073}},
        "n_days": 60,
        "engine_gate": {"excess_annual": 0.10, "max_drawdown": -0.10, "excess_sharpe": 1.0},
    }
    m.update(over)
    return m


_GATE_OFF = {
    "min_excess_annual": None,
    "max_drawdown": None,
    "min_excess_sharpe": None,
    "enforce_nav_gates": True,
}


# ── 1. 判据清单：与 STAGE_TWO_CRITERIA 逐条对齐 ──────────────────────


def test_criteria_source_covers_every_stage_two_criterion(mod):
    assert set(mod._CRITERION_SOURCE) == set(STAGE_TWO_CRITERIA)
    assert mod._criteria_gap() == []


def test_gap_names_the_missing_criterion(mod):
    """少一条就必须点名——「不可见」是这个缺陷最贵的部分。"""
    patched = {k: v for k, v in mod._CRITERION_SOURCE.items() if k != "n_days"}
    original = mod._CRITERION_SOURCE
    mod._CRITERION_SOURCE = patched
    try:
        assert mod._criteria_gap() == ["n_days"]
    finally:
        mod._CRITERION_SOURCE = original


def test_main_refuses_revoke_when_coverage_gap(mod):
    """缺口非空 + `--revoke` ⇒ `return 2`，不许在清单不全时做不可逆动作。"""
    src = inspect.getsource(mod.main)
    assert "if gap and args.revoke:" in src
    assert "return 2" in src


def test_stage_one_extra_declares_sign_flip(mod):
    """`val_sign_flip` 不在 STAGE_TWO_CRITERIA 里，但同样是「判据」，必须声明。"""
    assert "val_sign_flip" in mod._STAGE_ONE_EXTRA
    src = inspect.getsource(mod.audit_member)
    assert "val_sign_flip" in src


# ── 2. 相关性读数：跨来源但自报出处 ─────────────────────────────────


def test_corr_prefers_candidate_when_delivered_is_the_sentinel(mod):
    ro, src = mod._corr_readout_pair({"similarity": _SENTINEL}, {"similarity": _MEASURED})
    assert src == "candidate"
    assert ro["measured"] is True
    assert ro["value"] == pytest.approx(0.39609629791842216, abs=1e-12)


def test_corr_prefers_delivered_when_both_measured(mod):
    """交付口径以交付时落盘为准（§70.28 定调未改）——两个都测到时用正式库那份。"""
    deliv = dict(_MEASURED, max_abs_corr=0.39953800105726994)
    ro, src = mod._corr_readout_pair({"similarity": deliv}, {"similarity": _MEASURED})
    assert src == "delivered"
    assert ro["value"] == pytest.approx(0.39953800105726994, abs=1e-12)


def test_corr_returns_unmeasured_when_both_are_sentinels(mod):
    ro, src = mod._corr_readout_pair({"similarity": _SENTINEL}, {"similarity": _SENTINEL})
    assert src is None
    assert ro["measured"] is False


def test_corr_returns_unmeasured_when_no_similarity_at_all(mod):
    ro, src = mod._corr_readout_pair({}, {})
    assert src is None
    assert ro["measured"] is False


def test_sentinel_no_longer_reads_as_the_best_cell(mod, prod):
    """核心回归：哨兵 + 候选池真值 ⇒ 工具输出的读数必须是 0.3961，不是 0.0。"""
    d = mod.audit_member(
        "m_comb_skew_std_kurt120_volg",
        {"metrics": _metrics(), "similarity": _SENTINEL},
        {"metrics": _metrics(), "similarity": _MEASURED},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["max_cs_corr_measured"] is True
    assert d["max_cs_corr"] == pytest.approx(0.3961, abs=1e-4)
    assert d["max_cs_corr_src"] == "candidate"
    # 0.3961 < 0.40 ⇒ 裁决不变（放行），但读数与出处都在
    assert d["passed"] is True
    assert d["judged"] is True


def test_corr_above_threshold_uses_the_real_value(mod, prod):
    """真值越过 0.40 就必须拒——修前那个哨兵会静默放行。"""
    measured = dict(_MEASURED, max_abs_corr=0.4115)
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(), "similarity": _SENTINEL},
        {"metrics": _metrics(), "similarity": measured},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["max_cs_corr_src"] == "candidate"
    assert any(r.startswith("max_cs_corr=") for r in d["st2"])
    assert d["passed"] is False


# ── 3. 未测到 ≠ 不合格（撤销是不可逆动作）───────────────────────────


def test_unmeasured_corr_blocks_the_verdict_but_not_a_revoke(mod, prod):
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(), "similarity": _SENTINEL},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["passed"] is True  # 不改裁决
    assert d["judged"] is False  # 但也不给「合格」结论
    assert any(n.startswith("max_cs_corr 未测到") for n in d["notes"])
    assert d["max_cs_corr"] is None
    assert d["max_cs_corr_src"] is None
    # 未测到不进撤销名单
    src = inspect.getsource(mod.main)
    assert 'bad = [d for d in verdicts if not d["passed"]]' in src


def test_n_days_note_is_not_a_critical_gap(mod, prod):
    """`n_days` 那条「只记录」不算缺口——`min_eval_days=None` 是口径，不是缺测。"""
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert any(n.startswith("n_days=") for n in d["notes"])
    assert d["judged"] is True


def test_main_splits_the_conclusion_three_ways(mod):
    src = inspect.getsource(mod.main)
    assert "未测到 {len(unjudged)} 个（不作结论）" in src


# ── 4. val 保留比：现算优先，读不到才回落存档值（纪律 384）───────────


def test_retention_is_recomputed_not_read(mod, prod):
    """存档值 0.657000 与现算 0.657036 不同；门必须比现算的那个。"""
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(val_ic_retention=0.657000), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["val_retention_src"] == "recomputed"
    assert d["val_retention"] == pytest.approx(0.044051 / 0.067045, abs=1e-12)
    assert d["val_retention"] != pytest.approx(0.657000, abs=1e-9)


def test_retention_falls_back_to_archived_with_a_marker(mod, prod):
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(train_ic=None, val_ic=None, val_ic_retention=0.62),
         "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["val_retention_src"] == "archived"
    assert d["val_retention"] == pytest.approx(0.62)


def test_retention_unmeasurable_is_not_a_zero(mod, prod):
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(train_ic=None, val_ic=None), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["val_retention"] is None
    assert d["val_retention_src"] is None
    assert any(r.startswith("val_retention=None") for r in d["st2"])


def test_near_zero_train_ic_does_not_produce_a_huge_ratio(mod, prod):
    """近零分母走助手的 `None`，不返回天文数字（那是「没测到」的另一种写法）。"""
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(train_ic=1e-15, val_ic=0.04), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["val_retention"] is None


# ── 5. val_sign_flip：修前一次都没查过 ──────────────────────────────


@pytest.mark.parametrize(
    "train_ic,val_ic,flipped",
    [(0.05, 0.04, False), (-0.05, -0.04, False), (0.05, -0.04, True), (-0.05, 0.04, True)],
)
def test_sign_flip_detection(mod, prod, train_ic, val_ic, flipped):
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(train_ic=train_ic, val_ic=val_ic), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    hit = any(r.startswith("val_sign_flip") for r in d["st2"])
    assert hit is flipped


# ── 6. 指标读哪一层：三种存量格式都要能读出数（不许假阳性）───────────


def test_ingest_metrics_only_member_is_not_read_as_empty(mod, prod):
    """老成员 B/C 的指标只在 `ingest_metrics` 里；读空会被判成一堆 None = 假阳性。"""
    d = mod.audit_member(
        "s4_turn8_short_w",
        {"ingest_metrics": _metrics(), "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["passed"] is True
    assert d["metrics"]["train_ic"] == pytest.approx(0.067045)


def test_candidate_metrics_fill_gaps_but_delivered_wins(mod, prod):
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(train_ic=0.05), "similarity": _MEASURED},
        {"metrics": _metrics(train_ic=0.99, train_icir=0.5)},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["metrics"]["train_ic"] == pytest.approx(0.05)  # 正式库那份优先
    assert d["metrics"]["train_icir"] == pytest.approx(0.876519)  # 只补缺失的叶子


# ── 7. 引擎裁决缺失是硬失败（交付资格不成立）───────────────────────


def test_missing_engine_gate_is_a_hard_failure(mod, prod):
    d = mod.audit_member(
        "x",
        {"metrics": {k: v for k, v in _metrics().items() if k != "engine_gate"},
         "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["passed"] is False
    assert any(r.startswith("engine_gate_missing") for r in d["fails"])


def test_disabled_nav_gate_is_not_a_failure(mod, prod):
    """三个净值阈值都是 `None` 时只记录；不拿脚本默认值冒充生效口径。"""
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(engine_gate={"excess_annual": -0.5, "max_drawdown": -0.9}),
         "similarity": _MEASURED},
        {},
        prod=prod,
        gate=_GATE_OFF,
    )
    assert d["fails"] == []


def test_numeric_nav_gate_still_bites(mod, prod):
    gate = dict(_GATE_OFF, min_excess_annual=0.03)
    d = mod.audit_member(
        "x",
        {"metrics": _metrics(engine_gate={"excess_annual": -0.112}),
         "similarity": _MEASURED},
        {},
        prod=prod,
        gate=gate,
    )
    assert any("excess_annual" in r for r in d["fails"])
