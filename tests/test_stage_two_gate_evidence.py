"""stage_two 裁决必须带着它的尺子一起出门（缺陷 OT，docs §70.284）。

背景（修前实测，152 条候选 registry / 245 个 run 目录）
------------------------------------------------------
`StageTwoStats.run` 修前只交 `passed` + `fail_reasons`（裸 token，例如
`"train_ic"`），判过的**那个数**与**当时那一版门槛**一个都不在返回值里：

- `extra` 只有 `_corr_extra` 与双尺子/`n_days` 的跳过清单；
- `submit.py` 因此只能把 `{"passed", "fail_reasons"}` 写进
  `payload["delivery_check"]["stage_two"]`（stage_one 早有 `extra`，这一档没有）；
- 失败分支也没把读数并进 registry（`metrics_patch` 只带 `engine_gate`）；
- 于是 `promotion_fail_reasons` 里 20 条 reason 混了**三种格式**
  （13 条裸 token / 6 条 `name=value(thr x)` / 1 条 `engine_gate.x<y`），
  **0 条**带门槛快照；拿今天的门槛复算，2/20 与记录自己的数**对不上**
  （`a20_turnvol_yoy_cpxnp_tri_5d` 记 `train_ic` 而记录里 `train_ic=0.037089`
  高于今门槛 0.025）——它当时是按更高的一版门槛判的，而那一版没留下来。

本文件锁定六个不变式
--------------------
1. 通过态与失败态**都**下发 `gate_numbers`，键集合逐字等于 `STAGE_TWO_CRITERIA`；
2. 每条判据记录带 `value` / `threshold` / `op` / `measured`（三态不许坍缩成 0.0）；
3. 未测到 ⇒ `value is None` 且 `measured is False`；判据未启用 ⇒ `threshold is None`
   且 `disabled is True`（「没测」与「没启用」不是同一件事）；
4. `fail_reasons` 里的**每个** token 都能在 `gate_numbers` 里找到归宿——要么它自己
   是一条判据名，要么它是某条判据的 `sub_reasons`（保留比那层的四条子理由）；
5. 第二份实现（`scripts/audit_promotion_consistency.py`）必须逐个声明怎么复现
   每条判据，漏一个就拒绝运行（`_criteria_gap()` → 退出码 2）；
6. `submit.py` 把 `extra` 写进 payload、把 `gate_numbers` 并进失败分支的
   `metrics_patch`（结构锁）。
"""

from __future__ import annotations

import importlib.util
import inspect
from dataclasses import replace
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery_checker import (
    STAGE_TWO_CRITERIA,
    DeliveryChecker,
    StageTwoStats,
)
from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

ROOT = Path(__file__).resolve().parents[1]

# 其余判据全部达标，以便任何 fail_reason 都只来自被点名的那个量。
TRAIN_GOOD: dict = {
    "ic": 0.040,
    "icir": 0.40,
    "n_days": 480,
    "winsorized_abs_ic_decay": 0.020,
    "mls_fmb": {"mean_rho": 0.35},
    "quantile_portfolio": {"tradable_depth_excess": {"k20": 0.08}},
}
VAL_GOOD: dict = {"ic": 0.030, "val_long_excess": 0.020, "n_days": 240}
SIM_GOOD: dict = {"max_abs_corr": 0.10, "top_neighbors": [{"name": "x", "corr": 0.10}]}


def _checker(**prod_overrides) -> DeliveryChecker:
    base = DeliveryCriteria.defaults()
    return DeliveryChecker(replace(base, production=replace(base.production, **prod_overrides)))


def _run(train=None, val=None, sim=None, **prod_overrides):
    chk = _checker(**prod_overrides)
    return chk.stage_two(
        dict(train if train is not None else TRAIN_GOOD),
        dict(val if val is not None else VAL_GOOD),
        dict(sim if sim is not None else SIM_GOOD),
    )


def _sub_tokens(extra: dict) -> set[str]:
    """`gate_numbers` 里所有 `sub_reasons` 的 token（保留比那层的子理由）。"""
    out: set[str] = set()
    for rec in (extra.get("gate_numbers") or {}).values():
        for tok in rec.get("sub_reasons") or ():
            out.add(str(tok))
    return out


# ── 1. 两态都下发完整判据表 ──────────────────────────────────────────


def test_pass_path_carries_every_criterion():
    res = _run()
    assert res.passed is True, res.fail_reasons
    gate = res.extra["gate_numbers"]
    assert set(gate) == set(STAGE_TWO_CRITERIA)


def test_fail_path_carries_every_criterion():
    res = _run(train={"ic": 0.001, "icir": 0.01, "n_days": 60}, val={"ic": 0.0005})
    assert res.passed is False
    gate = res.extra["gate_numbers"]
    assert set(gate) == set(STAGE_TWO_CRITERIA)


def test_every_record_has_the_four_fields():
    gate = _run().extra["gate_numbers"]
    for name, rec in gate.items():
        assert set(rec) >= {"value", "threshold", "op", "measured"}, name
        assert rec["op"] in {"abs_ge", "ge", "le", "lt"}, name
        assert isinstance(rec["measured"], bool), name


def test_thresholds_match_the_criteria_actually_used():
    """快照里的门槛必须就是这一版 `ProductionCriteria` 生效的值。"""
    p = DeliveryCriteria.defaults().production
    gate = _run().extra["gate_numbers"]
    assert gate["train_ic"]["threshold"] == pytest.approx(float(p.min_train_abs_ic))
    assert gate["train_icir"]["threshold"] == pytest.approx(float(p.min_train_icir))
    assert gate["val_ic"]["threshold"] == pytest.approx(float(p.min_val_abs_ic))
    assert gate["val_retention"]["threshold"] == pytest.approx(float(p.min_val_ic_retention))
    assert gate["winsorized_abs_ic_decay"]["threshold"] == pytest.approx(
        float(p.max_winsorized_abs_ic_decay)
    )
    assert gate["max_cs_corr"]["threshold"] == pytest.approx(float(p.max_abs_corr))


# ── 2. 三态：没测到 ≠ 0.0，没启用 ≠ 阈值很小 ─────────────────────────


def test_unmeasured_ic_is_none_not_zero():
    res = _run(train={"icir": 0.40}, val={"ic": 0.030})
    rec = res.extra["gate_numbers"]["train_ic"]
    assert rec["value"] is None
    assert rec["measured"] is False
    assert "train_ic" in res.fail_reasons


def test_nan_ic_is_not_a_reading():
    res = _run(train={"ic": float("nan"), "icir": 0.40}, val={"ic": 0.030})
    rec = res.extra["gate_numbers"]["train_ic"]
    assert rec["value"] is None and rec["measured"] is False


def test_disabled_criteria_are_marked_not_just_absent():
    # 默认 spec 的 `min_eval_days` 是 None ⇒ 这条判据这次没启用，不是门槛 0。
    gate = _run().extra["gate_numbers"]
    assert gate["n_days"]["threshold"] is None
    assert gate["n_days"]["disabled"] is True
    # 但读数照样记下来（今天的样本量仍是有信息量的）。
    assert gate["n_days"]["value"] == 480

    gate2 = _run(min_mean_rho=None, min_k20=None).extra["gate_numbers"]
    assert gate2["mean_rho"]["disabled"] is True
    assert gate2["k20"]["disabled"] is True


def test_n_days_reason_and_record_agree():
    res = _run(min_eval_days=240, train={**TRAIN_GOOD, "n_days": 60})
    assert res.passed is False
    reason = [r for r in res.fail_reasons if r.startswith("n_days=")]
    assert len(reason) == 1, res.fail_reasons
    rec = res.extra["gate_numbers"]["n_days"]
    assert rec["value"] == 60
    assert rec["threshold"] == 240
    assert rec["std_error_ratio"] == pytest.approx(2.0)


# ── 3. 每个 token 都有归宿（唯一逻辑源）──────────────────────────────


_CASES = {
    "train_ic_absent": ({"icir": 0.40}, VAL_GOOD, SIM_GOOD, {}),
    "train_icir_low": ({"ic": 0.04, "icir": 0.01}, VAL_GOOD, SIM_GOOD, {}),
    "val_ic_low": (TRAIN_GOOD, {"ic": 0.001, "n_days": 240}, SIM_GOOD, {}),
    "val_ic_missing": (TRAIN_GOOD, {"n_days": 240}, SIM_GOOD, {}),
    "val_sign_flip": (TRAIN_GOOD, {"ic": -0.030, "n_days": 240}, SIM_GOOD, {}),
    "val_retention_low": (TRAIN_GOOD, {"ic": 0.005, "n_days": 240}, SIM_GOOD, {}),
    "val_long_excess_low": (
        TRAIN_GOOD,
        {"ic": 0.030, "val_long_excess": -0.01, "n_days": 240},
        SIM_GOOD,
        {},
    ),
    "winsor_high": (
        {**TRAIN_GOOD, "winsorized_abs_ic_decay": 0.5},
        VAL_GOOD,
        SIM_GOOD,
        {},
    ),
    "corr_high": (TRAIN_GOOD, VAL_GOOD, {"max_abs_corr": 0.45}, {}),
    "corr_unusable": (TRAIN_GOOD, VAL_GOOD, {"max_abs_corr": "abc"}, {}),
    "rho_low": (
        {**TRAIN_GOOD, "mls_fmb": {"mean_rho": -0.1}},
        VAL_GOOD,
        SIM_GOOD,
        {},
    ),
    "k20_low": (
        {**TRAIN_GOOD, "quantile_portfolio": {"tradable_depth_excess": {"k20": -0.5}}},
        VAL_GOOD,
        SIM_GOOD,
        {},
    ),
    "n_days_low": ({**TRAIN_GOOD, "n_days": 60}, VAL_GOOD, SIM_GOOD, {"min_eval_days": 240}),
    "all_good": (TRAIN_GOOD, VAL_GOOD, SIM_GOOD, {}),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_every_reason_token_is_answerable_from_gate_numbers(case):
    train, val, sim, overrides = _CASES[case]
    res = _run(train, val, sim, **overrides)
    gate = res.extra["gate_numbers"]
    subs = _sub_tokens(res.extra)
    for token in res.fail_reasons:
        head = str(token).split("=", 1)[0]
        assert head in gate or head in subs, (case, token, sorted(gate), sorted(subs))


def test_failing_case_actually_fails():
    """上一条的正向对照：矩阵里除 all_good 外必须真的被拦。"""
    for case, (train, val, sim, overrides) in _CASES.items():
        res = _run(train, val, sim, **overrides)
        if case == "all_good":
            assert res.passed is True, res.fail_reasons
        else:
            assert res.passed is False, case


# ── 4. 子阶段证据不许在合并时丢掉（纪律 386）────────────────────────


def test_retention_child_evidence_is_uploaded():
    extra = _run().extra
    assert extra["val_retention"] == pytest.approx(0.75)
    assert extra["val_n_days"] == 240
    assert extra["min_val_ic_retention"] == pytest.approx(
        float(DeliveryCriteria.defaults().production.min_val_ic_retention)
    )


def test_retention_record_carries_its_sub_reasons():
    res = _run(val={"ic": 0.005, "n_days": 240})
    rec = res.extra["gate_numbers"]["val_retention"]
    assert rec["measured"] is True
    assert rec["sub_reasons"] == ["val_retention"]
    assert rec["value"] == pytest.approx(0.125)


def test_corr_unmeasured_is_flagged_not_zeroed():
    res = _run(sim={})
    rec = res.extra["gate_numbers"]["max_cs_corr"]
    assert rec["value"] is None
    assert rec["measured"] is False
    assert rec["unmeasured_reason"] == "key_absent"


# ── 5. 第二份实现必须覆盖同一个判据集合 ─────────────────────────────


def _load_audit_module():
    path = ROOT / "scripts" / "audit_promotion_consistency.py"
    spec = importlib.util.spec_from_file_location("_audit_promotion_consistency", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_audit_script_covers_every_criterion():
    mod = _load_audit_module()
    assert set(mod._CRITERION_SOURCE) == set(STAGE_TWO_CRITERIA)
    assert mod._criteria_gap() == []


def test_audit_script_refuses_to_run_when_a_criterion_is_uncovered():
    mod = _load_audit_module()
    patched = {k: v for k, v in mod._CRITERION_SOURCE.items() if k != "n_days"}
    mod._CRITERION_SOURCE = patched
    assert mod._criteria_gap() == ["n_days"]
    src = inspect.getsource(mod.main)
    assert "if gap:" in src and "return 2" in src


def test_audit_script_recomputes_retention_instead_of_reading_it():
    """存档的 `val_ic_retention` 是派生值；门比的是 |val_ic|/|train_ic|（纪律 384）。"""
    mod = _load_audit_module()
    src = inspect.getsource(mod.main)
    assert 'vals["min_val_ic_retention"] = ratio' in src
    assert 'kind == "ge"' not in src  # 守卫：不做别处已经做过的重算分支
    assert mod._CRITERION_SOURCE["val_retention"] == "derived"


# ── 6. submit.py 结构锁 ──────────────────────────────────────────────


def test_submit_persists_stage_two_extra():
    src = (ROOT / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py").read_text(
        encoding="utf-8"
    )
    assert src.count('"extra": stage_two_extra') == 1
    assert '"stage_two_gate": stage_two_gate' in src
    assert "metrics_patch=_st2_patch" in src
    # 失败分支必须同时落 reasons 与读数，缺一半就又回到「结论无尺子」。
    assert "fail_reasons=stage_two_reasons," in src


def test_stage_two_criteria_matches_the_class():
    """清单只能是 `StageTwoStats` 真正会判的那批名字（少一个就漏记）。"""
    assert len(STAGE_TWO_CRITERIA) == len(set(STAGE_TWO_CRITERIA))
    gate = StageTwoStats(DeliveryCriteria.defaults()).run(
        {"train_metrics": TRAIN_GOOD, "val_metrics": VAL_GOOD, "similarity": SIM_GOOD}
    ).extra["gate_numbers"]
    assert set(gate) == set(STAGE_TWO_CRITERIA)
