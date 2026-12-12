"""stage_two 双尺子（mean_rho / k20）准入门槛的单元测试。

背景（docs §22.4）
------------------
`StageTwoStats` 此前只判 IC/ICIR/val 保留比/截尾衰减/相关性五类，看不见
**分组单调性**与**深度衰减**。库里已有两把经 200 次随机分半实验验证可迁移
的尺子，却从未进入裁决路径（docs §20.7 断裂点 2）：

- `mean_rho` = `metrics.mls_fmb.mean_rho`（Fama-MacBeth 十分组均值秩相关）；
- `k20`     = `metrics.quantile_portfolio.tradable_depth_excess.k20`（可交易域
              深度曲线第 20 档的样本外年化超额）。

本文件锁定五件事：
1. 两键缺失时**跳过而非拒绝**（lite profile 只算 cross_sectional_core）；
2. 跳过原因写入 `StageResult.extra`，不许静默；
3. 各自独立判定，可以单挂其中一个；
4. 阈值比较用 `<`，恰好等于放行（与其它门槛一致）；
5. `None` = 该尺子不启用，不产生 extra 也不产生 fail_reason。
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from alphaagent.factor.mining.delivery_checker import DeliveryChecker
from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

# 与 test_delivery_checker.GOOD_STAGE2_* 同构：其余六项全部达标，
# 这样任何 fail_reason 都只能来自双尺子本身。
TRAIN_BASE: dict = {"ic": 0.04, "icir": 0.4, "winsorized_abs_ic_decay": 0.02}
VAL_BASE: dict = {"ic": 0.03, "val_long_excess": 0.02, "n_days": 100}
LOW_CORR: dict = {"max_abs_corr": 0.1}


def _train(rho: float | None = None, k20: float | None = None) -> dict:
    """构造带双尺子的 train metrics；None 表示该键缺失。"""
    d = dict(TRAIN_BASE)
    if rho is not None:
        d["mls_fmb"] = {"mean_rho": rho}
    if k20 is not None:
        d["quantile_portfolio"] = {"tradable_depth_excess": {"k20": k20}}
    return d


def _checker(**prod_overrides) -> DeliveryChecker:
    base = DeliveryCriteria.defaults()
    return DeliveryChecker(replace(base, production=replace(base.production, **prod_overrides)))


# ── 1. 默认值来自 dataclass，且是 §19 验证过的平衡点 ─────────────────


def test_default_thresholds_are_the_verified_balance_point():
    """默认 0.20 / 0.0 是 §19 的「拦住坏组、不误杀好组」平衡点。"""
    p = DeliveryCriteria.defaults().production
    assert p.min_mean_rho == 0.20
    assert p.min_k20 == 0.0


def test_research_spec_carries_dual_ruler_keys():
    """三件套之一：默认值必须能经 to_spec_dict 出现在 research_spec 里。"""
    spec = DeliveryCriteria.defaults().to_spec_dict()
    prod = spec["production"]
    assert prod["min_mean_rho"] == 0.20
    assert prod["min_k20"] == 0.0


# ── 2. 双尺子全达标 → 通过，且 extra 记录实际值 ──────────────────────


def test_pass_when_both_rulers_met():
    res = _checker().stage_two(_train(rho=0.35, k20=0.08), VAL_BASE, LOW_CORR)
    assert res.passed is True
    assert res.fail_reasons == []
    assert res.extra["dual_ruler"] == {"mean_rho": 0.35, "k20": 0.08}
    assert res.extra["dual_ruler_skipped"] == []
    assert res.extra["dual_ruler_thresholds"] == {"min_mean_rho": 0.2, "min_k20": 0.0}


# ── 3. 各自独立拒绝 ────────────────────────────────────────────────


def test_mean_rho_below_threshold_rejects():
    res = _checker().stage_two(_train(rho=0.05, k20=0.08), VAL_BASE, LOW_CORR)
    assert res.passed is False
    assert res.fail_reasons == ["mean_rho"]


def test_k20_below_threshold_rejects():
    res = _checker().stage_two(_train(rho=0.35, k20=-0.12), VAL_BASE, LOW_CORR)
    assert res.passed is False
    assert res.fail_reasons == ["k20"]


def test_both_below_gives_two_reasons():
    """§19 的最坏组：rho 低 + k20 负 → OOS −27.23% / 0% 为正 / DD −64.19%。"""
    res = _checker().stage_two(_train(rho=0.05, k20=-0.20), VAL_BASE, LOW_CORR)
    assert res.passed is False
    assert sorted(res.fail_reasons) == ["k20", "mean_rho"]


# ── 4. 缺失跳过而非拒绝（lite profile 路径） ────────────────────────


def test_missing_both_is_skipped_not_rejected():
    """train_screen_lite 只算 cross_sectional_core，两键必不存在 → 不许拒绝。"""
    res = _checker().stage_two(dict(TRAIN_BASE), VAL_BASE, LOW_CORR)
    assert res.passed is True
    assert res.fail_reasons == []
    assert sorted(res.extra["dual_ruler_skipped"]) == ["k20", "mean_rho"]
    assert res.extra["dual_ruler"] == {}


def test_missing_one_checks_the_other():
    """只缺 k20 时 mean_rho 照判——不允许「缺一个就两个都不判」。"""
    res = _checker().stage_two(_train(rho=0.05), VAL_BASE, LOW_CORR)
    assert res.passed is False
    assert res.fail_reasons == ["mean_rho"]
    assert res.extra["dual_ruler_skipped"] == ["k20"]


def test_non_finite_value_counts_as_missing():
    """NaN 与缺失同处理：跳过并记录，不当作 0 去拒绝。"""
    res = _checker().stage_two(_train(rho=float("nan"), k20=0.08), VAL_BASE, LOW_CORR)
    assert res.passed is True
    assert res.extra["dual_ruler_skipped"] == ["mean_rho"]
    assert res.extra["dual_ruler"] == {"k20": 0.08}


# ── 5. 阈值比较用 `<`，恰好等于放行 ─────────────────────────────────


@pytest.mark.parametrize(
    "rho,k20",
    [(0.20, 0.0), (0.20, 0.08), (0.35, 0.0)],
)
def test_exact_threshold_passes(rho, k20):
    res = _checker().stage_two(_train(rho=rho, k20=k20), VAL_BASE, LOW_CORR)
    assert res.passed is True, res.fail_reasons


# ── 6. None = 不启用，不产生任何双尺子副作用 ────────────────────────


def test_none_disables_ruler_without_extra_noise():
    chk = _checker(min_mean_rho=None, min_k20=None)
    res = chk.stage_two(dict(TRAIN_BASE), VAL_BASE, LOW_CORR)
    assert res.passed is True
    # 只是「不产生双尺子噪音」，不是「extra 为空」：缺陷 OT（docs §70.284）之后
    # `gate_numbers` 无条件随结论下发（每条判据的读数+门槛+方向），
    # 双尺子关掉时那两个键仍然不许出现。
    assert "dual_ruler" not in res.extra
    assert "dual_ruler_skipped" not in res.extra
    assert "dual_ruler_thresholds" not in res.extra
    assert res.extra["gate_numbers"]["mean_rho"]["disabled"] is True
    assert res.extra["gate_numbers"]["k20"]["disabled"] is True


def test_none_does_not_even_look_at_the_metric():
    """关掉 mean_rho 后，哪怕指标是灾难性的也不能拦。"""
    chk = _checker(min_mean_rho=None)
    res = chk.stage_two(_train(rho=-0.30, k20=0.08), VAL_BASE, LOW_CORR)
    assert res.passed is True
    assert "mean_rho" not in res.extra["dual_ruler"]


# ── 7. 其余六项门槛不受影响（回归护栏） ─────────────────────────────


@pytest.mark.parametrize(
    "train,val,expected",
    [
        ({**TRAIN_BASE, "ic": 0.01}, VAL_BASE, "train_ic"),
        ({**TRAIN_BASE, "icir": 0.1}, VAL_BASE, "train_icir"),
        (TRAIN_BASE, {**VAL_BASE, "ic": 0.005}, "val_ic"),
        (TRAIN_BASE, {**VAL_BASE, "ic": -0.03}, "val_sign_flip"),
        (TRAIN_BASE, {**VAL_BASE, "val_long_excess": -0.01}, "val_long_excess"),
        ({**TRAIN_BASE, "winsorized_abs_ic_decay": 0.15}, VAL_BASE, "winsorized_abs_ic_decay"),
    ],
)
def test_legacy_gates_still_fire(train, val, expected):
    """加双尺子不能把原有六项检查顶掉。"""
    res = _checker().stage_two(train, val, LOW_CORR)
    assert res.passed is False
    assert expected in res.fail_reasons


def test_correlation_gate_still_fires():
    res = _checker().stage_two(_train(rho=0.35, k20=0.08), VAL_BASE, {"max_abs_corr": 0.5})
    assert res.passed is False
    assert "max_cs_corr" in res.fail_reasons
