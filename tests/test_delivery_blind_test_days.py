"""盲测终审的分母与三态理由（缺陷 OQ，docs §70.281）。

修前三件事一起错：
1. `test_metrics["n_days"]`（去重叠后有效天数，`cs_ic_summary` 产出）在 `submit.py` 的
   `test_report` 白名单里被丢掉 ⇒ 那条「唯一诚实样本外」的 IC **没有分母**：
   日志、payload、registry 三处都没有；
2. 空窗（`n_days == 0`，面板非空但因子值全 NaN）与评估崩溃（`test_metrics = {}`）
   共用 `blind_test_ic_missing` ⇒ 「基础设施坏了」被写成「因子没有 IC」；
3. `BlindTestStage.run` 返回的 `StageResult` **完全没有 `extra`** ⇒ 285 条失败裁决
   不带任何标定读数。

本文件钉住四件事：`extra` 三键（含分母）在两态都在、空窗/评估失败/缺 IC 三个理由互不代用、
bool 与非有限值不是读数、`or` 式跨量纲回落不存在；外加两条源码结构锁与一条真语料取证。
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery_criteria import BlindTestCriteria, DeliveryCriteria
from alphaagent.factor.mining.delivery_checker import BlindTestStage, DeliveryChecker, day_count_of


@pytest.fixture()
def checker() -> DeliveryChecker:
    return DeliveryChecker(DeliveryCriteria())


# ── 一、分母随读数下发（纪律 347）────────────────────────────────────────────


def test_extra_carries_denominator_on_pass(checker) -> None:
    result = checker.blind_test({"ic": 0.05}, {"ic": 0.03, "n_days": 120})
    assert result.passed is True
    assert result.fail_reasons == []
    assert result.extra["test_n_days"] == 120
    assert result.extra["test_ic"] == pytest.approx(0.03)
    assert result.extra["train_ic"] == pytest.approx(0.05)
    assert result.extra["test_ic_retention"] == pytest.approx(0.6)
    assert result.extra["min_ic_retention"] == pytest.approx(0.50)
    assert result.extra["min_test_abs_ic"] == pytest.approx(0.015)


def test_extra_carries_denominator_on_fail(checker) -> None:
    """失败裁决同样要带分母——修前 285 条失败裁决一个字都没有。"""
    result = checker.blind_test({"ic": 0.05}, {"ic": 0.01, "n_days": 47})
    assert result.passed is False
    assert "blind_test_ic_retention" in result.fail_reasons
    assert result.extra["test_n_days"] == 47
    assert result.extra["test_ic_retention"] == pytest.approx(0.2)


def test_extra_keeps_none_when_day_count_missing(checker) -> None:
    """`n_days` 缺键 ⇒ `None`（没测到），不是 0，也不是拿别的键顶上。"""
    result = checker.blind_test({"ic": 0.05}, {"ic": 0.03})
    assert result.passed is True
    assert result.extra["test_n_days"] is None


def test_zero_days_is_a_reading_not_a_missing_value(checker) -> None:
    """`n_days == 0` 是读数（测过，且那天数是零），必须如实落在 extra 里。"""
    result = checker.blind_test({"ic": 0.05}, {"ic": float("nan"), "n_days": 0})
    assert result.extra["test_n_days"] == 0


# ── 二、三个失败理由互不代用（纪律 378：第三态必须有测试打到）───────────────


def test_window_empty_is_its_own_reason(checker) -> None:
    """面板切片非空但因子全 NaN ⇒ `n_days == 0` + `ic: NaN`，不是「缺 IC」。"""
    result = checker.blind_test({"ic": 0.05}, {"ic": float("nan"), "n_days": 0})
    assert result.passed is False
    assert result.fail_reasons == ["blind_test_window_empty"]
    assert result.extra["skipped"] == "test_window_empty"


def test_eval_error_is_its_own_reason(checker) -> None:
    result = checker.blind_test(
        {"ic": 0.05}, {}, test_error="test_evaluation_failed"
    )
    assert result.passed is False
    assert result.fail_reasons == ["blind_test_eval_error"]
    assert result.extra["test_error"] == "test_evaluation_failed"


def test_eval_error_wins_over_empty_window(checker) -> None:
    """两个信号同时在时按「更上游」报：评估崩了就不谈窗口空不空。"""
    result = checker.blind_test(
        {"ic": 0.05},
        {"ic": float("nan"), "n_days": 0},
        test_error="test_evaluation_failed",
    )
    assert result.fail_reasons == ["blind_test_eval_error"]


def test_ic_missing_when_no_day_count_and_no_ic(checker) -> None:
    result = checker.blind_test({"ic": 0.05}, {})
    assert result.passed is False
    assert result.fail_reasons == ["blind_test_ic_missing"]


def test_ic_missing_drops_bool_and_non_finite(checker) -> None:
    for bad in (True, False, float("inf"), float("-inf"), float("nan")):
        result = checker.blind_test({"ic": 0.05}, {"ic": bad, "n_days": 90})
        assert result.fail_reasons == ["blind_test_ic_missing"], bad
        assert result.extra["test_ic"] is None


def test_near_zero_train_ic_is_unusable_not_zero_retention(checker) -> None:
    result = checker.blind_test({"ic": 0.0}, {"ic": 0.03, "n_days": 90})
    assert result.passed is False
    assert "blind_test_train_ic_near_zero" in result.fail_reasons
    assert result.extra["test_ic_retention"] is None
    assert result.extra["test_ic_retention_unusable"] == "train_ic_near_zero"


# ── 三、不许跨量纲回落（纪律 377）───────────────────────────────────────────


def test_no_cross_key_fallback_in_stage(checker) -> None:
    """只有 `n_instruments`（标的数）时不得当成天数：那是一把不同的尺子。"""
    result = checker.blind_test({"ic": 0.05}, {"ic": 0.03, "n_instruments": 5388})
    assert result.passed is True
    assert result.extra["test_n_days"] is None


def test_day_count_ignores_instruments() -> None:
    assert day_count_of({"n_days": 60, "n_instruments": 5388}) == 60
    assert day_count_of({"n_instruments": 5388}) is None
    assert day_count_of({"n_days": 0}) == 0


# ── 四、裁决逐位不变（只改读数，不改通过率）─────────────────────────────────


def _legacy_verdict(t_ic, s_ic, b) -> list[str]:
    """修前 `BlindTestStage.run` 的裁决复刻（用于等价性对照）。"""
    if t_ic is None or s_ic is None:
        return ["blind_test_ic_missing"]
    t, s = float(t_ic), float(s_ic)
    reasons: list[str] = []
    if b.require_sign_consistency and (t >= 0) != (s >= 0):
        reasons.append("blind_test_sign_flip")
    if abs(s) < float(b.min_test_abs_ic):
        reasons.append("blind_test_abs_ic")
    if abs(t) > 1e-12:
        if abs(s) / abs(t) < b.min_ic_retention:
            reasons.append("blind_test_ic_retention")
    else:
        reasons.append("blind_test_train_ic_near_zero")
    return reasons


@pytest.mark.parametrize("t_ic", [-0.08, -0.02, 0.0, 0.02, 0.05, 0.12])
@pytest.mark.parametrize("s_ic", [-0.06, -0.02, -0.01, 0.01, 0.03, 0.30])
def test_verdict_parity_with_legacy(checker, t_ic, s_ic) -> None:
    b = DeliveryCriteria().blind_test
    result = checker.blind_test({"ic": t_ic, "n_days": 400}, {"ic": s_ic, "n_days": 100})
    assert result.fail_reasons == _legacy_verdict(t_ic, s_ic, b), (t_ic, s_ic)
    assert result.passed == (result.fail_reasons == [])


def test_parity_holds_with_each_threshold_override() -> None:
    """门槛换了口径也要逐位一致（覆盖 5d/20d 的 override 取值）。"""
    for crit in (
        BlindTestCriteria(),
        BlindTestCriteria(min_ic_retention=0.35, min_test_abs_ic=0.0225),
        BlindTestCriteria(min_ic_retention=0.60, min_test_abs_ic=0.0398),
        BlindTestCriteria(require_sign_consistency=False),
    ):
        c = DeliveryChecker(DeliveryCriteria(blind_test=crit))
        for t_ic in (-0.05, 0.01, 0.04):
            for s_ic in (-0.03, 0.005, 0.02, 0.09):
                got = c.blind_test(
                    {"ic": t_ic, "n_days": 400}, {"ic": s_ic, "n_days": 100}
                ).fail_reasons
                assert got == _legacy_verdict(t_ic, s_ic, crit), (crit, t_ic, s_ic)


def test_checker_kwarg_is_optional(checker) -> None:
    """`test_error` 是可选关键字参数：既有调用点（rescreen 等）零改动。"""
    sig = inspect.signature(DeliveryChecker.blind_test)
    assert sig.parameters["test_error"].default is None
    assert sig.parameters["test_error"].kind is inspect.Parameter.KEYWORD_ONLY
    assert checker.blind_test({"ic": 0.05}, {"ic": 0.03}).passed is True


# ── 五、源码结构锁 ──────────────────────────────────────────────────────────


def test_stage_reuses_shared_helpers() -> None:
    src = inspect.getsource(BlindTestStage.run)
    assert "day_count_of(" in src
    assert "val_retention_ratio(" in src
    assert "_finite_float(" in src
    assert 'get("n_instruments")' not in src
    # 修前的裸 float(...) 读值链不许回来（纪律 345：bool 不是读数）
    assert "float(t_ic)" not in src and "float(s_ic)" not in src


def test_submit_reads_the_ingest_coverage_key() -> None:
    """`_ingest_metrics_cached` 产出的键是 `coverage`；`factor_coverage` 是评估引擎的名字。"""
    root = Path(__file__).resolve().parents[1]
    src = (root / "alphaagent/factor/mining/delivery/submit.py").read_text(encoding="utf-8")
    assert 'get("factor_coverage")' not in src
    assert 'metrics_train.get("coverage")' in src
    assert 'test_metrics.get("coverage")' in src


# ── 六、真语料取证（这条支撑「修前覆盖率恒为 null」的判断）──────────────────


def test_registry_has_no_factor_coverage_key() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
    if not path.exists():
        pytest.skip("registry 不在本机")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        pytest.skip("registry 为空")
    n_with_cov = 0
    for rec in data.values():
        metrics = rec.get("metrics") or {}
        assert metrics.get("factor_coverage") is None
        if metrics.get("coverage") is not None:
            n_with_cov += 1
    assert n_with_cov > 0
