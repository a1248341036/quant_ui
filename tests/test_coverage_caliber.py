"""缺陷 OS（docs §70.283）：被门裁决的那个覆盖率，必须是档案里存的那个覆盖率。

三件事一起钉：

1. **读数唯一实现** `coverage_of`：两个键名（`coverage` 入库链路 / `factor_coverage`
   评估引擎）都认，但**不借 `or` 回落**——`0.0` 是「测过且为零」，不是「没测到」。
2. **判定现场要落盘**：`StageOneStats` 通过/失败两态都带 `extra`，
   `DeliveryChecker.stage_one_stats` 不再把子阶段的 `extra` 丢掉，
   `submit.py` 把它写进 registry（`train_coverage` / `metrics_window` / `stage_one_precheck`）。
3. **重筛不许换尺子**：`rescreen_candidate_pool` 先读 `train_coverage`，
   读不到才回落混合窗并标注 `blended_legacy`。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery.delivery_checker import (
    COVERAGE_KEYS,
    DeliveryChecker,
    StageOneStats,
    coverage_of,
)
from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "artifacts" / "alphaagent" / "factorzoo" / "candidate_main" / "mining_candidate_registry.json"


# ── 一、读数三态（唯一实现）─────────────────────────────────────────────

@pytest.mark.parametrize(
    "metrics, expect_value, expect_key",
    [
        ({}, None, None),
        ({"ic": 0.03}, None, None),                      # 两个键都没有 ⇒ 没测到
        ({"coverage": 0.999}, 0.999, "coverage"),
        ({"factor_coverage": 0.95}, 0.95, "factor_coverage"),
        # 两个键同时在场：先 `coverage`（入库链路的名字），并报出实际读的那个键
        ({"coverage": 0.8, "factor_coverage": 0.95}, 0.8, "coverage"),
        # 测到 0 —— 这是本缺陷的核心：`0.0` 不许被第二个键顶掉
        ({"coverage": 0.0, "factor_coverage": 0.95}, 0.0, "coverage"),
        ({"coverage": 0.0}, 0.0, "coverage"),
        # 显式 None / NaN / inf / bool / 不可解析 ⇒ 三态里「没测到」，但键名如实报出
        ({"coverage": None, "factor_coverage": 0.95}, None, "coverage"),
        ({"coverage": float("nan")}, None, "coverage"),
        ({"coverage": float("inf")}, None, "coverage"),
        ({"coverage": True}, None, "coverage"),
        ({"coverage": "abc"}, None, "coverage"),
        # 数值字符串是历史兼容行为（`_finite_float` 有意接受）
        ({"coverage": "0.9"}, 0.9, "coverage"),
        (None, None, None),
        (["not", "a", "dict"], None, None),
    ],
)
def test_coverage_of_three_states(metrics, expect_value, expect_key) -> None:
    value, key = coverage_of(metrics)
    if expect_value is None:
        assert value is None
    else:
        assert value == pytest.approx(expect_value)
    assert key == expect_key


def test_coverage_keys_prefers_ingest_name() -> None:
    """键名顺序是有意的：入库链路产 `coverage`，评估引擎产 `factor_coverage`。"""
    assert COVERAGE_KEYS == ("coverage", "factor_coverage")


# ── 二、判定不变：`0.0` 是读数，不是缺失 ────────────────────────────────

def _stats(criteria: DeliveryCriteria | None = None) -> StageOneStats:
    return StageOneStats(criteria or DeliveryCriteria.defaults())


def _metrics(**kw):
    base = {"ic": 0.04, "icir": 0.40, "coverage": 0.95, "cs_pearson_autocorr": 0.6}
    base.update(kw)
    return base


def test_measured_zero_coverage_is_rejected_not_overridden() -> None:
    """`coverage=0.0` + 另一个键 0.95 ⇒ 仍按 0.0 判拒（修前会被 0.95 放行）。"""
    res = _stats().run({"metrics": _metrics(coverage=0.0, factor_coverage=0.95)})
    assert res.passed is False
    assert "coverage" in res.fail_reasons
    assert res.extra["coverage"] == 0.0
    assert res.extra["coverage_key"] == "coverage"


def test_explicit_none_coverage_does_not_borrow_second_key() -> None:
    res = _stats().run({"metrics": _metrics(coverage=None, factor_coverage=0.95)})
    assert res.passed is False
    assert "coverage" in res.fail_reasons
    assert res.extra["coverage"] is None
    assert res.extra["coverage_key"] == "coverage"


def test_factor_coverage_only_dict_still_gates_normally() -> None:
    """评估引擎口径（只有 `factor_coverage`）在仓里是真实存在的形状，必须照旧放行。"""
    m = {"ic": 0.04, "icir": 0.40, "factor_coverage": 0.95, "cs_pearson_autocorr": 0.6}
    res = _stats().run({"metrics": m})
    assert res.passed is True
    assert res.extra["coverage"] == pytest.approx(0.95)
    assert res.extra["coverage_key"] == "factor_coverage"


def test_gate_boundary_is_unchanged() -> None:
    """门槛值 0.85 用 `<=`：正好等于门槛仍判拒（与修前逐位一致）。"""
    crit = DeliveryCriteria.defaults()
    thr = float(crit.candidate.min_coverage)
    assert _stats(crit).run({"metrics": _metrics(coverage=thr)}).passed is False
    assert _stats(crit).run({"metrics": _metrics(coverage=thr + 1e-6)}).passed is True


# ── 三、证据落盘：两态都带 extra ─────────────────────────────────────────

def test_pass_path_reports_the_numbers_it_compared() -> None:
    res = _stats().run({"metrics": _metrics()})
    assert res.passed is True
    crit = DeliveryCriteria.defaults().candidate
    extra = res.extra
    assert set(extra) >= {"ic", "icir", "coverage", "coverage_key",
                          "min_abs_ic", "min_icir", "min_coverage"}
    assert extra["ic"] == pytest.approx(0.04)
    assert extra["icir"] == pytest.approx(0.40)
    assert extra["min_abs_ic"] == pytest.approx(float(crit.min_abs_ic))
    assert extra["min_icir"] == pytest.approx(float(crit.min_icir))
    assert extra["min_coverage"] == pytest.approx(float(crit.min_coverage))


def test_fail_path_also_reports_numbers() -> None:
    res = _stats().run({"metrics": _metrics(ic=0.001)})
    assert res.passed is False
    assert "ic" in res.fail_reasons
    assert res.extra["ic"] == pytest.approx(0.001)
    assert res.extra.get("increment_track") is None


def test_increment_rescue_is_visible_in_extra() -> None:
    """靠增量轨捞回来的记录，档案里必须看得出「raw 门原本没过什么」。

    这里用 `coverage=0.0` 当 raw 门的唯一败因：它既是「测到 0 不许被顶掉」的用例，
    也证明救援后的 `extra` 同时带着门槛数字、覆盖率键名与 `raw_gate_failed`。
    """
    m = _metrics(ic=0.050, coverage=0.0, resid_ic=0.020, increment=0.5)
    res = _stats().run({"metrics": m})
    assert res.passed is True
    assert res.extra["increment_track"] is True
    assert res.extra["raw_gate_failed"] == ["coverage"]
    assert res.extra["raw_ic"] == pytest.approx(0.050)
    assert res.extra["resid_ic"] == pytest.approx(0.020)
    assert res.extra["increment"] == pytest.approx(0.5)
    # 门槛数字与读数同一份 extra
    assert res.extra["coverage_key"] == "coverage"
    assert res.extra["coverage"] == 0.0


def test_checker_merges_stage_extra() -> None:
    """`DeliveryChecker.stage_one_stats` 此前把子阶段 extra 整段丢掉。"""
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    res = checker.stage_one_stats(_metrics())
    assert res.passed is True
    assert res.extra["coverage_key"] == "coverage"
    assert res.extra["coverage"] == pytest.approx(0.95)


def test_checker_merge_keeps_first_writer() -> None:
    """合并用 setdefault：后一档不许覆盖前一档已报的同一个键。"""
    from alphaagent.factor.mining.delivery.delivery_checker import StageResult

    class _A:
        name = "a"

        def run(self, evidence):
            return StageResult(passed=True, extra={"marker": "first", "tail": 1})

    class _B:
        name = "b"

        def run(self, evidence):
            return StageResult(passed=True, extra={"marker": "second", "other": 2})

    checker = DeliveryChecker(DeliveryCriteria.defaults())
    checker.stage_one = [_A(), _B()]
    res = checker.stage_one_stats(_metrics())
    assert res.extra == {"marker": "first", "tail": 1, "other": 2}


# ── 四、submit 侧结构锁（写侧）──────────────────────────────────────────

def _submit_src() -> str:
    return (ROOT / "alphaagent" / "factor" / "mining" / "delivery" / "submit.py").read_text(encoding="utf-8")


def test_submit_stores_train_coverage_and_window() -> None:
    src = _submit_src()
    assert 'reported[f"{prefix}_coverage"]' in src
    assert '"metrics_window"' in src
    assert '"caliber": "train_start_to_val_end"' in src
    assert '"caliber": "train_only"' in src
    # 判定现场一起存档
    assert 'reported["stage_one_precheck"] = stage_one_extra' in src
    # 覆盖率不再各读各的
    assert "coverage_of(metrics)" in src
    assert 'coverage_key=stage_one_extra.get("coverage_key")' in src


def test_submit_payload_carries_stage_one_extra() -> None:
    src = _submit_src()
    assert src.count('"extra": stage_one_extra') == 2, "两个出口（预检失败 / 正常）都要带"
    assert "stage_one_result = self.checker.stage_one_stats(" in src


# ── 五、重筛口径（读侧）──────────────────────────────────────────────────

def test_rescreen_prefers_train_coverage() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_rescreen_mod", ROOT / "scripts" / "rescreen_candidate_pool.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    m = {"train_coverage": 0.91, "coverage": 0.42}
    value, caliber, key = mod._coverage_evidence(m)
    assert value == pytest.approx(0.91)
    assert caliber == mod.COVERAGE_CALIBER_TRAIN
    assert key == "train_coverage"

    value, caliber, key = mod._coverage_evidence({"coverage": 0.42})
    assert value == pytest.approx(0.42)
    assert caliber == mod.COVERAGE_CALIBER_LEGACY
    assert key == "coverage"

    value, caliber, key = mod._coverage_evidence({"factor_coverage": 0.5})
    assert value == pytest.approx(0.5)
    assert caliber == mod.COVERAGE_CALIBER_LEGACY

    value, caliber, key = mod._coverage_evidence({})
    assert value is None and key is None
    assert caliber == mod.COVERAGE_CALIBER_MISSING

    value, caliber, key = mod._coverage_evidence({"train_coverage": float("nan")})
    assert value is None
    assert caliber == mod.COVERAGE_CALIBER_MISSING

    # 测到 0 也是读数
    value, caliber, _key = mod._coverage_evidence({"train_coverage": 0.0})
    assert value == 0.0
    assert caliber == mod.COVERAGE_CALIBER_TRAIN


def test_rescreen_evidence_marks_caliber() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_rescreen_mod2", ROOT / "scripts" / "rescreen_candidate_pool.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    entry = {"metrics": {"train_ic": 0.05, "train_icir": 0.4, "coverage": 0.5,
                         "cs_pearson_autocorr": 0.3}}
    train, _val, _test, _sim = mod._evidence(entry)
    assert train["coverage"] == pytest.approx(0.5)
    assert train["coverage_caliber"] == mod.COVERAGE_CALIBER_LEGACY


# ── 六、真语料不变式（只读 registry，不加载面板）────────────────────────

@pytest.mark.skipif(not REGISTRY.exists(), reason="候选 registry 不在本机")
def test_real_registry_caliber_is_always_decidable() -> None:
    """每条能进门的记录都必须能读出覆盖率口径，且口径只可能是那两种。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_rescreen_mod3", ROOT / "scripts" / "rescreen_candidate_pool.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert isinstance(registry, dict) and registry
    legacy = 0
    for fid, entry in registry.items():
        if not isinstance(entry, dict):
            continue
        train, _val, _test, _sim = mod._evidence(entry)
        value = train["coverage"]
        caliber = train["coverage_caliber"]
        if value is None:
            # 「读不出」只允许来自「键真的不存在 / 值非有限」，不许出现第四种原因
            assert caliber == mod.COVERAGE_CALIBER_MISSING, fid
            continue
        assert caliber in (mod.COVERAGE_CALIBER_TRAIN, mod.COVERAGE_CALIBER_LEGACY), fid
        if caliber == mod.COVERAGE_CALIBER_LEGACY:
            legacy += 1
    # 存量记录都是 `blended_legacy` 形状（2026-12-13 之前入库）；修后新记录才会出现 train
    assert legacy >= 1
