"""「这条读数算不算变了」是一把尺（缺陷 MT / §70.230，纪律 239 / 262）回归。

被锁死的有两件事：

① **趋势表的容差带曾经是死的**：`trend.get_metric_trend` 修前写
   `delta = round(curr - prev, 4)` 再判 `abs(delta) < 1e-4` —— 四舍五入到 4 位之后
   |Δ| 只能是 `0` 或 `≥1e-4`，所以那个「1e-4 容差带」**结构上一次也没生效过**
   （纪律 262：有个带子但它拦不住任何东西）。任何 0.0001 的抖动都被印成 `[+]`/`[-]`。

② **同一个问题有两份判据**（纪律 239）：对比表走**对称相对** 10%（`is_pp` 走绝对
   1.5pp），趋势表走**绝对** `1e-4` ⇒ 同一对读数在两张表里给出相反答案。实测
   `effective_novelty_rate` 的 174 个相邻 Δ 里 **92 个（53%）** 被对比表判「无变化」
   而趋势表印了箭头；`operator_entropy` 90 个、`structure_variety` 76 个同形。

修法不是调阈值，是**把判定收成一个函数** `compare.classify_delta`，两张表都调它。
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

import alphaagent.factor.mining.bench.compare as cmp_mod
import alphaagent.factor.mining.bench.trend as trend
from alphaagent.factor.mining.bench.compare import (
    _DEFAULT_ABS_TOL_PP,
    _DEFAULT_REL_TOL,
    METRIC_SPECS,
    classify_delta,
    compare_scorecards,
)

TREND_SRC = Path(inspect.getfile(trend)).read_text(encoding="utf-8")
COMPARE_SRC = Path(inspect.getfile(cmp_mod)).read_text(encoding="utf-8")

NOVELTY = "effective_novelty_rate"   # 0~1 的率，走对称相对带
YIELD_PCT = "stage_one_yield_pct"     # 真百分点（0~100），走绝对带


def _old_verdict(prev: float, curr: float, *, higher_good: bool = True) -> str:
    """修前趋势表的判定（逐字复刻被删掉的那 6 行），只用来证明「改了什么」。"""
    delta = round(curr - prev, 4)
    if abs(delta) < 1e-4:
        return "[=]"
    is_good = (delta > 0) if higher_good else (delta < 0)
    return "[+]" if is_good else "[-]"


# ── ① 死掉的那条带 ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("prev,curr", [
    (0.5000, 0.5001),    # round 后恰好 1e-4 ⇒ 旧代码放行
    (0.5000, 0.50004),   # round 后 0.0 ⇒ 旧代码也判 [=]（但它本来就没在判）
    (1.0000, 1.0009),
    (0.9872, 0.9873),
])
def test_dead_absolute_band_is_gone(prev, curr):
    """0.01%~0.09% 的抖动：旧代码按「非零即变」印箭头，新代码落在相对带内印 `[=]`。"""
    cls = classify_delta(METRIC_SPECS[NOVELTY], prev, curr)
    assert cls["verdict"] == "[=]"
    assert cls["in_band"] is True


def test_band_is_judged_on_raw_difference_not_on_the_rounded_one():
    """带子必须用**原始差值**判，不能拿四舍五入后的值判（这就是旧带的死因）。

    `0.0001 → 0.00014`：原始差 4e-5（旧代码 round 成 `0.0` ⇒ 恒 `[=]`），
    但相对变化 28.6% ⇒ 按对比表同一把尺应当判 `[+]`。两个方向都钉住。
    """
    cls = classify_delta(METRIC_SPECS[NOVELTY], 0.0001, 0.00014)
    assert cls["delta"] == pytest.approx(0.0)          # 显示层四舍五入照旧
    assert cls["rel_delta"] == pytest.approx(0.2857, abs=1e-4)
    assert cls["verdict"] == "[+]"                     # 判定层不许跟着被抹平
    assert _old_verdict(0.0001, 0.00014) == "[=]"      # 修前是这么读的


def test_tiny_numeric_jitter_no_longer_becomes_an_arrow():
    """真实语料里最典型的假箭头：`operator_entropy 0.7942 → 0.7941`（Δ=−0.0001）。"""
    cls = classify_delta(METRIC_SPECS["operator_entropy"], 0.7942, 0.7941)
    assert cls["verdict"] == "[=]"
    assert _old_verdict(0.7942, 0.7941) == "[-]"       # 修前印了一个「变坏」


# ── ② 一把尺：趋势表与对比表必须同意 ───────────────────────────────────────
@pytest.mark.parametrize("key,prev,curr", [
    (NOVELTY, 0.8955, 0.9872),            # rel 9.29% ⇒ 带内
    (NOVELTY, 0.9872, 0.9205),            # rel −6.76% ⇒ 带内
    (NOVELTY, 0.9205, 0.60),              # rel −53% ⇒ 带外
    ("operator_entropy", 0.8254, 0.7757),
    ("structure_variety", 0.8833, 0.5000),
    ("family_coverage", 16.0, 15.0),      # 整数计数，相对带 6.25%
    ("family_coverage", 16.0, 6.0),
    ("total_tokens", 2.4906e6, 1.0e6),
    ("repeat_attempt_rate", 0.30, 0.20),  # higher_is_better=False
    (YIELD_PCT, 10.0, 11.0),              # 百分点带 1.5
    (YIELD_PCT, 10.0, 13.0),
])
def test_single_ruler(key, prev, curr):
    """同一个 `(prev, curr)`，对比表与 `classify_delta`（趋势表调的就是它）判定必须一致。"""
    spec = METRIC_SPECS[key]
    from_one = classify_delta(spec, prev, curr)

    base = {
        "time_meta": {"config_hash": "cfg", "research_spec_hash": "s"},
        "exploration": {key: prev, "eval_attempts_n": 40},
    }
    curr_sc = {
        "time_meta": {"config_hash": "cfg", "research_spec_hash": "s"},
        "exploration": {key: curr, "eval_attempts_n": 40},
    }
    res = compare_scorecards(curr_sc, base)
    items = res["deterministic_metrics"] + res["reference_metrics"]
    from_two = next(it for it in items if it["key"] == key)

    assert from_two["verdict"] == from_one["verdict"]
    assert from_two["delta"] == from_one["delta"]
    assert from_two["rel_delta"] == from_one["rel_delta"]


def test_trend_rows_agree_with_classify_delta(tmp_path, monkeypatch):
    """端到端：真跑 `get_metric_trend`，逐行 verdict 与 `classify_delta` 逐字相同。"""
    for i, v in enumerate([0.8955, 0.9872, 0.9205, 0.6000]):
        d = tmp_path / f"r{i}"
        d.mkdir()
        sc = {
            "run_id": f"r{i}",
            "time_meta": {"created_at": f"2026-10-01T0{i}:00:00", "config_hash": "cfg"},
            "exploration": {NOVELTY: v, "eval_attempts_n": 40},
        }
        (d / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
        (d / "run.messages.json.gz").write_bytes(b"")
    monkeypatch.setattr(trend, "UI_ROOT", tmp_path)

    items = trend.get_metric_trend(NOVELTY, last=10)
    vals = [r["value"] for r in items]
    assert vals == pytest.approx([0.8955, 0.9872, 0.9205, 0.6000])

    prev = None
    for row in items:
        if prev is None:
            assert row["verdict"] == "-"
            assert row["delta"] is None
        else:
            want = classify_delta(METRIC_SPECS[NOVELTY], prev, row["value"])
            assert row["verdict"] == want["verdict"]
            assert row["delta"] == want["delta"]
            assert row["rel_delta"] == want["rel_delta"]
        prev = row["value"]

    verdicts = [r["verdict"] for r in items]
    assert verdicts == ["-", "[=]", "[=]", "[-]"]      # 修前是 ['-', '[+]', '[-]', '[-]']


# ── 旧语义必须一字不差地留着 ───────────────────────────────────────────────
def test_pp_metrics_keep_the_absolute_band():
    """真百分点（0~100）仍走绝对带 1.5pp —— 这一条不是调阈值（§70.225 未撤销）。"""
    assert METRIC_SPECS[YIELD_PCT]["is_pp"] is True
    assert classify_delta(METRIC_SPECS[YIELD_PCT], 50.0, 51.4)["verdict"] == "[=]"
    assert classify_delta(METRIC_SPECS[YIELD_PCT], 50.0, 51.6)["verdict"] == "[+]"
    assert classify_delta(METRIC_SPECS[YIELD_PCT], 50.0, 48.6)["verdict"] == "[=]"   # 反对称
    assert classify_delta(METRIC_SPECS[YIELD_PCT], 50.0, 48.4)["verdict"] == "[-]"


def test_higher_is_better_false_flips_the_arrow():
    spec = METRIC_SPECS["repeat_attempt_rate"]
    assert spec["higher_is_better"] is False
    assert classify_delta(spec, 0.30, 0.10)["verdict"] == "[+]"
    assert classify_delta(spec, 0.10, 0.30)["verdict"] == "[-]"


def test_zero_baseline_is_not_swallowed():
    """§70.224 的对称分母不许被这次重构弄回去。"""
    assert classify_delta(METRIC_SPECS[NOVELTY], 0.0, 0.5)["verdict"] == "[+]"
    assert classify_delta(METRIC_SPECS[NOVELTY], 0.5, 0.0)["verdict"] == "[-]"
    a = classify_delta(METRIC_SPECS[NOVELTY], 0.0, 0.0)
    assert a["verdict"] == "[=]" and a["delta"] == 0.0


def test_one_sided_reading_is_not_a_judgement():
    """判不了 ≠ 无变化（纪律 240 / MS）：任一侧 `None` ⇒ `-`、`in_band=None`。"""
    for prev, curr in ((None, 0.5), (0.5, None), (None, None)):
        out = classify_delta(METRIC_SPECS[NOVELTY], prev, curr)
        assert out["verdict"] == "-"
        assert out["in_band"] is None
        assert out["delta"] is None and out["rel_delta"] is None


def test_default_band_has_one_true_source():
    """带宽只有一个真源：签名默认值 = 模块常量，两边不许各写一份数字。"""
    assert _DEFAULT_REL_TOL == 0.10
    assert _DEFAULT_ABS_TOL_PP == 1.5
    sig_cmp = inspect.signature(compare_scorecards).parameters
    assert sig_cmp["rel_tol"].default == _DEFAULT_REL_TOL
    assert sig_cmp["abs_tol_pp"].default == _DEFAULT_ABS_TOL_PP
    sig_cls = inspect.signature(classify_delta).parameters
    assert sig_cls["rel_tol"].default == _DEFAULT_REL_TOL
    assert sig_cls["abs_tol_pp"].default == _DEFAULT_ABS_TOL_PP


# ── 源码级防腐 ─────────────────────────────────────────────────────────────
def _code_lines(src: str) -> str:
    """去掉注释行，只留可执行代码（注释里写历史字面量是允许的，代码里不许再出现）。"""
    return "\n".join(
        ln for ln in src.splitlines()
        if not ln.lstrip().startswith("#")
    )


def test_trend_has_no_private_tolerance_band_left():
    """趋势表里不许再有自己的容差阈值（`1e-4` 是旧死的那个），必须走 `classify_delta`。"""
    code = _code_lines(TREND_SRC)
    assert "1e-4" not in code
    assert "round(curr_v - prev_v" not in code
    assert "classify_delta(" in code
    assert "higher_good" not in code


def test_compare_has_exactly_one_verdict_implementation():
    """判定字面量只许在 `classify_delta` 里**被赋值/返回**；别处只许拿来比较计数。"""
    body_start = COMPARE_SRC.index("def classify_delta(")
    body_end = COMPARE_SRC.index("def compare_scorecards(")
    outside = _code_lines(COMPARE_SRC[:body_start] + COMPARE_SRC[body_end:])
    for ln in outside.splitlines():
        if any(t in ln for t in ('"[=]"', '"[+]"', '"[-]"')):
            assert "==" in ln, f"判定字面量被赋值/返回了：{ln.strip()}"
    # 判定必须来自同一个函数，不许再自己判阈值
    assert "abs(rel" not in outside
    assert "< 1e-4" not in outside


def test_trend_table_prints_the_band_it_uses():
    """表尾必须印出判定口径（读者要能分清「带内」与「数值完全相同」）。"""
    rows = [{
        "run_id": "r1", "created_at": "2026-10-01T01:00:00", "wall_minutes": 5.0,
        "commit": "abc12345", "note": "", "config_hash": "cfg", "value": 0.9,
        "delta": None, "rel_delta": None, "verdict": "-", "not_measured": False,
    }]
    tbl = trend.format_trend_table(NOVELTY, rows)
    assert "容差带" in tbl
    assert "对称相对 10%" in tbl
    assert "数值相同" in tbl

    tbl_pp = trend.format_trend_table(YIELD_PCT, rows)
    assert "1.5 个百分点" in tbl_pp
