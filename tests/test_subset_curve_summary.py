"""累积子集曲线的读侧小结（缺陷 OE / §70.270）。

修前这段逻辑内联在 `scripts/train_ml_composite.py` 的 ⑦b 块里，三个病：

1. `best` 只在 `valid`（`blended` 非 `None`）非空时定义，下一段 `risk_valid`
   （`oos_sharpe` 非 `None`）可以独立非空 ⇒ `f"IC 峰值 k={best['k']}"` 抛 `NameError`，
   且发生在一次要跑 `2×n_features` 次拟合的长跑**末尾**；
2. `r.get("blended") is not None` 放 `nan`/`inf` 过去，`max()` 遇 `nan` 的返回取决于
   元素顺序 ⇒ 可能印出伪造的「最优规模 k=1」；
3. `full = valid[-1]["blended"]` 把「最大的**有读数**的 k」当全量，末几个 k 没读数时
   标签就错；而且从不说这条曲线的融合口径（跨模型等权 `nanmean`）不是报告 headline
   的 `--blend-weight` 融合。

本文件钉住：`summarize_subset_curve` 的三态、`full_k` 的取法、`best` 的 tie-break、
`format_subset_curve` 的三件必印（口径 / 母体 / 不做裁决），以及「不许再内联一份」的结构锁。
"""

from __future__ import annotations

import ast
import math
import pathlib
import re

import pytest

from alphaagent.factor.stacking.model import (
    SUBSET_CURVE_BLEND_RULE,
    _finite_num,
    format_subset_curve,
    summarize_subset_curve,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train_ml_composite.py"
MODEL = REPO_ROOT / "alphaagent" / "factor" / "stacking" / "model.py"


def _row(k, blended=None, sharpe=None, mdd=None, z=None, n_days=None, names=None, **kw):
    row = {"k": k, "blended": blended, "oos_sharpe": sharpe, "oos_max_drawdown": mdd}
    if z is not None:
        row["blended_z"] = z
    if n_days is not None:
        row["blended_n_days"] = n_days
    if names is not None:
        row["names"] = names
    row.update(kw)
    return row


# ── 一、`_finite_num` 三态 ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, 0.0),          # 真零原样返回（「测到零」不是「没测到」）
        (-0.0, 0.0),
        (1.25, 1.25),
        (7, 7.0),
        (None, None),
        (True, None),        # bool 先判，不许变成 1.0/0.0
        (False, None),
        ("0.5", 0.5),
        ("abc", None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
    ],
)
def test_finite_num_three_states(value, expected):
    got = _finite_num(value)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


# ── 二、空曲线 / 全缺 ────────────────────────────────────────────────────


def test_empty_curve_does_not_crash():
    s = summarize_subset_curve([])
    assert s["caliber"] == "empty"
    assert s["n_points"] == 0
    assert s["best_k"] is None and s["full_k"] is None
    assert "empty_curve" in s["flags"]
    lines = format_subset_curve(s)
    assert any("没有 k 行" in ln for ln in lines)


def test_none_curve_does_not_crash():
    assert summarize_subset_curve(None)["caliber"] == "empty"


def test_all_missing_is_not_zero_ic():
    curve = [_row(1), _row(2), _row(3)]
    s = summarize_subset_curve(curve)
    assert s["caliber"] == "none"
    assert s["n_ic_measured"] == 0
    assert s["n_ic_missing"] == 3
    assert s["best_k"] is None and s["best_ic"] is None
    assert s["full_k"] == 3 and s["full_measured"] is False
    assert "no_ic_measured" in s["flags"]
    assert "full_row_missing_ic" in s["flags"]
    text = "\n".join(format_subset_curve(s))
    assert "一个都没测出 IC" in text
    assert "不是「IC 为零」" in text


# ── 三、修前的崩点：valid 空但 risk_valid 非空 ────────────────────────────


def test_risk_only_curve_no_name_error():
    """修前这里抛 `NameError: name 'best' is not defined`（`risk_valid` 分支引 `best`）。"""
    curve = [
        _row(1, sharpe=0.9, mdd=-0.10),
        _row(2, sharpe=1.4, mdd=-0.12),
    ]
    s = summarize_subset_curve(curve)  # 不抛异常即是修好的第一层
    assert s["caliber"] == "risk_only"
    assert s["n_risk_measured"] == 2
    assert s["risk_best_k"] == 2
    assert s["risk_best_sharpe"] == pytest.approx(1.4)
    assert s["risk_best_max_drawdown"] == pytest.approx(-0.12)
    lines = format_subset_curve(s)
    assert any("风险口径峰值：k=2" in ln for ln in lines)
    # 风险口径能印，但**不许**因此印一个 IC 峰值
    assert not any("IC 口径最优" in ln for ln in lines)


# ── 四、nan / inf 不许进 max ─────────────────────────────────────────────


def test_non_finite_blended_is_missing():
    curve = [
        _row(1, blended=float("nan"), sharpe=0.5),
        _row(2, blended=None),
        _row(3, blended=float("inf")),
        _row(4, blended=0.03),
    ]
    s = summarize_subset_curve(curve)
    assert s["n_ic_measured"] == 1
    assert s["n_ic_missing"] == 3
    assert s["best_k"] == 4 and s["best_ic"] == pytest.approx(0.03)
    assert s["risk_best_k"] == 1  # nan 的 sharpe 也不许进 max
    assert s["risk_best_sharpe"] == pytest.approx(0.5)


def test_nan_sharpe_is_missing():
    curve = [_row(1, blended=0.01, sharpe=float("nan")), _row(2, blended=0.02, sharpe=None)]
    s = summarize_subset_curve(curve)
    assert s["n_risk_measured"] == 0
    assert s["risk_best_k"] is None
    assert "no_risk_measured" in s["flags"]


# ── 五、全量 = k 最大那一行，不是「最大的有读数的 k」 ──────────────────────


def test_full_is_max_k_not_last_valid():
    curve = [
        _row(1, blended=0.010),
        _row(2, blended=0.020),
        _row(3, blended=None),   # 全量这一行没读数
    ]
    s = summarize_subset_curve(curve)
    assert s["full_k"] == 3
    assert s["full_measured"] is False
    assert s["full_ic"] is None
    assert s["best_k"] == 2
    assert s["best_is_full"] is None          # 拿不到全量 ⇒ 不下「能不能精简」的判断
    assert s["delta_best_vs_full"] is None
    text = "\n".join(format_subset_curve(s))
    assert "全量（k=3）：这一行没有可读 IC" in text
    # 修前会把 k=2（valid[-1]）当全量，于是印出「差值 +0.000000」这种假对照
    assert "差值：" not in text


def test_explicit_full_k_wins():
    curve = [_row(1, blended=0.01), _row(2, blended=0.02)]
    s = summarize_subset_curve(curve, full_k=1)
    assert s["full_k"] == 1
    assert s["full_ic"] == pytest.approx(0.01)
    assert s["best_k"] == 2
    assert s["best_is_full"] is False
    assert s["delta_best_vs_full"] == pytest.approx(0.01)


def test_tie_break_prefers_smaller_k():
    curve = [_row(3, blended=0.02), _row(1, blended=0.02), _row(2, blended=0.02)]
    s = summarize_subset_curve(curve)
    assert s["best_k"] == 1
    assert s["full_k"] == 3
    assert s["best_is_full"] is False


def test_tie_break_for_risk_also_deterministic():
    curve = [_row(4, blended=0.01, sharpe=1.0), _row(2, blended=0.01, sharpe=1.0)]
    s = summarize_subset_curve(curve)
    assert s["risk_best_k"] == 2


# ── 六、真实语料格：`20260907_221540`（唯一跑过 --subset-curve 的 run） ────

REAL_CURVE = [
    _row(1, 0.00729), _row(2, 0.03239), _row(3, 0.03287), _row(4, 0.04518),
    _row(5, 0.04687), _row(6, 0.03022), _row(7, 0.04407), _row(8, 0.04539),
    _row(9, 0.04570), _row(10, 0.04580), _row(11, 0.04857), _row(12, 0.04215),
]
REPORT_OOS_IC_BLENDED = 0.03989  # 同 run report["oos_ic_blended"]["ic_mean"]


def test_real_run_full_caliber_differs_from_report_headline():
    """口径证据：曲线的「全量」不是报告那个数（0.04215 vs 0.03989，+5.7%）。"""
    s = summarize_subset_curve(REAL_CURVE)
    assert s["full_k"] == 12
    assert s["full_ic"] == pytest.approx(0.04215)
    rel = (s["full_ic"] - REPORT_OOS_IC_BLENDED) / REPORT_OOS_IC_BLENDED
    assert rel > 0.05          # 差 5% 以上 ⇒ 两个数不可互换
    assert s["blend_rule"] == SUBSET_CURVE_BLEND_RULE


def test_real_run_reports_best_and_delta_without_inference():
    s = summarize_subset_curve(REAL_CURVE)
    assert s["best_k"] == 11
    assert s["best_ic"] == pytest.approx(0.04857)
    assert s["delta_best_vs_full"] == pytest.approx(0.006420, abs=1e-6)
    assert s["inference"] == "none_unpaired"
    text = "\n".join(format_subset_curve(s))
    assert "未配对检验" in text
    assert "不得据此删因子" in text


def test_no_ic_caliber_but_risk_measured_flags_below_two():
    curve = [dict(r, blended_z=0.4, blended_n_days=144) for r in REAL_CURVE]
    s = summarize_subset_curve(curve)
    assert s["best_z"] == pytest.approx(0.4)
    assert s["best_n_days"] == 144
    assert "best_z_below_2" in s["flags"]
    text = "\n".join(format_subset_curve(s))
    assert "144 天" in text and "z=+0.40" in text


# ── 七、`format_subset_curve` 的三件必印 ────────────────────────────────


def test_format_always_prints_caliber_first():
    for curve in ([], [_row(1, blended=0.01)], [_row(1, sharpe=0.5)]):
        lines = format_subset_curve(summarize_subset_curve(curve))
        assert lines, "至少要印口径行"
        assert "口径：" in lines[0]
        assert SUBSET_CURVE_BLEND_RULE in lines[0]
        assert "--blend-weight" in lines[0]


def test_format_prints_denominator_of_ic_measurement():
    curve = [_row(1, blended=0.01), _row(2, blended=None)]
    text = "\n".join(format_subset_curve(summarize_subset_curve(curve)))
    assert "全部 2 个 k 里有读数 1 个、缺读数 1 个" in text


def test_best_equals_full_says_no_room_to_prune():
    curve = [_row(1, blended=0.01), _row(2, blended=0.05)]
    text = "\n".join(format_subset_curve(summarize_subset_curve(curve)))
    assert "IC 峰值就在全量那一行" in text
    assert "差值：" not in text


# ── 八、结构锁：不许再内联一份 ──────────────────────────────────────────


def test_script_delegates_to_helper():
    src = SCRIPT.read_text(encoding="utf-8")
    assert "summarize_subset_curve(" in src
    assert "format_subset_curve(" in src
    # 修前的内联判据（这几个指纹必须消失）
    assert not re.search(r"valid\s*=\s*\[r for r in subset_curve", src)
    assert "best['k']" not in src
    assert not re.search(r"^\s*risk_valid\s*=", src, re.M)
    assert "max(risk_valid" not in src
    assert 'max(valid, key=' not in src


def test_model_helper_is_unique_implementation():
    src = MODEL.read_text(encoding="utf-8")
    assert "def summarize_subset_curve(" in src
    assert "def format_subset_curve(" in src
    assert "def _finite_num(" in src
    # 全仓只许这一份（口径判据不许在读侧重写第二遍）
    hits = []
    for path in (REPO_ROOT / "scripts").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "def summarize_subset_curve(" in text:
            hits.append(path)
    assert hits == [], f"读侧小结只许在 model.py 里实现，发现副本：{hits}"


def test_curve_rows_carry_blend_rule_and_three_state_keys():
    tree = ast.parse(MODEL.read_text(encoding="utf-8"))
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "cumulative_subset_curve"
    )
    src = ast.get_source_segment(MODEL.read_text(encoding="utf-8"), fn) or ""
    for key in ("blended_z", "blended_n_days", "blended_ic_ir", "blend_rule"):
        assert key in src, f"曲线行必须下发 {key}"
    assert "max(valid" not in src


def test_report_carries_summary_key_in_both_branches():
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count('"subset_curve_summary"') == 2, "split/非 split 两个 report 必须同键"
    assert 'subset_summary = None' in src
