"""缺陷 OF / §70.271：前端读侧两处自算（衰减 Top20 的挑行、曲线峰值）接后端口径。

修前 `MlPanel.vue` 三个病：
1. `decayRows` 按 `Math.abs(b.ic_oos || 0)` 降序取前 20 —— 对量值取绝对值做排序，
   方向反掉的因子（OOS IC < 0）被当成「最强的因子」排到图最上面；真实语料 95 份带衰减表
   的 report、3435 行里 268 行 `ic_oos < 0`，49/95 份的图里混进负 IC 行（合计 130 行），
   3/95 份直接被顶掉一个正 IC 行。
2. `|| 0` 当真值回落：`null`/`NaN` 全变 0 参与排序，「没测到」与「测到就是 0」同形。
3. `bestSubset` 自己 `reduce` 取 max，丢掉 §70.270 刚算好的 `subset_curve_summary`
   （`best_z`/`best_n_days`/`inference`/`delta_best_vs_full` 一个不印），
   且 `r.blended != null` 放过 `NaN`（JS 里 `NaN != null` 为真）⇒ 首行是 NaN 时
   `reduce` 恒返回它，页面印 `k=NaN：blended NaN`。

判据现在只在 `static/src/utils/format.js` 写一次（`pickDecayRows` / `subsetPeakText`），
组件只搬。这里钉四层：挑行语义、峰值三态、真跑 node 的输出、结构锁。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")


def _run_node(expr: str, payload) -> object:
    """在 node 里真跑一次 format.js 的 helper（`expr` 拿到 payload 后的表达式）。"""
    node = shutil.which("node")
    if not node:
        pytest.skip("node 不可用，跳过 JS 逐位对账")
    script = (
        "import('" + FORMAT_JS.as_uri() + "').then(m => {"
        "const payload = " + json.dumps(payload, ensure_ascii=False) + ";"
        "console.log(JSON.stringify(" + expr + "));"
        "});"
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _pick(rows, top_n=20):
    return _run_node("m.pickDecayRows(payload.rows, payload.top_n)",
                     {"rows": rows, "top_n": top_n})


def _peak(report):
    return _run_node("m.subsetPeakText(payload.report)", {"report": report})


# ── 一、衰减 Top20 的挑行语义 ────────────────────────────────────────
def test_negative_rows_are_not_ranked_as_strongest():
    """21 个正 IC + 1 个 −0.09：修前 −0.09 排第一，修后它进 negative_rows 且不进 Top20。"""
    rows = [{"name": f"p{i:02d}", "ic_oos": 0.03 + i * 0.001} for i in range(21)]
    rows.append({"name": "flipped", "ic_oos": -0.09})
    got = _pick(rows)
    names = [r["name"] for r in got["rows"]]
    assert "flipped" not in names
    assert len(names) == 20
    # 带符号降序：p20 (0.050) 在首位，p01 (0.031) 垫底
    assert names[0] == "p20" and names[-1] == "p01"
    assert [r["name"] for r in got["negative_rows"]] == ["flipped"]
    assert got["n_negative"] == 1 and got["n_positive"] == 21 and got["n_usable"] == 22


def test_all_negative_curve_keeps_rows_visible():
    """全负（语料 0/95，但可达）：Top20 为空、负行按「越负越前」单列，不能整块消失。"""
    rows = [{"name": "a", "ic_oos": -0.01}, {"name": "b", "ic_oos": -0.30},
            {"name": "c", "ic_oos": -0.05}]
    got = _pick(rows)
    assert got["rows"] == []
    assert [r["name"] for r in got["negative_rows"]] == ["b", "c", "a"]


def test_missing_ic_is_not_zero():
    """`|| 0` 把 null/NaN 写成 0 参与排序；修后它们进 n_missing，不进任何排序集。"""
    rows = [
        {"name": "measured", "ic_oos": 0.02},
        {"name": "null_ic", "ic_oos": None},
        {"name": "nan_ic", "ic_oos": float("nan")},
        {"name": "no_key"},
        {"name": "true_zero", "ic_oos": 0.0},
    ]
    got = _pick(rows)
    assert got["n_missing"] == 3
    assert got["n_usable"] == 2
    assert got["n_total"] == 5
    names = [r["name"] for r in got["rows"]]
    # 真 0.0 保留（不是缺值），因为没有负行，它排在有读数里的最后
    assert names == ["measured", "true_zero"]


def test_tie_break_is_deterministic_by_name():
    rows = [{"name": "beta", "ic_oos": 0.05}, {"name": "alpha", "ic_oos": 0.05},
            {"name": "gamma", "ic_oos": 0.05}]
    assert [r["name"] for r in _pick(rows)["rows"]] == ["alpha", "beta", "gamma"]


def test_empty_table_caliber():
    got = _pick([])
    assert got["caliber"] == "empty"
    assert got["rows"] == [] and got["n_total"] == 0
    assert "空" in got["note"]
    assert _pick([{"name": "x", "ic_oos": 0.01}])["caliber"] == "signed_ic_oos"


def test_note_carries_population_and_negative_count():
    rows = ([{"name": f"p{i}", "ic_oos": 0.01 * (i + 1)} for i in range(25)]
            + [{"name": "n1", "ic_oos": -0.02}, {"name": "n2", "ic_oos": -0.03},
               {"name": "m", "ic_oos": None}])
    got = _pick(rows)
    assert "共 28 个因子" in got["note"]
    assert "2 个方向为负" in got["note"]
    assert "1 个没有 OOS IC 读数" in got["note"]
    assert "n2" in got["title"] and "n1" in got["title"]


# ── 二、曲线峰值的三态 ──────────────────────────────────────────────
def test_peak_prefers_backend_summary():
    """后端已给口径时，页面必须印天数与 z（修前一个都不印）。"""
    report = {
        "subset_curve": [{"k": 11, "blended": 0.04857}, {"k": 12, "blended": 0.04215}],
        "subset_curve_summary": {
            "best_k": 11, "best_ic": 0.04857, "best_z": 2.61, "best_n_days": 118,
            "full_k": 12, "full_ic": 0.04215, "delta_best_vs_full": 0.00642,
            "inference": "paired_bootstrap", "caliber": "ic",
            "blend_rule": "equal_weight_nanmean_across_kinds", "flags": [],
        },
    }
    got = _peak(report)
    assert got["text"].startswith("k=11：0.04857")
    assert "118 天" in got["text"] and "z=2.61" in got["text"]
    assert not got["text"].endswith("*")
    assert got["warn"] is False
    assert "equal_weight_nanmean_across_kinds" in got["title"]
    assert "0.04215" in got["title"] and "+0.00642" in got["title"]


def test_peak_unpaired_and_missing_z_warns():
    """本语料真实的形状：z 与天数都没有、inference=none_unpaired ⇒ 必须带星 + 告警。"""
    report = {
        "subset_curve": [{"k": 11, "blended": 0.04857}],
        "subset_curve_summary": {
            "best_k": 11, "best_ic": 0.04857, "best_z": None, "best_n_days": None,
            "full_k": 12, "full_ic": 0.04215, "delta_best_vs_full": 0.00642,
            "inference": "none_unpaired", "caliber": "ic", "flags": [],
        },
    }
    got = _peak(report)
    assert got["text"].endswith("*")
    assert "z 未测" in got["text"] and "天数未测" in got["text"]
    assert got["warn"] is True
    assert "未配对" in got["title"] and "不得据此删因子" in got["title"]


def test_peak_no_ic_measured_is_third_state():
    report = {"subset_curve": [{"k": 1, "blended": None}],
              "subset_curve_summary": {"best_k": None, "best_ic": None,
                                       "caliber": "none", "flags": ["no_ic_measured"]}}
    got = _peak(report)
    assert got["text"] == "IC 峰值未测"
    assert got["warn"] is False
    assert "no_ic_measured" in got["title"]


def test_peak_fallback_skips_nan_and_warns():
    """早于 §70.270 的 run：只有曲线。首行 NaN 不许让 reduce 一路把它带出来。"""
    report = {"subset_curve": [
        {"k": 1, "blended": float("nan")},
        {"k": 2, "blended": None},
        {"k": 3, "blended": 0.03989},
        {"k": 4, "blended": 0.04100},
    ]}
    got = _peak(report)
    assert got["text"].startswith("k=4：0.04100")
    assert got["text"].endswith("*")
    assert got["warn"] is True
    assert "§70.270" in got["title"] and "不是同一口径" in got["title"]


def test_peak_fallback_tie_break_by_k():
    report = {"subset_curve": [{"k": 5, "blended": 0.03}, {"k": 2, "blended": 0.03}]}
    assert _peak(report)["text"].startswith("k=2：")


def test_peak_without_curve_is_blank():
    assert _peak({})["text"] == ""
    assert _peak({"subset_curve": []})["text"] == ""


def test_peak_all_non_finite_curve():
    got = _peak({"subset_curve": [{"k": 1, "blended": None},
                                  {"k": 2, "blended": float("nan")}]})
    assert "未测" in got["text"]


# ── 三、结构锁：判据只有一份、组件只搬 ──────────────────────────────
def test_component_does_not_recompute_readings():
    vue = ML_PANEL.read_text(encoding="utf-8")
    assert "Math.abs(b.ic_oos" not in vue            # 对量值取绝对值排序
    assert "ic_oos || 0" not in vue                  # 缺值当 0
    assert "b.blended > a.blended" not in vue         # 自己 reduce 取 max
    assert "pickDecayRows" in vue and "subsetPeakText" in vue
    # 后端 §70.270 下发的口径键必须真被消费，不许继续当它不存在
    assert "subset_curve_summary" in FORMAT_JS.read_text(encoding="utf-8")


def test_helpers_have_single_implementation():
    js = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function pickDecayRows" in js
    assert "export function subsetPeakText" in js
    for path in (ROOT / "static" / "src").rglob("*.vue"):
        src = path.read_text(encoding="utf-8")
        assert "function pickDecayRows" not in src, path
        assert "function subsetPeakText" not in src, path


# ── 四、真实语料：修后 Top20 里一条负 IC 都不许有 ────────────────────
@pytest.mark.skipif(not STACKING.is_dir(), reason="本机没有 stacking 语料")
def test_corpus_top20_has_no_reversed_factor():
    reports = sorted(STACKING.glob("*/report.json"))
    checked = 0
    changed = 0
    neg_in_top = 0
    for path in reports:
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # 损坏的 report 不参与
            continue
        rows = [r for r in (rep.get("decay_table") or []) if isinstance(r, dict)]
        if not rows:
            continue
        checked += 1
        got = _pick(rows)
        for r in got["rows"]:
            if (r.get("ic_oos") or 0) < 0:
                neg_in_top += 1
        legacy = sorted(rows, key=lambda r: -abs(r.get("ic_oos") or 0))[:20]
        if [r.get("name") for r in legacy] != [r.get("name") for r in got["rows"]]:
            changed += 1
    assert checked >= 90, checked
    assert neg_in_top == 0                      # 修后：反向因子永不进 Top20
    assert changed >= 1                         # 修前修后确实不是同一批行
