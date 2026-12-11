"""缺陷 OG / §70.272：「多样性增益」把不同 label 节拍的单因子 IC 混在一个 max 里。

修前 `MlPanel.vue`：

```js
bestSingleIc() {                      // 全表取最大，不看 frequency
  const ics = rows.map(r => r.ic_oos).filter(v => Number.isFinite(Number(v)))
  return ics.length ? Math.max(...ics.map(Number)) : null
}
diversificationGain() { return this.blendedIc - this.bestSingleIc }
```

三个病：
1. `--split-models` 下 `decay_table` 的每一行是**按它所属频段自己的 label 节拍**算的
   （`train_ml_composite.py::decay_table(..., horizon_days=gr.label_days)` 并打上
   `row["frequency"]`），而 `oos_ic_blended` 是**融合后统一节拍**
   （`forward_return_label(panel, args.label_days)`）⇒ 拿 20 日标签的单因子 IC
   去减 5 日标签的组合 IC。真实语料 95 份带衰减表里 **21 份**是混节拍表，
   **16 份**的 argmax 落在非本 run 节拍（全是 20d），差距 +0.0255 ~ +0.0522。
2. 「最强」是 N 个点估计里挑出来的最大，N 从 8 到 51 不等，页面一个字都不说；
   单行拿到几天（`n_oos_days`）也不说（本语料 0/3435 行有该键，属 §70.261 之后的新键）。
3. `diversificationGain >= 0 ? 'ic-pos' : 'ic-neg'` 对 `null` 恒为 `false`
   ⇒ 算不出来时印一个空白 + 红色（缺值被画成「负增益」）。

判据现在只在 `static/src/utils/format.js::diversityGainText` 写一次，组件只搬。
这里钉四层：节拍对齐、母体与三态、真语料不变式、结构锁。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")


def _run_node(expr: str, payload) -> object:
    """在 node 里真跑一次 format.js 的 helper（`expr` 拿到 payload 后的表达式）。

    payload 走临时文件而不是命令行 —— 真实 report 的 JSON 塞进 `-e` 会撞
    Windows 的命令行长度上限（`WinError 206 文件名或扩展名太长`）。
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("node 不可用，跳过 JS 逐位对账")
    with tempfile.TemporaryDirectory() as td:
        data = Path(td) / "payload.json"
        data.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        script = (
            "import('" + FORMAT_JS.as_uri() + "').then(async m => {"
            "const fs = await import('node:fs');"
            "const payload = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));"
            "console.log(JSON.stringify(" + expr + "));"
            "});"
        )
        out = subprocess.run(
            [node, "--input-type=module", "-e", script, str(data)],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _gain(report):
    return _run_node("m.diversityGainText(payload.report)", {"report": report})


def _mixed_report():
    """一个真形状的混节拍 run：label_days=5，表里 1d/5d/20d 三档都有，20d 的最大。"""
    return {
        "label_days": 5,
        "oos_ic_blended": {"ic_mean": 0.0850},
        "decay_table": [
            {"name": "b2x_mom20", "ic_oos": 0.1230, "frequency": "20d"},
            {"name": "ov_gap_w20_q05_e3", "ic_oos": 0.0708, "frequency": "5d"},
            {"name": "t3_cold_trend80", "ic_oos": 0.0661, "frequency": "5d"},
            {"name": "sml_insz_atc5z", "ic_oos": -0.0208, "frequency": "1d"},
        ],
    }


# ── 一、节拍对齐：最强单因子只在本 run 的 label 节拍里取 ──────────────
def test_best_single_is_picked_inside_own_horizon():
    got = _gain(_mixed_report())
    # 全表最大是 20d 的 +0.1230；同节拍 5d 的最大是 +0.0708
    assert got["best"] == pytest.approx(0.0708), got
    assert got["gain"] == pytest.approx(0.0850 - 0.0708, abs=1e-12)
    assert got["caliber"] == "same_horizon"
    assert got["n_candidates"] == 2          # 两个 5d 候选
    assert got["n_dropped"] == 2             # 一条 20d + 一条 1d 被排除
    assert got["warn"] is True               # 与旧读数不同 ⇒ 必须在页面上可见


def test_dropped_bands_are_named_in_note():
    got = _gain(_mixed_report())
    assert "20d×1" in got["note"] and "1d×1" in got["note"]
    assert "已排除 2 条异节拍读数" in got["note"]
    assert "同节拍 5d" in got["note"]


def test_sign_flips_relative_to_the_mixed_caliber():
    """同一份 report：跨节拍取 max ⇒ 增益为负；同节拍 ⇒ 增益为正。"""
    rep = _mixed_report()
    legacy = rep["oos_ic_blended"]["ic_mean"] - max(r["ic_oos"] for r in rep["decay_table"])
    assert legacy < 0
    assert _gain(rep)["gain"] > 0


def test_non_split_run_keeps_every_row():
    """非 --split-models 的 run 没有 frequency 键，全部行本来就同节拍。"""
    rep = {
        "label_days": 5,
        "oos_ic_blended": {"ic_mean": 0.04},
        "decay_table": [{"name": "a", "ic_oos": 0.07}, {"name": "b", "ic_oos": 0.09}],
    }
    got = _gain(rep)
    assert got["caliber"] == "single_horizon"
    assert got["best"] == pytest.approx(0.09)
    assert got["n_candidates"] == 2 and got["n_dropped"] == 0
    assert got["warn"] is False              # 与旧读数一致 ⇒ 不告警


# ── 二、三态与母体 ────────────────────────────────────────────────
def test_no_same_horizon_row_is_not_measured():
    rep = _mixed_report()
    rep["decay_table"] = [{"name": "b2x_mom20", "ic_oos": 0.123, "frequency": "20d"}]
    got = _gain(rep)
    assert got["gain"] is None and got["best"] is None
    assert got["text"] == "未测"
    assert got["caliber"] == "no_same_horizon"
    assert got["warn"] is True
    assert "20d" in got["title"]


def test_missing_label_days_refuses_to_pick():
    rep = {"oos_ic_blended": {"ic_mean": 0.04},
           "decay_table": [{"name": "a", "ic_oos": 0.07, "frequency": "5d"}]}
    got = _gain(rep)
    assert got["gain"] is None and got["caliber"] == "unknown_horizon"
    assert "label_days" in got["title"]


def test_non_finite_candidates_are_not_zero():
    # JSON 里没有 NaN 字面量（浏览器 JSON.parse 也不接受），落到前端只能是字符串/None
    rep = {"label_days": 5, "oos_ic_blended": {"ic_mean": 0.04},
           "decay_table": [{"name": "a", "ic_oos": None},
                           {"name": "b", "ic_oos": "nan"},
                           {"name": "c", "ic_oos": "inf"}]}
    got = _gain(rep)
    assert got["gain"] is None and got["best"] is None
    assert got["text"] == "未测"
    assert got["n_usable"] == 0


def test_true_zero_ic_is_kept_as_candidate():
    rep = {"label_days": 5, "oos_ic_blended": {"ic_mean": 0.04},
           "decay_table": [{"name": "z", "ic_oos": 0.0}, {"name": "y", "ic_oos": -0.01}]}
    got = _gain(rep)
    assert got["best"] == 0.0                # 真 0.0 是读数，不许当缺失
    assert got["gain"] == pytest.approx(0.04)


def test_missing_blended_ic_is_not_measured():
    rep = {"label_days": 5, "oos_ic_blended": {"ic_mean": None},
           "decay_table": [{"name": "a", "ic_oos": 0.07}]}
    got = _gain(rep)
    assert got["best"] == pytest.approx(0.07)
    assert got["gain"] is None and got["text"] == "未测"
    assert got["warn"] is True


def test_tie_break_by_name():
    rep = {"label_days": 5, "oos_ic_blended": {"ic_mean": 0.04},
           "decay_table": [{"name": "zzz", "ic_oos": 0.05}, {"name": "aaa", "ic_oos": 0.05}]}
    got = _gain(rep)
    assert got["bestName"] == "aaa"


def test_n_days_reported_when_present():
    rep = {"label_days": 5, "oos_ic_blended": {"ic_mean": 0.04},
           "decay_table": [{"name": "a", "ic_oos": 0.07, "n_oos_days": 118}]}
    got = _gain(rep)
    assert got["n_days"] == 118
    assert "118 天" in got["title"] and "118 天" in got["note"]


def test_blank_report_is_blank():
    assert _gain({})["text"] == ""
    assert _gain(None)["text"] == ""


# ── 三、结构锁：判据只有一份、组件只搬 ──────────────────────────────
def test_component_does_not_recompute_best_single():
    vue = ML_PANEL.read_text(encoding="utf-8")
    assert "Math.max(...ics" not in vue            # 自己取最大
    assert "bestSingleIc()" not in vue             # 组件里不许再有这个 computed
    assert "diversificationGain()" not in vue      # 同名 computed 也不许回来
    assert "diversityGainText" in vue              # 唯一实现必须是搬进来的那个
    # 缺值不许再被画成负增益：类绑定必须带 gain !== null 守卫
    assert "diversityPick.gain !== null" in vue


def test_helper_has_single_implementation():
    js = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function diversityGainText" in js
    assert "GAIN_CALIBER_RULE = 'same_horizon'" in js
    for path in (ROOT / "static" / "src").rglob("*.vue"):
        src = path.read_text(encoding="utf-8")
        assert "function diversityGainText" not in src, path


# ── 四、真实语料：混节拍被纠正，非混节拍一个都不许动 ────────────────
@pytest.mark.skipif(not STACKING.is_dir(), reason="本机没有 stacking 语料")
def test_corpus_horizon_alignment_on_real_reports():
    reports = sorted(STACKING.glob("*/report.json"))
    checked = 0
    mixed = 0
    changed = 0
    flip = 0
    single = 0
    for path in reports:
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # 损坏的 report 不参与
            continue
        rows = [r for r in (rep.get("decay_table") or []) if isinstance(r, dict)]
        if not rows:
            continue
        checked += 1
        blended = rep.get("oos_ic_blended", {}).get("ic_mean")
        vals = [r.get("ic_oos") for r in rows]
        vals = [v for v in vals if isinstance(v, (int, float)) and v == v]
        got = _gain(rep)
        legacy = None
        if vals and isinstance(blended, (int, float)):
            legacy = float(blended) - max(vals)
        if any(isinstance(r.get("frequency"), str) for r in rows):
            mixed += 1
        else:
            single += 1
            assert got["caliber"] == "single_horizon"
            assert got["n_dropped"] == 0
        if legacy is not None and got["gain"] is not None:
            if abs(got["gain"] - legacy) > 1e-12:
                changed += 1
            if (got["gain"] < 0) != (legacy < 0):
                flip += 1
    assert checked >= 90, checked
    assert mixed >= 20 and single >= 70, (mixed, single)
    assert changed >= 15 and changed <= mixed, (changed, mixed)   # 改动只发生在混节拍表
    assert flip >= 10, flip                                      # 且确有符号翻正的
