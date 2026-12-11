"""§70.279 / 缺陷 OO：headline 卡的三个数都印错了主语。

`MlPanel.vue` 的 headline（第 377–398 行）三张卡，各印错一处：

1. **`engine_gate`**：`activeReport.gate?.passed ? '通过' : '未过'`——两态。真实语料 97 份
   report 里 **2 份**没有 `gate` 块（`20260909_hrp_2023rolling` / `20260909_scheme_multi`），
   页面把「没跑过门禁」印成「未过」+ 标红。同一个判据的另外两处（训练列表行、库条目）
   早已改走 `format.js::gateCell`（§70.274 / 缺陷 OI 的次生病），这一处漏改（纪律 372）。
2. **`特征 / 折数`**：`(feature_names||[]).length / folds`——
   ①`folds` 是**切出来的折数**，含不出任何 OOS 预测的退化折（数据右端 OOS 只 1 个交易日、
   标签未成熟、`skipped`）。真实语料 **38/97 份**切出折数高于有效折数（30 份 2→1、
   1 份 3→2），而 `min_folds>=2` 这条准入线要剔除**正是**这一档（§50.3：`folds=1` 的
   折级 IC 中位 −0.0310、1/8 为正 vs `folds>=2` +0.0683、84/86 为正）；
   ②两个不同母体的计数用 `/` 拼成**比值形状**（12 个特征除以 2 折没有含义）。
3. 侧栏每一行的 `t.n_folds ?? '—'` 是同一处错误的第二个读点。

判据只有一份：`alphaagent/core/fold_counts.py`（训练侧 `model.count_effective_folds`、
准入门控 `admit_ml_runs._folds` 一族、页面三处共用），三态：
`effective=None` 是**数不出**（不是 0），`count_for_threshold` 才是门槛口径。

本测试钉五层：判据三态 / 反推与训练侧同源 / 两个服务都下发 / 读侧文案（真跑 node）/
真语料不变式与结构锁。
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLD_PY = ROOT / "alphaagent" / "core" / "fold_counts.py"
ADMIT_PY = ROOT / "scripts" / "admit_ml_runs.py"
MODEL_PY = ROOT / "alphaagent" / "factor" / "stacking" / "model.py"
STACKING_PY = ROOT / "backend" / "stacking_service.py"
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
OPS_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlOpsPanel.vue"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")

from alphaagent.core.fold_counts import (  # noqa: E402
    FOLD_SOURCE_TOKENS,
    fold_counts_from_lists,
    fold_counts_of_report,
    fold_entry_ok,
    fold_report_lists,
)


# ─────────────────── 第一层：判据三态 ───────────────────

def test_entry_judgement_three_states():
    """有效 = 至少一条 `not skipped and n_oos > 0`；缺席/全 skipped/n_oos=0 都不算。"""
    assert fold_entry_ok([{"n_oos": 30, "n_days": 30, "n_train": 500}])[0] is True
    assert fold_entry_ok([{"n_oos": 1, "n_days": 1}])[0] is True
    assert fold_entry_ok([{"skipped": True, "n_oos": 30}])[0] is False
    assert fold_entry_ok([{"n_oos": 0}])[0] is False
    assert fold_entry_ok([{"n_oos": None}])[0] is False
    assert fold_entry_ok([])[0] is False
    assert fold_entry_ok([None, "x"])[0] is False
    # 「任一有效即有效」+ best_days 取最大值
    ok, days, ntr = fold_entry_ok([
        {"skipped": True, "n_oos": 99, "n_days": 99, "n_train": 1000},
        {"n_oos": 5, "n_days": 7, "n_train": 300},
        {"n_oos": 6, "n_days": 11, "n_train": 200},
    ])
    assert ok is True and days == 11 and ntr == 1000


def test_counts_from_lists_same_slot_any_list_counts():
    """分频/分模型的折是同一份 `folds`：同一折序位任一条有产出即有效。"""
    diag = fold_counts_from_lists([
        [{"n_oos": 30}, {"skipped": True}],
        [{"skipped": True}, {"n_oos": 12}],
    ])
    assert diag == {"generated": 2, "effective": 2, "degenerate": [], "n_lists": 2}
    assert fold_counts_from_lists([]) is None
    assert fold_counts_from_lists([[]]) is None


def test_report_readout_prefers_stored_then_derived():
    """三级来源：落盘真值 → 条目反推 → 切出折数（严格顺序，且 `effective` 不回落）。"""
    stored = fold_counts_of_report({
        "folds": 4, "folds_effective": 3,
        "fold_metrics": {"ridge": [{"oos_start": "2025-01-01", "n_oos": 30},
                                   {"oos_start": "2025-07-01", "skipped": True},
                                   {"oos_start": "2026-01-01", "n_oos": 20},
                                   {"oos_start": "2026-07-01", "n_oos": 10}]},
    })
    assert stored["source"] == "effective" and stored["effective"] == 3
    assert stored["count_for_threshold"] == 3 and stored["written"] is True
    assert stored["note"] == "stored_effective"

    derived = fold_counts_of_report({
        "folds": 2,
        "fold_metrics": {"ridge": [{"oos_start": "2025-01-01", "n_oos": 30, "n_days": 30},
                                   {"oos_start": "2025-07-01", "skipped": True,
                                    "n_oos": 0, "n_days": 0}]},
    })
    assert derived["source"] == "derived" and derived["effective"] == 1
    assert derived["generated"] == 2 and derived["degenerate"] == [2]
    assert derived["count_for_threshold"] == 1 and derived["n_lists"] == 1

    only = fold_counts_of_report({"folds": 4})
    assert only["source"] == "generated" and only["effective"] is None
    assert only["count_for_threshold"] == 4 and only["note"] == "generated_only"

    none = fold_counts_of_report({})
    assert none["source"] == "none" and none["effective"] is None
    assert none["count_for_threshold"] is None and none["note"] == "no_fold_count"

    for out in (stored, derived, only, none):
        assert out["source"] in FOLD_SOURCE_TOKENS
        assert set(out) == {
            "generated", "effective", "source", "count_for_threshold",
            "degenerate", "n_lists", "written", "note",
        }, "形状恒定——缺测是 None，不是缺键"


def test_entry_count_mismatch_is_refused_not_guessed():
    """条目数与 `folds` 对不上 ⇒ 反推被拒（effective=None），但「数过」要留痕。"""
    out = fold_counts_of_report({"folds": 3, "fold_metrics": {"ridge": [
        {"oos_start": "2025-01-01", "n_oos": 9}]}})
    assert out["effective"] is None
    assert out["source"] == "generated" and out["n_lists"] == 1
    assert out["note"] == "derived_mismatch_generated"
    assert out["count_for_threshold"] == 3


def test_bool_and_nonsense_fold_counts_are_none():
    """`True` 不是 1 折，`1.5` 不截断，负数/NaN/inf 都不是读数（纪律 301/307）。"""
    for bad in (True, False, 1.5, -2, "2", None, float("nan"), float("inf")):
        assert fold_counts_of_report({"folds": bad})["generated"] is None, bad
    assert fold_counts_of_report({"folds": 3.0})["generated"] == 3


def test_fold_metrics_shape_two_generations():
    """两种历史形状都要收：整模型 `{ridge:[...]}` 与 `per_frequency[组]["fold_metrics"]`。"""
    whole = {"fold_metrics": {
        "ridge": [{"oos_start": "2025-01-01", "n_oos": 5},
                  {"oos_start": "2025-07-01", "n_oos": 6}],
        "lgbm": [{"oos_start": "2025-01-01", "n_oos": 5},
                 {"oos_start": "2025-07-01", "n_oos": 6}]}}
    per_freq = {"per_frequency": {"daily": {"fold_metrics": [
        {"oos_start": "2025-01-01", "n_oos": 5},
        {"oos_start": "2025-07-01", "n_oos": 6}]}}}
    assert len(fold_report_lists(whole)) == 2
    assert len(fold_report_lists(per_freq)) == 1
    # `fold_diag` 的诊断明细（带 `reason`）不许混进来：混进来会把有效折数压低
    diag = {"fold_metrics": [{"oos_start": "2024-01-01", "reason": "degenerate"}]}
    assert fold_report_lists(diag) == []


# ─────────────────── 第二层：一处判据、三处消费 ───────────────────

def test_admit_helpers_delegate_to_the_single_source():
    """准入侧四个 helper 必须与模块逐位一致（它们过去各写一遍）。"""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from admit_ml_runs import (  # noqa: E402
        _fold_report_lists, _folds, _folds_derived, _folds_generated, _folds_source,
    )
    rep = {
        "folds": 2,
        "fold_metrics": {"ridge": [{"n_oos": 30}, {"skipped": True}]},
    }
    c = fold_counts_of_report(rep)
    assert _fold_report_lists(rep) == fold_report_lists(rep)
    assert _folds(rep) == c["count_for_threshold"] == 1
    assert _folds_derived(rep) == c["effective"] == 1
    assert _folds_generated(rep) == c["generated"] == 2
    assert _folds_source(rep) == c["source"] == "derived"


def test_model_delegates_to_the_single_source():
    """训练侧的 `count_effective_from_reports` 只在模块之外留薄别名。"""
    src = MODEL_PY.read_text(encoding="utf-8")
    assert "from alphaagent.core.fold_counts import" in src
    assert "return fold_counts_from_lists(report_lists)" in src
    assert "return fold_entry_ok(entries)" in src
    # 判据本体不许在 model 里再出现一遍
    assert "not e.get" not in src.split("def _fold_entries_ok")[1].split("def ")[1]
    from alphaagent.factor.stacking.model import count_effective_from_reports
    lists = fold_report_lists({"fold_metrics": [{"n_oos": 4}, {"skipped": True}]})
    assert count_effective_from_reports(lists) == fold_counts_from_lists(lists)


def test_admit_does_not_import_the_heavy_stack():
    """读侧工具不许为了数折数去拉 numba/pandas（这就是单开 `alphaagent/core` 的理由）。"""
    src = ADMIT_PY.read_text(encoding="utf-8")
    assert "from alphaagent.core.fold_counts import" in src
    assert "from alphaagent.factor.stacking.model import count_effective_from_reports" not in src
    head = FOLD_PY.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(numpy|pandas)\b", head, re.M)


def test_both_services_publish_fold_counts():
    """两个下发点（训练列表 / 详情）都必须带上形状恒定的读数。"""
    src = STACKING_PY.read_text(encoding="utf-8")
    assert 'item["fold_counts"] = fold_counts_of_report(report)' in src
    assert 'report["fold_counts"] = fold_counts_of_report(report)' in src
    assert 'item["n_folds"] = report.get("folds")' in src, "旧键保留原义，供兼容读者"
    assert "from alphaagent.core.fold_counts import fold_counts_of_report" in src


# ─────────────────── 第三层：读侧唯一实现（真跑 node） ───────────────────

_JS_HARNESS = r"""
import { foldCountsText, featureFoldText, gateCell } from '../static/src/utils/format.js'
const D = { derived: 'derived_from_fold_metrics' }
const out = {
  full:   foldCountsText({fold_counts: {generated: 4, effective: 4, source: 'derived', note: D.derived}}),
  lag:    foldCountsText({fold_counts: {generated: 2, effective: 1, source: 'derived', note: D.derived}}),
  only:   foldCountsText({fold_counts: {generated: 4, effective: null, source: 'generated', note: 'generated_only'}}),
  refuse: foldCountsText({fold_counts: {generated: 2, effective: null, source: 'generated', note: 'derived_mismatch_generated'}}),
  none:   foldCountsText({}),
  legacy: foldCountsText({n_folds: 2}),
  stored: foldCountsText({fold_counts: {generated: 5, effective: 5, source: 'effective', note: 'stored_effective'}}),
  feat:   featureFoldText({feature_names: ['a','b','c'],
                           fold_counts: {generated: 2, effective: 1, source: 'derived', note: D.derived}}),
  featNo: featureFoldText({}),
  gateOn:  gateCell({gate: {passed: true}}),
  gateOff: gateCell({gate: {passed: false}}),
  gateNil: gateCell({gate: {}}),
  gateFlat: gateCell({gate_passed: true, gate: {passed: false}}),
}
console.log(JSON.stringify(out))
"""


def _js() -> dict:
    script = ROOT / "testtmp" / "_fold_counts_harness.mjs"
    script.parent.mkdir(exist_ok=True)
    script.write_text(_JS_HARNESS, encoding="utf-8")
    proc = subprocess.run(["node", str(script)], capture_output=True, text=True,
                          encoding="utf-8", cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_js_fold_cell_prints_effective_not_generated():
    out = _js()
    assert out["full"]["text"] == "有效 4 折" and out["full"]["warn"] is False
    assert out["lag"]["text"] == "有效 1 折（切出 2）" and out["lag"]["warn"] is True
    assert out["stored"]["text"] == "有效 5 折"
    # 有效折数未知时**不回落**成切出折数当有效折数用
    assert out["only"]["text"] == "4 折（有效未测）" and out["only"]["effective"] is None
    assert out["refuse"]["text"] == "2 折（有效未测）"
    assert out["none"]["text"] == "折数未测"
    # 旧后端（只有 n_folds）也不许印成「有效 N 折」
    assert out["legacy"]["text"] == "2 折（有效未测）" and out["legacy"]["warn"] is True


def test_js_titles_say_why():
    """纪律 373：第三态必须带「为什么」，否则「未测」会被读成「0」。"""
    out = _js()
    assert "退化折" in out["lag"]["title"]
    assert "min_folds" in out["lag"]["title"]
    assert "不是可判读" not in out["lag"]["title"]
    assert "未知" in out["only"]["title"]
    assert "对不上" in out["refuse"]["title"]
    for k in ("full", "lag", "only", "refuse", "none"):
        assert out[k]["title"], k


def test_js_feature_fold_is_two_counts_not_a_ratio():
    """12 个特征除以 2 折没有含义：必须是「N 特征 · 有效 M 折」。"""
    out = _js()
    assert out["feat"]["text"] == "3 特征 · 有效 1 折（切出 2）"
    assert "/" not in out["feat"]["text"]
    assert out["featNo"]["text"] == "特征数未测 · 折数未测"
    assert out["featNo"]["nFeatures"] is None


def test_js_gate_cell_accepts_nested_report_gate():
    """headline 卡读的是 `report.gate.passed`（嵌一层），扁平键仍优先。"""
    out = _js()
    assert out["gateOn"]["text"] == "通过" and out["gateOn"]["warn"] is False
    assert out["gateOff"]["text"] == "未过" and out["gateOff"]["state"] == "failed"
    assert out["gateNil"]["text"] == "未测" and out["gateNil"]["warn"] is True
    assert out["gateFlat"]["text"] == "通过"


def test_panel_no_longer_prints_generated_folds():
    """结构锁：三处旧写法一个都不许回来。"""
    panel = ML_PANEL.read_text(encoding="utf-8")
    assert "reportGate.text" in panel and "reportFold.text" in panel
    assert "foldCountsText" in panel and "featureFoldText" in panel
    assert "gateCell(this.activeReport || {})" in panel
    assert "featureFoldText(this.activeReport || {})" in panel
    for bad in (r"activeReport\.gate\?\.passed",
                r"\(activeReport\.feature_names \|\| \[\]\)\.length",
                r"\{\{\s*t\.n_folds"):
        assert not re.search(bad, panel), bad
    fmt = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function foldCountsText" in fmt
    assert "export function featureFoldText" in fmt


def test_ops_panel_is_the_fifth_read_point():
    """运营总览的「特征/折」列是同一个量的第 5 个读出点（纪律 372 的漏网点）。

    修前它是 `{{ t.n_features ?? '—' }} / {{ t.n_folds ?? '—' }}`：分母同样是切出折数，
    同样用 `/` 拼成比值形状。它是本轮唯一在 `MlPanel.vue` 之外的同量读出点，
    所以锁两件事：①不再直接印 `n_folds`；②格子文案来自 `foldCountsText`。
    """
    ops = OPS_PANEL.read_text(encoding="utf-8")
    assert "foldCountsText" in ops, "运营总览必须走唯一实现"
    assert "foldCell(t).text" in ops, "格子文案必须来自 foldCountsText"
    assert "foldCell(t).title" in ops, "读不出/退化折必须带「为什么」"
    assert not re.search(r"t\.n_folds", ops), "运营总览不许直接印切出折数"
    assert not re.search(r"n_features[^\n]*\n?[^\n]*\}\}\s*/\s*\{\{", ops), "不许用 / 把两个计数拼成比值"


# ─────────────────── 第四层：真语料不变式 ───────────────────

def _reports() -> list[tuple[str, dict]]:
    if not STACKING.is_dir():
        pytest.skip("共享语料不在本机")
    out = []
    for f in sorted(STACKING.glob("*/report.json")):
        try:
            rep = json.loads(f.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # noqa: BLE001 - 损坏的 report 由别的测试管
            continue
        if isinstance(rep, dict):
            out.append((f.parent.name, rep))
    if not out:
        pytest.skip("没有 report.json")
    return out


def test_real_corpus_effective_never_exceeds_generated():
    """不变式：有效折数 ≤ 切出折数；且 `count_for_threshold` 只在真的什么都没有时才 None。"""
    rows = _reports()
    for name, rep in rows:
        c = fold_counts_of_report(rep)
        if c["effective"] is not None and c["generated"] is not None:
            assert c["effective"] <= c["generated"], name
        if c["generated"] is not None:
            assert c["count_for_threshold"] is not None, name
        assert c["source"] in FOLD_SOURCE_TOKENS, name


def test_real_corpus_matches_the_frozen_baseline():
    """冻结基线（2026-12-12 实测 97 份）：读侧改口径后必须逐位不变。

    `derived` 91 / `generated` 6；切出折数 > 有效折数 **38** 份（30 份 2→1）；
    这 38 份就是页面过去虚高的那批 —— 判据一改口径就会变，所以钉死。
    """
    rows = _reports()
    src: dict[str, int] = {}
    over = 0
    for name, rep in rows:
        c = fold_counts_of_report(rep)
        src[c["source"]] = src.get(c["source"], 0) + 1
        if c["effective"] is not None and c["generated"] is not None:
            assert 0 <= c["effective"] <= c["generated"], name
            if c["generated"] > c["effective"]:
                over += 1
        # 与准入侧的读法必须逐位一致（同一份判据的两条入口）
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from admit_ml_runs import _folds, _folds_source  # noqa: E402
        assert _folds(rep) == c["count_for_threshold"], name
        assert _folds_source(rep) == c["source"], name
    assert src.get("derived") == 91, src
    assert src.get("generated") == 6, src
    assert over == 38, over
