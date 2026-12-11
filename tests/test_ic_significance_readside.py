"""§70.278 / 缺陷 ON：IC 的尺子算好了，但读侧一格都没搬。

§70.244（缺陷 NH）已经把「显著性」从 ``ic_ir·√n`` 换成重叠感知的 HAC `z`，
`train_ml_composite._blended_oos_ic` 也把它连同 `z_iid`/`variance_inflation`/`n_eff_overlap`
一起写进 `report["oos_ic_blended"]`。**但两条展示链一个键都没搬**：

* `stacking_service.list_trainings` 只取 `ic_mean` / `ic_ir`（真实语料 97 份 report 里
  带 `z` 的 **0 份**，因为它们都早于 §70.244；但即便新 run 落了 `z`，这一层也读不出来）；
* `composite_factor_service.list_composite_factors` 多取一个 `n_days`，仍然没有 `z`。

于是页面把 IC / ICIR 平铺在列里，读者唯一能自己算的显著性量是 `ic_ir·√n_days`——
**正是被作废的 iid 尺子**。同一语料两遍重算逐日截面 IC 的实测（四个持有周期）：

| `label_days` | `z_iid` | `z_hac` | 膨胀倍数 | 有效天数 |
|---|---|---|---|---|
| 1  | 10.05 | 9.13 | 1.21×  | 468.0 |
| 3  | 12.42 | 8.33 | 2.22×  | 155.3 |
| 10 | 15.32 | 5.96 | 6.62×  | 45.9  |
| 20 | 9.86  | 2.63 | 14.09× | 7.2   |

⇒ 过不过 2 这条线会翻转，且 `√(n/h)` 那种「按重叠期打折」的代理**低估**真实膨胀
（ld=20 时代理 2.67× vs 真实 14.09×）。

本测试钉四层：

1. **归一化三态**（`backend/ic_significance_view.py`）：有 HAC z 才判读；只有 iid 量时
   反解 `z_iid` 并标 `iid_only`（**不判读**）；连 `ic_ir`/`n_days` 都没有 ⇒ `unmeasured`。
2. **两个 list 服务都下发** `oos_ic_sig`（形状恒定，缺测是 `None` 不是缺键）；详情也挂。
3. **读侧唯一实现** `format.js::icSignificanceText` 四态文案（真跑 node 对账）+ 结构锁。
4. **真语料不变式**：带 `z` 的报告绝不许被判成 `iid_only`（反过来也不行）。
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEW_PY = ROOT / "backend" / "ic_significance_view.py"
STACKING_PY = ROOT / "backend" / "stacking_service.py"
CFS_PY = ROOT / "backend" / "composite_factor_service.py"
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
OPS_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlOpsPanel.vue"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")

from backend.ic_significance_view import (  # noqa: E402
    IC_MIN_ABS_Z, ic_significance_readout,
)


# ─────────────────── 第一层：归一化三态 ───────────────────

def test_hac_z_is_passed_through_and_judged():
    """有 HAC z ⇒ 原值透传 + 判读。口径一个都不许被改。"""
    out = ic_significance_readout({
        "ic_mean": 0.095833, "ic_ir": 0.67547, "n_days": 459,
        "z": 5.96, "z_iid": 15.32, "z_method": "hac_bartlett", "z_lags": 9,
        "n_eff_overlap": 45.9, "variance_inflation": 6.62, "readable_ratio": 0.87,
    })
    assert out["verdict"] == "significant" and out["judged"] is True
    assert out["z"] == 5.96 and out["z_iid"] == 15.32
    assert out["z_iid_derived"] is False
    assert out["variance_inflation"] == 6.62 and out["n_eff_overlap"] == 45.9
    assert out["ic_mean"] == 0.095833 and out["n_days"] == 459


def test_flat_z_is_judged_not_significant():
    """|z| < 2 ⇒ `judged_flat`：**判不动**，不许写成「不显著」（那是另一个结论）。"""
    out = ic_significance_readout({"ic_mean": 0.0887, "n_days": 124, "z": 1.70})
    assert out["verdict"] == "judged_flat" and out["judged"] is True


@pytest.mark.parametrize("z,verdict", [(2.0, "significant"), (1.999, "judged_flat")])
def test_z_threshold_boundary(z, verdict):
    """门槛是 `|z| >= 2.0`（含等号），且门槛值来自模块常量而不是散落字面量。"""
    assert IC_MIN_ABS_Z == 2.0
    assert ic_significance_readout({"z": z, "n_days": 100})["verdict"] == verdict


def test_missing_z_falls_back_to_iid_but_refuses_to_judge():
    """存量报告只有 `ic_ir`/`n_days` ⇒ 反解 `z_iid`，但**不判读**（第三态）。"""
    out = ic_significance_readout({"ic_mean": 0.0887, "ic_ir": 0.68228005, "n_days": 124})
    assert out["verdict"] == "iid_only" and out["judged"] is False
    assert out["z"] is None
    assert out["z_iid_derived"] is True
    # 反解式就是 `ic_significance` 自己的式子，不是第二套算法
    assert math.isclose(out["z_iid"], 0.68228005 * math.sqrt(124), rel_tol=0, abs_tol=1e-12)


def test_stored_z_iid_wins_over_derivation():
    """落盘的 `z_iid` 优先于反解（`z_iid_derived` 必须为 False，读侧据此说清来源）。"""
    out = ic_significance_readout({"ic_ir": 0.5, "n_days": 200, "z_iid": 3.21})
    assert out["z_iid"] == 3.21 and out["z_iid_derived"] is False


def test_no_readings_is_unmeasured_with_constant_key_shape():
    """一片空白 ⇒ `unmeasured`，且**键形状恒定**（读侧不用猜键在不在）。"""
    for block in (None, {}, {"ic_mean": None, "ic_ir": None, "n_days": None}):
        out = ic_significance_readout(block)
        assert out["verdict"] == "unmeasured" and out["judged"] is False
        for key in ("ic_mean", "ic_ir", "n_days", "z", "z_iid", "z_method", "z_lags",
                    "n_eff_overlap", "variance_inflation", "readable_ratio",
                    "horizon_days"):
            assert key in out and out[key] is None


def test_bool_and_nonfinite_are_not_readings():
    """`True` / `nan` / `inf` 都不是读数（`float(True)==1.0`、`nan<2` 恒 False）。"""
    out = ic_significance_readout({"ic_ir": True, "n_days": True, "z": True})
    assert out["verdict"] == "unmeasured" and out["z"] is None and out["n_days"] is None
    out2 = ic_significance_readout({"z": float("nan"), "z_iid": float("inf"),
                                    "ic_ir": 0.5, "n_days": 10})
    assert out2["z"] is None and out2["verdict"] == "iid_only"
    assert math.isclose(out2["z_iid"], 0.5 * math.sqrt(10), abs_tol=1e-12)


def test_n_days_zero_does_not_derive():
    """`n_days=0` 时 `√0=0` 会伪造「z=0 = 完全不显著」⇒ 不许反解。"""
    out = ic_significance_readout({"ic_ir": 0.9, "n_days": 0})
    assert out["z_iid"] is None and out["verdict"] == "unmeasured"


# ─────────────────── 第二层：两个服务都下发 ───────────────────

def _write_report(out_dir: Path, blended: dict | None, *, label_days=5) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "scheme": "ml", "mining_end": "2026-06-30", "label_days": label_days,
        "args": {"label_days": label_days}, "folds": 3, "feature_names": ["f1", "f2"],
        "gate": {"passed": True}, "fold_metrics": {}, "decay_table": [],
    }
    if blended is not None:
        report["oos_ic_blended"] = blended
    (out_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return out_dir


def test_list_trainings_publishes_significance(tmp_path, monkeypatch):
    """修前 `list_trainings` 只搬 `oos_ic_mean`/`oos_ic_ir`（§70.278）。"""
    from backend import stacking_service as ss
    root = tmp_path / "stacking"
    monkeypatch.setattr(ss, "STACKING_ROOT", root)
    monkeypatch.setattr(ss, "_proc_status", lambda: ("idle", None))
    _write_report(root / "run_hac", {
        "ic_mean": 0.0719, "ic_ir": 0.5388, "n_days": 466,
        "z": 8.33, "z_iid": 12.42, "variance_inflation": 2.22, "z_lags": 2,
    }, label_days=3)
    _write_report(root / "run_old", {"ic_mean": 0.0887, "ic_ir": 0.68228, "n_days": 124},
                  label_days=20)
    items = {it["train_id"]: it for it in ss.list_trainings(limit=10)}
    assert items["run_hac"]["oos_ic_sig"]["verdict"] == "significant"
    assert items["run_hac"]["oos_ic_sig"]["z"] == 8.33
    assert items["run_old"]["oos_ic_sig"]["verdict"] == "iid_only"
    assert items["run_old"]["oos_ic_sig"]["z"] is None
    assert items["run_old"]["oos_ic_sig"]["judged"] is False


def test_get_training_attaches_significance(tmp_path, monkeypatch):
    """`MlPanel` headline 读的是 report 详情 ⇒ 详情必须挂同一份归一化块。"""
    from backend import stacking_service as ss
    root = tmp_path / "stacking"
    monkeypatch.setattr(ss, "STACKING_ROOT", root)
    monkeypatch.setattr(ss, "_proc_status", lambda: ("idle", None))
    monkeypatch.setattr(ss, "get_training_events", lambda _t: [])
    _write_report(root / "run_x", {"ic_mean": 0.0604, "ic_ir": 0.4645, "n_days": 468,
                                   "z": 9.13, "z_iid": 10.05})
    detail = ss.get_training("run_x")
    sig = detail["report"]["oos_ic_sig"]
    assert sig["verdict"] == "significant" and sig["z"] == 9.13
    # 原始块不被改写（只新增键，读数逐位不变）
    assert detail["report"]["oos_ic_blended"]["z"] == 9.13
    assert detail["report"]["oos_ic_blended"]["ic_mean"] == 0.0604


@pytest.fixture()
def cf_db(tmp_path, monkeypatch):
    from backend import composite_factor_service as cfs
    path = tmp_path / "cf.db"
    monkeypatch.setattr(cfs, "DB_PATH", path)
    return path


def test_list_composite_factors_publishes_significance(cf_db):
    """库表同病（修前 `n_days` 都有了、`z` 还是没有）。"""
    from backend import composite_factor_service as cfs
    con = sqlite3.connect(cf_db)
    try:
        con.execute(
            "CREATE TABLE composite_factors (id TEXT PRIMARY KEY, name TEXT, scheme TEXT,"
            " created_at TEXT, train_id TEXT, metrics_json TEXT, provenance_json TEXT,"
            " features_json TEXT, note TEXT)"
        )
        con.execute(
            "INSERT INTO composite_factors VALUES (?,?,?,?,?,?,?,?,?)",
            ("cf1", "组合A", "ml", "2026-12-12T00:00:00", "run1",
             json.dumps({"oos_ic_blended": {"ic_mean": 0.0887, "ic_ir": 0.68228,
                                            "n_days": 124}}),
             json.dumps({"label_days": 20}), json.dumps({"feature_names": ["f1"]}), ""),
        )
        con.commit()
    finally:
        con.close()
    row = cfs.list_composite_factors(limit=5)[0]
    assert row["oos_ic_sig"]["verdict"] == "iid_only"
    assert math.isclose(row["oos_ic_sig"]["z_iid"], 0.68228 * math.sqrt(124), abs_tol=1e-9)
    assert row["oos_ic_sig"]["z"] is None


def test_services_do_not_implement_their_own_ruler():
    """结构锁：唯一实现只能在 `ic_significance_view`，服务里不许再出现 `sqrt` 反解。"""
    for path in (STACKING_PY, CFS_PY):
        src = path.read_text(encoding="utf-8")
        assert "ic_significance_readout" in src, path.name
        assert not re.search(r"ic_ir[\"']?\)?\s*\*\s*math\.sqrt", src), path.name
    view = VIEW_PY.read_text(encoding="utf-8")
    assert "IC_MIN_ABS_Z = 2.0" in view
    for verdict in ("significant", "judged_flat", "iid_only", "unmeasured"):
        assert verdict in view


# ─────────────────── 第三层：读侧唯一实现（真跑 node） ───────────────────

_JS_HARNESS = r"""
import { icSignificanceText } from '../static/src/utils/format.js'
const cases = [
  ['hac', {oos_ic_sig: {z: 5.96, z_iid: 15.32, n_days: 459, ic_ir: 0.6755,
                        variance_inflation: 6.62, n_eff_overlap: 45.9, z_lags: 9,
                        z_method: 'hac_bartlett', verdict: 'significant', judged: true}}],
  ['flat', {oos_ic_sig: {z: 1.7, n_days: 124, verdict: 'judged_flat', judged: true}}],
  ['iid', {oos_ic_sig: {z: null, z_iid: 7.5989, z_iid_derived: true, n_days: 124,
                        verdict: 'iid_only', judged: false}}],
  ['none', {oos_ic_sig: {z: null, z_iid: null, n_days: null, verdict: 'unmeasured'}}],
  ['noblock', {}],
]
const out = {}
for (const [k, row] of cases) out[k] = icSignificanceText(row)
console.log(JSON.stringify(out))
"""


def _js() -> dict:
    script = ROOT / "testtmp" / "_ic_sig_harness.mjs"
    script.parent.mkdir(exist_ok=True)
    script.write_text(_JS_HARNESS, encoding="utf-8")
    proc = subprocess.run(["node", str(script)], capture_output=True, text=True,
                          encoding="utf-8", cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_js_cell_four_states():
    out = _js()
    assert out["hac"]["text"] == "z +5.96" and out["hac"]["judged"] is True
    assert out["hac"]["warn"] is False
    assert out["flat"]["text"].endswith("判不动") and out["flat"]["warn"] is True
    assert out["iid"]["text"] == "iid z +7.60*" and out["iid"]["judged"] is False
    assert out["iid"]["warn"] is True
    assert out["none"]["text"] == "未测" and out["none"]["verdict"] == "unmeasured"
    assert out["noblock"]["text"] == "未测"


def test_js_iid_title_says_it_is_not_judgeable():
    """带 `*` 的 iid z 必须在 title 里写明「不可判读」，否则 `*` 会被当脚注。"""
    out = _js()
    assert "不可判读" in out["iid"]["title"] or "不是可判读" in out["iid"]["title"]
    assert "2" in out["iid"]["title"]          # 门槛出现在说明里
    assert "n_days" in out["iid"]["title"] or "天数" in out["iid"]["title"]


def test_panels_only_move_the_result():
    """结构锁：两个面板都不许自己从 `ic_ir·√n` 反解，只许搬 `icSignificanceText`。"""
    ops = OPS_PANEL.read_text(encoding="utf-8")
    panel = ML_PANEL.read_text(encoding="utf-8")
    for src, name in ((ops, "MlOpsPanel"), (panel, "MlPanel")):
        assert "icSignificanceText" in src, name
        assert not re.search(r"Math\.sqrt\([^)]*n_?days", src), name
        assert "显著性" in src, name
    assert "icSig(t).text" in ops
    assert "icSig(c).text" in panel
    assert "reportIcSig.text" in panel
    fmt = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function icSignificanceText" in fmt


# ─────────────────── 第四层：真语料不变式 ───────────────────

def test_real_corpus_verdict_matches_available_keys():
    """真语料不变式：有 `z` ⇒ 不许判成 `iid_only`；没有 `z` ⇒ 不许判成显著。"""
    if not STACKING.is_dir():
        pytest.skip("共享语料不在本机")
    files = sorted(STACKING.glob("*/report.json"))
    if not files:
        pytest.skip("没有 report.json")
    n = 0
    for f in files:
        try:
            report = json.loads(f.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # noqa: BLE001 - 损坏的 report 由别的测试管
            continue
        blended = report.get("oos_ic_blended")
        if not isinstance(blended, dict):
            continue
        out = ic_significance_readout(blended)
        n += 1
        if "z" in blended and blended["z"] is not None:
            assert out["verdict"] != "iid_only", f
        else:
            assert out["verdict"] != "significant", f
            assert out["judged"] is False, f
    assert n > 0
