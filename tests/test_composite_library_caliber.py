"""§70.273 / 缺陷 OH：组合因子库把不同预测周期的 OOS IC 当成同一个数。

四层各钉一遍：

1. **身份**：`label_days` 必须进指纹（同特征、同挖掘终点、只改持有周期的两次 run 不是同一个东西），
   旧指纹保留只用于找回存量条目。
2. **口径块**：条目落库时必须带 `caliber`（修前 17/17 条 `metrics_json` 里一格口径都没有）。
3. **判定**：`compare_composite_quality` 在两端周期不同/读不出时走第三态，**不许**落成
   「实测更差」；同周期才按带符号代数值比大小。
4. **读侧**：`format.js::compositeIcText` 三态 + 组件只搬运（跑真 node 对账 + 结构锁）。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sqlite3
from pathlib import Path

import pytest

from backend import composite_factor_service as cfs

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
SERVICE_PY = ROOT / "backend" / "composite_factor_service.py"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")


# ─────────────────── 第一层：指纹身份 ───────────────────

def test_fingerprint_differs_by_horizon():
    """同特征 / 同挖掘终点 / 同方案，只改持有周期 ⇒ 必须不同指纹。"""
    feats = ["f1", "f2"]
    assert cfs.compute_combo_fingerprint("ml", feats, "2026-06-30", label_days=5) != \
        cfs.compute_combo_fingerprint("ml", feats, "2026-06-30", label_days=20)


def test_fingerprint_stable_and_order_free():
    feats_a = ["f2", "f1"]
    feats_b = ["f1", "f2"]
    fp = cfs.compute_combo_fingerprint("ml", feats_a, "2026-06-30", label_days=5)
    assert fp == cfs.compute_combo_fingerprint("ml", feats_b, "2026-06-30", label_days=5)
    assert len(fp) == 16


def test_fingerprint_unknown_horizon_is_its_own_identity():
    """周期读不出 ⇒ 单独一个身份（既不是 5 日也不是 20 日），且与「显式 5 日」不同。"""
    feats = ["f1"]
    unknown = cfs.compute_combo_fingerprint("ml", feats, "2026-06-30", label_days=None)
    five = cfs.compute_combo_fingerprint("ml", feats, "2026-06-30", label_days=5)
    assert unknown != five
    assert unknown == cfs.compute_combo_fingerprint("ml", feats, "2026-06-30")


def test_legacy_fingerprint_matches_pre_fix_formula():
    """旧指纹必须逐位等于修前公式（否则存量 17 条一条都找不回来）。"""
    feats = ["f1", "f2"]
    old = hashlib.sha256("ml|f1,f2|2026-06-30".encode("utf-8")).hexdigest()[:16]
    assert cfs.legacy_combo_fingerprint("ml", feats, "2026-06-30") == old
    assert cfs.legacy_combo_fingerprint("ml", feats, "2026-06-30") != \
        cfs.compute_combo_fingerprint("ml", feats, "2026-06-30", label_days=5)


def test_fingerprint_has_version_prefix_and_horizon_token():
    """结构锁：新指纹的原料里必须有版本号与持有周期，缺一个就退回修前的撞车态。"""
    src = SERVICE_PY.read_text(encoding="utf-8")
    start = src.index("def compute_combo_fingerprint(")
    body = src[start:src.index("def legacy_combo_fingerprint(")]
    assert "_FP_VERSION" in body
    assert "_horizon_token(" in body
    assert "ld=" in body


# ─────────────────── 第二层：口径块来源 ───────────────────

@pytest.mark.parametrize("value,expected", [
    (5, 5), (5.0, 5), ("20", 20), (20, 20),
    (None, None), (0, None), (-1, None), ("", None), ("abc", None),
    (float("nan"), None), (float("inf"), None), (True, None), (False, None),
])
def test_horizon_of_three_state(value, expected):
    """`_horizon_of` 是三态：读不出/非法必须是 `None`，不是 0 也不是 5。"""
    assert cfs._horizon_of({"label_days": value}) == expected


def test_caliber_from_report_prefers_args():
    """`report["args"]` 是运行身份真源（§70.264），压过顶层读数。"""
    report = {"args": {"label_days": 20, "score_smooth": 20}, "label_days": 5}
    assert cfs._caliber_from_report(report)["label_days"] == 20


def test_caliber_from_report_falls_back_to_toplevel():
    assert cfs._caliber_from_report({"label_days": 5})["label_days"] == 5


def test_caliber_from_report_unknown_stays_none():
    """未知口径是 `None`（第三态），**不许**回落成默认 5 日。"""
    cal = cfs._caliber_from_report({})
    assert cal["label_days"] is None
    assert cal["score_smooth"] is None


def test_caliber_from_stored_sources():
    """存量条目：`metrics["caliber"]` → `provenance` → 顶层键。"""
    from_caliber = cfs._caliber_from_stored({"caliber": {"label_days": 20}}, {"label_days": 5})
    from_prov = cfs._caliber_from_stored({}, {"label_days": 5})
    from_top = cfs._caliber_from_stored({"label_days": 5})
    assert (from_caliber["label_days"], from_prov["label_days"], from_top["label_days"]) == (20, 5, 5)
    assert cfs._caliber_from_stored({}, {})["label_days"] is None


# ─────────────────── 第三层：判定三态 ───────────────────

def _metrics(ic, label_days=5):
    out = {"oos_ic_blended": {"ic_mean": ic, "n_days": 120, "ic_ir": 0.4}}
    if label_days is not None:
        out["label_days"] = label_days
    return out


def test_same_horizon_signed_compare():
    hi = cfs.compare_composite_quality(_metrics(0.09), _metrics(0.07))
    lo = cfs.compare_composite_quality(_metrics(0.07), _metrics(0.09))
    assert (hi["decision"], hi["reason"], hi["caliber_match"]) == ("overwrite", "new_ic_higher", True)
    assert (lo["decision"], lo["reason"]) == ("skip", "duplicate_inferior")


def test_horizon_mismatch_is_unknown_and_echoes_both():
    """核心回归：跨周期比大小 = 报告一次没发生的比较。"""
    res = cfs.compare_composite_quality(
        _metrics(0.0887, label_days=20), _metrics(0.0709, label_days=5))
    assert res["decision"] == "unknown"
    assert res["reason"] == "horizon_mismatch"
    assert res["caliber_match"] is False
    assert res["new_label_days"] == 20
    assert res["existing_label_days"] == 5
    # 即使新的代数值更高也不许覆盖
    assert res["new_ic_mean"] > res["existing_ic_mean"]


def test_unknown_horizon_is_caliber_unknown_not_inferior():
    res = cfs.compare_composite_quality(_metrics(0.09, label_days=None), _metrics(0.07))
    assert (res["decision"], res["reason"]) == ("unknown", "caliber_unknown")
    assert res["caliber_match"] is None
    assert res["new_label_days"] is None


def test_ic_missing_beats_horizon_checks():
    """检查顺序：IC 缺失先判（`{}` 形态的老证据保留原原因词）。"""
    no_ic = {"label_days": 20}
    res = cfs.compare_composite_quality(no_ic, _metrics(0.07, label_days=5))
    assert res["reason"] == "new_ic_missing"


def test_existing_without_ic_overwrites_even_across_horizon():
    """旧条目没有 IC ⇒ 覆盖不丢证据；口径不匹配照实上报。"""
    res = cfs.compare_composite_quality(
        _metrics(0.05, label_days=20), {"oos_ic_blended": {}, "label_days": 5})
    assert (res["decision"], res["reason"]) == ("overwrite", "existing_ic_missing")
    assert res["caliber_match"] is False


def test_compare_accepts_explicit_calibers():
    """调用方可以直接给口径块（入库路径就这么传，避免二次解析）。"""
    res = cfs.compare_composite_quality(
        _metrics(0.05), _metrics(0.06),
        new_caliber={"label_days": 20}, existing_caliber={"label_days": 20},
    )
    assert res["decision"] == "skip"
    assert res["caliber_match"] is True


def test_compare_body_has_no_abs():
    """结构锁（纪律 302 的延续）：这几条判据里不许再出现 `abs(` 调用。"""
    import ast

    tree = ast.parse(SERVICE_PY.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "compare_composite_quality")
    calls = [
        n.func.id for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "abs" not in calls


# ─────────────────── 第四层：入库 / 列表 ───────────────────

_MISSING = object()


def _write_report(out_dir: Path, ic, *, label_days=5, features=("f1", "f2"),
                  mining_end="2026-06-30") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "scheme": "ml",
        "scheme_label": "ML 组合",
        "mining_end": mining_end,
        "panel_start": "2023-01-01",
        "panel_end": "2024-12-31",
        "score_smooth": label_days,
        "feature_names": list(features),
        "dropped": [],
        "eval_mode": "tuning",
        "blind_test_isolated": True,
        "decay_table": [],
        "gate": {"passed": True, "fail_reasons": []},
        "fold_metrics": {},
        "scheme_compare": {},
    }
    if label_days is not None:
        report["label_days"] = label_days
        report["args"] = {"label_days": label_days, "scheme": "ml"}
    if ic is not _MISSING:
        report["oos_ic_blended"] = {"ic_mean": ic, "n_days": 120, "ic_ir": 0.4}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return out_dir


@pytest.fixture()
def db(tmp_path, monkeypatch):
    path = tmp_path / "cf.db"
    monkeypatch.setattr(cfs, "DB_PATH", path)
    return path


def _rows(db_path: Path) -> list[sqlite3.Row]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        return list(con.execute("SELECT * FROM composite_factors").fetchall())
    finally:
        con.close()


def test_same_features_different_horizon_saves_two_rows(db, tmp_path):
    """核心回归：只改持有周期的两次 run 必须落成两条，而不是互相覆盖。"""
    _write_report(tmp_path / "run_ld5", 0.0709, label_days=5)
    _write_report(tmp_path / "run_ld20", 0.0887, label_days=20)
    first = cfs.save_composite_factor(tmp_path / "run_ld5", auto_ingest=True)
    second = cfs.save_composite_factor(tmp_path / "run_ld20", auto_ingest=True)
    rows = _rows(db)
    assert len(rows) == 2
    assert first["id"] != second["id"]
    horizons = sorted(
        json.loads(r["metrics_json"])["caliber"]["label_days"] for r in rows)
    assert horizons == [5, 20]


def test_saved_entry_carries_caliber_block(db, tmp_path):
    """修前 17/17 条 `metrics_json` 里一格口径都没有 ⇒ 页面无从判断这几日标签。"""
    _write_report(tmp_path / "run_a", 0.0709, label_days=5)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    metrics = json.loads(_rows(db)[0]["metrics_json"])
    assert metrics["caliber"]["label_days"] == 5
    assert metrics["caliber"]["score_smooth"] == 5
    assert metrics["caliber"]["scheme"] == "ml"
    prov = json.loads(_rows(db)[0]["provenance_json"])
    assert prov["combo_fp_version"] == cfs._FP_VERSION
    assert prov["combo_fp"] != prov["combo_fp_legacy"]


def test_same_horizon_dedup_still_updates(db, tmp_path):
    """同周期同指纹照旧去重（去重能力不许被这次修改弄丢）。"""
    _write_report(tmp_path / "run_a", 0.0709, label_days=5)
    _write_report(tmp_path / "run_b", 0.0809, label_days=5)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    res = cfs.save_composite_factor(tmp_path / "run_b", auto_ingest=True)
    assert res.get("updated") is True
    assert len(_rows(db)) == 1
    assert json.loads(_rows(db)[0]["metrics_json"])["oos_ic_blended"]["ic_mean"] == pytest.approx(0.0809)


def _insert_legacy_row(db_path: Path, cf_id: str, horizon, ic, out_dir: Path) -> str:
    """插一条「旧指纹 + 口径只在 provenance」的存量条目（修前 17 条就是这个形态）。"""
    legacy_fp = cfs.legacy_combo_fingerprint("ml", ["f1", "f2"], "2026-06-30")
    with cfs._connect() as con:
        con.execute(
            "INSERT INTO composite_factors (id, name, scheme, created_at, train_id, out_dir,"
            " score_path, params_json, provenance_json, metrics_json, features_json, note, combo_fp)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (cf_id, "老条目", "ml", "2026-09-10 10:11:01", "run_old", str(out_dir),
             None, "{}", json.dumps({"label_days": horizon}, ensure_ascii=False),
             json.dumps({"oos_ic_blended": {"ic_mean": ic}}, ensure_ascii=False),
             json.dumps({"feature_names": ["f1", "f2"]}, ensure_ascii=False), "n", legacy_fp),
        )
    return legacy_fp


def test_auto_ingest_unknown_caliber_does_not_report_inferior(db, tmp_path):
    """新 run 读不出周期、靠旧指纹找到候选 ⇒ 保守跳过，原因词 `caliber_unknown`。

    注意顺序陷阱：`label_days` 已进指纹，所以「读不出周期的新 run」默认**撞不上**新指纹，
    只有走旧指纹找回存量条目时才会进比较 ⇒ 这条路径正是修前 `or 0` 判据会误判的地方。
    """
    _insert_legacy_row(db, "cf_legacy0001", 5, 0.0709, tmp_path)
    _write_report(tmp_path / "run_unknown", 0.02, label_days=None)
    res = cfs.save_composite_factor(tmp_path / "run_unknown", auto_ingest=True)
    assert res.get("skipped_reason") == "caliber_unknown"
    assert res["comparison"]["decision"] == "unknown"
    assert res["comparison"]["caliber_match"] is None
    assert len(_rows(db)) == 1


def test_unknown_caliber_new_run_gets_own_entry(db, tmp_path):
    """读不出周期的 run 不与任何新指纹撞车 ⇒ 另建条目（不许当成 5 日同型号去比）。"""
    _write_report(tmp_path / "run_ld5", 0.0709, label_days=5)
    _write_report(tmp_path / "run_unknown", 0.02, label_days=None)
    cfs.save_composite_factor(tmp_path / "run_ld5", auto_ingest=True)
    cfs.save_composite_factor(tmp_path / "run_unknown", auto_ingest=True)
    rows = _rows(db)
    assert len(rows) == 2
    horizons = sorted(
        (json.loads(r["metrics_json"])["caliber"]["label_days"] or -1) for r in rows)
    assert horizons == [-1, 5]


def test_legacy_fingerprint_rows_are_still_reachable(db, tmp_path):
    """存量条目（旧指纹 + 口径只在 provenance）必须还能被同周期 run 找到。"""
    _write_report(tmp_path / "run_a", 0.0709, label_days=5)
    _insert_legacy_row(db, "cf_legacy0001", 5, 0.05, tmp_path)
    res = cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    assert res["id"] == "cf_legacy0001"
    assert res.get("updated") is True
    assert len(_rows(db)) == 1


def test_legacy_row_with_other_horizon_is_not_overwritten(db, tmp_path):
    """存量条目是 20 日的 ⇒ 5 日 run 必须另建条目，不许借旧指纹吃掉它。"""
    _write_report(tmp_path / "run_a", 0.0709, label_days=5)
    _insert_legacy_row(db, "cf_legacy0020", 20, 0.0887, tmp_path)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    rows = _rows(db)
    assert len(rows) == 2
    assert any(r["id"] == "cf_legacy0020" for r in rows)


def test_list_exposes_caliber_and_three_state_horizon(db, tmp_path):
    """读侧必须拿到 `label_days`/`caliber`；读不出是 `None` 而不是 0。"""
    _write_report(tmp_path / "run_a", 0.0709, label_days=20)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    with cfs._connect() as con:
        con.execute(
            "INSERT INTO composite_factors (id, name, scheme, created_at, train_id, out_dir,"
            " score_path, params_json, provenance_json, metrics_json, features_json, note, combo_fp)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("cf_nocaliber", "无口径", "ml", "2026-09-10 10:11:01", "run_x", str(tmp_path),
             None, "{}", "{}", json.dumps({"oos_ic_blended": {"ic_mean": 0.06}}),
             json.dumps({"feature_names": []}), "n", None),
        )
    items = {x["id"]: x for x in cfs.list_composite_factors(limit=50)}
    assert items[[i for i in items if i != "cf_nocaliber"][0]]["label_days"] == 20
    assert items["cf_nocaliber"]["label_days"] is None
    assert items["cf_nocaliber"]["caliber"]["label_days"] is None
    assert items["cf_nocaliber"]["oos_ic"] == pytest.approx(0.06)


# ─────────────────── 第五层：读侧（真跑 node） ───────────────────

def _run_node(expr: str, payload) -> object:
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


def _ic_text(row):
    return _run_node("m.compositeIcText(payload.row)", {"row": row})


def test_ic_text_prints_horizon():
    res = _ic_text({"oos_ic": 0.0709, "label_days": 5, "caliber": {"score_smooth": 5}})
    assert res["text"] == "5d"
    assert res["horizon"] == 5
    assert res["warn"] is False


def test_ic_text_unknown_horizon_is_third_state():
    """核心回归：读不出周期不许默认当 5 日，也不许印 0。"""
    res = _ic_text({"oos_ic": 0.0709})
    assert res["text"] == "周期未知"
    assert res["horizon"] is None
    assert res["warn"] is True


def test_ic_text_reads_caliber_block():
    res = _ic_text({"oos_ic": 0.0887, "caliber": {"label_days": 20, "score_smooth": 20}})
    assert res["text"] == "20d"


def test_ic_text_zero_horizon_is_unknown():
    assert _ic_text({"oos_ic": 0.07, "label_days": 0})["horizon"] is None


def test_panel_wires_composite_ic_from_format():
    """结构锁：组件只搬运（不许再自写一套周期判断/格式化）。"""
    panel = ML_PANEL.read_text(encoding="utf-8")
    fmt = FORMAT_JS.read_text(encoding="utf-8")
    assert "compositeIcText" in fmt
    assert "export function compositeIcText(" in fmt
    assert "compositeIc(row)" in panel or "compositeIc(c)" in panel
    assert "from '../../utils/format.js'" in panel
    # 库表那列必须把周期印出来，不是只给 title
    assert "compositeIc(c).text" in panel


# ─────────────────── 第六层：真语料不变式 ───────────────────

def _readable_reports() -> list[dict]:
    if not STACKING.exists():
        pytest.skip("语料不在本机")
    out = []
    for p in sorted(STACKING.glob("*/report.json")) + sorted(STACKING.glob("*/*/report.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 — 坏报告不算语料
            continue
    if not out:
        pytest.skip("语料为空")
    return out


def test_real_corpus_fingerprints_are_horizon_pure():
    """修前实测：96 份可读 report 折成 48 个指纹，其中 2 个横跨 1/3/5/10/20 五种周期。"""
    reports = _readable_reports()
    groups: dict[str, set] = {}
    for rep in reports:
        feats = rep.get("feature_names") or []
        cal = cfs._caliber_from_report(rep)
        ld = cfs._horizon_of(cal)
        fp = cfs.compute_combo_fingerprint(
            str(rep.get("scheme") or "ml"), feats, rep.get("mining_end"), label_days=ld)
        groups.setdefault(fp, set()).add(ld)
    dirty = {fp: hs for fp, hs in groups.items() if len(hs) > 1}
    assert dirty == {}, f"修后仍有多周期共用一个指纹：{dirty}"
    assert len(groups) >= 48
