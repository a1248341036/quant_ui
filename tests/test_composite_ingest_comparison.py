"""组合因子入库判定：缺失 ≠ 零、比较带符号（§70.250 / 缺陷 NK）。

修前 `save_composite_factor` 用
``abs(float((report.get("oos_ic_blended") or {}).get("ic_mean") or 0.0))``
与已有条目比大小，两处病：

1. **缺值当零**——这次没算出 OOS IC 与「IC 恰好为零」在判定里完全等价，且 0 恒落在
   「更差」那一侧 ⇒ 自动入库把没测过的 run 写成 ``skipped_reason="duplicate_inferior"``
   （报告了一个从未发生的比较）；
2. **`abs()` 吃掉符号**——组合分数是给 long-only top-N 用的，``ic_mean<0`` 意味着排序方向
   反了。实测语料 `20260829_134634` 的 ``ic_mean = −0.1305``，按 `abs()` 赢过库里全部 17 条
   正确方向的条目（最大 ``+0.0887``）⇒ **方向坏掉的模型反而最容易被判「更好」并覆盖掉
   它能找到的第一条正确条目**。

本文件锁住：三态比较语义、符号参与、入库返回值与落库的 `ingest_comparison` 证据。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from backend import composite_factor_service as cfs  # noqa: E402


# ───────────────────────────── 夹具 ─────────────────────────────

def _metrics(ic_mean, *, label="oos_ic_blended", label_days=5):
    """造 report/metrics 里那一块。``ic_mean=None`` 表示键在但没值。

    ``label_days`` 默认给 5：§70.273 起比较要求两端**同持有周期**才能判优劣（三态），
    缺这个键会走 ``caliber_unknown``。专门测「周期未知」的用例显式传 ``label_days=None``。
    """
    if ic_mean is _MISSING:
        return {}
    block = {label: {"ic_mean": ic_mean, "n_days": 120, "ic_ir": 0.4}}
    if label_days is not None:
        block["label_days"] = label_days
    return block


_MISSING = object()


def _write_report(out_dir: Path, ic_mean, *, scheme="ml") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "scheme": scheme,
        "scheme_label": "ML 学习加权（Ridge+LGBM）",
        "eval_mode": "tuning",
        "mining_end": "2026-06-30",
        "panel_start": "2024-07-01",
        "panel_end": "2024-12-31",
        "label_days": 5,
        "score_smooth": 1,
        "feature_names": ["f1", "f2"],
        **_metrics(ic_mean),
    }
    if ic_mean is _MISSING:
        report.pop("oos_ic_blended", None)
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """把库重定向到 tmp —— 绝不碰 artifacts/alphaagent/composite_factors.db。"""
    db_path = tmp_path / "composite_factors.db"
    monkeypatch.setattr(cfs, "DB_PATH", db_path)
    return db_path


def _rows(db_path: Path):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM composite_factors")]
    finally:
        con.close()


# ─────────────────────── 第一层：_ic_mean 三态 ───────────────────────

def test_ic_mean_reads_value():
    assert cfs._ic_mean({"oos_ic_blended": {"ic_mean": 0.0749}}) == pytest.approx(0.0749)


def test_ic_mean_keeps_true_zero():
    """真零是合法读数，必须原样返回 0.0（它不等于「缺失」）。"""
    assert cfs._ic_mean({"oos_ic_blended": {"ic_mean": 0.0}}) == 0.0


@pytest.mark.parametrize(
    "block",
    [
        {},                                            # 无块
        {"oos_ic_blended": None},                      # 块为 None
        {"oos_ic_blended": {}},                        # 块里无键
        {"oos_ic_blended": {"ic_mean": None}},         # 键在值为 None
        {"oos_ic_blended": {"ic_mean": "n/a"}},        # 非数值
        {"oos_ic_blended": {"ic_mean": float("nan")}},  # NaN
        {"oos_ic_blended": {"ic_mean": float("inf")}},  # inf
        None,                                          # 整个参数为 None
        "not-a-dict",                                  # 类型不对
    ],
)
def test_ic_mean_missing_is_none_not_zero(block):
    """取不到就 None——修前这一格回落 0.0，所以「没测过」与「恰好为零」等价。"""
    assert cfs._ic_mean(block) is None


# ─────────────────── 第二层：compare_composite_quality 三态 ───────────────────

def test_compare_new_missing_is_unknown():
    res = cfs.compare_composite_quality(_metrics(_MISSING), _metrics(0.05))
    assert res["decision"] == "unknown"
    assert res["reason"] == "new_ic_missing"
    assert res["new_ic_mean"] is None
    assert res["existing_ic_mean"] == pytest.approx(0.05)


def test_compare_existing_missing_overwrites_with_evidence():
    res = cfs.compare_composite_quality(_metrics(0.06), _metrics(_MISSING))
    assert res["decision"] == "overwrite"
    assert res["reason"] == "existing_ic_missing"


def test_compare_higher_wins_lower_skips():
    hi = cfs.compare_composite_quality(_metrics(0.09), _metrics(0.07))
    lo = cfs.compare_composite_quality(_metrics(0.07), _metrics(0.09))
    eq = cfs.compare_composite_quality(_metrics(0.07), _metrics(0.07))
    assert (hi["decision"], hi["reason"]) == ("overwrite", "new_ic_higher")
    assert (lo["decision"], lo["reason"]) == ("skip", "duplicate_inferior")
    assert eq["decision"] == "skip"


def test_compare_is_signed_not_absolute():
    """核心回归：反向 run（ic_mean<0）即便 |IC| 更大也不得判为更好。

    实测语料 `20260829_134634` 的 ic_mean = −0.1305，库里 17 条正确方向条目最大 +0.0887。
    修前 `abs()` 会判它「更好」并覆盖。
    """
    res = cfs.compare_composite_quality(_metrics(-0.1305), _metrics(0.0887))
    assert res["decision"] == "skip"
    assert res["reason"] == "duplicate_inferior"
    assert res["rule"] == cfs._INGEST_RULE


def test_compare_negative_vs_negative_is_arithmetic():
    """两个都是负的时候按代数值比较（−0.05 好过 −0.13），不是比谁更负。"""
    better = cfs.compare_composite_quality(_metrics(-0.05), _metrics(-0.13))
    worse = cfs.compare_composite_quality(_metrics(-0.13), _metrics(-0.05))
    assert better["decision"] == "overwrite"
    assert worse["decision"] == "skip"


def test_compare_rule_label_is_stable():
    """`rule` 会随条目落库，改名等于让历史证据与当前判据对不上。

    §70.273 起判据多了「同持有周期」这一条 ⇒ 名字改成 ``signed_ic_mean_same_horizon``。
    **跨 2026-12-12 的 `ingest_comparison.rule` 因此不能与之后的同表比较语义**（旧名字
    只承诺了符号，没承诺节拍）。
    """
    assert cfs._INGEST_RULE == "signed_ic_mean_same_horizon"
    assert cfs.compare_composite_quality(_metrics(0.1), _metrics(0.1))["rule"] == cfs._INGEST_RULE


# ─────────────────── 第三层：save_composite_factor 端到端 ───────────────────

def test_insert_records_inserted_comparison(db, tmp_path):
    out = tmp_path / "run_a"
    _write_report(out, 0.07)
    res = cfs.save_composite_factor(out, auto_ingest=True)
    assert res["ok"] is True and "id" in res
    rows = _rows(db)
    assert len(rows) == 1
    metrics = json.loads(rows[0]["metrics_json"])
    assert metrics["ingest_comparison"]["decision"] == "inserted"
    assert metrics["ingest_comparison"]["new_ic_mean"] == pytest.approx(0.07)


def test_auto_ingest_skips_measurably_inferior(db, tmp_path):
    _write_report(tmp_path / "run_a", 0.09)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    _write_report(tmp_path / "run_b", 0.02)
    res = cfs.save_composite_factor(tmp_path / "run_b", auto_ingest=True)
    assert res.get("skipped_reason") == "duplicate_inferior"
    assert res["comparison"]["new_ic_mean"] == pytest.approx(0.02)
    assert res["comparison"]["existing_ic_mean"] == pytest.approx(0.09)
    assert len(_rows(db)) == 1


def test_auto_ingest_missing_ic_is_ic_missing_not_inferior(db, tmp_path):
    """修前的核心病灶：没算出 IC 却被写成「比现有差」。"""
    _write_report(tmp_path / "run_a", 0.09)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    _write_report(tmp_path / "run_b", _MISSING)          # report 里根本没有 oos_ic_blended
    res = cfs.save_composite_factor(tmp_path / "run_b", auto_ingest=True)
    assert res.get("skipped_reason") == "ic_missing"
    assert res.get("skipped_reason") != "duplicate_inferior"
    assert res["comparison"]["decision"] == "unknown"
    assert res["comparison"]["new_ic_mean"] is None


def test_auto_ingest_reverse_ic_never_overwrites(db, tmp_path):
    """反向 run（|IC| 更大但符号为负）不得覆盖正确方向的条目。"""
    _write_report(tmp_path / "run_good", 0.0887)
    cfs.save_composite_factor(tmp_path / "run_good", auto_ingest=True)
    _write_report(tmp_path / "run_inverted", -0.1305)
    res = cfs.save_composite_factor(tmp_path / "run_inverted", auto_ingest=True)
    assert res.get("skipped_reason") == "duplicate_inferior"
    rows = _rows(db)
    assert len(rows) == 1
    kept = json.loads(rows[0]["metrics_json"])
    assert kept["oos_ic_blended"]["ic_mean"] == pytest.approx(0.0887)


def test_manual_save_with_missing_ic_still_overwrites(db, tmp_path):
    """手工入库是显式动作：IC 缺失也照旧覆盖，但要把「无法比较」写进条目。"""
    _write_report(tmp_path / "run_a", 0.09)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    _write_report(tmp_path / "run_b", _MISSING)
    res = cfs.save_composite_factor(tmp_path / "run_b", auto_ingest=False)
    assert res.get("updated") is True
    assert "skipped_reason" not in res
    rows = _rows(db)
    assert len(rows) == 1
    metrics = json.loads(rows[0]["metrics_json"])
    assert metrics["ingest_comparison"]["decision"] == "unknown"
    assert metrics["ingest_comparison"]["reason"] == "new_ic_missing"


def test_measured_run_overwrites_entry_without_ic(db, tmp_path):
    """旧条目没 IC、新 run 有 ⇒ 覆盖，并把依据写成 existing_ic_missing。"""
    _write_report(tmp_path / "run_a", _MISSING)
    cfs.save_composite_factor(tmp_path / "run_a", auto_ingest=True)
    _write_report(tmp_path / "run_b", 0.06)
    res = cfs.save_composite_factor(tmp_path / "run_b", auto_ingest=True)
    assert res.get("updated") is True
    assert res["comparison"]["reason"] == "existing_ic_missing"
    metrics = json.loads(_rows(db)[0]["metrics_json"])
    assert metrics["ingest_comparison"]["decision"] == "overwrite"


# ─────────────────────── 结构锁：旧写法不得复活 ───────────────────────

def test_no_abs_ic_comparison_left_in_source():
    """`abs(float(...ic_mean...))` 与 `ic_mean") or 0.0` 都是这条缺陷的指纹。"""
    src = (WORKTREE / "backend" / "composite_factor_service.py").read_text(encoding="utf-8")
    assert "abs(float(" not in src
    assert 'ic_mean") or 0.0' not in src
    assert "compare_composite_quality(" in src
