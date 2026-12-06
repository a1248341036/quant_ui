"""`scripts/diff_run_caliber.py` 的判读规则（口径不同 ⇒ 读数禁止同表）。

这条工具补的是 §70.62 缺的那半条腿：规矩写了「跨口径不得同表、不得换算」，
但 corpus 里 96 份 report 的口径段从来没人读出来做差，于是「哪个 run 更好」
仍靠肉眼比 run_id。判读规则只允许有一份实现（本模块的 `verdict`）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "diff_run_caliber", ROOT / "scripts" / "diff_run_caliber.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


D = _mod()


def _report(**over) -> dict:
    gate = {
        "ruler": {"exclude_st": True, "price_ceiling": 10.0, "buffer_ratio": 0.5},
        "eval_params": {"top_n": 10, "capital": 100000.0},
        "fee_caliber": {"sell_cost_basis": "statutory_schedule", "fee_split": True},
        "thresholds": {"min_excess_annual": None},
        "metrics": {"超额年化": 0.2138},
        "bench_metrics": {"夏普": 1.03},
    }
    gate.update(over)
    return {"run_id": "r1", "eval_mode": "tuning", "gate": gate}


def test_same_caliber_when_only_readings_differ() -> None:
    a = _report()
    b = _report(metrics={"超额年化": 0.0656})
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "same_caliber"
    keys = [k for k, _, _ in diff["diffs"]["metrics"]]
    assert keys == ["超额年化"]
    assert diff["diffs"]["ruler"] == []


def test_ruler_difference_blocks_comparison() -> None:
    """`exclude_st` 差一位就是 13.86~29.19pp（GG），绝不能被读成「读数差异」。"""
    a = _report()
    b = _report(ruler={"exclude_st": False, "price_ceiling": 10.0, "buffer_ratio": 0.5})
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_caliber"
    assert any("ruler" in n for n in diff["notes"])
    assert any("不可同表" in n for n in diff["notes"])


def test_eval_params_difference_blocks_comparison() -> None:
    a = _report()
    b = _report(eval_params={"top_n": 20, "capital": 100000.0})
    assert D.build_diff(a, b)["verdict"] == "different_caliber"


def test_threshold_only_difference_is_flagged() -> None:
    a = _report()
    b = _report(thresholds={"min_excess_annual": 0.03})
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_threshold"
    assert any("passed" in n for n in diff["notes"])


def test_missing_key_is_not_none() -> None:
    """缺键与「值为 None」必须分得开（纪律 134）。"""
    a = _report(eval_params={"top_n": 10})
    b = _report(eval_params={"top_n": 10, "capital": None})
    rows = D.build_diff(a, b)["diffs"]["eval_params"]
    assert rows == [("capital", D._MISSING, None)]


def test_missing_gate_section_does_not_crash() -> None:
    """整份 report 没有 `gate` ⇒ 一侧口径全缺，判「缺记」而不是崩（96 份里有 2 份这种）。"""
    assert D.build_diff({"run_id": "x"}, _report())["verdict"] == "incomplete_caliber"


def test_resolve_and_cli_with_tmp_runs(tmp_path: Path, capsys) -> None:
    for name, over in (("runA", {}), ("runB", {"metrics": {"超额年化": 0.0656}})):
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(_report(**over), ensure_ascii=False),
                                       encoding="utf-8")
    rc = D.main([str(tmp_path / "runA"), str(tmp_path / "runB")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "口径与判定线均相同" in out
    assert "超额年化" in out


def test_cli_exit_code_2_on_caliber_diff(tmp_path: Path, capsys) -> None:
    for name, over in (("runA", {}), ("runB", {"ruler": {"exclude_st": False}})):
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(_report(**over), ensure_ascii=False),
                                       encoding="utf-8")
    assert D.main([str(tmp_path / "runA"), str(tmp_path / "runB")]) == 2


def test_json_mode_is_machine_readable(tmp_path: Path, capsys) -> None:
    for name in ("runA", "runB"):
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(_report(), ensure_ascii=False),
                                       encoding="utf-8")
    assert D.main([str(tmp_path / "runA"), str(tmp_path / "runB"), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "same_caliber"
    assert isinstance(payload["diffs"], dict)


def test_resolve_rejects_unknown_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        D.resolve_report("no_such_run", tmp_path)


def test_absent_caliber_section_is_unknown_not_same() -> None:
    """两侧都缺 `fee_caliber` ⇒ 口径未知（纪律 163）。

    存量 96 份 report 正是这个形状（§70.152 之前没落过费用生效值）。逐键做差得到
    「无差异」，若不单独判未知，工具会把「没人记过」判成「两边一致 ⇒ 可直接同表」，
    那正是本工具要治的病（纪律 161）。
    """
    a = _report()
    b = _report(metrics={"超额年化": 0.0656})
    a["gate"].pop("fee_caliber")
    b["gate"].pop("fee_caliber")
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "unknown_caliber"
    assert diff["absent"] == ["fee_caliber"]
    assert any("口径未知" in n for n in diff["notes"])
    assert any("不得同表" in n for n in diff["notes"])


def test_one_side_absent_is_incomplete_not_different() -> None:
    """只有一侧缺 ⇒ 「无从比较」，不是「参数不同」（纪律 163 第二形态）。

    实测 96 份存量 report 里 `ruler` 只有 8 份、`fee_caliber` 0 份 ⇒ 若把「一侧整段缺」
    判成「不同」，读者会去追根本不存在的口径漂移（那 20 个键在另一侧不存在）。
    """
    a = _report()
    b = _report()
    b["gate"].pop("fee_caliber")
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "incomplete_caliber"
    assert any("口径缺记" in n for n in diff["notes"])


def test_incomplete_caliber_exit_code_5(tmp_path: Path, capsys) -> None:
    a, b = _report(), _report()
    b["gate"].pop("fee_caliber")
    for name, rep in (("runA", a), ("runB", b)):
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    assert D.main([str(tmp_path / "runA"), str(tmp_path / "runB")]) == 5
    assert "口径缺记" in capsys.readouterr().out


def test_unknown_caliber_exit_code_3(tmp_path: Path, capsys) -> None:
    for name in ("runA", "runB"):
        rep = _report()
        rep["gate"].pop("fee_caliber")
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    assert D.main([str(tmp_path / "runA"), str(tmp_path / "runB")]) == 3
    assert "口径未知" in capsys.readouterr().out


def test_unknown_caliber_is_visible_in_json(tmp_path: Path, capsys) -> None:
    for name in ("runA", "runB"):
        rep = _report()
        rep["gate"].pop("fee_caliber")
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    D.main([str(tmp_path / "runA"), str(tmp_path / "runB"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "unknown_caliber"
    assert payload["absent"] == ["fee_caliber"]


def test_fee_caliber_difference_blocks_comparison() -> None:
    """费用生效值差一位就是「参数相同、钱不同」（IB / §70.152）。"""
    a = _report()
    b = _report(fee_caliber={"sell_cost_basis": "flat", "fee_split": False})
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_caliber"
    assert any("fee_caliber" in n for n in diff["notes"])


def test_window_difference_is_its_own_verdict() -> None:
    """窗口不同 ≠ 口径漂移：结论要分开，否则「每次对比都说口径不同」（纪律 164）。"""
    a = _report()
    b = _report()
    a["gate"]["ruler"] = {**a["gate"]["ruler"], "window_start": "2024-07-01",
                          "nav_days": 124}
    b["gate"]["ruler"] = {**b["gate"]["ruler"], "window_start": "2023-01-30",
                          "nav_days": 469}
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_window"
    assert diff["diffs"]["window"], "窗口键必须落进 window 段"
    assert diff["diffs"]["ruler"] == [], "窗口键不许留在 ruler 里"
    assert any("不同裁决窗口" in n for n in diff["notes"])


def test_ruler_path_and_derived_readings_do_not_decide_caliber() -> None:
    """`nav_path` / 4 个派生读数不是口径旋钮（存量 96 run 的 ruler 里混着它们）。"""
    a = _report()
    b = _report()
    a["gate"]["ruler"] = {**a["gate"]["ruler"], "nav_path": r"D:\runs\a\nav.parquet",
                          "bench_annual": 0.714, "excess_sharpe_se": 1.4273}
    b["gate"]["ruler"] = {**b["gate"]["ruler"], "nav_path": r"D:\runs\b\nav.parquet",
                          "bench_annual": -0.0137, "excess_sharpe_se": 0.7347}
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "same_caliber"
    assert diff["diffs"]["ruler"] == []
    keys = {k for k, _, _ in diff["diffs"]["ruler_derived"]}
    assert keys == {"bench_annual", "excess_sharpe_se"}
    assert not any("nav_path" in k for k, _, _ in diff["diffs"]["ruler_derived"])


def test_window_exit_code_4(tmp_path: Path, capsys) -> None:
    for name, days in (("runA", 124), ("runB", 469)):
        rep = _report()
        rep["gate"]["ruler"] = {**rep["gate"]["ruler"], "nav_days": days}
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    assert D.main([str(tmp_path / "runA"), str(tmp_path / "runB")]) == 4
    assert "不同裁决窗口" in capsys.readouterr().out

# ---------------------------------------------------------------- 谁和谁能同表（--matrix） ------
def test_matrix_clusters_only_same_caliber_runs() -> None:
    """簇 = 「同口径」连通块；`different_window` 也必须分开（窗口不同不可同表）。"""
    a = _report()
    b = _report(metrics={"超额年化": 0.11})          # 只有读数不同 ⇒ 与 a 同口径
    c = _report(ruler={"exclude_st": False})         # 旋钮不同 ⇒ 与 a/b 不同口径
    flats = [(n, D._flat(r)) for n, r in (("a", a), ("b", b), ("c", c))]
    matrix = D.comparability_matrix(flats)
    assert matrix["codes"][("a", "b")] == "same_caliber"
    assert matrix["codes"][("a", "c")] == "different_caliber"
    assert matrix["clusters"][0] == ["a", "b"]
    assert ["c"] in matrix["clusters"]


def test_matrix_counts_which_key_blocks_comparison() -> None:
    c = _report(ruler={"exclude_st": False})
    flats = [(n, D._flat(r)) for n, r in (("a", _report()), ("c", c))]
    matrix = D.comparability_matrix(flats)
    assert matrix["key_counts"]["ruler.exclude_st"] == 1


def test_matrix_reports_caliber_coverage_per_section() -> None:
    """覆盖率是这张表的头条：存量 96 份里 `ruler` 只有 8 份、`fee_caliber` 0 份。"""
    no_fee = _report()
    no_fee["gate"].pop("fee_caliber")
    flats = [(n, D._flat(r)) for n, r in (("a", _report()), ("b", no_fee))]
    matrix = D.comparability_matrix(flats)
    assert matrix["coverage"]["ruler"] == 2
    assert matrix["coverage"]["fee_caliber"] == 1


def test_matrix_cli_exit_zero_and_prints_cluster(tmp_path: Path, capsys) -> None:
    for name in ("runA", "runB", "runC"):
        rep = _report() if name != "runC" else _report(ruler={"exclude_st": False})
        d = tmp_path / name
        d.mkdir()
        (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    assert D.main(["--matrix", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "口径登记覆盖率" in out
    assert "同口径簇 1 个" in out


# ---------------------------------------------------------------- 口径清点表（§70.155） ----------
def _ml_report(**over) -> dict:
    """ML 报告的形态：口径在顶层与 `gate` 标量里，**没有** `gate.ruler`。"""
    gate = {"top_n": 10, "freq": "daily", "selection_mode": "pct",
            "selection_pct": 0.1, "metrics": {"超额年化": 0.05},
            # 真实 ML report 都落 `thresholds`（96 份里 92 份有）；不给它会让
            # 「判定线未知」这条（缺陷 FQ）把所有 fixture 都判成 unknown_threshold
            "thresholds": {"min_excess_annual": 0.03, "min_excess_sharpe": 0.5,
                           "max_drawdown": None, "min_daily_overlap": 0.0,
                           "min_invested_ratio": 0.5},
            "fee_caliber": {"sell_cost_basis": "statutory_schedule"}}
    rep = {
        "run_id": "ml1",
        "folds": [{"train": "2023-01-01", "val": "2024-01-01"}],
        "feature_names": ["a", "b", "c"],
        "include_factors": ["f1", "f2"],
        "scheme": "ml",
        "eval_mode": "tuning",
        "label_days": 5,
        "panel_start": "2019-10-01",
        "panel_end": "2026-11-30",
        "mining_end": "2025-12-31",
        "oos_ic_blended": 0.074,
        "gate": gate,
    }
    rep.update(over)
    return rep


def test_train_section_gives_ml_reports_a_caliber() -> None:
    """只读 `gate.ruler` 的版本会把 ML 报告判成「没有口径」（96 份里只有 8 份有 ruler）。"""
    flat = D._flat(_ml_report())
    assert flat["train"]["scheme"] == "ml"
    assert flat["gate"]["top_n"] == 10
    assert flat["train"]                       # 非空 ⇒ coverage 计到


def test_ml_reports_with_same_top_level_knobs_are_comparable() -> None:
    a = _ml_report()
    b = _ml_report(run_id="ml2", oos_ic_blended=0.061)   # 只有读数不同
    assert D.build_diff(a, b)["verdict"] == "same_caliber"


def test_ml_reports_with_different_factor_sets_are_not_comparable() -> None:
    """换因子集 = 换模型，读数不可同表；长度相同也必须能看出来（摘要而不是「3 项」）。"""
    a = _ml_report()
    b = _ml_report(feature_names=["a", "b", "d"])
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_caliber"
    assert any("feature_names" in n for n in diff["notes"])


def test_digest_of_list_differs_even_when_length_matches() -> None:
    assert D._digest([1, 2, 3]) != D._digest([1, 2, 4])
    assert D._digest([1, 2, 3]) == D._digest([1, 2, 3])
    assert D._digest("x") == "x"


def test_missing_ruler_alone_is_not_unknown_caliber() -> None:
    """`ruler` 两侧都缺而 `train` 都在 ⇒ 不是「口径未知」（旧版会判 unknown）。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "same_caliber"
    assert not diff["absent"]


def test_missing_fee_caliber_still_blocks_comparison() -> None:
    """必记段不受上面那条影响：`fee_caliber` 缺 ⇒ 口径未知（决定净值、无替代来源）。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    a["gate"].pop("fee_caliber")
    b["gate"].pop("fee_caliber")
    assert D.build_diff(a, b)["verdict"] == "unknown_caliber"


def test_unknown_caliber_keys_flags_unclassified_top_level_key() -> None:
    """清点表的守卫：上游新增一个决定读数的字段必须报出来，不能被静默当读数忽略。"""
    rep = _ml_report()
    assert D.unknown_caliber_keys(rep) == []
    rep["brand_new_knob"] = 0.3
    rep["gate"]["another_knob"] = 1
    assert D.unknown_caliber_keys(rep) == ["brand_new_knob", "gate.another_knob"]


def test_matrix_near_miss_points_at_the_closest_pair() -> None:
    """差异键最少的那一对是「下一步该重跑哪两条」的答案，必须出现在输出里。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    c = _ml_report(run_id="ml3", freq_hint=None)
    c["gate"] = dict(c["gate"], freq="weekly", top_n=20)
    flats = [(n, D._flat(r)) for n, r in (("a", a), ("b", b), ("c", c))]
    matrix = D.comparability_matrix(flats)
    count, left, right, keys = matrix["near_miss"][0]
    assert {left, right} == {"a", "c"}
    assert count == 2 and set(keys) == {"gate.freq", "gate.top_n"}
    text = D.format_matrix(matrix)
    assert "最接近可同表" in text


# ---------------------------------------------------------------- 缺陷 FQ：判定线段的新旧键 ----------
def test_threshold_gap_separates_value_diff_from_missing_key() -> None:
    """「值不同」与「只有一侧记了」必须分开：后者是版本差，不是调参（缺陷 FQ）。"""
    rows, only_a, only_b = D.threshold_gap(
        {"min_excess_annual": 0.03, "old_key": 1},
        {"min_excess_annual": 0.05, "new_key": 2})
    assert rows == [("min_excess_annual", 0.03, 0.05)]
    assert only_a == ["old_key"] and only_b == ["new_key"]


def test_threshold_keys_missing_on_one_side_is_not_a_threshold_change() -> None:
    """旧 run 少落键（真实语料 63/96 只落 5 个键）⇒ 判「缺记」，不判「判定线不同」。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    for key in ("min_excess_sharpe", "max_drawdown", "min_daily_overlap"):
        b["gate"]["thresholds"].pop(key)
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "incomplete_threshold"
    text = "\n".join(diff["notes"])
    assert "没有一处值不同" in text and "缺记" in text


def test_threshold_value_change_still_wins_over_missing_key() -> None:
    """两边都有值的键真的不同 ⇒ 仍是 `different_threshold`，缺键只作补充说明。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    b["gate"]["thresholds"]["min_excess_annual"] = 0.10
    b["gate"]["thresholds"].pop("min_invested_ratio")
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "different_threshold"
    text = "\n".join(diff["notes"])
    assert "min_excess_annual" in text and "min_invested_ratio" in text


def test_both_sides_without_thresholds_is_unknown_not_same() -> None:
    """两侧都没落判定线 ⇒ 判定线未知（纪律 161：没人记过 ≠ 两边一致）。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    a["gate"].pop("thresholds")
    b["gate"].pop("thresholds")
    diff = D.build_diff(a, b)
    assert diff["verdict"] == "unknown_threshold"
    assert D._EXIT_CODES["unknown_threshold"] == 3


def test_threshold_inventory_reports_key_coverage_and_short_runs() -> None:
    """清点表要回答「这个键是哪一版加的」，并把少落键的 run 点名。"""
    a = _ml_report()
    b = _ml_report(run_id="ml2")
    b["gate"]["thresholds"].pop("min_daily_overlap")
    b["gate"]["thresholds"].pop("min_invested_ratio")
    flats = [("a", D._flat(a)), ("b", D._flat(b))]
    inv = D.threshold_inventory(flats)
    assert inv["counts"]["min_excess_annual"] == 2
    assert inv["counts"]["min_invested_ratio"] == 1
    assert inv["last_seen"]["min_invested_ratio"] == "a"
    text = D.format_inventory(inv)
    assert "判定线键清点" in text and "min_invested_ratio" in text

