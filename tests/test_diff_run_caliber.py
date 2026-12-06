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
    assert D.build_diff({"run_id": "x"}, _report())["verdict"] == "different_caliber"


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
