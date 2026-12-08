"""`scripts/recompute_resolution.py` 的口径门与回算（缺陷 LD，§70.201）。

补的是 EH（§70.57）与 BE（§42.4）之间的一个洞：
- EH 定了「σ 必须来自被检验的那条超额序列」，修复后 `resolution_stats` 返
  `sigma_source` ⇒ **修复后跑过的 run 有指纹**；
- BE 落盘 `nav.parquet` 的目的就是「换判据不必重跑」；
- 但两者之间没有工具，于是「存量 run 的 z 还能不能引用」只能靠记忆。

本模块锁三件事：
1. **回算本身**：σ/SE/z 从 `(nav/bench)` 的日变化算，分子分母同源（纪律㉞）；
2. **口径门**：`gate.ruler` 缺 `bench_basis_cash` / `adjust_corporate_actions` ⇒
   退出码 2、不出判读（EJ/EC 之前的 nav 里 bench 边界不可判，硬算出来的 σ
   与 §70.62 表里的 15~17% 不是同一把尺子）；
3. **指纹**：`judgement_resolution` 里没有 `sigma_source` 即旧法（ann/sharpe 反解），
   读数只能记录、不得裁决。
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TD = 244.0


def _mod():
    spec = importlib.util.spec_from_file_location(
        "recompute_resolution", ROOT / "scripts" / "recompute_resolution.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _mod()


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #
def _write_run(tmp_path: Path, *, nav: pd.Series | None = None, bench: pd.Series | None = None,
               ruler: dict | None = None, jr: dict | None = None, name: str = "run1") -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    if nav is not None and bench is not None:
        df = pd.concat([nav.rename("nav"), bench.rename("bench")], axis=1)
        df.index.name = "date"
        df.to_parquet(d / "nav.parquet")
    report = {
        "run_id": name,
        "gate": {"ruler": ruler if ruler is not None else {
            "bench_basis_cash": "close", "adjust_corporate_actions": True}},
        "judgement_resolution": jr if jr is not None else {
            "t_years": 1.0, "sigma_ann": 0.2, "se_excess": 0.2, "z": 1.0, "judged": False,
            "sigma_source": "excess_series"},
    }
    (d / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return d


def _series(n: int = 260, sigma_d: float = 0.01, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """构造一条已知日波动的超额序列（bench 恒 1 ⇒ (nav/bench) 的日变化就是 nav 的日收益）。"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, sigma_d, n)
    nav = pd.Series(100.0 * np.cumprod(1.0 + ret),
                    index=pd.bdate_range("2024-01-02", periods=n))
    bench = pd.Series(1.0, index=nav.index)
    return nav, bench


# --------------------------------------------------------------------------- #
# 回算
# --------------------------------------------------------------------------- #
def test_sigma_and_z_come_from_the_same_series(tmp_path: Path) -> None:
    """σ 与分子必须同源于 (nav/bench) 的日变化（纪律㉞）。"""
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rec = R.resolution_from_parquet(d)
    ex = nav.pct_change().dropna()
    assert rec["n_days"] == len(ex) == 259
    assert rec["sigma_ann"] == pytest.approx(float(ex.std(ddof=1) * math.sqrt(TD)), rel=1e-9)
    assert rec["excess_ann"] == pytest.approx(float(ex.mean() * TD), rel=1e-9)
    # z = 年化均值 / (σ/√T) —— 不许出现任何 annual_return/sharpe 反解
    assert rec["z"] == pytest.approx(rec["excess_ann"] / rec["se_excess"], rel=1e-9)
    assert rec["judged"] is bool(abs(rec["z"]) >= R.MIN_ABS_Z)


def test_bench_is_divided_out_before_taking_excess(tmp_path: Path) -> None:
    """基准同涨同跌时超额应≈0；直接把 nav 当超额会得到 σ≈40%。"""
    idx = pd.bdate_range("2024-01-02", periods=200)
    rng = np.random.default_rng(7)
    base = np.cumprod(1.0 + rng.normal(0.0005, 0.012, len(idx)))
    nav = pd.Series(100.0 * base, index=idx)
    bench = pd.Series(100.0 * base, index=idx)
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rec = R.resolution_from_parquet(d)
    assert abs(rec["sigma_ann"]) < 1e-9
    assert rec["excess_ann"] == pytest.approx(0.0, abs=1e-9)


def test_non_positive_bench_days_are_dropped_not_turned_into_inf(tmp_path: Path) -> None:
    """未复权基准的 0 值必须剔除；不剔除会造 inf 并把 σ 变成 NaN。"""
    nav, bench = _series(n=120)
    bench = bench.copy()
    bench.iloc[10] = 0.0
    bench.iloc[11] = -1.0
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rec = R.resolution_from_parquet(d)
    assert rec["dropped_days"] == 2
    assert math.isfinite(rec["sigma_ann"])
    assert math.isfinite(rec["z"])


def test_many_dropped_days_warns_visibly(tmp_path: Path) -> None:
    """剔除比例超线必须留可见告警（纪律⑭：降级不能静默）。"""
    nav, bench = _series(n=100)
    bench = bench.copy()
    bench.iloc[:40] = 0.0
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rec = R.resolution_from_parquet(d)
    assert rec["dropped_ratio"] > R.MAX_DROPPED_RATIO
    assert rec["warning"] and "失真" in rec["warning"]


def test_too_few_points_gives_no_reading(tmp_path: Path) -> None:
    nav, bench = _series(n=10)
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rec = R.resolution_from_parquet(d)
    assert rec["sigma_ann"] is None and rec["z"] is None
    assert rec["warning"]


# --------------------------------------------------------------------------- #
# 口径门
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("missing", ["bench_basis_cash", "adjust_corporate_actions"])
def test_unknown_caliber_is_refused(tmp_path: Path, missing: str) -> None:
    """缺任一个口径键 ⇒ 退出码 2、不出判读（bench 边界/复权不可判）。"""
    ruler = {"bench_basis_cash": "close", "adjust_corporate_actions": True}
    ruler.pop(missing)
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench, ruler=ruler)
    code, res = R.evaluate(d)
    assert code == 2
    assert missing in res["caliber"]["missing"]
    assert res["refused"]


def test_unknown_caliber_can_be_forced_and_is_tagged_legacy(tmp_path: Path) -> None:
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench, ruler={"bench_basis_cash": "close"})
    code, res = R.evaluate(d, allow_unknown_caliber=True)
    assert code == 0
    assert res["legacy"] is True
    assert "[legacy" in R.format_row(res)


def test_tagged_caliber_passes_gate(tmp_path: Path) -> None:
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench)
    code, res = R.evaluate(d)
    assert code == 0
    assert "legacy" not in res
    assert res["caliber"]["ok"] is True


# --------------------------------------------------------------------------- #
# 指纹与输入校验
# --------------------------------------------------------------------------- #
def test_reported_sigma_without_source_is_flagged_legacy(tmp_path: Path) -> None:
    """EH 修复前的 report 没有 sigma_source ⇒ 那个 σ 是 ann/sharpe 反解，标 legacy。"""
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench,
                   jr={"t_years": 1.0, "sigma_ann": 0.0857, "z": 0.523, "judged": False})
    report = R.load_report(d)
    rep = R.reported_sigma(report)
    assert rep["legacy_sigma"] is True
    assert rep["sigma_source"] is None


def test_reported_sigma_with_source_is_not_flagged(tmp_path: Path) -> None:
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench)
    rep = R.reported_sigma(R.load_report(d))
    assert rep["legacy_sigma"] is False
    assert rep["sigma_source"] == "excess_series"


def test_missing_nav_parquet_is_an_input_error(tmp_path: Path) -> None:
    d = _write_run(tmp_path)  # 不写 nav
    code, res = R.evaluate(d)
    assert code == 1
    assert "nav.parquet" in res["error"]


def test_parquet_without_bench_column_is_rejected(tmp_path: Path) -> None:
    d = _write_run(tmp_path)
    pd.DataFrame({"nav": [1.0, 1.1, 1.2]},
                 index=pd.bdate_range("2024-01-02", periods=3)).to_parquet(d / "nav.parquet")
    code, res = R.evaluate(d)
    assert code == 1
    assert "nav/bench" in res["error"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_empty_corpus_is_not_success(tmp_path: Path) -> None:
    """语料为空必须退出 1——「0 个 run」被读成绿是这套语料的老毛病。"""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert R.main(["--all", "--root", str(empty)]) == 1


def test_cli_all_reports_worst_code_and_json(tmp_path: Path, capsys) -> None:
    nav, bench = _series()
    _write_run(tmp_path, nav=nav, bench=bench, name="ok_run")
    _write_run(tmp_path, nav=nav, bench=bench, name="legacy_run", ruler={"bench_basis_cash": "close"})
    code = R.main(["--all", "--root", str(tmp_path)])
    assert code == 2  # 最坏码（口径未知）优先，避免批量扫描把拒绝藏起来
    out = capsys.readouterr().out
    assert "扫描 2 个 run" in out and "口径未知被拒 1" in out

    code = R.main(["--all", "--root", str(tmp_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert {r["run"] for r in payload} == {"ok_run", "legacy_run"}
    assert code == 2


def test_cli_resolve_run_accepts_report_path(tmp_path: Path) -> None:
    nav, bench = _series()
    d = _write_run(tmp_path, nav=nav, bench=bench, name="r9")
    assert R.resolve_run(str(d / "report.json"), tmp_path) == d
    assert R.resolve_run("r9", tmp_path) == d
