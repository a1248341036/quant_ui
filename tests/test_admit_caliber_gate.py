"""`scripts/admit_ml_runs.py` 的口径闸门（缺陷 LF，docs §70.203）。

背景：ADMIT 的头条读数是「干净池 n=23，净 alpha 中位 +5.55%」，被引用为「项目真实 alpha
的可复现答案」。但池里的 `excess_annual` 横跨三种互不兼容的引擎口径：

- §70.44（缺陷 ED）ST 涨跌停判定失效 ⇒ 旧口径超额**偏乐观 6.0~14.5pp**；
- §70.52（缺陷 EC）引擎从不复权 ⇒ 旧口径超额**偏悲观 0.75~6.13pp**；
- §70.62（缺陷 EJ）基准估值边界 o2o → c2c。

两个偏差都随窗口内的送转/ST 分布摆动，**不能换算、只能重跑**。写侧 `engine_gate` 已经在
`ruler` 里落了 `adjust_corporate_actions` / `bench_basis_cash`（缺陷 GN/EC/EJ），
但存量 report 一个都没有 ⇒ 读侧必须**把「口径未知」当成一档**，不许静默混算。

这些测试锁四件事：
1. `_caliber` 只从 `gate.ruler` 取证，缺键留空、不按 run 日期猜；
2. `labeled` 要求复权与基准两键同时在（只落一个不算「有口径」）；
3. 混合/未知口径的池不得再自称「单一答案」，必须打出分布与告警；
4. 同口径带标签的池仍报单一答案（闸门不能把正常情形也改掉）。
"""
from __future__ import annotations

import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "admit_ml_runs.py"


def _load():
    spec = importlib.util.spec_from_file_location("admit_ml_runs_lf", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def admit():
    return _load()


def _rep(ruler=None, *, gate_extra=None) -> dict:
    gate: dict = {"enabled": True, "freq": "daily", "window": {"start": "2024-07-01",
                                                              "end": "2024-12-31"}}
    if ruler is not None:
        gate["ruler"] = ruler
    if gate_extra:
        gate.update(gate_extra)
    return {"gate": gate}


# --- 1. 取证：只读 gate.ruler ------------------------------------------------

def test_caliber_unknown_when_ruler_missing(admit):
    cal = admit._caliber(_rep())
    assert cal["labeled"] is False
    assert admit._caliber_label(cal) == "unknown"


def test_caliber_unknown_when_ruler_empty(admit):
    """历史 report 的 `gate.ruler` 就是空 `{}`（缺陷 CE），不是 None。"""
    cal = admit._caliber(_rep({}))
    assert cal["labeled"] is False
    assert admit._caliber_label(cal) == "unknown"


def test_caliber_reads_only_whitelisted_keys(admit):
    """`ruler` 里还有几十个别的键（窗口/读数/派生量），不许被当成口径带出来。"""
    cal = admit._caliber(_rep({
        "adjust_corporate_actions": True,
        "bench_basis_cash": "close",
        "exclude_st": True,
        "short_window": True,      # 窗口描述，不是口径
        "excess_sharpe": 0.108,    # 读数，不是口径
    }))
    assert cal["labeled"] is True
    assert "short_window" not in cal and "excess_sharpe" not in cal
    # 两个元数据键（缺陷 LH）：`missing` 说缺哪个判定键、`ruler_present` 区分「ruler 是空 {}」
    # 与「ruler 有内容但这几条口径没落」——两者都读成「口径未知」，但修的时候是两件事。
    assert set(cal) == {"adjust_corporate_actions", "bench_basis_cash", "exclude_st",
                        "labeled", "missing", "ruler_present"}
    assert cal["missing"] == [] and cal["ruler_present"] is True


def test_caliber_label_needs_both_keys(admit):
    """只落复权键（GN 之前）、或只落基准键，都不算「有口径」——否则混算会漏网。"""
    only_ca = admit._caliber(_rep({"adjust_corporate_actions": True}))
    only_bb = admit._caliber(_rep({"bench_basis_cash": "close"}))
    assert only_ca["labeled"] is False and only_bb["labeled"] is False
    assert admit._caliber_label(only_ca) == "unknown"
    assert admit._caliber_label(only_bb) == "unknown"


# --- 2. 标签形态 --------------------------------------------------------------

def test_caliber_label_shapes(admit):
    full = admit._caliber(_rep({
        "adjust_corporate_actions": True, "bench_basis_cash": "close", "exclude_st": True,
    }))
    assert admit._caliber_label(full) == "CA/close/noST"

    off = admit._caliber(_rep({
        "adjust_corporate_actions": False, "bench_basis_cash": "open", "exclude_st": False,
    }))
    assert admit._caliber_label(off) == "noCA/open/ST"


def test_caliber_label_missing_exclude_st_is_not_guessed(admit):
    """`exclude_st` 没落 ⇒ 打 `ex?`，不许默认成「已剔 ST」。"""
    cal = admit._caliber(_rep({"adjust_corporate_actions": True, "bench_basis_cash": "close"}))
    assert admit._caliber_label(cal) == "CA/close/ex?"


# --- 3. 报表闸门 ---------------------------------------------------------------

def _row(name, excess, *, cal_label="unknown", state="ADMIT") -> dict:
    return {
        "run": name,
        "state": state,
        "window": "2024-07-01~2024-12-31",
        "freq": "daily",
        "folds": 3,
        "folds_generated": 3,
        "folds_source": "effective",
        "excess": excess,
        "gross": excess,
        "caliber": {"labeled": cal_label != "unknown"},
        "caliber_label": cal_label,
    }


def _render(admit, rows, min_folds=2) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        admit.report(rows, min_folds, 0.20, 0.0)
    return buf.getvalue()


def test_report_flags_cross_caliber_pool(admit):
    """存量语料的情形：干净池里全是 `unknown` ⇒ 不许自称「单一答案」。"""
    out = _render(admit, [_row("a", 0.05), _row("b", 0.06)])
    assert "口径分布 1 档" in out
    assert "`unknown`×2" in out
    assert "跨口径混算" in out
    assert "这就是「项目真实 alpha」的可复现答案" not in out
    assert "候选池读数" in out


def test_report_flags_mixed_labelled_pool(admit):
    """同一池里两种带标签口径并存也混算不得，哪怕没有 unknown。"""
    rows = [_row("a", 0.05, cal_label="CA/close/noST"),
            _row("b", 0.09, cal_label="noCA/open/ST")]
    out = _render(admit, rows)
    assert "口径分布 2 档" in out
    assert "跨口径混算" in out
    assert "这就是「项目真实 alpha」的可复现答案" not in out


def test_report_keeps_single_caliber_headline(admit):
    """全部同口径且带标签 ⇒ 仍然是单一答案，闸门不许把正常情形改坏。"""
    rows = [_row("a", 0.05, cal_label="CA/close/noST"),
            _row("b", 0.09, cal_label="CA/close/noST")]
    out = _render(admit, rows)
    assert "口径分布 1 档" in out
    assert "跨口径混算" not in out
    assert "这就是「项目真实 alpha」的可复现答案" in out


def test_report_row_shows_caliber_column(admit):
    out = _render(admit, [_row("a", 0.05, cal_label="CA/close/noST")])
    assert "口径" in out
    assert "CA/close/noST" in out


def test_report_state_table_warns_when_unknown_present(admit):
    out = _render(admit, [_row("a", 0.05), _row("b", -0.30, state="REJECT:folds")])
    assert "上表四行的净α/毛α中位同样是跨口径混算" in out


# --- 4. `--require-caliber` ---------------------------------------------------

def test_require_caliber_returns_1_when_nothing_labelled(admit, tmp_path):
    """存量语料实测：94/94 都没有口径标签 ⇒ 必须报错退出，不能打一张空表。"""
    run = tmp_path / "run_x"
    run.mkdir()
    (run / "report.json").write_text(
        '{"gate": {"enabled": true, "freq": "daily", "passed": true,'
        ' "metrics": {"excess_annual": 0.05}, "ruler": {} },'
        ' "folds": 3 }',
        encoding="utf-8",
    )
    err = io.StringIO()
    import contextlib
    with redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        code = admit.main(["--root", str(tmp_path), "--require-caliber"])
    assert code == 1
    assert "没有一条 run 带口径标签" in err.getvalue()
