"""有效折数（缺陷 LE，docs §70.202）。

背景：`walk_forward_splits` 会在数据右端切出退化折——面板终点正落折边界时最后
一折的 OOS 只有 1 个交易日，而那天的标签尚未成熟 ⇒ `fit_predict_walkforward`
标 `skipped`、不出任何 OOS 预测。历史口径把 `len(folds)` 当折数（`report.folds`
/ gate `n_folds` / `min_folds>=2` / `admits` 的准入判断），于是「实际 1 折」的 run
顶着「2 折」过关，而 docs §50 的污染证据正是按折数=1 统计的。

本文件的守卫：
1. `count_effective_folds` 的正确性（退化折 / 薄折 / 多列表对齐 / 缺报告条目）；
2. `train_ml_composite` 把 **有效折数**（不是 `len(folds)`）传给 gate 的 `n_folds`，
   并把切出折数留在 `ruler.n_folds_generated`（漏传即口径不可追溯）；
3. `admit_ml_runs` 优先读 `folds_effective`，旧 run 退回 `folds` 并标来源。
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _folds(*specs):
    from alphaagent.factor.stacking.model import WalkForwardFold

    out = []
    for start, n in specs:
        dts = pd.DatetimeIndex(pd.bdate_range(start, periods=n))
        out.append(WalkForwardFold(train_dates=dts[:20], oos_dates=dts))
    return out


# ── 1. count_effective_folds ────────────────────────────────────────────────


def test_effective_drops_degenerate_trailing_fold():
    """实测形状：2 折，第 2 折 OOS=1 日、skipped（n_oos=0）⇒ 有效 1 折。"""
    from alphaagent.factor.stacking.model import count_effective_folds

    folds = _folds(("2024-07-01", 123), ("2024-12-31", 1))
    reports = [[
        {"oos_start": "2024-07-01", "oos_end": "2024-12-27", "n_train": 1_638_211,
         "n_oos": 608_079, "n_days": 123, "ic_mean": 0.0537},
        {"oos_start": "2024-12-31", "oos_end": "2024-12-31", "n_train": 2_250_435,
         "skipped": True},
    ]]
    diag = count_effective_folds(folds, reports)
    assert diag["generated"] == 2
    assert diag["effective"] == 1
    assert len(diag["degenerate"]) == 1
    d = diag["degenerate"][0]
    assert d["index"] == 2  # 1-based，与报告里的「第 N 折」一致
    assert d["oos_days"] == 1
    assert d["n_train"] == 2_250_435
    assert d["reason"] == "no_mature_label"  # 样本够，是标签未成熟


def test_effective_all_skipped_is_zero():
    from alphaagent.factor.stacking.model import count_effective_folds

    folds = _folds(("2024-07-01", 5), ("2024-08-01", 5))
    diag = count_effective_folds(folds, [[{"n_train": 5, "skipped": True}] * 2])
    assert diag["generated"] == 2
    assert diag["effective"] == 0
    assert [d["reason"] for d in diag["degenerate"]] == ["train_too_small"] * 2


def test_effective_requires_positive_oos_rows():
    """非 skipped 但 n_oos=0（拟合了却没落任何 OOS 行）同样不算有效。"""
    from alphaagent.factor.stacking.model import count_effective_folds

    folds = _folds(("2024-07-01", 30))
    diag = count_effective_folds(folds, [[{"n_train": 500, "n_oos": 0, "n_days": 0}]])
    assert diag["effective"] == 0
    assert diag["degenerate"][0]["reason"] == "no_mature_label"


def test_effective_missing_report_entry_is_degenerate():
    """报告列表比 folds 短（某折没留条目）不能算有效，也不能静默补齐。"""
    from alphaagent.factor.stacking.model import count_effective_folds

    folds = _folds(("2024-07-01", 20), ("2024-10-01", 20))
    diag = count_effective_folds(folds, [[{"n_train": 500, "n_oos": 40, "n_days": 20}]])
    assert diag["effective"] == 1
    assert diag["degenerate"][0]["index"] == 2
    assert diag["degenerate"][0]["reason"] == "missing_report"


def test_effective_any_group_counts_multi_list():
    """分频模式：多个组/多个模型的报告列表同序位，任一有产出即该折有效。"""
    from alphaagent.factor.stacking.model import count_effective_folds

    folds = _folds(("2024-07-01", 60), ("2024-10-01", 40))
    # 组 1 两折都有；组 2 的第二折全 skipped（组特征缺失）
    lists = [
        [{"n_train": 900, "n_oos": 100, "n_days": 60},
         {"n_train": 1200, "n_oos": 40, "n_days": 40}],
        [{"n_train": 900, "n_oos": 100, "n_days": 60},
         {"n_train": 1200, "skipped": True}],
    ]
    diag = count_effective_folds(folds, lists)
    assert diag["effective"] == 2
    assert diag["degenerate"] == []


def test_effective_flags_thin_but_keeps_valid():
    """薄折仍是有效折，只进 `thin` 清单（记录刻度，不是判据）。"""
    from alphaagent.factor.stacking.model import FOLD_THIN_OOS_DAYS, count_effective_folds

    folds = _folds(("2024-07-01", 120), ("2024-12-01", 3))
    diag = count_effective_folds(
        folds,
        [[{"n_train": 900, "n_oos": 5000, "n_days": 120},
          {"n_train": 1200, "n_oos": 300, "n_days": 3}]],
    )
    assert diag["effective"] == 2
    assert diag["degenerate"] == []
    assert diag["thin"] == [{
        "index": 2,
        "oos_start": diag["thin"][0]["oos_start"],
        "oos_end": diag["thin"][0]["oos_end"],
        "n_days": 3,
    }]
    assert diag["thin"][0]["n_days"] < FOLD_THIN_OOS_DAYS
    assert diag["thin_threshold"] == FOLD_THIN_OOS_DAYS


def test_effective_empty_inputs():
    from alphaagent.factor.stacking.model import count_effective_folds

    assert count_effective_folds([], [])["effective"] == 0
    assert count_effective_folds([], [])["generated"] == 0


# ── 2. train_ml_composite 的接线（源头断言） ──────────────────────────────


@pytest.fixture(scope="module")
def train_src() -> str:
    return (REPO_ROOT / "scripts" / "train_ml_composite.py").read_text(encoding="utf-8")


def test_gate_receives_effective_folds(train_src: str):
    """gate 的 `n_folds` 必须是有效折数——退回 `len(folds)` 即缺陷复现。"""
    assert "n_folds=fold_diag[\"effective\"]" in train_src
    # 只查**代码行**：注释里提到旧写法是说明，不是口径。
    bad = [ln for ln in train_src.splitlines() if ln.strip().startswith("n_folds=len(folds)")]
    assert not bad, f"gate 仍按切出折数计：{bad}"


def test_ruler_records_both_fold_counts(train_src: str):
    """切出折数与有效折数都要落进 ruler，否则「2 折里 1 折退化」事后看不见。"""
    assert '"n_folds_generated": fold_diag["generated"]' in train_src
    assert '"folds_effective": fold_diag["effective"]' in train_src
    assert '"fold_degenerate": fold_diag["degenerate"]' in train_src


def test_report_carries_effective_folds_in_both_branches(train_src: str):
    """report 两个分支（分频 / 非分频）都要带 `folds_effective`，ruler 里也有一份。"""
    # 2 处 report 分支 + 1 处 gate ruler_extra
    assert train_src.count('"folds_effective": fold_diag["effective"]') == 3
    assert train_src.count('"fold_diag": fold_diag') == 2
    # `folds` 原义保留（切出折数），便于与历史 run 同口径比对
    assert train_src.count('"folds": len(folds)') == 2


def test_fold_diag_computed_before_gate(train_src: str):
    """折数诊断必须在 gate 调用之前算出来（顺序错则拿到未定义变量）。

    只在 `main()` 体内比位置：`run_sensitivity_grid` 定义在 `main()` **之前**，它的
    `n_folds=fold_diag["effective"]` 用的是自己的形参（§70.241），拿全文首个匹配比
    位置会恒假。
    """
    body = train_src.split("def main()", 1)[1]
    assert body.index("fold_diag = count_effective_folds") < body.index(
        'n_folds=fold_diag["effective"]'
    )
    # 敏感性臂的 fold_diag 必须是形参传入，不许在函数体里另算一份
    sig = train_src.split("def run_sensitivity_grid", 1)[1].split(") -> dict:", 1)[0]
    assert "fold_diag" in sig



def test_scores_scope_carries_effective_folds():
    """`scores_scope` 是分数的口径指纹，读侧问「这份 OOS 池由几折拼出来」时也只认有效折。

    不传 `folds_effective` 时**不写**该键——旧调用方不该凭空多出一个数字（纪律 163）。
    """
    mod = _load_train_module()
    if mod is None:  # 训练脚本依赖较重，导入失败就跳过（源码级断言仍有覆盖）
        pytest.skip("train_ml_composite 不可导入")
    import numpy as np
    import pandas as pd

    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=6), ["000001.SZ"]], names=["datetime", "instrument"]
    )
    panel = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)
    folds = [
        type("F", (), {"oos_dates": pd.DatetimeIndex([idx[3][0]])})(),
        type("F", (), {"oos_dates": pd.DatetimeIndex([idx[4][0]])})(),
    ]
    values = np.full(len(idx), np.nan)
    values[3] = 1.0  # 分数只覆盖第 1 折的 OOS 日 —— 第 2 折退化的写法
    scope = mod._scores_scope(values, panel, folds, 5)
    assert scope["n_folds"] == 2
    assert "n_folds_effective" not in scope

    scope2 = mod._scores_scope(values, panel, folds, 5, folds_effective=1)
    assert scope2["n_folds"] == 2 and scope2["n_folds_effective"] == 1
    assert scope2["n_days"] == 1 and scope2["n_codes"] == 1


def _load_train_module():
    """把 scripts/train_ml_composite.py 当模块导入（仅测试用，失败返回 None）。"""
    spec = importlib.util.spec_from_file_location(
        "train_ml_composite_mod", REPO_ROOT / "scripts" / "train_ml_composite.py"
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    old_argv = sys.argv[:]
    sys.argv = ["train_ml_composite.py"]
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001 — 依赖缺失时跳过，不影响源码级断言
        return None
    finally:
        sys.argv = old_argv
    return mod


# ── 3. admit_ml_runs 的读侧 ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def admit_mod():
    spec = importlib.util.spec_from_file_location(
        "admit_ml_runs_mod", REPO_ROOT / "scripts" / "admit_ml_runs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_admit_prefers_effective(admit_mod):
    rep = {"folds": 2, "folds_effective": 1}
    assert admit_mod._folds(rep) == 1
    assert admit_mod._folds_source(rep) == "effective"


def test_admit_legacy_falls_back_with_label(admit_mod):
    """旧 run 没有 folds_effective ⇒ 退回切出折数，但来源必须标出来。"""
    rep = {"folds": 2}
    assert admit_mod._folds(rep) == 2
    assert admit_mod._folds_source(rep) == "generated"


def test_admit_effective_zero_is_not_none(admit_mod):
    """0 是真实读数（全折退化），不是缺值——`or` 式回落会把它变成 2。"""
    rep = {"folds": 2, "folds_effective": 0}
    assert admit_mod._folds(rep) == 0
    assert 0 < admit_mod.DEFAULT_MIN_FOLDS


# ── 4. 没有 folds_effective 的旧 run：从 fold_metrics 反推（LE 读侧补全）────


_DEGEN_ENTRIES = [
    {"oos_start": "2024-07-01", "oos_end": "2024-12-27", "n_train": 1_638_211,
     "n_oos": 608_079, "n_days": 123},
    {"oos_start": "2024-12-31", "oos_end": "2024-12-31", "n_train": 2_250_435,
     "skipped": True},
]


def test_reports_counter_agrees_with_folds_counter():
    """两条入口必须同一把尺：有 folds 对象时数出来的和从 report 反推的必须相等。"""
    from alphaagent.factor.stacking.model import (
        count_effective_folds,
        count_effective_from_reports,
    )

    folds = _folds(("2024-07-01", 123), ("2024-12-31", 1))
    a = count_effective_folds(folds, [list(_DEGEN_ENTRIES)])
    b = count_effective_from_reports([list(_DEGEN_ENTRIES)])
    assert b is not None
    assert (a["generated"], a["effective"]) == (b["generated"], b["effective"]) == (2, 1)
    assert [d["index"] for d in a["degenerate"]] == b["degenerate"] == [2]


def test_reports_counter_none_when_no_entries():
    """没有条目就不是「0 折」——返回 None，让调用方标来源（纪律 163）。"""
    from alphaagent.factor.stacking.model import count_effective_from_reports

    assert count_effective_from_reports([]) is None
    assert count_effective_from_reports([[], []]) is None


def test_reports_counter_any_list_counts_per_index():
    """分频/分模型多列表：同一折序位「任一条有产出即有效」。"""
    from alphaagent.factor.stacking.model import count_effective_from_reports

    l1 = [{"n_oos": 10, "n_days": 30}, {"skipped": True}]
    l2 = [{"skipped": True}, {"n_oos": 7, "n_days": 5}]
    diag = count_effective_from_reports([l1, l2])
    assert diag is not None
    assert diag["generated"] == 2 and diag["effective"] == 2
    assert diag["degenerate"] == []


def test_admit_derives_from_fold_metrics(admit_mod):
    """旧 run 没有 `folds_effective`（或它是 null），但逐折条目在盘上 ⇒ 反推 1 折。"""
    for rep in (
        {"folds": 2, "fold_metrics": {"ridge": list(_DEGEN_ENTRIES)}},
        {"folds": 2, "folds_effective": None,
         "fold_metrics": {"ridge": list(_DEGEN_ENTRIES)}},
    ):
        assert admit_mod._folds(rep) == 1
        assert admit_mod._folds_source(rep) == "derived"


def test_admit_reads_per_frequency_fold_metrics(admit_mod):
    """分频模式的条目挂在 `per_frequency[组].fold_metrics` 下，别只认顶层。"""
    rep = {
        "folds": 2,
        "per_frequency": {"groups": {"1d": {"fold_metrics": {"lgbm": list(_DEGEN_ENTRIES)}}}},
    }
    assert admit_mod._folds(rep) == 1
    assert admit_mod._folds_source(rep) == "derived"


def test_admit_derivation_requires_alignment(admit_mod):
    """条目数 ≠ 切出折数 ⇒ 位序对不上，退回切出折数并标 `generated`（不猜）。"""
    rep = {"folds": 3, "fold_metrics": {"ridge": list(_DEGEN_ENTRIES)}}
    assert admit_mod._folds(rep) == 3
    assert admit_mod._folds_source(rep) == "generated"


def test_admit_ignores_diag_lists(admit_mod):
    """`fold_diag` 的 degenerate/thin 明细也带 `oos_start`，不得当成折条目收进来。"""
    rep = {
        "folds": 2,
        "fold_diag": {"degenerate": [{"index": 2, "oos_start": "2024-12-31",
                                      "oos_end": "2024-12-31", "reason": "no_mature_label"}],
                      "thin": [{"index": 1, "oos_start": "2024-07-01", "n_days": 3}]},
    }
    assert admit_mod._fold_report_lists(rep) == []
    assert admit_mod._folds(rep) == 2
    assert admit_mod._folds_source(rep) == "generated"
