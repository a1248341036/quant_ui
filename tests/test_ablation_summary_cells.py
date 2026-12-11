"""缺陷 MU / §70.231：消融汇总表的读侧把「没测到」印成 0，还把整只 arm 静默丢掉。

两个消融脚本（`scripts/run_ablation_study.py` / `scripts/run_memory_ablation.py`）的
`generate_ablation_summary` 修前是两份**各写一遍**的读侧（纪律 239/258）：

1. `.get(k, 0)` —— 键存在且值为 `None` 时**返回 `None`**（不是 0），于是
   `f"{None:.2f}/m"` / `f"{None:.1f}%"` 抛 `TypeError`；
2. `cg.get("dup_dead_end_rate", 0) * 100` —— `None * 100` 抛 `TypeError`；
3. 两处外层 `except Exception: continue` —— 上面两个异常一起被吞掉 ⇒ **整只 arm 从大表
   里消失**，报表看起来「这个实验组没跑」，实际是读侧自己炸了；
4. `cg.get("confirmed_ratio_pct") or 0.0` —— 母体为空（§70.222 之后写侧给 `None`）
   被印成 `0.0%`，读成「一次核对都没发生」= 「一次都没证实」。

本文件锁四件事：
1. `bench.cells` 的三态解析/渲染（数值 / 数字串 / 缺值）与「0 不是缺值」；
2. `_arm_record` 对缺键与 `None` 一律返回 `None`，**不兜底成 0**；
3. 真跑两个脚本的 `generate_ablation_summary`：含 `None` 的 arm **仍然出现在大表里**、
   缺值印 `—`、不抛异常；
4. 聚合时的母体：同一只 arm 的重复里有一份缺值，均值必须是「有读数那几份」的均值，
   不是被 0 拉低后的均值。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.bench as bench_cli
import scripts.run_ablation_study as study_mod
import scripts.run_memory_ablation as mem_mod
from alphaagent.factor.mining.bench import cells


# ── 1. 三态解析 / 渲染 ────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    (0.0, 0.0),            # 真 0 是读数
    ("0.0", 0.0),          # CSV 形状
    (0.9577, 0.9577),
    (" 12.5 ", 12.5),
    (None, None),          # 缺值
    ("", None),            # CSV 缺值
    ("abc", None),         # 脏值
    (True, None),          # bool 不是数
])
def test_cell_num(raw, expected):
    assert cells.cell_num(raw) == expected


def test_cell_text_renders_dash_for_missing():
    assert cells.cell_text(None, 2, "/m") == cells.MISSING_CELL
    assert cells.cell_text(0.0, 2, "/m") == "0.00/m"       # 0 不许变 —
    assert cells.cell_text("12.34", 1, "%") == "12.3%"


def test_cell_pct_scales_ratio():
    assert cells.cell_pct(0.5) == "50.0%"
    assert cells.cell_pct(None) == cells.MISSING_CELL
    assert cells.cell_pct(0.0) == "0.0%"


def test_bench_cli_shares_one_implementation():
    """`scripts/bench.py` 的台账守卫必须是同一个函数（纪律 258：删掉重复，别对齐）。"""
    assert bench_cli._cell_num is cells.cell_num


# ── 2. `_arm_record`：缺键 / None ⇒ None ──────────────────────────

def _scorecard(run_id: str = "run_x", **over) -> dict:
    sc = {
        "run_id": run_id,
        "summary": {"total_turns": 5, "eval_throughput": 3.5},
        "funnel": {
            "unique_train_evaluated": 10,
            "candidate_stored": 2,
            "production_stored": 0,
            "stage_one_yield_pct": 20.0,
            "gate_survival_pct": 0.0,
            "unsubmitted_promising": 1,
            "near_miss_count": 0,
        },
        "cognition": {"confirmed_ratio_pct": 40.0, "dup_dead_end_rate": 0.25},
    }
    for block, kv in over.items():
        sc.setdefault(block, {}).update(kv)
    return sc


def _write_arm(root: Path, name: str, sc: dict) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "scorecard.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
    return d


def test_arm_record_keeps_missing_as_none(tmp_path):
    sc = _scorecard()
    sc["cognition"]["dup_dead_end_rate"] = None      # 写侧 §70.218/§70.226 之后是 None
    sc["funnel"]["stage_one_yield_pct"] = None
    sc["summary"].pop("eval_throughput")             # 键直接不存在
    rec = study_mod._arm_record(_write_arm(tmp_path, "A1", sc))
    assert rec["DeadEnd%"] is None
    assert rec["StageOneYield%"] is None
    assert rec["Throughput"] is None
    # 其余仍要读出来（缺值不许污染别的栏）
    assert rec["Turns"] == 5.0
    assert rec["Attempts"] == 10.0
    assert rec["ConfRatio%"] == 40.0


def test_arm_record_zero_is_zero_not_missing(tmp_path):
    rec = study_mod._arm_record(_write_arm(tmp_path, "A1", _scorecard()))
    assert rec["ProdStored"] == 0.0
    assert rec["NearMiss"] == 0.0
    assert rec["GateSurvival%"] == 0.0
    assert rec["DeadEnd%"] == 25.0                    # 0.25 * 100，保留一位


# ── 3. 真跑汇总：含 None 的 arm 不许消失 ──────────────────────────

def test_study_summary_keeps_arms_with_none(tmp_path, capsys):
    _write_arm(tmp_path, "control", _scorecard(run_id="control_run"))
    broken = _scorecard(run_id="none_run")
    broken["cognition"]["dup_dead_end_rate"] = None   # 修前：None * 100 → arm 被吞
    broken["cognition"]["confirmed_ratio_pct"] = None
    broken["funnel"]["stage_one_yield_pct"] = None
    _write_arm(tmp_path, "A1_no_memory", broken)
    _write_arm(tmp_path, "B1_minimal_prompt", {"run_id": "legacy_run"})  # 老 schema，块全缺

    study_mod.generate_ablation_summary(tmp_path)
    out = capsys.readouterr().out

    for arm in ("control", "A1_no_memory", "B1_minimal_prompt"):
        assert arm in out, f"{arm} 从大表里消失了（读侧异常被静默吞掉）"
    assert cells.MISSING_CELL in out                   # 缺值印 —，不是 0.0%
    assert "0.0% 而不是" not in out
    assert (tmp_path / "ablation_summary.csv").is_file()


def test_memory_summary_keeps_arms_with_none(tmp_path, capsys):
    _write_arm(tmp_path, "control", _scorecard(run_id="mem_control"))
    broken = _scorecard(run_id="mem_broken")
    broken["summary"]["eval_throughput"] = None        # 修前 f"{None:.2f}/m" 直接抛
    broken["funnel"]["stage_one_yield_pct"] = None     # 修前 f"{None:.1f}%" 直接抛
    _write_arm(tmp_path, "M1_no_evidence", broken)

    mem_mod.generate_ablation_summary(tmp_path)
    out = capsys.readouterr().out

    assert "mem_control" in out
    assert "mem_broken" in out
    assert cells.MISSING_CELL in out
    assert (tmp_path / "memory_ablation_summary.csv").is_file()


# ── 4. 聚合母体：缺值不许拉低均值 ────────────────────────────────

def test_repeat_mean_skips_missing(tmp_path, capsys):
    """同一 arm 两次重复：一次海选过线率 10.0、一次没读数 ⇒ 均值必须是 10.0，不是 5.0。"""
    ok = _scorecard(run_id="rep1")
    ok["funnel"]["stage_one_yield_pct"] = 10.0
    _write_arm(tmp_path, "control_rep1", ok)
    miss = _scorecard(run_id="rep2")
    miss["funnel"]["stage_one_yield_pct"] = None
    _write_arm(tmp_path, "control_rep2", miss)

    study_mod.generate_ablation_summary(tmp_path)
    out = capsys.readouterr().out
    assert "10.0%" in out
    assert "5.0%" not in out          # 被 0 顶替后的均值

    import csv
    rows = list(csv.DictReader(
        (tmp_path / "ablation_summary.csv").open(encoding="utf-8-sig")))
    row = rows[0]
    assert row["Arm"] == "control"
    assert float(row["StageOneYield%_mean"]) == pytest.approx(10.0)
    assert row["StageOneYield%_count"] == "1"        # 只有一个真读数


def test_unreadable_scorecard_is_reported_not_silent(tmp_path, capsys):
    """坏 scorecard 必须留一行可见告警（纪律 218：静默丢弃 = 报表撒谎）。"""
    bad = tmp_path / "C1_no_prediction"
    bad.mkdir()
    (bad / "scorecard.json").write_text("{not json", encoding="utf-8")
    _write_arm(tmp_path, "control", _scorecard(run_id="ok_run"))

    study_mod.generate_ablation_summary(tmp_path)
    captured = capsys.readouterr()
    assert "C1_no_prediction" in captured.err
    assert "control" in captured.out
