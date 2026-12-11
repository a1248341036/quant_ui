"""复现命令保真（缺陷 NX / §70.263）。

修前三处病，全部在这里钉死：
1. 只印 5~7 个参数，`--train-months` / `--eval-mode` / `--step-months` / `--max-corr` /
   `--blend-weight` / `--split-models` 一律不印 ⇒ 照命令行跑用的是**脚本默认值**。
   真实语料 10 份 `params.json` 的 `train_months` **10/10 都是 18**（脚本默认 12）。
2. `--isolation holdout` 是**写死的字面量**，而脚本默认是 `strict`。
3. `--mining-end {report.get(...)}` 缺键时直接印字面 `None`；`--out-dir` 指回**被复现的
   那个目录** ⇒ 一次「复现」把原始 `report.json`/`scores.parquet` 覆盖掉。
"""
from __future__ import annotations

import json
from pathlib import Path

from backend.composite_factor_service import (
    _read_run_params,
    _repro_command,
    _repro_gaps,
    _repro_out_dir,
    _repro_plan,
    _repro_value,
)

FULL_PARAMS = {
    "modes": ["technical", "fundamental"],
    "scheme": "ml",
    "model": "both",
    "label_days": 5,
    "eval_mode": "blind_test",
    "isolation": "strict",
    "train_months": 18,
    "step_months": 6,
    "purge_days": 5,
    "warmup_days": 250,
    "max_corr": 0.6,
    "blend_weight": "icir",
    "decay_months": 12,
    "n_seeds": 5,
    "split_models": True,
    "include_ml_increment": True,
    "no_candidate": False,
    "no_gate": False,
    "write_pred": False,
    "size_neutral": True,
}

FULL_REPORT = {
    "scheme": "ml",
    "label_days": 5,
    "score_smooth": 5,
    "eval_mode": "blind_test",
    "mining_end": "2022-12-31",
    "include_factors": ["f1", "f2"],
}


def _mk(tmp_path: Path, params: dict | None, report: dict) -> Path:
    out = tmp_path / "run_a"
    out.mkdir(parents=True, exist_ok=True)
    if params is not None:
        (out / "params.json").write_text(json.dumps(params, ensure_ascii=False), encoding="utf-8")
    return out


# ── 一、身份参数必须来自读数 ────────────────────────────────────────────────
def test_params_json_args_are_printed(tmp_path):
    """params.json 里的真实入参必须出现在命令里（修前一律丢）。"""
    out = _mk(tmp_path, FULL_PARAMS, FULL_REPORT)
    cmd = _repro_command(FULL_REPORT, out)
    for token in (
        "--train-months 18",
        "--step-months 6",
        "--purge-days 5",
        "--warmup-days 250",
        "--max-corr 0.6",
        "--blend-weight icir",
        "--eval-mode blind_test",
        "--isolation strict",
        "--split-models",
        "--include-ml-increment",
    ):
        assert token in cmd, token


def test_train_months_default_is_not_printed(tmp_path):
    """对照：修前那条命令（无 params.json、report 无 train_months）里的默认值 12 不许凭空印。"""
    out = _mk(tmp_path, None, FULL_REPORT)
    body = _repro_command(FULL_REPORT, out).partition(" # ")[0]
    assert "--train-months" not in body
    assert "--train-months" in _repro_gaps(FULL_REPORT, out)


def test_full_evidence_has_no_gap(tmp_path):
    """证据齐（params + report 覆盖全部白名单）⇒ gaps 为空 = 可保真复现。"""
    out = _mk(tmp_path, FULL_PARAMS, FULL_REPORT)
    gaps = _repro_gaps(FULL_REPORT, out)
    assert gaps == [], gaps
    assert "未能还原" not in _repro_command(FULL_REPORT, out)


def test_score_smooth_one_is_printed(tmp_path):
    """修前判据是 `int(score_smooth or 0) > 1`：真值 1 被漏掉，跑出来是脚本默认 0。"""
    out = _mk(tmp_path, {"modes": ["technical"]}, {"score_smooth": 1})
    assert "--score-smooth 1" in _repro_command({"score_smooth": 1}, out)


def test_score_smooth_zero_is_printed_as_zero(tmp_path):
    """真 0 是读数（= 不平滑），不许因「假值」被丢。"""
    out = _mk(tmp_path, {}, {})
    assert "--score-smooth 0" in _repro_command({"score_smooth": 0}, out)


def test_params_win_over_report(tmp_path):
    """两处冲突时取 params.json（真实入参），report 只是读数。"""
    out = _mk(tmp_path, {"label_days": 5}, {"label_days": 10})
    assert "--label-days 5" in _repro_command({"label_days": 10}, out)


# ── 二、缺值不许印字面 None、不许裸落默认值 ─────────────────────────────────
def test_missing_mining_end_never_prints_none(tmp_path):
    """修前缺键直接印 `--mining-end None`（PowerShell 会把 None 当字符串传进去）。"""
    out = _mk(tmp_path, None, {})
    body = _repro_command({}, out).partition(" # ")[0]
    assert "--mining-end None" not in body
    assert "None" not in body
    assert "--mining-end" in _repro_gaps({}, out)


def test_nan_and_empty_are_treated_as_missing(tmp_path):
    out = _mk(tmp_path, None, {})
    report = {"label_days": float("nan"), "scheme": "", "mining_end": None}
    body = _repro_command(report, out).partition(" # ")[0]
    assert "--label-days" not in body
    assert "--mining-end" not in body
    assert {"--label-days", "--scheme", "--mining-end"} <= set(_repro_gaps(report, out))


def test_repro_value_prefers_params_and_skips_nan():
    assert _repro_value("label_days", {"label_days": 10}, {"label_days": 5}) == 5
    assert _repro_value("label_days", {"label_days": 10}, {}) == 10
    assert _repro_value("label_days", {"label_days": float("nan")}, {}) is None
    assert _repro_value("label_days", {}, {}) is None


def test_false_flag_is_omitted_but_not_a_gap(tmp_path):
    """已知为 False 的开关（= 脚本默认）省略是对的；只有**不知道**才是 gap。"""
    out = _mk(tmp_path, {"split_models": False, "size_neutral": True}, {})
    body = _repro_command({}, out).partition(" # ")[0]
    assert "--split-models" not in body
    assert "--split-models" not in _repro_gaps({}, out)


def test_size_neutral_false_prints_off_switch(tmp_path):
    out = _mk(tmp_path, {"size_neutral": False}, {})
    assert "--no-size-neutral" in _repro_command({}, out)
    assert "--no-size-neutral" not in _repro_gaps({}, out)


# ── 三、复现不许覆盖原始产物 ────────────────────────────────────────────────
def test_repro_writes_to_separate_dir(tmp_path):
    out = _mk(tmp_path, FULL_PARAMS, FULL_REPORT)
    cmd = _repro_command(FULL_REPORT, out)
    repro = _repro_out_dir(out)
    assert repro.name == "run_a_repro"
    assert f'--out-dir "{repro}"' in cmd
    # 原始目录不许作为 --out-dir 出现（只许出现在尾注里）
    assert f'--out-dir "{out}"' not in cmd
    assert "run_a_repro/" in cmd


def test_pred_out_follows_repro_dir(tmp_path):
    out = _mk(tmp_path, FULL_PARAMS, FULL_REPORT)
    cmd = _repro_command(FULL_REPORT, out)
    assert f'--pred-out "{_repro_out_dir(out) / "scores.parquet"}"' in cmd
    assert f'{out / "scores.parquet"}"' not in cmd


def test_gap_note_is_a_comment(tmp_path):
    """尾注必须是 `#` 注释（PowerShell 语义），否则整条命令会被当成带了多余参数。"""
    out = _mk(tmp_path, None, {})
    cmd = _repro_command({}, out)
    assert " # " in cmd
    head, _, tail = cmd.partition(" # ")
    assert "train_ml_composite.py" in head
    assert "未能还原" in tail


# ── 四、返回形状与结构锁 ────────────────────────────────────────────────────
def test_plan_returns_command_and_gaps(tmp_path):
    out = _mk(tmp_path, FULL_PARAMS, FULL_REPORT)
    cmd, gaps = _repro_plan(FULL_REPORT, out)
    assert isinstance(cmd, str) and isinstance(gaps, list)
    assert cmd == _repro_command(FULL_REPORT, out)
    assert gaps == _repro_gaps(FULL_REPORT, out)


def test_read_run_params_tolerates_bad_json(tmp_path):
    out = tmp_path / "run_bad"
    out.mkdir()
    (out / "params.json").write_text("{not json", encoding="utf-8")
    assert _read_run_params(out) == {}
    assert _read_run_params(tmp_path / "nope") == {}


def test_structure_lock_no_hardcoded_isolation():
    """锁：命令构造处不许再出现写死的 `--isolation` 字面量（必须来自读数）。"""
    src = Path("backend/composite_factor_service.py").read_text(encoding="utf-8")
    body = src.split("_REPRO_VALUE_ARGS", 1)[1].split("def _repro_gaps", 1)[0]
    assert '"--isolation holdout"' not in src
    assert 'parts.append("--isolation' not in body


def test_structure_lock_out_dir_goes_through_helper():
    """锁：`--out-dir` 只许来自 `_repro_out_dir`，不许直接拼 `out_dir`。"""
    src = Path("backend/composite_factor_service.py").read_text(encoding="utf-8")
    body = src.split("def _repro_plan", 1)[1].split("def _repro_command", 1)[0]
    assert "_repro_out_dir(out_dir)" in body
    assert '{out_dir}"' not in body


def test_structure_lock_gaps_are_stored():
    """锁：入库路径必须把 gaps 一起落库，否则「能不能真复现」永远只能靠猜。"""
    src = Path("backend/composite_factor_service.py").read_text(encoding="utf-8")
    assert '"repro_unknown": _repro_gaps(report, out_dir)' in src
