"""代码身份轴（缺陷 OV / §70.286）：采集到的 commit 必须进可比性判读。

背景：台账已经采了代码身份（`bench_meta.json` 的 `commit`/`dirty`、`ledger.csv` 两列），
报告头也把它印出来了，但「能不能同表比」那套判据一个键都没读 —— 真实语料 8 条台账记录
横跨 8 个 commit（3 条 `dirty=True`），配置判据却只比 `(research_spec_hash, research_mode)`。

本文件锁四件事：
1. 读侧唯一实现 `code_identity_from_meta` / `code_axis` / `same_commit` 的三态语义；
2. 代码轴**只标注、不否决** —— `matched`/`known`/`reason`/两个轴清单逐位不变；
3. 报告与趋势表把「代码变过」印出来（含 API run 那种只有 `code_commit` 的形状）；
4. 写侧两条链路（后端 `run_meta` 与 `agentscope_run`）都落四个键。
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from alphaagent.core.code_identity import (
    CODE_IDENTITY_KEYS,
    code_axis,
    code_break,
    code_identity_from_meta,
    format_code_note,
    same_commit,
)
from alphaagent.factor.mining.bench.compare import (
    _config_compare,
    compare_scorecards,
    format_one_page_report,
)

SPEC_A = "a" * 64
FULL_A = "4d4b0be1234567890abcdef1234567890abcdef1"
FULL_B = "3e24df81234567890abcdef1234567890abcdef2"
SHORT_A = FULL_A[:7]


def _sc(run_id: str, meta: dict, yield_pct: float) -> dict:
    return {
        "run_id": run_id,
        "time_meta": dict(meta),
        "headline": {"stage_one_yield_pct": yield_pct},
    }


BASE_META = {
    "config_hash": f"spec:{SPEC_A}|mode:report",
    "research_spec_hash": SPEC_A,
    "research_mode": "report",
}


# ── 1. 读侧三态 ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "meta,commit,dirty,source",
    [
        # bench_meta.json 的旧键名（存量 11 份就是它）
        ({"commit": FULL_A, "dirty": False, "branch": "main"}, FULL_A, False, "git"),
        # run_meta.json 的新键名（本轮写侧新增）
        ({"code_commit": FULL_A, "code_dirty": True}, FULL_A, True, "git"),
        # 显式写了但没测到 ⇒ 未知，不是「等于 'unknown'」
        ({"code_commit": "unknown", "code_dirty": False}, None, False, "unknown"),
        ({"commit": "", "dirty": None}, None, None, "unknown"),
        ({"commit": "-"}, None, None, "unknown"),
        ({"commit": None}, None, None, "unknown"),
        ({}, None, None, "unknown"),
        # 布尔不是 commit
        ({"commit": True}, None, None, "unknown"),
        # 脏标记只认明确取值，其余是未知
        ({"commit": FULL_A, "dirty": "yes"}, FULL_A, True, "git"),
        ({"commit": FULL_A, "dirty": "maybe"}, FULL_A, None, "git"),
    ],
)
def test_code_identity_from_meta_truth_table(meta, commit, dirty, source):
    ident = code_identity_from_meta(meta)
    assert tuple(ident) == CODE_IDENTITY_KEYS
    assert ident["code_commit"] == commit
    assert ident["code_dirty"] is dirty
    assert ident["code_source"] == source


def test_code_axis_three_states():
    """不可比的三种理由必须各自具名（`None` 只有一个值，理由有三个）。"""
    assert code_axis({})["reason"] == "code_missing"
    assert code_axis({})["token"] is None

    dirty = code_axis({"code_commit": FULL_A, "code_dirty": True})
    assert dirty["token"] is None and dirty["reason"] == "code_dirty"
    # commit 仍然要读出来：报告要印「哪份代码，脏的」
    assert dirty["commit"] == FULL_A

    unknown_dirty = code_axis({"code_commit": FULL_A})
    assert unknown_dirty["token"] is None
    assert unknown_dirty["reason"] == "code_unknown_dirty"

    ok = code_axis({"code_commit": FULL_A, "code_dirty": False})
    assert ok["token"] == FULL_A and ok["reason"] is None


@pytest.mark.parametrize(
    "a,b,expect",
    [
        (FULL_A, FULL_A, True),
        (SHORT_A, FULL_A, True),   # 台账存 7 位、bench_meta 存 40 位
        (FULL_A, SHORT_A, True),
        (FULL_A.upper(), FULL_A, True),
        (FULL_A, FULL_B, False),
        ("4d4b0b", FULL_A, False),  # 太短的前缀不构成证据
        (None, FULL_A, None),
        (FULL_A, None, None),
        ("", "", None),
    ],
)
def test_same_commit(a, b, expect):
    assert same_commit(a, b) is expect


def test_code_break_three_states_and_notes():
    same = code_break(
        {"code_commit": FULL_A, "code_dirty": False},
        {"commit": SHORT_A, "dirty": False},
    )
    assert same["changed"] is False
    assert "未变" in format_code_note(same) and SHORT_A[:8] in format_code_note(same)

    moved = code_break(
        {"code_commit": FULL_A, "code_dirty": False},
        {"commit": FULL_B, "dirty": False},
    )
    assert moved["changed"] is True
    note = format_code_note(moved)
    assert FULL_B[:8] in note and FULL_A[:8] in note
    assert "不是纯配置效应" in note

    unknown = code_break({"code_commit": FULL_A, "code_dirty": False}, {})
    assert unknown["changed"] is None
    assert "code_missing" in unknown["note"]
    assert "不可比" in format_code_note(unknown)


# ── 2. 只标注、不否决 ──────────────────────────────────────────────────────


def _verdict_keys(cmp: dict) -> dict:
    return {k: cmp[k] for k in ("matched", "known", "decided_by", "reason",
                                "mismatched_axes", "unknown_axes", "comparable_axes")}


def test_code_axis_does_not_change_config_verdict():
    """同一对配置，加不加代码身份，配置判据的七个字段必须逐位相同。"""
    bare = _config_compare(
        {"research_spec_hash": SPEC_A, "research_mode": "report"},
        {"research_spec_hash": SPEC_A, "research_mode": "report"},
    )
    with_code = _config_compare(
        {"research_spec_hash": SPEC_A, "research_mode": "report",
         "code_commit": FULL_A, "code_dirty": False},
        {"research_spec_hash": SPEC_A, "research_mode": "report",
         "code_commit": FULL_B, "code_dirty": False},
    )
    assert _verdict_keys(bare) == _verdict_keys(with_code)
    assert with_code["matched"] is True
    assert with_code["mismatched_axes"] == []
    # 差异只在 code 块里
    assert with_code["code"]["changed"] is True


def test_code_break_alone_never_makes_verdict_invalid():
    """代码变了但配置一致 ⇒ 总评仍是 IMPROVED 之类，绝不因此 INVALID。

    这不是宽松：代码每天都动，把它做成否决条件会让评测表整年清空。
    """
    diff = compare_scorecards(
        _sc("curr", {"research_spec_hash": SPEC_A, "research_mode": "report",
                     "code_commit": FULL_A, "code_dirty": False}, 20.0),
        _sc("base", dict(BASE_META, code_commit=FULL_B, code_dirty=False), 10.0),
    )
    assert diff["overall"] != "INVALID_CONFIG_MISMATCH"
    assert diff["config_matched"] is True
    assert diff["code_changed"] is True
    assert "代码已变" in diff["code_note"]


def test_scorecard_exposes_code_changed_three_state():
    missing = compare_scorecards(
        _sc("curr", dict(BASE_META), 20.0), _sc("base", dict(BASE_META), 10.0)
    )
    assert missing["code_changed"] is None  # 两侧都没测到
    assert "未测到" in missing["code_note"] or "code_missing" in missing["code_note"]


# ── 3. 报告与趋势表印出来 ──────────────────────────────────────────────────


def test_report_prints_code_axis_line_and_caveat():
    curr = _sc("curr", {"research_spec_hash": SPEC_A, "research_mode": "report",
                        "code_commit": FULL_A, "code_dirty": False}, 20.0)
    base = _sc("base", dict(BASE_META, code_commit=FULL_B, code_dirty=False), 10.0)
    diff = compare_scorecards(curr, base)
    text = format_one_page_report(curr, base, diff)
    assert "代码判据:" in text
    assert "注意:" in text and "代码已变" in text


def test_report_header_commit_reads_api_run_identity():
    """API/监控启动的 run 只有 `code_commit`，修前那一格恒印 `unknown`。"""
    curr = _sc("curr", {"research_spec_hash": SPEC_A, "research_mode": "report",
                        "code_commit": FULL_A, "code_dirty": False}, 20.0)
    base = _sc("base", dict(BASE_META, commit=FULL_B, dirty=False), 10.0)
    text = format_one_page_report(curr, base, compare_scorecards(curr, base))
    assert FULL_A[:8] in text
    assert "Commit: unknown" not in text


def _fake_run(root: Path, run_id: str, created: str, meta: dict, value: float) -> None:
    d = root / run_id
    d.mkdir(parents=True)
    score = {
        "run_id": run_id,
        "time_meta": dict(meta, created_at=created, research_spec_hash=SPEC_A),
        "headline": {"stage_one_yield_pct": value},
    }
    (d / "scorecard.json").write_text(json.dumps(score), encoding="utf-8")
    (d / f"{run_id}.messages.json.gz").write_bytes(gzip.compress(b"{}"))


def test_trend_marks_delta_across_code_versions(tmp_path, monkeypatch):
    """同一配置下相邻两 run 换了 commit ⇒ Δ 带 `*` 且说明行出现。"""
    from alphaagent.factor.mining.bench import trend as trend_mod

    _fake_run(tmp_path, "r1", "2026-01-01T00:00:00", {"commit": FULL_B, "dirty": False}, 10.0)
    _fake_run(tmp_path, "r2", "2026-01-02T00:00:00", {"commit": FULL_A, "dirty": False}, 20.0)
    monkeypatch.setattr(trend_mod, "UI_ROOT", tmp_path)

    rows = trend_mod.get_metric_trend("stage_one_yield_pct", last=10)
    assert [r["run_id"] for r in rows] == ["r1", "r2"]
    assert rows[0]["code_changed"] is None      # 第一条没有上一 run 可对
    assert rows[1]["code_changed"] is True
    assert rows[1]["code_commit"] == FULL_A      # API run 也能落到这一列

    table = trend_mod.format_trend_table("stage_one_yield_pct", rows)
    assert "*" in table
    assert "跨了代码版本" in table or "混着代码改动" in table


def test_trend_code_unknown_is_reported_not_hidden(tmp_path, monkeypatch):
    from alphaagent.factor.mining.bench import trend as trend_mod

    _fake_run(tmp_path, "r1", "2026-01-01T00:00:00", {}, 10.0)
    _fake_run(tmp_path, "r2", "2026-01-02T00:00:00", {}, 20.0)
    monkeypatch.setattr(trend_mod, "UI_ROOT", tmp_path)

    rows = trend_mod.get_metric_trend("stage_one_yield_pct", last=10)
    assert rows[0]["code_compared"] is False      # 分组首行：结构上无可比对象
    assert rows[1]["code_changed"] is None
    table = trend_mod.format_trend_table("stage_one_yield_pct", rows)
    # 分母是「有上一 run 的行」（1 行），不是「表里所有行」（2 行）
    assert "1/1 行的代码身份未测到" in table
    assert "*" not in table


# ── 4. 写侧两条链路都落四个键（源码结构锁） ────────────────────────────────


def test_backend_run_meta_writes_code_identity():
    src = Path("backend/alphaagent_service.py").read_text(encoding="utf-8")
    assert "code_meta: dict[str, Any] = field(default_factory=lambda: code_identity(" in src
    for key in CODE_IDENTITY_KEYS:
        assert f'"{key}": self.code_meta.get("{key}")' in src


def test_agentscope_run_meta_writes_code_identity():
    src = Path("alphaagent/factor/mining/agent/agentscope_run.py").read_text(encoding="utf-8")
    assert "**code_identity()," in src


def test_time_meta_carries_code_identity():
    src = Path("alphaagent/factor/mining/bench/extended_metrics.py").read_text(encoding="utf-8")
    for key in CODE_IDENTITY_KEYS:
        assert f'"{key}": code_ident["{key}"]' in src
