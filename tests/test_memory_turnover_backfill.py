# -*- coding: utf-8 -*-
"""缺陷 KZ 回归：存量 `annual_turnover` 的口径标签必须回填出来。

GQ（§70.119）把「日频旧值」标出来这件事只对**新写入**生效：`_flatten` 打
`annual_turnover_source = legacy_daily` + `annual_turnover_flag = daily_caliber`
只在入库那一刻发生。此前落库的记录一个标签都没有（2026-12-09 实测：带
`annual_turnover` 的 1,817 条里带 `annual_turnover_source` 的 **0 条**），于是
研究总结「组合年换手」列拿不到 source ⇒ **不显示「日频旧」角标**（`metricCaliber`
空 source 返回空短标签），`0.33` 被当年值读，weekly 口径差 ≈49 倍。

注意边界：**排序不受影响、也不该受影响**——`_RECENT_SORT_EXPRS["annual_turnover"]`
的 CASE 要求 `flag IS NULL`，日频值按设计在年化排序里视为缺值（单位不同不能比大小）。
回填的价值只在「这一格是谁给的」这个标签上。

判据可判不是猜：GQ 之前唯一写入路径是
`flat.setdefault("annual_turnover", qp.get("avg_daily_side_turnover"))`。回填只加
标签、不碰值；超 `LEGACY_DAILY_TURNOVER_CEILING` 的跳过（宁可空标签不给错标签）。
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from alphaagent.factor.mining.memory import advisory as advisory_mod
from alphaagent.factor.mining.memory.constants import (
    LEGACY_DAILY_TURNOVER_CEILING,
    LEGACY_TURNOVER_BACKFILL_KEY,
)
from alphaagent.factor.mining.research_memory import ResearchMemoryStore


def _store(tmp_path) -> ResearchMemoryStore:
    store = ResearchMemoryStore(tmp_path / "m.db")
    store.recent(limit=1)  # 懒建表 + 首次迁移（空库，标记会写下）
    return store


def _insert(tmp_path, entry_id: str, metrics: dict) -> None:
    """直接插行：模拟 GQ 之前入库的存量记录（绕开 `_flatten`）。"""
    conn = sqlite3.connect(tmp_path / "m.db")
    try:
        conn.execute(
            "INSERT INTO memory_entries (id, factor_name, expression, verdict, metrics_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (entry_id, entry_id, f"RANK({entry_id})", "promising",
             json.dumps(metrics, ensure_ascii=False)),
        )
        conn.commit()
    finally:
        conn.close()


def _scoreboard(tmp_path, entry_id: str) -> dict:
    conn = sqlite3.connect(tmp_path / "m.db")
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT metrics_json FROM memory_entries WHERE id = ?", (entry_id,)
        ).fetchone()
    finally:
        conn.close()
    return json.loads(row["metrics_json"])


def _clear_flag(tmp_path) -> None:
    """抹掉守卫标记 + 重开库 ⇒ 模拟「升级后第一次打开存量库」。"""
    conn = sqlite3.connect(tmp_path / "m.db")
    try:
        conn.execute("DELETE FROM store_meta WHERE k = ?", (LEGACY_TURNOVER_BACKFILL_KEY,))
        conn.commit()
    finally:
        conn.close()


def test_startup_backfill_labels_legacy_daily(tmp_path):
    """升级后第一次开库：存量日频值补上标签与 `daily_side_turnover`，值不变。"""
    _store(tmp_path)
    _insert(tmp_path, "old1", {"annual_turnover": 0.21, "ic": 0.03})
    _insert(tmp_path, "old2", {"annual_turnover": 1.789})
    _clear_flag(tmp_path)

    _store(tmp_path)  # 触发一次性回填

    m1 = _scoreboard(tmp_path, "old1")
    assert m1["annual_turnover"] == pytest.approx(0.21)  # 值一个字节不改
    assert m1["annual_turnover_source"] == "legacy_daily"
    assert m1["annual_turnover_flag"] == "daily_caliber"
    assert m1["daily_side_turnover"] == pytest.approx(0.21)
    assert m1["ic"] == pytest.approx(0.03)  # 其它键不受影响
    assert _scoreboard(tmp_path, "old2")["annual_turnover_source"] == "legacy_daily"


def test_backfill_keeps_existing_labels(tmp_path):
    """已有来源的记录一律不动（含真年化来源），不当成待回填对象。"""
    _store(tmp_path)
    _insert(tmp_path, "new1", {
        "annual_turnover": 9.28,
        "annual_turnover_source": "quantile_top_group",
    })
    _insert(tmp_path, "new2", {
        "annual_turnover": 0.19,
        "annual_turnover_source": "legacy_daily",
        "annual_turnover_flag": "daily_caliber",
    })
    summary = _store(tmp_path).backfill_turnover_caliber(apply=True)

    assert summary["scanned"] == 2
    assert summary["skipped_labeled"] == 2
    assert summary["applied"] == 0
    assert _scoreboard(tmp_path, "new1")["annual_turnover_source"] == "quantile_top_group"
    assert _scoreboard(tmp_path, "new1")["annual_turnover"] == pytest.approx(9.28)


def test_backfill_skips_implausible_annual_values(tmp_path):
    """超过安全阀的值更像年化 ⇒ 跳过并计数，不给错标签。"""
    _store(tmp_path)
    _insert(tmp_path, "ann1", {"annual_turnover": LEGACY_DAILY_TURNOVER_CEILING + 26.0})
    summary = _store(tmp_path).backfill_turnover_caliber(apply=True)

    assert summary["skipped_looks_annual"] == 1
    assert summary["applied"] == 0
    assert "annual_turnover_source" not in _scoreboard(tmp_path, "ann1")


def test_backfill_guarded_once_but_manual_rerun_works(tmp_path):
    """守卫标记写过就不再扫全表；手工调用仍是幂等逃生口。"""
    _store(tmp_path)
    _insert(tmp_path, "late1", {"annual_turnover": 0.33})
    _store(tmp_path)  # 守卫已在 ⇒ 不扫，late1 仍未标
    assert "annual_turnover_source" not in _scoreboard(tmp_path, "late1")

    summary = _store(tmp_path).backfill_turnover_caliber(apply=True)  # 手工补
    assert summary["applied"] == 1
    assert _scoreboard(tmp_path, "late1")["annual_turnover_source"] == "legacy_daily"

    again = _store(tmp_path).backfill_turnover_caliber(apply=True)  # 幂等
    assert again["applied"] == 0
    assert again["skipped_labeled"] == 1


def test_backfill_dry_run_does_not_write(tmp_path):
    """预演只统计不落库（`apply=False`）。"""
    _store(tmp_path)
    _insert(tmp_path, "dry1", {"annual_turnover": 0.33})
    summary = _store(tmp_path).backfill_turnover_caliber(apply=False)

    assert summary["candidates"] == 1
    assert summary["applied"] == 0
    assert "annual_turnover_source" not in _scoreboard(tmp_path, "dry1")


def test_dry_run_does_not_trigger_startup_migration(tmp_path):
    """预演走只读连接：既不写标签，也不触发一次性迁移（守卫标记仍缺席）。"""
    _store(tmp_path)
    _insert(tmp_path, "ro1", {"annual_turnover": 0.33})
    _clear_flag(tmp_path)

    summary = ResearchMemoryStore(tmp_path / "m.db").backfill_turnover_caliber(apply=False)

    assert summary["candidates"] == 1
    assert "annual_turnover_source" not in _scoreboard(tmp_path, "ro1")
    conn = sqlite3.connect(tmp_path / "m.db")
    try:
        flag = conn.execute(
            "SELECT 1 FROM store_meta WHERE k = ?", (LEGACY_TURNOVER_BACKFILL_KEY,)
        ).fetchone()
    finally:
        conn.close()
    assert flag is None  # 标记没被顺手写下 ⇒ 下次真开库仍会回填

    _store(tmp_path)  # 正常路径照旧回填
    assert _scoreboard(tmp_path, "ro1")["annual_turnover_source"] == "legacy_daily"


def test_backfilled_daily_value_stays_out_of_annual_sort(tmp_path):
    """边界守卫：回填标签**不得**顺手把日频值塞进年化排序。

    GQ 的 CASE 要求 `annual_turnover_flag IS NULL`——日频值在「组合年换手」排序里
    按设计视为缺值（单位不同不能比大小）。谁把 flag 去掉来「修排序」，就是把
    「46 倍/年」与「0.19/日」重新混到一把尺子上。
    """
    _store(tmp_path)
    _insert(tmp_path, "s1", {"annual_turnover": 0.21})
    _clear_flag(tmp_path)
    _store(tmp_path)

    conn = sqlite3.connect(tmp_path / "m.db")
    conn.row_factory = sqlite3.Row
    try:
        # 前提：回填确实发生了（否则这条守卫什么都没验到）
        metrics = _scoreboard(tmp_path, "s1")
        assert metrics["annual_turnover_flag"] == "daily_caliber"
        annual = conn.execute(
            f"SELECT {advisory_mod._RECENT_SORT_EXPRS['annual_turnover']} AS v "  # noqa: S608 - 表达式来自登记表
            "FROM memory_entries WHERE id = 's1'"
        ).fetchone()["v"]
        daily = conn.execute(
            f"SELECT {advisory_mod._RECENT_SORT_EXPRS['daily_side_turnover']} AS v "  # noqa: S608 - 同上
            "FROM memory_entries WHERE id = 's1'"
        ).fetchone()["v"]
    finally:
        conn.close()
    assert annual is None  # 单位不同 ⇒ 不进年换手排序（设计如此，不是回归）
    assert daily == pytest.approx(0.21)  # 真实信息在日频列里，排得动

