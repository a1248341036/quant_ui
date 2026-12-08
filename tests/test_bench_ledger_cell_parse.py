"""缺陷 MQ / §70.227：台账是 CSV，`bench ls` 的缺值守卫把**每一行**都判成缺值。

`load_ledger()` 走 `csv.DictReader`，交回来的每个值都是 `str`（`"0.0"`、`"0.9577"`、
空串＝缺值）。`cmd_ls` 的两列守卫只认 `(int, float)` ⇒ 真实台账 **8/8 行两列全印 `—`**
（实测），读起来像「一次都没测过」/「一次评估都没发生」，而 CSV 里明明写着 `0.95`。

这条与 MP（§70.226）是同一个病根的第二个现场：MP 修的是写侧造分母，这里修的是
读侧把字符串当非数值（纪律 248：缺值口径有 N 个出口）。本文件锁：
1. `_cell_num` 的六种输入（数值 / 数字串 / 空串 / None / 非数值串 / bool）；
2. `cmd_ls` 对真实形状的行必须印出数字（`0.96` / `0.0%`），不是 `—`；
3. 真缺值仍然印 `—`（别把「没测过」顺手印成 0）。
"""
from __future__ import annotations

import argparse

import pytest

import alphaagent.factor.mining.bench.ledger as ledger_mod
import scripts.bench as bench_cli

# ── 1. 单元格解析 ──────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    (0.9577, 0.9577),          # 内存里已经是数值（scorecard 直读路径）
    ("0.9577", 0.9577),        # CSV 真实形状
    ("0.0", 0.0),              # 真 0 必须是 0，不是「缺值」
    (" 0.5 ", 0.5),            # 带空白的数字串
    ("", None),                # CSV 缺值
    (None, None),              # 键不存在
    ("abc", None),             # 非数值（历史脏值）
    (True, None),              # bool 不是数（`float(True)` 会印成 1）
])
def test_cell_num(raw, expected):
    assert bench_cli._cell_num(raw) == expected


# ── 2. `bench ls` 渲染：真实 CSV 形状 ──────────────────────────────

def _row(**kw) -> dict:
    base = {
        "created_at": "2026-12-11T03:00:00.123456+00:00",
        "run_id": "20261211_110000_bench_abcdef",
        "commit": "abcdef12",
        "stage_one_yield_pct": "0.0",
        "effective_novelty_rate": "0.9577",
        "verdict": "INVALID_CONFIG_MISMATCH",
    }
    base.update(kw)
    return base


@pytest.fixture
def ledger_rows(monkeypatch):
    """把 `load_ledger` 换成可控行（`cmd_ls` 在函数内 import，patch 模块属性即可）。"""
    def _install(rows):
        monkeypatch.setattr(ledger_mod, "load_ledger", lambda: rows)
        return rows
    return _install


def _ls(capsys, limit: int = 0) -> str:
    rc = bench_cli.cmd_ls(argparse.Namespace(csv=False, limit=limit))
    assert rc == 0
    return capsys.readouterr().out


def test_ls_renders_numeric_strings(ledger_rows, capsys):
    ledger_rows([_row()])
    out = _ls(capsys)
    assert "0.96" in out            # 有效新颖率 0.9577 → 0.96
    assert "0.0%" in out            # 海选过线率 0.0 → 0.0%
    assert out.count("—") <= 1      # 只剩「总评不可读」这类真缺值，不是整列


def test_ls_renders_missing_cells_as_dash(ledger_rows, capsys):
    ledger_rows([_row(stage_one_yield_pct="", effective_novelty_rate="")])
    out = _ls(capsys)
    assert "—" in out
    assert "0.00" not in out        # 缺值不许印成 0.00


def test_ls_handles_absent_keys(ledger_rows, capsys):
    """老台账没有这两列（列名随 schema 变过）⇒ 不抛、印 `—`。"""
    row = _row()
    row.pop("stage_one_yield_pct")
    row.pop("effective_novelty_rate")
    ledger_rows([row])
    out = _ls(capsys)
    assert "—" in out


def test_ls_keeps_zero_distinct_from_missing(ledger_rows, capsys):
    ledger_rows([
        _row(effective_novelty_rate="0.0"),
        _row(effective_novelty_rate=""),
    ])
    out = _ls(capsys)
    assert "0.00" in out            # 真 0
    assert "—" in out               # 真缺值
