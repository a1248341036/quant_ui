"""缺陷 LC 回归（docs §70.200）：「日单边换手」这一格有读侧消费者、没有写侧生产者。

链路取证（写侧 → 库 → 读侧 → 前端）：

| 面 | 修前状态 |
|---|---|
| `_flatten_backtest_metrics` 块④ | ❌ 两条路径（十分位腿 / 从被标日频的年化值复制）都**只写值不写 `_source`** |
| `_compact_metrics` | ❌ `daily_side_turnover_source` 不在字符串白名单 ⇒ 即使写了也落不了库 |
| 库（68,584 行实测） | ❌ `daily_side_turnover` 1,817 条、`daily_side_turnover_source` **0 条** |
| 后端 `_turnover_readout` | ✅ 一直在读 `daily_side_turnover_source`（L1933）⇒ 恒为 None |
| 前端 `CALIBER_SHORT` | ❌ 缺 `per_trading_day` / `per_rebalance` / `legacy_per_rebalance` ⇒ 角标原样显示英文 |
| 前端研究总结换手悬停 | ❌ 日频那半段只贴裸数字，不带口径 |

修的是「写侧缺生产者 + 前端缺映射」，**任何默认读数一字未改**（挑选顺序保持 qp 优先，
纪律 90）⇒ §70.62 四窗基线不用重跑；存量 1,817 条不可回填（写侧当时没记来源，
`annual_turnover_source` 那条可判路径见缺陷 KZ，日频这一列没有等价证据）。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from alphaagent.factor.mining.memory.constants import (
    DAILY_TURNOVER_CALIBERS,
    DAILY_TURNOVER_SOURCE_KEY,
    DIRECTION_CALIBERS,
    ENGINE_TURNOVER_CALIBERS,
    EXCESS_CALIBERS,
    LEGACY_ENGINE_TURNOVER_KEY,
    RETURN_CALIBERS,
    TURNOVER_CALIBERS,
    TURNOVER_LEGACY_DAILY_FLAG,
)
from alphaagent.factor.mining.memory.schema import SchemaMixin

_flatten = SchemaMixin._flatten_backtest_metrics
_compact = SchemaMixin._compact_metrics

ROOT = Path(__file__).resolve().parents[1]
JS_UTILS = ROOT / "static" / "src" / "utils" / "alphaagent.js"
RESEARCH_SUMMARY = ROOT / "static" / "src" / "components" / "alphaagent" / "ResearchSummary.vue"


def _per_day_label() -> str:
    return next(label for key, label, _n in ENGINE_TURNOVER_CALIBERS
                if key == "avg_daily_side_turnover")


# ── 1. 写侧：十分位腿给出日频换手时，标签必须同源落库 ────────────────────────
def test_daily_leg_writes_source_label():
    profile = {"quantile_portfolio": {"avg_daily_side_turnover": 0.19}}
    flat = _flatten({}, profile)
    assert flat["daily_side_turnover"] == pytest.approx(0.19)
    assert flat[DAILY_TURNOVER_SOURCE_KEY] == _per_day_label()


# ── 2. payload 自带的扁平键：标 `payload`，不冒充登记表里的腿 ────────────────
def test_payload_flat_key_is_labelled_payload():
    flat = _flatten({"daily_side_turnover": 0.07}, {})
    assert flat["daily_side_turnover"] == pytest.approx(0.07)
    assert flat[DAILY_TURNOVER_SOURCE_KEY] == "payload"


# ── 3. 已带来源的扁平键：不许被覆盖（setdefault 语义）─────────────────────
def test_existing_source_is_not_overwritten():
    metrics = {"daily_side_turnover": 0.07, DAILY_TURNOVER_SOURCE_KEY: "engine_gate"}
    flat = _flatten(metrics, {})
    assert flat[DAILY_TURNOVER_SOURCE_KEY] == "engine_gate"


# ── 4. 挑选顺序不变（纪律 90）：两处都有值 ⇒ 仍是十分位腿赢，只是标签跟着换 ──
def test_leg_still_wins_over_flat_and_label_follows_it():
    metrics = {"daily_side_turnover": 0.07}
    profile = {"quantile_portfolio": {"avg_daily_side_turnover": 0.19}}
    flat = _flatten(metrics, profile)
    assert flat["daily_side_turnover"] == pytest.approx(0.19), "默认读数动了（纪律 90）"
    assert flat[DAILY_TURNOVER_SOURCE_KEY] == _per_day_label()


# ── 5. 存量形状：从被标日频的年化值复制过来时，标签是 `legacy_daily` ─────────
def test_legacy_copy_is_labelled_legacy_daily():
    legacy_label = next(label for key, label, _n in DAILY_TURNOVER_CALIBERS
                        if key == "annual_turnover")
    flat = _flatten({"annual_turnover": 0.33}, {})
    assert flat["annual_turnover_flag"] == TURNOVER_LEGACY_DAILY_FLAG
    assert flat["daily_side_turnover"] == pytest.approx(0.33)
    assert flat[DAILY_TURNOVER_SOURCE_KEY] == legacy_label


# ── 6. 两道门：造了键还要过 `_compact_metrics`（纪律 195/198）────────────────
def test_compact_keeps_daily_value_and_source():
    profile = {"quantile_portfolio": {"avg_daily_side_turnover": 0.19}}
    compact = _compact(_flatten({}, profile))
    assert compact["daily_side_turnover"] == pytest.approx(0.19)
    assert compact[DAILY_TURNOVER_SOURCE_KEY] == _per_day_label()


def test_compact_drops_nothing_that_flatten_wrote():
    legacy_label = next(label for key, label, _n in DAILY_TURNOVER_CALIBERS
                        if key == "annual_turnover")
    compact = _compact(_flatten({"annual_turnover": 0.33}, {}))
    assert compact[DAILY_TURNOVER_SOURCE_KEY] == legacy_label
    assert compact["annual_turnover_flag"] == TURNOVER_LEGACY_DAILY_FLAG


# ── 7. 前端映射按**登记表**清点，不手列名字（新增一档标签就红）───────────────
def _caliber_short_block() -> str:
    src = JS_UTILS.read_text(encoding="utf-8")
    m = re.search(r"export const CALIBER_SHORT = \{(.+?)\n\}", src, re.S)
    assert m, "找不到 CALIBER_SHORT 定义"
    return m.group(1)


def _caliber_hint_block() -> str:
    src = JS_UTILS.read_text(encoding="utf-8")
    m = re.search(r"export const CALIBER_HINT = \{(.+?)\n\}", src, re.S)
    assert m, "找不到 CALIBER_HINT 定义"
    return m.group(1)


def _all_register_labels() -> set[str]:
    labels: set[str] = set()
    for table in (EXCESS_CALIBERS, RETURN_CALIBERS, TURNOVER_CALIBERS,
                  DAILY_TURNOVER_CALIBERS, ENGINE_TURNOVER_CALIBERS):
        labels.update(label for _key, label, _note in table)
    # 引擎存量键的标记值（`avg_daily_turnover_flag = per_rebalance`）
    labels.add("per_rebalance")
    labels.add("legacy_per_rebalance")
    return labels


def test_every_register_label_has_a_short_name():
    block = _caliber_short_block()
    missing = sorted(l for l in _all_register_labels() if not re.search(rf"\b{l}:", block))
    assert not missing, f"CALIBER_SHORT 缺这些口径标签（角标会显示英文）：{missing}"


def test_every_register_label_has_a_hint():
    block = _caliber_hint_block()
    missing = sorted(l for l in _all_register_labels() if not re.search(rf"\b{l}:", block))
    assert not missing, f"CALIBER_HINT 缺这些口径标签的说明：{missing}"


def test_direction_labels_are_registered_too():
    """方向来源标签与超额来源标签是同一批名字（KU 的一张表）。"""
    block = _caliber_short_block()
    missing = sorted(l for l, _s, _i, _n in DIRECTION_CALIBERS if not re.search(rf"\b{l}:", block))
    assert not missing


def test_legacy_engine_turnover_flag_label_is_mapped():
    """`engine_gate.turnover_caliber_diag` 给存量键打的标记值也要能显示。"""
    block = _caliber_short_block()
    assert re.search(r"\blegacy_per_rebalance:", block)


# ── 8. 前端悬停：日频那半段必须带口径，不能只贴裸数字 ────────────────────────
def test_research_summary_daily_hint_carries_caliber():
    src = RESEARCH_SUMMARY.read_text(encoding="utf-8")
    assert "daily_side_turnover_source" in src, "研究总结的日频换手悬停没读口径标签"
    assert "LEGACY_ENGINE_TURNOVER_KEY" not in src  # 只是标记前端不该自己拼后端常量


# ── 9. 键名字面量唯一（LB 的同一条纪律：三处必须同一个串）──────────────────
def test_source_key_constant_matches_backend_and_frontend_literals():
    key = DAILY_TURNOVER_SOURCE_KEY
    backend = (ROOT / "backend" / "alphaagent_service.py").read_text(encoding="utf-8")
    assert f'"{key}"' in backend, "后端读侧用的字面量与常量不一致"
    assert LEGACY_ENGINE_TURNOVER_KEY == "avg_daily_turnover"
