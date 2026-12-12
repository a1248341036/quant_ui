# -*- coding: utf-8 -*-
"""漏斗最后一级的三处口径修复（缺陷 PF / §70.296）。

三处病在同一个字段上叠加：

1. **幽灵键**：``rescue_unsubmitted_promising`` 读 ``out["candidate"]``，而
   ``delivery/submit.py`` 只写 ``candidate_stored`` ⇒ 漏斗 ``candidate_stored``
   结构性恒 0（真语料 246 份 steps.log 的 69 条 ``auto_submit_rescue`` 全 False）。
2. **计数被写成 bool**：调用处 ``if _rescue_stat.get("stored"): production_stored = True``
   把 ``sum(...)`` 的 int 覆盖成 ``True`` ⇒ 字段类型在 int/bool 之间翻转、多次入库压成 1，
   且下游 ``val_to_production_rate`` 的分子变成 bool。
3. **母体不同的比值**：``production_stored`` 数**提交记录条数**、``len(val_attempts)``
   数**去重表达式数** ⇒ 比值可 >1；而真正同母体的一级（记录/记录）根本没有。

本文件既锁 ``funnel_rate()`` 的三态语义，也锁调用处与漏斗键的结构形态。
"""
from __future__ import annotations

import pathlib

import pytest

from alphaagent.factor.mining.agent.agentscope_run import (
    RATE_BASIS_RECORD_TO_RECORD,
    RATE_BASIS_RECORDS_PER_EXPR,
    funnel_rate,
)

_SRC = pathlib.Path(__file__).resolve().parents[1] / "alphaagent/factor/mining/agent/agentscope_run.py"


# ── funnel_rate 三态真值表 ────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("num", "den", "expected"),
    [
        (2, 90, 0.0222),           # 真语料 cd579834a596 的 val→候选段
        (0, 90, 0.0),              # 测到且为零：如实返回 0.0，不是 None
        (3, 3, 1.0),
        (4, 2, 2.0),               # 跨母体可以 >1 —— 由 *_basis 负责说清，不由函数藏起来
        (1, 0, None),              # 分母为 0：不许产出 inf
        (None, 10, None),
        (1, None, None),           # 分母缺测 ⇒ None（纪律 379 的分母版）
        (True, 10, None),          # bool 不是读数
        (1, False, None),
        (float("nan"), 10, None),
        (1, float("nan"), None),
        (1, float("inf"), None),
        ("x", 10, None),
        (1, "x", None),
        (0.123456, 1, 0.1235),     # 默认 4 位
    ],
)
def test_funnel_rate_three_state(num, den, expected):
    assert funnel_rate(num, den) == expected


def test_funnel_rate_zero_numerator_keeps_zero():
    """0 与 None 必须分得开：0 是「测到、没有转化」，None 是「没测到」。"""
    assert funnel_rate(0, 90) == 0.0
    assert funnel_rate(0, 90) is not None


# ── 结构锁：产出键名 / 累加 / 漏斗三率各带 basis ─────────────────────────
def test_rescue_reads_the_real_payload_key():
    src = _SRC.read_text(encoding="utf-8")
    assert 'out.get("candidate_stored")' in src
    # 幽灵键不许回来（submit.py 两条出口都写 candidate_stored）
    assert 'out.get("candidate")' not in src
    assert '"candidate": out.get' not in src


def test_rescue_counts_are_accumulated_not_overwritten():
    src = _SRC.read_text(encoding="utf-8")
    assert "production_stored += _rescue_counts[\"production\"]" in src
    assert "candidate_stored += _rescue_counts[\"candidate\"]" in src
    # 修前的写法：把计数变量直接赋成 True
    assert "production_stored = True" not in src
    assert "candidate_stored = True" not in src


def test_funnel_exposes_three_rates_with_basis():
    src = _SRC.read_text(encoding="utf-8")
    for key in (
        "val_to_production_rate",
        "val_to_candidate_rate",
        "candidate_to_production_rate",
    ):
        assert f'"{key}": funnel_rate(' in src, key
        assert f'"{key}_basis"' in src, key
    assert f'"{RATE_BASIS_RECORDS_PER_EXPR}"' in src.replace("'", '"')
    assert f'"{RATE_BASIS_RECORD_TO_RECORD}"' in src.replace("'", '"')
    assert 'auto_rescue' in src


def test_no_inline_division_left_for_funnel_rates():
    """唯一实现：三个率都不许再出现 ``round(... / len(val_attempts))`` 这类手搓除法。"""
    src = _SRC.read_text(encoding="utf-8")
    assert "production_stored / len(val_attempts)" not in src
    assert "candidate_stored / len(val_attempts)" not in src
    assert "production_stored / candidate_stored" not in src
