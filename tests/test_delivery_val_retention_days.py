"""交付门「val 保留比」格的量纲与三态（缺陷 OP，docs §70.280，2026-12-12 已修）。

修前三病，全部落在 ``StageOneValRetention``：

1. **量纲错配 + 空窗分支不可达**：``val_metrics.get("n_days") or
   val_metrics.get("n_instruments")`` 用 ``or`` 串了两个不同量纲的键。
   ``n_days`` 是 ``cs_ic_summary`` 按持有期**去重叠后**的有效样本数
   （真实候选库 p50 = 60 天），``n_instruments`` 是截面标的数（p50 = 5388
   只）⇒ 窗口空掉时读到的是 5000 级标的数，``int(...) == 0`` 永不成立
   ⇒ docstring 写的「val 窗口无数据时跳过」在真实语料里**走不到**，
   空窗因子被当成 ``val_ic_missing`` 拒掉（理由还指错了地方）。
2. **``n_days = NaN`` 直接崩**：修前那行 ``int(n_days_val)`` 无保护，
   ``NaN`` 抛 ``ValueError: cannot convert float NaN to integer``，
   把整条判定链打断而不是给出一个 ``StageResult``。
3. **日志里第二把尺子**：``submit.py`` 的 step 日志写
   ``abs(val_ic or 0) / (train_ic or 1e-12)`` ⇒ train IC 恰为 0 时印出
   1e10 量级的「保留比」、val IC 缺失时印 ``0.0``（把「没测到」写成
   「保留比为 0」）。判定与日志从此共用 ``val_retention_ratio``。
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import pytest

from alphaagent.factor.mining.delivery_checker import (
    VAL_DAY_KEYS,
    DeliveryChecker,
    StageOneValRetention,
    day_count_of,
    val_retention_ratio,
)
from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

NAN = float("nan")
INF = float("inf")

_REPO_ROOT = Path(__file__).resolve().parents[1]
# 共享工作区的数据产物（worktree 里没有 artifacts/）；找不到就跳过真语料不变式。
_REGISTRY = Path(
    "D:/Quant/quant_ui/artifacts/alphaagent/factorzoo/candidate_main/"
    "mining_candidate_registry.json"
)


def _stage(min_ratio: float = 0.5, min_abs: float = 0.0) -> StageOneValRetention:
    return StageOneValRetention(min_ratio, min_abs)


# ── 1. day_count_of 的真值表 ─────────────────────────────────────


@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({"n_days": 60}, 60),
        ({"n_days": 0}, 0),           # 明确空窗，不是「读不出」
        ({"n_days": 60.0}, 60),
        ({"n_days": "60"}, 60),       # 落盘成字符串
        ({"n_days": " 60.7 "}, 60),
        ({"n_days": None}, None),
        ({"n_days": "abc"}, None),
        ({"n_days": ""}, None),
        ({"n_days": True}, None),     # bool 是 int 的实例（纪律 345）
        ({"n_days": False}, None),
        ({"n_days": NAN}, None),
        ({"n_days": INF}, None),
        ({"n_days": -3}, None),       # 负数不是天数
        ({"n_days": [60]}, None),
        ({}, None),
        ({"n_instruments": 5388}, None),   # 量纲不同：绝不当天数用
        (None, None),
        ("n_days", None),
    ],
)
def test_day_count_of_truth_table(metrics, expected):
    assert day_count_of(metrics) == expected


def test_day_count_keys_are_the_unit_of_record():
    """只认去重叠天数这一个键（不许再出现量纲不同的兄弟键）。"""
    assert VAL_DAY_KEYS == ("n_days",)


# ── 2. 保留比三态 ────────────────────────────────────────────────


def test_retention_ratio_three_states():
    assert val_retention_ratio(0.04, 0.02) == pytest.approx(0.5)
    assert val_retention_ratio(0.04, -0.02) == pytest.approx(0.5)   # abs 语义
    assert val_retention_ratio(-0.04, 0.02) == pytest.approx(0.5)
    assert val_retention_ratio(0.04, 0.0) == 0.0                    # 测过且为零
    assert val_retention_ratio("0.04", "0.02") == pytest.approx(0.5)
    # 读不出 / 近零分母 ⇒ 不可算：既不返回 0 也不返回天文数字
    assert val_retention_ratio(0.0, 0.02) is None
    assert val_retention_ratio(1e-13, 0.02) is None
    assert val_retention_ratio(None, 0.02) is None
    assert val_retention_ratio(0.04, None) is None
    assert val_retention_ratio(NAN, 0.02) is None
    assert val_retention_ratio(0.04, INF) is None
    assert val_retention_ratio(True, 0.02) is None
    assert val_retention_ratio("x", 0.02) is None


# ── 3. 空窗是「跳过」而不是「缺 IC」────────────────────────────


def test_empty_val_window_skips_not_fails():
    """``n_days == 0`` ⇒ 跳过 + 说出理由（修前被 ``n_instruments`` 顶掉）。"""
    result = _stage().run({
        "train_metrics": {"ic": 0.04},
        "val_metrics": {"n_days": 0, "n_instruments": 5388, "ic": NAN},
    })
    assert result.passed is True
    assert result.fail_reasons == []
    assert result.extra["skipped"] == "val_window_empty"
    assert result.extra["val_n_days"] == 0


def test_instruments_alone_never_means_empty_window():
    """只有 ``n_instruments`` 的 dict 不构成天数读数：按 IC 正常判。"""
    result = _stage().run({
        "train_metrics": {"ic": 0.04},
        "val_metrics": {"n_instruments": 5388, "ic": 0.03},
    })
    assert result.passed is True
    assert result.extra["val_n_days"] is None
    assert "skipped" not in result.extra


def test_nan_day_count_does_not_crash():
    """``n_days = NaN`` 修前抛 ``ValueError``（不是 StageResult）。"""
    result = _stage().run({
        "train_metrics": {"ic": 0.04},
        "val_metrics": {"n_days": NAN, "ic": 0.02},
    })
    assert isinstance(result.fail_reasons, list)
    assert result.passed is True
    assert result.extra["val_n_days"] is None
    # 同一个 NaN 在 IC 上仍然按「缺读数」拒（两处不冲突）
    miss = _stage().run({
        "train_metrics": {"ic": 0.04},
        "val_metrics": {"n_days": NAN, "ic": NAN},
    })
    assert miss.fail_reasons == ["val_ic_missing"]


# ── 4. 判定语义逐条不变 ─────────────────────────────────────────


@pytest.mark.parametrize(
    "train_ic,val_ic,reasons",
    [
        (0.04, 0.03, []),
        (0.04, 0.02, []),                       # 保留比正好 0.5（< 判定，放行）
        (0.04, 0.015, ["val_retention"]),       # 0.375 < 0.5
        (0.04, -0.03, ["val_sign_flip"]),
        (0.04, None, ["val_ic_missing"]),
        (None, 0.03, ["val_ic_missing"]),
        (0.04, NAN, ["val_ic_missing"]),
        (0.04, 0.0, ["val_abs_ic"]),            # min_abs_ic=0.015 时见下一条
    ],
)
def test_reason_semantics_unchanged(train_ic, val_ic, reasons):
    stage = _stage(0.5, 0.015 if val_ic is not None else 0.0)
    result = stage.run({
        "train_metrics": {"ic": train_ic},
        "val_metrics": {"n_days": 60, "ic": val_ic},
    })
    assert result.fail_reasons == reasons


def test_ratio_and_threshold_travel_with_the_verdict():
    """纪律 347：比值必须与它自己的分母/阈值一起落盘，读侧不用反推。"""
    result = _stage(0.5, 0.0).run({
        "train_metrics": {"ic": 0.04},
        "val_metrics": {"n_days": 60, "ic": 0.015},
    })
    assert result.extra["val_retention"] == pytest.approx(0.375)
    assert result.extra["min_val_ic_retention"] == pytest.approx(0.5)
    assert result.extra["val_n_days"] == 60


def test_near_zero_train_ic_records_why_ratio_is_absent():
    """近零分母：本层不裁决，但必须说明「为什么没有保留比」。"""
    result = _stage(0.5, 0.0).run({
        "train_metrics": {"ic": 0.0},
        "val_metrics": {"n_days": 60, "ic": 0.02},
    })
    assert result.passed is True
    assert result.extra["val_retention"] is None
    assert result.extra["val_retention_unusable"] == "train_ic_near_zero"


# ── 5. 跳过不会放松正式库门（stage_two 另有 val 绝对下限）──────


def test_stage_two_still_rejects_empty_val_window():
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    result = checker.stage_two(
        {"ic": 0.04, "icir": 0.4, "winsorized_abs_ic_decay": 0.02},
        {"n_days": 0, "n_instruments": 5388, "ic": NAN, "val_long_excess": 0.02},
        {"max_abs_corr": 0.1},
    )
    assert result.passed is False
    assert "val_ic" in result.fail_reasons      # 空窗在 stage_two 仍然拦下


# ── 6. 结构锁：源码里不许再出现旧写法 ──────────────────────────


def _read(rel: str) -> str:
    return (_REPO_ROOT / rel).read_text(encoding="utf-8")


def test_no_instruments_fallback_in_source():
    """判定体里不许再出现量纲不同的兄弟键，也不许裸 `int()` 解析天数。"""
    run_src = inspect.getsource(StageOneValRetention.run)
    assert "n_instruments" not in run_src
    assert "int(" not in run_src              # 修前的 NaN 崩溃点
    assert "day_count_of(val_metrics)" in run_src
    # 助手本身不许碰截面量纲（真值表已覆盖，这里再钉一行源码级约束）
    days_src = inspect.getsource(day_count_of)
    assert "VAL_DAY_KEYS" in days_src


def test_submit_log_line_uses_the_same_ruler():
    src = _read("alphaagent/factor/mining/delivery/submit.py")
    assert "val_retention_ratio(" in src
    # 旧日志那把尺子（`or 1e-12` 分母 / `or 0` 分子）不许回来
    assert 'round(abs(float(val_metrics.get("ic")' not in src
    assert 'float(metrics_train.get("ic") or 1e-12)' not in src


# ── 7. 真语料不变式 ────────────────────────────────────────────


@pytest.mark.skipif(not _REGISTRY.exists(), reason="需要共享工作区的候选库产物")
def test_real_corpus_day_counts_are_days_not_instruments():
    """真实候选库：``n_days`` 是一个两个数量级小于标的数的天数读数。"""
    data = json.loads(_REGISTRY.read_text(encoding="utf-8"))
    records = list(data.values()) if isinstance(data, dict) else list(data)
    days, bad = [], []
    for rec in records:
        if not isinstance(rec, dict):
            bad.append(None)
            continue
        metrics = rec.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        n = day_count_of(metrics)
        if n is None:
            bad.append(rec.get("name"))
        else:
            days.append(n)
    assert len(days) >= 100, f"语料太小，不变式没有意义：{len(days)}"
    # 修前若真的回落到 n_instruments，读到的会是 5000 级数字
    assert max(days) < 2000, f"疑似读成标的数：max={max(days)}"
    assert all(d >= 0 for d in days)
    # 记录（不断言）：本语料目前没有 0 天空窗，空窗是潜伏但可达
    assert bad == [] or len(days) + len(bad) == len(records)
    assert math.isfinite(float(sum(days)))
