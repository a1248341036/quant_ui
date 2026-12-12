# -*- coding: utf-8 -*-
"""失败原因必须可枚举（缺陷 OZ，docs §70.290）。

修前同一个量有两个病，一个根：**写侧把判据名、读数、门槛、说明拼成一句话，
读侧只能靠子串猜**。

- 写侧：`delivery_checker.stage_one_stats` 有 4 条 reason 长这样
  `avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly；…组合换手过高，实盘不可交付)`。
- 读侧：`run_metrics._parse_steps` 用 `raw.split(",")` 切，句子里的逗号把一句话切成两半
  （`组合日单边换手过高，实盘不可交付)` 38 次、`avg_daily_side_turnover=0.81 > 0.65
  (rebalance_freq=weekly` 5 次），同一个判据被按读数拆成 N 格。
- 真语料（245 个 run / 246 份 `steps.log`）：`fail=[...]` 原文 stage_one **191 个不同值**、
  `stage_one_fail_reasons` 直方图 **171 个桶**，而判据只有 **8 个**。
- `blind_fail` 的判据是子串 `blind_test_failed`，命中的是 `submit_result` 行里的
  `skipped=blind_test_failed:<理由>`（摘要），不是裁决行 ⇒ 真值 285 只数到 80（漏 71.9%），
  而通过态完全没有读数（没有分母）。

本文件钉住修后的两件事：①判据名可枚举、证据不丢；②盲测成败只看裁决行。
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from alphaagent.factor.mining import run_metrics
from alphaagent.factor.mining.delivery import delivery_checker
from alphaagent.factor.mining.delivery.delivery_checker import (
    REASON_DECILE_BINS,
    REASON_DECILE_COLLAPSE,
    REASON_TURNOVER_UNMEASURED,
    STAGE_ONE_STATS_REASONS,
    DeliveryChecker,
)
from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
from alphaagent.factor.mining.run_metrics import (
    REASON_UNPARSED_KEY,
    _parse_steps,
    _split_fail_list,
    normalize_fail_reason,
)


# ── 一、归一化真值表 ────────────────────────────────────────────────────
@pytest.mark.parametrize("raw,expected", [
    # 裸判据名原样返回（这是修后的主形状）
    ("ic", "ic"),
    ("icir", "icir"),
    ("coverage", "coverage"),
    ("cs_autocorr", "cs_autocorr"),
    ("max_cs_corr", "max_cs_corr"),
    ("max_drawdown", "max_drawdown"),
    ("hold_overlap", "hold_overlap"),
    ("high_turnover", "high_turnover"),
    # 「判据名<读数」⇒ 取键名（mcp_server / harness_mine 同族写法）
    ("cs_autocorr<0.18", "cs_autocorr"),
    ("engine_gate.excess_sharpe<0.5", "engine_gate.excess_sharpe"),
    ("train_ic=-0.0012", "train_ic"),
    # 「判据名=读数 > 门槛 (说明)」⇒ 取键名
    ("avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly)", "avg_daily_side_turnover"),
    ("decile_bins=5 < 8 (等频十分位严重塌缩，极端组失真不可信)", "decile_bins"),
    ("decile_collapse_ratio=1.00 > 0.30 (截面常数簇扎堆导致分箱频繁塌缩)",
     "decile_collapse_ratio"),
    # 存量人读句子（前缀已丢）⇒ 按关键字归位，不许留成独立桶
    ("组合日单边换手过高，实盘不可交付)", "avg_daily_side_turnover"),
    ("组合换手过高，实盘不可交付", "avg_daily_side_turnover"),
    ("截面常数簇扎堆导致分箱频繁塌缩", "decile_collapse_ratio"),
    # 带引号/空白的写法（`fail=['ic', 'icir']` 逐片传入时）
    (" 'ic' ", "ic"),
    ('"icir"', "icir"),
    # 认不出来 ⇒ 具名兜底桶（计数可见，不许静默丢弃）
    ("完全看不懂的一句话", REASON_UNPARSED_KEY),
    ("", ""),
    (None, ""),
])
def test_normalize_fail_reason(raw, expected):
    assert normalize_fail_reason(raw) == expected


def test_normalize_covers_every_stage_one_stats_judge():
    """写侧枚举的每个判据名，经读侧归一化后必须原样返回（两个清单不许漂移）。"""
    for judge in STAGE_ONE_STATS_REASONS:
        assert normalize_fail_reason(judge) == judge
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", judge), judge


# ── 二、切分必须尊重括号 ────────────────────────────────────────────────
def test_split_fail_list_respects_parentheses():
    raw = ("ic,avg_rebalance_side_turnover=0.81 > 0.50 (rebalance_freq=daily, "
           "换手过高，不可交付),icir")
    assert _split_fail_list(raw) == [
        "ic",
        "avg_rebalance_side_turnover=0.81 > 0.50 (rebalance_freq=daily, 换手过高，不可交付)",
        "icir",
    ]


def test_split_fail_list_handles_fullwidth_and_nesting():
    raw = "ic,a=1 (b=2（c=3, d=4）, e=5),icir"
    parts = _split_fail_list(raw)
    assert len(parts) == 3
    assert parts[0] == "ic" and parts[2] == "icir"
    assert parts[1].startswith("a=1 (")


def test_split_fail_list_single_and_empty():
    assert _split_fail_list("ic") == ["ic"]
    assert _split_fail_list("") == [""]
    assert _split_fail_list(None) == [""]


# ── 三、写侧：判据名进 fail_reasons，证据进 extra ──────────────────────
def _metrics(**qp_over) -> dict:
    qp = {"avg_daily_side_turnover": 0.25, "collapse_ratio": 0.0}
    qp.update(qp_over)
    return {
        "ic": 0.030,
        "icir": 0.40,
        "coverage": 0.95,
        "cs_pearson_autocorr": 0.50,
        "decile_mean_label": [{"decile": i + 1, "mean_label": 0.001 * (i + 1)} for i in range(10)],
        "quantile_portfolio": qp,
    }


def _checker_gate_on() -> DeliveryChecker:
    """换手门 2026-10-26 起默认关闭（`enforce_turnover_gate=False`）⇒ 必须显式开。"""
    return DeliveryChecker(
        DeliveryCriteria.from_spec({"candidate": {"enforce_turnover_gate": True}})
    )


def test_stage_one_stats_reasons_are_all_enumerable():
    """任何一条拒绝都必须落在 `STAGE_ONE_STATS_REASONS` 里（可枚举 = 可聚合）。"""
    checker = _checker_gate_on()
    cases = [
        _metrics(avg_daily_side_turnover=0.99, collapse_ratio=0.90),
        _metrics(avg_daily_side_turnover=None),
        _metrics(avg_daily_side_turnover=0.25, collapse_ratio=0.0),
    ]
    seen: set[str] = set()
    for m in cases:
        res = checker.stage_one_stats(m)
        for r in res.fail_reasons:
            assert r in STAGE_ONE_STATS_REASONS, r
            seen.add(r)
    assert {"avg_daily_side_turnover", REASON_DECILE_COLLAPSE} <= seen


def test_stage_one_stats_turnover_reason_keeps_reading_and_threshold():
    """`fail_reasons` 只出判据名，但读数/门槛/人读句子一个都不许丢。"""
    checker = _checker_gate_on()
    res = checker.stage_one_stats(_metrics(avg_daily_side_turnover=0.99))
    assert res.fail_reasons == ["avg_daily_side_turnover"]
    nums = res.extra["gate_numbers"]
    assert nums["turnover"] == 0.99
    assert isinstance(nums["turnover_threshold"], float)
    assert nums["turnover_caliber"]  # 口径标签必须在
    notes = res.extra["gate_notes"]
    assert any("avg_daily_side_turnover=0.99" in n for n in notes)
    assert any("实盘不可交付" in n for n in notes)


def test_stage_one_stats_unmeasured_turnover_is_named():
    """「缺日频读数」是一条自己的判据名（修前它与人读句子共用同一个 token 空间）。"""
    checker = _checker_gate_on()
    res = checker.stage_one_stats(_metrics(avg_daily_side_turnover=None))
    assert res.fail_reasons == [REASON_TURNOVER_UNMEASURED]
    assert res.extra["gate_numbers"]["turnover"] is None
    assert any("缺日频读数" in n for n in res.extra["gate_notes"])


def test_stage_one_stats_turnover_gate_off_writes_no_evidence():
    """门关着时换手既不判也不出证据（`gate_numbers` 里不许留一个「像判过」的数）。"""
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    res = checker.stage_one_stats(_metrics(avg_daily_side_turnover=0.99))
    assert res.passed and res.fail_reasons == []
    assert "turnover" not in (res.extra.get("gate_numbers") or {})


def test_stage_one_stats_pass_path_has_no_reason_noise():
    """通过态：`fail_reasons` 空，`gate_notes` 不许有噪音（否则「通过」也带着拒绝文案）。"""
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    res = checker.stage_one_stats(_metrics())
    assert res.passed and res.fail_reasons == []
    assert "gate_notes" not in res.extra
    # 通过态的尺子仍然要在（`gate_numbers` 无条件记录）
    assert res.extra["gate_numbers"]["decile_bins"] == 10


def test_stage_one_stats_degenerate_bins_reason():
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    m = _metrics()
    m["decile_mean_label"] = m["decile_mean_label"][:5]
    res = checker.stage_one_stats(m)
    assert res.fail_reasons == [REASON_DECILE_BINS]
    assert res.extra["gate_numbers"]["decile_bins"] == 5


# ── 四、读侧：同一判据聚到同一格 ────────────────────────────────────────
def _write_steps(tmp_path: Path, lines: list[str]) -> Path:
    d = tmp_path / "run_x"
    d.mkdir()
    (d / "steps.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_reason_histogram_merges_different_readings(tmp_path):
    """同一个判据、不同读数 ⇒ **一格**（修前是 3 格，还各带半句话）。"""
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.stage_one | f1 | passed=False "
        "| fail=[avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly, 组合换手过高，实盘不可交付)] | ms=1",
        "2026-09-06 00:02:00 |INFO| turn=0 | submit.stage_one | f2 | passed=False "
        "| fail=[avg_daily_side_turnover=0.66 > 0.65 (rebalance_freq=weekly, 组合换手过高，实盘不可交付)] | ms=1",
        "2026-09-06 00:03:00 |INFO| turn=0 | submit.stage_one | f3 | passed=False "
        "| fail=[组合日单边换手过高，实盘不可交付)] | ms=1",
    ])
    _stage, _gate, s1 = _parse_steps(d)
    assert s1 == {"avg_daily_side_turnover": 3}


def test_reason_histogram_keeps_distinct_judges_apart(tmp_path):
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.stage_one | f1 | passed=False "
        "| fail=[ic,icir] | ms=1",
        "2026-09-06 00:02:00 |INFO| turn=0 | submit.stage_one | f2 | passed=False "
        "| fail=[cs_autocorr<0.18] | ms=1",
    ])
    _stage, _gate, s1 = _parse_steps(d)
    assert s1 == {"ic": 1, "icir": 1, "cs_autocorr": 1}


def test_unparsed_reason_is_visible_not_dropped(tmp_path):
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.stage_one | f1 | passed=False "
        "| fail=[某个没人认识的判据] | ms=1",
    ])
    _stage, _gate, s1 = _parse_steps(d)
    assert s1 == {REASON_UNPARSED_KEY: 1}


def test_gate_histogram_also_normalized(tmp_path):
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.engine_gate | f1 | passed=False "
        "| fail=[excess_sharpe<0.5,max_drawdown] | ms=1",
    ])
    _stage, gate, _s1 = _parse_steps(d)
    assert set(gate) == {"excess_sharpe", "max_drawdown"}


# ── 五、读侧：盲测成败只看裁决行 ────────────────────────────────────────
def test_blind_test_counts_verdict_lines_only(tmp_path):
    """`submit_result` 的 `skipped=blind_test_failed` 是摘要，不是裁决。

    修前它被数成一次盲测失败：既漏掉所有没打 `skipped=` 的失败（真语料 205/285），
    又凭空造出一个「失败」而没有任何通过读数。现在裁决行两态各数一次。
    """
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.blind_test | f1 | passed=False "
        "| fail=[blind_test_abs_ic] | ms=1",
        "2026-09-06 00:02:00 |INFO| turn=0 | submit.blind_test | f2 | passed=True | ms=1",
        "2026-09-06 00:03:00 |INFO| turn=0 | submit_result | f1 "
        "| skipped=blind_test_failed:blind_ic | error=BlindTestError",
    ])
    stage, _g, _s = _parse_steps(d)
    assert (stage["blind_fail"], stage["blind_pass"]) == (1, 1)


def test_blind_test_failure_without_passed_flag_still_counts(tmp_path):
    """存量裁决行不打 `passed=`（修前就是这样）⇒ 带 `fail=[...]` 就得算失败。"""
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.blind_test | f1 "
        "| test_ic=-0.0101 | retention=4.408 | sign=False | fail=[blind_test_abs_ic] | ms=1",
    ])
    stage, _g, _s = _parse_steps(d)
    assert (stage["blind_fail"], stage["blind_pass"]) == (1, 0)


def test_blind_test_legacy_pass_line_counts_as_pass(tmp_path):
    """存量通过态裁决行既无 `passed=` 也无 `fail=` ⇒ 必须算通过（不能算缺失）。"""
    d = _write_steps(tmp_path, [
        "2026-09-06 00:01:00 |INFO| turn=0 | submit.blind_test | f1 "
        "| test_ic=0.0212 | retention=0.812 | sign=True | ms=1",
    ])
    stage, _g, _s = _parse_steps(d)
    assert (stage["blind_fail"], stage["blind_pass"]) == (0, 1)


# ── 六、结构锁：旧判据不许复活 ──────────────────────────────────────────
def _code_only(obj) -> str:
    """源码去掉注释行（文档里必须能写出那个旧字符串，代码里不许再有它）。"""
    lines = inspect.getsource(obj).splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def test_parse_steps_no_longer_matches_summary_substring():
    """`_parse_steps` 的**代码**里不许再出现 `blind_test_failed`（那是摘要行的字符串）。"""
    src = _code_only(run_metrics._parse_steps)
    assert "blind_test_failed" not in src
    assert 'submit.blind_test |' in src


def test_parse_steps_uses_shared_normalizer():
    """两处直方图都必须走 `_count_reasons`，不许再手搓 `split(",")`。"""
    src = _code_only(run_metrics._parse_steps)
    assert src.count("_count_reasons(") == 2
    assert '.split(",")' not in src


def test_writer_does_not_embed_readings_in_reason_tokens():
    """写侧：`stage_one_stats` 的 `reasons.append(...)` 只许放**判据名**。

    读数与门槛可以继续以 f-string 出现，但只能进 `gate_notes` / `gate_numbers`——
    判据名与证据分两个通道（纪律 388）。
    """
    src = inspect.getsource(delivery_checker.DeliveryChecker.stage_one_stats)
    appends = re.findall(r"reasons\.append\((.+?)\)\s*$", src, flags=re.MULTILINE)
    assert appends, "没找到 reasons.append，结构锁失效"
    for arg in appends:
        arg = arg.strip()
        assert not arg.startswith("f\""), f"判据名里塞了 f-string：{arg}"
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", arg), arg
    # 证据侧：至少三条人读句子（换手过高 / 缺读数 / 分箱 / 塌缩）
    assert src.count("gate_notes.append(") >= 4
    assert "gate_numbers" in src


# ── 七、真语料不变式（目录不在就跳过）──────────────────────────────────
_REAL_ROOTS = (
    Path(r"D:\Quant\quant_ui\logs\factor_mining\ui"),
    Path(r"C:\Users\zhoubw\Desktop\quant\logs"),
)


@pytest.mark.parametrize("root", _REAL_ROOTS)
def test_real_corpus_has_no_unparsed_reason(root: Path):
    """真实语料上 `unparsed_reason` 必须为 0：归一化要能覆盖**现实**的写法。"""
    if not root.exists():
        pytest.skip(f"语料目录不存在：{root}")
    dirs = [d for d in root.iterdir() if d.is_dir() and (d / "steps.log").exists()]
    if not dirs:
        pytest.skip("语料目录里没有 run")
    total: dict[str, int] = {}
    for d in dirs:
        _stage, _gate, s1 = _parse_steps(d)
        for k, v in s1.items():
            total[k] = total.get(k, 0) + v
    assert total.get(REASON_UNPARSED_KEY, 0) == 0, total


@pytest.mark.parametrize("root", _REAL_ROOTS)
def test_real_corpus_blind_counts_have_denominator(root: Path):
    """盲测必须有分母：失败数与通过数同时 > 0，且失败数就是裁决行里的失败数。"""
    if not root.exists():
        pytest.skip(f"语料目录不存在：{root}")
    dirs = [d for d in root.iterdir() if d.is_dir() and (d / "steps.log").exists()]
    if not dirs:
        pytest.skip("语料目录里没有 run")
    fail = passed = truth_fail = 0
    for d in dirs:
        stage, _g, _s = _parse_steps(d)
        fail += stage["blind_fail"]
        passed += stage["blind_pass"]
        for line in (d / "steps.log").read_text(encoding="utf-8", errors="ignore").splitlines():
            if "submit.blind_test |" in line and ("fail=[" in line or " passed=False" in line):
                truth_fail += 1
    assert fail == truth_fail
    assert fail > 0 and passed > 0
