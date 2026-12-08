"""`bench/compare.py` 的「配置是否一致」判据单点守卫（缺陷 ME / §70.215）。

背景：同一个问题「这份 scorecard 能不能和基线同表比」在本模块里有**两份实现**——
`compare_scorecards` 用 `(research_spec_hash, research_mode)` 身份判，`format_one_page_report`
的报告头用裸 `config_hash` 字符串相等判 ⇒ 两份答案会互相打架（一个说 IMPROVED、一个说
「不可直接比」），而且逐轴比较时 `None`（未知）被当成「不同」，缺 `research_mode` 的记录恒判
不匹配。

本文件锁三件事：
1. 报告头图标与 `overall` 永远一致（覆盖全部元数据组合）；
2. 逐轴语义 —— `None` 是「未知」不是「不同」；
3. 两侧都没有任何口径身份时不冒充可比、也不冒充不可比。
"""
from __future__ import annotations

import json

import pytest

from alphaagent.factor.mining.bench.compare import (
    _config_compare,
    _config_identity,
    compare_scorecards,
    format_one_page_report,
)

SPEC_A = "a" * 64
SPEC_B = "b" * 64
SHORT_HASH = "d4da7818f564"


def _sc(run_id: str, meta: dict, yield_pct: float) -> dict:
    return {
        "run_id": run_id,
        "time_meta": dict(meta),
        "headline": {"stage_one_yield_pct": yield_pct},
    }


BASE_OLD_FORMAT = {
    "config_hash": f"spec:{SPEC_A}|mode:report",
    "research_spec_hash": SPEC_A,
    "research_mode": "report",
}


# ── 1. 报告头与总评必须同源 ────────────────────────────────────────────────


def test_report_icon_agrees_with_verdict_across_hash_formats():
    """老格式基线 vs 新格式 run、同一 (spec, mode)：图标必须说「一致」。

    这是当前基线（`spec:<hash>|mode:report`）对之后任何 bench run 的形状——
    修复前总评 IMPROVED、报告头却印 `[不一致] (不可直接比)`。
    """
    base = _sc("base", BASE_OLD_FORMAT, 10.0)
    curr = _sc(
        "curr",
        {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"},
        20.0,
    )
    diff = compare_scorecards(curr, base)
    assert diff["config_matched"] is True
    assert diff["overall"] == "IMPROVED"

    rep = format_one_page_report(curr, base, diff)
    assert "[一致]" in rep
    assert "[不一致]" not in rep


def test_report_icon_flags_mismatch_when_spec_changed_under_same_short_hash():
    """短哈希相同、spec 正文变了：图标必须说「不一致」（往危险方向错的那一支）。"""
    base = _sc("base", {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"}, 10.0)
    curr = _sc("curr", {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_B, "research_mode": "report"}, 30.0)
    diff = compare_scorecards(curr, base)
    assert diff["config_matched"] is False
    assert diff["overall"] == "INVALID_CONFIG_MISMATCH"

    rep = format_one_page_report(curr, base, diff)
    assert "[不一致]" in rep
    assert "[一致]" not in rep


@pytest.mark.parametrize(
    "curr_meta,base_meta",
    [
        # 两侧都无元数据
        ({}, {}),
        # 只有哈希，且相等 / 不等
        ({"config_hash": "x"}, {"config_hash": "x"}),
        ({"config_hash": "x"}, {"config_hash": "y"}),
        # 身份一致 / 不一致（含两套哈希格式混用）
        (BASE_OLD_FORMAT, dict(BASE_OLD_FORMAT)),
        ({"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"}, BASE_OLD_FORMAT),
        ({"config_hash": SHORT_HASH, "research_spec_hash": SPEC_B, "research_mode": "report"}, BASE_OLD_FORMAT),
        # 单侧缺 mode（真实台账的主力形状）
        ({"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A}, BASE_OLD_FORMAT),
        ({"config_hash": SHORT_HASH, "research_spec_hash": SPEC_B}, BASE_OLD_FORMAT),
        # 两侧都缺 mode
        ({"research_spec_hash": SPEC_A}, {"research_spec_hash": SPEC_A}),
        ({"research_spec_hash": SPEC_A}, {"research_spec_hash": SPEC_B}),
        # 身份不一致但两侧都没有 config_hash（旧实现漏成 IMPROVED 的形状）
        ({"research_spec_hash": SPEC_A, "research_mode": "report"},
         {"research_spec_hash": SPEC_B, "research_mode": "report"}),
    ],
)
def test_report_icon_and_overall_never_disagree(curr_meta, base_meta):
    base = _sc("base", base_meta, 10.0)
    curr = _sc("curr", curr_meta, 20.0)
    diff = compare_scorecards(curr, base)
    rep = format_one_page_report(curr, base, diff)

    verdict_says_incomparable = diff["overall"] == "INVALID_CONFIG_MISMATCH"
    icon_says_incomparable = "[不一致]" in rep
    assert verdict_says_incomparable == icon_says_incomparable, (curr_meta, base_meta, diff["overall"], rep)
    # 图标三种状态互斥
    assert sum(t in rep for t in ("[一致]", "[不一致]", "[未知]")) == 1


# ── 2. 逐轴语义：None 是未知，不是不同 ────────────────────────────────────


def test_missing_mode_on_one_side_is_not_a_mismatch():
    """缺 `research_mode` 只让「模式轴」未知，spec 轴仍然可比且相等 ⇒ 判一致。"""
    cmp = _config_compare({"research_spec_hash": SPEC_A}, dict(BASE_OLD_FORMAT))
    assert cmp["matched"] is True
    assert cmp["known"] is False
    assert cmp["comparable_axes"] == ["research_spec_hash"]
    assert cmp["unknown_axes"] == ["research_mode"]
    assert cmp["mismatched_axes"] == []
    assert cmp["reason"] == "identity_match_partial"

    base = _sc("base", BASE_OLD_FORMAT, 10.0)
    curr = _sc("curr", {"research_spec_hash": SPEC_A}, 20.0)
    diff = compare_scorecards(curr, base)
    assert diff["overall"] == "IMPROVED"
    rep = format_one_page_report(curr, base, diff)
    assert "[一致]（部分轴未知）" in rep
    assert "unknown_axes" not in rep  # 中文键名，别把调试键名漏进报告


def test_spec_mismatch_decides_even_when_mode_is_unknown():
    """spec 轴已知且不同 ⇒ 判不一致，缺 mode 不影响结论。"""
    cmp = _config_compare({"research_spec_hash": SPEC_B}, dict(BASE_OLD_FORMAT))
    assert cmp["matched"] is False
    assert cmp["known"] is True
    assert cmp["mismatched_axes"] == ["research_spec_hash"]


def test_legacy_config_hash_parsing_feeds_identity_axes():
    """老格式 `spec:<hash>|mode:<mode>` 要被解析成身份轴，而不是当裸字符串比。"""
    cmp = _config_compare(
        {"config_hash": f"spec:{SPEC_A}|mode:report"},
        {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"},
    )
    assert cmp["decided_by"] == "identity"
    assert cmp["matched"] is True
    assert cmp["known"] is True


# ── 3. 不可判定的形状不许冒充 ─────────────────────────────────────────────


def test_identity_mismatch_without_any_config_hash_is_invalid():
    """两侧都没有 config_hash、但身份轴明确不同 ⇒ 必须 INVALID（旧实现漏成 IMPROVED）。"""
    base = _sc("base", {"research_spec_hash": SPEC_A, "research_mode": "report"}, 10.0)
    curr = _sc("curr", {"research_spec_hash": SPEC_B, "research_mode": "report"}, 20.0)
    diff = compare_scorecards(curr, base)
    assert diff["config_matched"] is False
    assert diff["overall"] == "INVALID_CONFIG_MISMATCH"


def test_no_identity_at_all_marks_unknown_not_comparable():
    """两侧完全没有口径身份：既不给 INVALID，也不冒充可比 —— 报告标 [未知]。"""
    base = _sc("base", {}, 10.0)
    curr = _sc("curr", {}, 20.0)
    cmp = _config_compare({}, {})
    assert cmp["matched"] is False
    assert cmp["known"] is False
    assert cmp["reason"] == "identity_absent"

    diff = compare_scorecards(curr, base)
    assert diff["config_matched"] is False
    assert diff["overall"] != "INVALID_CONFIG_MISMATCH"  # 历史行为：无证据不判死
    rep = format_one_page_report(curr, base, diff)
    assert "[未知]" in rep


def test_report_without_diff_res_recomputes_same_icon():
    """没传 diff_res 时报告自己调用同一判定器，图标必须与传 diff_res 时一致。"""
    base = _sc("base", BASE_OLD_FORMAT, 10.0)
    curr = _sc(
        "curr",
        {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"},
        20.0,
    )
    diff = compare_scorecards(curr, base)
    with_diff = format_one_page_report(curr, base, diff)
    without_diff = format_one_page_report(curr, base, None)
    assert ("[一致]" in with_diff) == ("[一致]" in without_diff) is True


def test_compare_returns_config_identity_detail():
    """`config_identity` 必须随 diff 一起返回，报告头才有单一真源可读。"""
    base = _sc("base", BASE_OLD_FORMAT, 10.0)
    curr = _sc("curr", {}, 20.0)
    diff = compare_scorecards(curr, base)
    identity = diff["config_identity"]
    assert set(identity) >= {
        "matched",
        "known",
        "decided_by",
        "mismatched_axes",
        "unknown_axes",
        "comparable_axes",
        "reason",
        "curr",
        "base",
    }
    assert identity["base"]["spec"] == SPEC_A
    assert identity["base"]["mode"] == "report"


# ── 4. 趋势读侧：分组与过滤也走同一判据 ──────────────────────────────────


def test_same_config_accepts_both_hash_formats():
    from alphaagent.factor.mining.bench.compare import same_config

    new_meta = {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"}
    assert same_config(None, new_meta) is True  # 不过滤
    assert same_config(f"spec:{SPEC_A}|mode:report", new_meta) is True
    assert same_config(f"spec:{SPEC_B}|mode:report", new_meta) is False
    assert same_config(SHORT_HASH, new_meta) is True
    # 只有短哈希时无法反推身份，仍按字符串判（不猜）
    assert same_config(SHORT_HASH, dict(BASE_OLD_FORMAT)) is False


def test_config_group_key_groups_across_hash_formats():
    from alphaagent.factor.mining.bench.compare import config_group_key

    old = config_group_key(dict(BASE_OLD_FORMAT))
    new = config_group_key({"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"})
    no_mode = config_group_key({"research_spec_hash": SPEC_A})
    assert old == new == no_mode == f"spec:{SPEC_A}"
    assert config_group_key({"research_spec_hash": SPEC_B}) != old
    assert config_group_key({"config_hash": "deadbeef"}) == "deadbeef"


def test_trend_delta_across_hash_formats(tmp_path, monkeypatch):
    """两套哈希格式的同口径 run 必须能算出 Δ 上一 run（旧实现各成一段、恒无 Δ）。"""
    import gzip

    from alphaagent.factor.mining.bench import trend

    ui_root = tmp_path / "ui"
    runs = [
        ("r1", f"spec:{SPEC_A}|mode:report", SPEC_A, "report", "2026-10-01T10:00:00", 10.0),
        ("r2", SHORT_HASH, SPEC_A, "report", "2026-10-02T10:00:00", 12.0),
        ("r3", SHORT_HASH, SPEC_B, "report", "2026-10-03T10:00:00", 30.0),
    ]
    for run_id, cfg_hash, spec, mode, created, val in runs:
        d = ui_root / run_id
        d.mkdir(parents=True)
        (d / "scorecard.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "time_meta": {
                        "created_at": created,
                        "config_hash": cfg_hash,
                        "research_spec_hash": spec,
                        "research_mode": mode,
                    },
                    "headline": {"stage_one_yield_pct": val},
                }
            ),
            encoding="utf-8",
        )
        with gzip.open(d / "run.messages.json.gz", "wb") as fh:
            fh.write(b"{}")

    monkeypatch.setattr(trend, "UI_ROOT", ui_root)
    items = trend.get_metric_trend("stage_one_yield_pct", last=0)
    assert [i["run_id"] for i in items] == ["r1", "r2", "r3"]
    by_id = {i["run_id"]: i for i in items}
    assert by_id["r1"]["delta"] is None  # 该口径第一条
    assert by_id["r2"]["delta"] == 2.0  # 跨哈希格式仍同组
    assert by_id["r3"]["delta"] is None  # spec 变了 ⇒ 新段
    assert by_id["r3"]["is_segment_start"] is True


def test_trend_filter_by_config_hash_works_across_formats(tmp_path, monkeypatch):
    """`config_hash` 过滤参数用老格式时，不能把新格式 run 全部漏掉。"""
    import gzip

    from alphaagent.factor.mining.bench import trend

    ui_root = tmp_path / "ui"
    for run_id, cfg_hash, spec in (
        ("r1", f"spec:{SPEC_A}|mode:report", SPEC_A),
        ("r2", SHORT_HASH, SPEC_A),
        ("r3", SHORT_HASH, SPEC_B),
    ):
        d = ui_root / run_id
        d.mkdir(parents=True)
        (d / "scorecard.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "time_meta": {
                        "created_at": f"2026-10-0{run_id[-1]}T10:00:00",
                        "config_hash": cfg_hash,
                        "research_spec_hash": spec,
                        "research_mode": "report",
                    },
                    "headline": {"stage_one_yield_pct": 10.0},
                }
            ),
            encoding="utf-8",
        )
        with gzip.open(d / "run.messages.json.gz", "wb") as fh:
            fh.write(b"{}")

    monkeypatch.setattr(trend, "UI_ROOT", ui_root)
    filtered = trend.get_metric_trend("stage_one_yield_pct", last=0, config_hash=f"spec:{SPEC_A}|mode:report")
    assert [i["run_id"] for i in filtered] == ["r1", "r2"]


# ── 5. 身份轴上的占位哨兵 = 「不知道」，不是「取值」 ─────────────────────


def test_identity_sentinels_are_unknown_not_values():
    """`spec:-|mode:unknown` 里的哨兵字面量必须归 `None`（纪律 240：未知 ≠ 取值）。

    `extended_metrics._time_meta_from_run` 在缺字段时把 config_hash 合成成
    `spec:<hash>|mode:<mode>`，缺项写 `-` / `unknown`。审计期实测 261 份 scorecard 里
    6 份是 `spec:-|mode:<真模式>`（spec 轴未知、mode 轴已知），0 份 `mode:unknown`。
    若不识别哨兵，`mode:unknown` 会被读成一个**可比值**——两份都不知道 mode 的记录
    会被判「mode 相同」，一份 `unknown` 对一份 `report` 会被判「不同」，两个方向都错。
    """
    assert _config_identity({"config_hash": "spec:-|mode:unknown"}) == (None, None)
    assert _config_identity({"config_hash": "spec:-|mode:technical_monthly"}) == (
        None,
        "technical_monthly",
    )
    assert _config_identity({"config_hash": f"spec:{SPEC_A}|mode:unknown"}) == (SPEC_A, None)
    # 显式字段带哨兵同样按未知处理
    assert _config_identity({"research_mode": "unknown"}) == (None, None)
    assert _config_identity({"research_spec_hash": "-"}) == (None, None)
    # 真实取值不受影响
    assert _config_identity({"research_spec_hash": SPEC_A, "research_mode": "report"}) == (
        SPEC_A,
        "report",
    )


def test_sentinel_mode_axis_does_not_produce_mismatch():
    """`mode:unknown` 对真 mode：mode 轴未知、spec 轴可比且相等 ⇒ 部分一致，不是不一致。"""
    base = _sc("base", {"config_hash": f"spec:{SPEC_A}|mode:unknown"}, 10.0)
    curr = _sc(
        "curr",
        {"config_hash": SHORT_HASH, "research_spec_hash": SPEC_A, "research_mode": "report"},
        20.0,
    )
    diff = compare_scorecards(curr, base)
    ident = diff["config_identity"]
    assert ident["unknown_axes"] == ["research_mode"]
    assert ident["comparable_axes"] == ["research_spec_hash"]
    assert ident["matched"] is True
    assert ident["known"] is False
    assert ident["reason"] == "identity_match_partial"
    assert diff["overall"] != "INVALID_CONFIG_MISMATCH"
    rep = format_one_page_report(curr, base, diff)
    assert "[一致]（部分轴未知）" in rep
    assert "[不一致]" not in rep

