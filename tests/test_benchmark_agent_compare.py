"""`scripts/benchmark_agent_run.py::compare_scorecards` 的读数守卫（缺陷 MH / §70.216）。

这个脚本是「两个 run 横向对比」的**命令行入口**（比 bench 报告更常用），旧实现有三处独立错误：

1. **缺值印成零**：`.get(key, 0)` / `or 0` ⇒ `confirmed_ratio_pct=None`（实测 87/261 份
   scorecard 是 None）被印成 `0.0%`，读起来像「一次都没证实」而不是「这条没算」；
2. **单位错**：百分比读数相减得到的是**百分点**，旧代码把 `{:.1f}%` 直接套在差值上
   ⇒ `60.8% → 68.3%` 印成 `+7.5%`，会被读成「相对提升 7.5%」（真实是 +7.5pp / 相对 +12.3%）；
3. **口径完全不判**：不看 `time_meta` 就把两个 run 的读数相减并印 `[+]`/`[-]`
   —— report 与 technical、spec 改版前后的对比会被读成「改动有效」。

本文件锁四件事：缺值 ⇒ `N/A`、百分比差值 ⇒ `pp`、口径不同/未知 ⇒ 不给方向、
基准判据**消费** `bench.compare` 的返回值（不许自己再判一套）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SPEC_A = "a" * 64
SPEC_B = "b" * 64
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_agent_run.py"


def _load_module():
    """按路径导入脚本（它不是包内模块，且导入会拉 bench.compare，需要仓库根在 sys.path）。"""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location("benchmark_agent_run_under_test", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def _sc(
    run_id: str,
    *,
    spec_hash: str | None = SPEC_A,
    mode: str | None = None,
    valid_ratio: float | None = 0.5,
    confirmed_pct: float | None = 50.0,
    candidate: int = 1,
) -> dict:
    time_meta: dict = {}
    if spec_hash:
        time_meta["research_spec_hash"] = spec_hash
    if mode:
        time_meta["research_mode"] = mode
    return {
        "run_id": run_id,
        "time_meta": time_meta,
        "headline": {},
        "summary": {
            "eval_throughput": 5.0,
            "wall_time_minutes": 10.0,
            "tool_time_ratio": 1.0,
            "token_factor_yield": 0.5,
            "valid_attempt_ratio": valid_ratio,
        },
        "funnel": {
            "stage_one_yield_pct": 10.0,
            "gate_survival_pct": 0.0,
            "production_stored": 0,
            "candidate_stored": candidate,
        },
        "cognition": {"confirmed_ratio_pct": confirmed_pct, "dup_dead_end_rate": 0.2},
    }


def _out(capsys) -> str:
    return capsys.readouterr().out


# ── 1. 缺值不许印成零 ────────────────────────────────────────────────────


def test_missing_metric_renders_na_not_zero(capsys):
    """`confirmed_ratio_pct=None`（87/261 份真实形状）⇒ `N/A`，且该行不许出现 `0.0%`。"""
    mod.compare_scorecards(_sc("a", confirmed_pct=None), _sc("b", confirmed_pct=None))
    text = _out(capsys)
    row = [ln for ln in text.splitlines() if "预测证实率" in ln][0]
    assert "N/A" in row
    assert "0.0%" not in row


def test_missing_metric_on_one_side_keeps_other_cell(capsys):
    """只有一侧缺值：已知的那一侧照印读数，变动列 `N/A`（不再把两格一起抹成 N/A）。"""
    mod.compare_scorecards(_sc("a", confirmed_pct=12.5), _sc("b", confirmed_pct=None))
    row = [ln for ln in _out(capsys).splitlines() if "预测证实率" in ln][0]
    assert "12.5%" in row
    assert row.rstrip().endswith("N/A")


def test_metric_num_rejects_non_numeric_and_nan():
    """`_metric_num`：缺键 / `None` / 布尔 / 非数值 / NaN 一律 `None`（NaN 不等于 0）。"""
    block = {"a": None, "b": "x", "c": True, "d": float("nan"), "e": 2.0}
    assert mod._metric_num(block, "missing") is None
    assert mod._metric_num(block, "a") is None
    assert mod._metric_num(block, "b") is None
    assert mod._metric_num(block, "c") is None
    assert mod._metric_num(block, "d") is None
    assert mod._metric_num(block, "e", 100.0) == 200.0
    assert mod._metric_num(None, "e") is None


# ── 2. 百分比差值必须印 pp ──────────────────────────────────────────────


def test_percentage_delta_uses_points_not_percent(capsys):
    """`0.5 → 0.6` 的语法自愈率差值是 **+10pp**；印成 `+10.0%` 会被读成相对提升。"""
    mod.compare_scorecards(_sc("a", valid_ratio=0.5), _sc("b", valid_ratio=0.6))
    row = [ln for ln in _out(capsys).splitlines() if "语法自愈率" in ln][0]
    assert "+10.00pp" in row
    assert "+10.0%" not in row


def test_delta_text_units_and_na():
    """变动列三种单位各印各的；缺值 `N/A`；零差值 `=`（不给方向）。"""
    assert mod._delta_text(None, "pct", False) == "N/A"
    assert mod._delta_text(0.0, "pct", False) == "="
    assert mod._delta_text(0.00001, "num", False) == "="
    assert mod._delta_text(1.5, "pct", False) == "+1.50pp [+]"
    assert mod._delta_text(-1.5, "pct", False) == "-1.50pp [-]"
    assert mod._delta_text(-2.0, "num", True) == "-2.00 [+]"
    assert mod._delta_text(3.0, "int", False) == "+3 [+]"


def test_single_run_card_renders_na_for_missing_readings(capsys):
    """单 run 卡片（`--run`）同样不许把缺值印成零，也不许在 `None * 100` 上崩。"""
    sc = _sc("a", confirmed_pct=None)
    sc["summary"]["tool_time_ratio"] = None
    sc["summary"]["eval_throughput"] = None
    sc["funnel"]["gate_survival_pct"] = None
    mod.print_scorecard(sc)
    text = _out(capsys)
    assert "N/A eval/min" in text
    assert "N/A (>100% = 并行工具调用)" in text
    assert "预测对账证实率:    N/A" in text
    assert "实盘存活率: N/A" in text
    # 缺值那几行一个百分号都不许带（真值如 50.0% / 0.0% 仍照印，不被这条守卫波及）
    for kw in ("评估吞吐", "工具耗时/墙钟", "预测对账证实率", "实盘存活率"):
        row = [ln for ln in text.splitlines() if kw in ln][0]
        assert "%" not in row or "N/A" in row


def test_legacy_compute_utilization_still_reads(capsys):
    """存量 scorecard 只有旧键 `compute_utilization`（被夹过的量）⇒ 仍要读出，不印 N/A。"""
    sc = _sc("a")
    sc["summary"].pop("tool_time_ratio")
    sc["summary"]["compute_utilization"] = 1.0
    mod.print_scorecard(sc)
    row = [ln for ln in _out(capsys).splitlines() if "工具耗时/墙钟" in ln][0]
    assert "100.0%" in row


# ── 3. 口径判据只许有一套：跨口径不许给方向 ──────────────────────────────


def test_mismatched_spec_suppresses_every_delta(capsys):
    """spec 正文不同 ⇒ 一行 `[+]`/`[-]` 都不许出现，变动列统一 `不可比`。"""
    mod.compare_scorecards(_sc("a", spec_hash=SPEC_A), _sc("b", spec_hash=SPEC_B))
    text = _out(capsys)
    assert "口径不同" in text
    assert "[+]" not in text and "[-]" not in text
    rows = [ln for ln in text.splitlines() if "不可比" in ln]
    assert len(rows) >= 11


def test_identity_absent_is_unknown_not_comparable(capsys):
    """两侧都没有任何身份证据 ⇒ `口径未知`（既不冒充可比、也不冒充不可比）。"""
    mod.compare_scorecards(_sc("a", spec_hash=None), _sc("b", spec_hash=None))
    text = _out(capsys)
    assert "口径未知" in text
    assert "[+]" not in text and "[-]" not in text


def test_partial_identity_still_gives_delta_with_note(capsys):
    """spec 相同、两侧都缺 mode ⇒ `identity_match_partial`：照给差值并挂 `[~]` 提示。

    纪律 240：`None` 是「未知」不是「不同」，把部分轴未知判成不可比，等于把
    「不知道 mode」写成「mode 不一致」。
    """
    mod.compare_scorecards(_sc("a", valid_ratio=0.5), _sc("b", valid_ratio=0.6))
    text = _out(capsys)
    assert "identity_match_partial" in text
    assert "[~]" in text
    assert "+10.00pp" in text


def test_caliber_states_come_from_bench_compare(monkeypatch):
    """口径状态必须来自 `bench.compare.compare_scorecards` 的返回值（不许脚本自己再判一套）。

    把基准判据换成一个固定返回的假函数：脚本的状态与证据行必须跟着它变。
    """
    seen: list[dict] = []

    def fake(curr, base):
        seen.append({"curr": curr.get("run_id"), "base": base.get("run_id")})
        return {
            "config_matched": False,
            "config_identity": {
                "matched": False,
                "known": True,
                "reason": "identity_mismatch",
                "comparable_axes": ["research_spec_hash"],
                "mismatched_axes": ["research_spec_hash"],
                "unknown_axes": [],
            },
        }

    monkeypatch.setattr(mod, "_bench_compare", fake)
    line, state = mod._comparability_line(_sc("a"), _sc("b"))
    assert state == "mismatch"
    assert "identity_mismatch" in line
    # 当前 run（b）作为 curr、基线（a）作为 base —— 与 bench 报告的调用方向一致
    assert seen == [{"curr": "b", "base": "a"}]
