# -*- coding: utf-8 -*-
"""P0/P1 挖掘产出率改进的回归测试（2026-09-05）。

覆盖：
- P0-1 _attach_yield_hints：训练过线 → submit_decision_required；未过线不加
- P0-2 near_miss：near-miss 判定（dispatch 宽口径 + memory._classify 档位口径）
  与 verdict=near_miss 的 conclusion 文案
- P1-4 PIT 警戒：train |IC| ≥ 0.045 → pit_warning
- P1-5 _yield_block：family 过线率统计块（零产出族 + 高产出族）
"""
from __future__ import annotations

import pytest

from alphaagent.factor.mining.tools._dispatch import (
    _attach_yield_hints,
    _near_miss_verdict,
)


def _result(ic=0.024, icir=0.3, cov=0.99, passed=True, split="train", turnover=None):
    metrics = {
        "cross_sectional_core": {"ic": ic, "icir": icir, "factor_coverage": cov},
    }
    if turnover is not None:
        metrics["quantile_portfolio"] = {"avg_daily_side_turnover": turnover}
    return {
        "ok": True,
        "passed": passed,
        "split": split,
        "metrics": metrics,
    }


class TestSubmitDecisionRequired:
    def test_passed_train_gets_decision_hint(self):
        r = _result()
        _attach_yield_hints(r, "expr", {})
        assert "submit_decision_required" in r
        assert "submit_factor" in r["submit_decision_required"]

    def test_failed_train_no_decision_hint(self):
        r = _result(ic=0.005, passed=False)
        _attach_yield_hints(r, "expr", {})
        assert "submit_decision_required" not in r

    def test_val_split_no_decision_hint(self):
        r = _result(split="val")
        _attach_yield_hints(r, "expr", {})
        assert "submit_decision_required" not in r


class TestIcirPreflightHint:
    """2026-09-12：run 42254d 中 2 次 submit_factor 死于 StageOne :icir——
    IC 过线但 ICIR<0.30 就提交，白烧一轮。promising 时按实际 ICIR 分流。"""

    def test_low_icir_replaces_promising_hint(self):
        r = _result(ic=0.03, icir=0.20, turnover=0.2)
        _attach_yield_hints(r, "expr", {})
        hint = r.get("submit_decision_required", "")
        assert "0.20" in hint          # 实际 ICIR 回显
        assert "升 ICIR" in hint       # 引导先升 IR 再交
        assert "请勿提交" in hint
        assert "①立即调用 submit_factor" not in hint  # 不再给提交选项

    def test_at_gate_icir_still_promising(self):
        # ICIR 恰达标(0.30)且换手低 → 正常 promising 提交提示
        r = _result(ic=0.03, icir=0.30, turnover=0.2)
        _attach_yield_hints(r, "expr", {})
        assert "submit_factor" in r["submit_decision_required"]
        assert "请勿提交" not in r["submit_decision_required"]

    def test_low_icir_no_turnover_field_still_blocks(self):
        # 无 quantile_portfolio(换手不可得)但 ICIR<0.30 → ICIR 预检照常触发
        r = _result(ic=0.03, icir=0.18)
        _attach_yield_hints(r, "expr", {})
        assert "升 ICIR" in r.get("submit_decision_required", "")


class TestTurnoverPreflightHint:
    """2026-09-12：run f7fa3d11caa2 中 16 次 submit_factor 死于 StageOne
    换手超标（0.57~1.20 > 0.50）——train 过线但换手超标时，promising 提示
    必须改为"勿提交 + 降噪建议"，省掉一次注定失败的 submit。
    2026-09-22 分档版：hard gate 按 engine_gate.freq 取 turnover_thresholds_by_freq
    （defaults freq=weekly → 0.65），红线区间（0.40~硬门）措辞不得升格为禁令。"""

    def test_high_turnover_replaces_promising_hint(self):
        r = _result(turnover=0.70)  # > weekly 分档硬门 0.65
        # 显式传硬门值：2026-10-26 起 enforce_turnover_gate 默认 False，
        # criteria.turnover_gate_limit 返回 inf，本类断言全部失效（且不报错，
        # 只表现为「恶样本也拿到 promising 文案」）。这里直接给定 0.65，
        # 验证的是「硬门 0.65 时文案正确」，与开关默认状态解耦。
        _attach_yield_hints(r, "expr", {}, turnover_gate_limit=0.65)
        hint = r.get("submit_decision_required", "")
        assert "0.70" in hint
        assert "请勿提交" in hint
        assert "①立即调用 submit_factor" not in hint  # 不再给提交选项

    def test_borderline_turnover_still_promising(self):
        # 恰好在 0.4 红线下 → 正常 promising 提示
        r = _result(turnover=0.40)
        _attach_yield_hints(r, "expr", {})
        assert "submit_factor" in r["submit_decision_required"]
        assert "请勿提交" not in r["submit_decision_required"]

    def test_zero_or_missing_turnover_still_promising(self):
        # 无 quantile_portfolio（如 legacy shape）→ 不影响 promising 提示
        r = _result()
        _attach_yield_hints(r, "expr", {})
        assert "请勿提交" not in r["submit_decision_required"]

    def test_advisory_band_distinguishes_hard_gate(self):
        # 0.41~硬门(0.65) 区间：超过建议红线(0.4)但未触 hard gate——文案
        # 不得谎称"必被 stage_one 拦截"，也不得升格为"请勿提交"禁令
        # （run ac54807ac194 实测：模型按过严口径自我审查放弃候选）。
        r = _result(turnover=0.45)
        _attach_yield_hints(r, "expr", {})
        hint = r["submit_decision_required"]
        assert "请勿提交" not in hint
        assert "建议红线" in hint
        # 2026-12-05（缺陷 DJ）：换手门已禁用时该分支措辞从「提交前应先降换手」
        # 改为「建议先降换手」——门不拦人，就不能用命令式口吻逼模型自我审查。
        assert "建议先降换手" in hint
        assert "必被 stage_one" not in hint

    def test_at_hard_gate_explicit_block(self):
        # 达到 hard gate(weekly 分档 0.65，>= 即拦) → 明确"必被 stage_one 拦截"
        r = _result(turnover=0.65)
        _attach_yield_hints(r, "expr", {}, turnover_gate_limit=0.65)
        hint = r["submit_decision_required"]
        assert "必被 stage_one" in hint
        assert "请勿提交" in hint


class TestNearMissHint:
    def test_near_miss_hint_injected(self):
        # |IC|=0.018 ∈ [0.016, 0.020)，ICIR>0.2，coverage>0.85 → near_miss 提示
        r = _result(ic=0.018, icir=0.35, cov=0.99, passed=False)
        _attach_yield_hints(r, "expr", {})
        assert "near_miss_hint" in r
        # 生产文案为"②或微调窗口长度/扩展正交信息源"（2026-10 措辞调整），按现行文案断言
        assert "微调窗口" in r["near_miss_hint"]

    def test_far_below_no_hint(self):
        r = _result(ic=0.005, icir=0.1, cov=0.99, passed=False)
        _attach_yield_hints(r, "expr", {})
        assert "near_miss_hint" not in r

    def test_pit_warning_overrides_near_miss(self):
        # |IC|=0.08 同时满足 PIT 高线 → 只给 PIT 警戒（return 提前）。
        # 2026-10-07 起 PIT 警戒仅对基本面/触及 funda_ 列的因子触发（价量高 IC 属正常
        # 信号，只有慢标签因子才需防 PIT 伪影），故 expr 必须含 funda_。
        r = _result(ic=0.08, icir=0.9, cov=0.99, passed=False)
        _attach_yield_hints(r, "funda_pe_ttm", {})
        assert "pit_warning" in r
        assert "near_miss_hint" not in r

    def test_pit_warning_threshold(self):
        # 基本面因子训练 |IC| ≥ 0.045 → PIT 警戒（同上，仅 funda_ 因子触发）
        r = _result(ic=0.046, icir=0.9, cov=0.99, passed=False)
        _attach_yield_hints(r, "funda_pe_ttm", {})
        assert "pit_warning" in r
        r2 = _result(ic=0.043, icir=0.9, cov=0.99, passed=False)
        _attach_yield_hints(r2, "funda_pe_ttm", {})
        assert "pit_warning" not in r2


class TestNearMissVerdict:
    def test_dispatch_helper_technical(self):
        assert _near_miss_verdict({"ic": 0.018, "icir": 0.3, "factor_coverage": 0.99}) is True
        assert _near_miss_verdict({"ic": 0.010, "icir": 0.3, "factor_coverage": 0.99}) is False
        assert _near_miss_verdict({"ic": 0.018, "icir": 0.1, "factor_coverage": 0.99}) is False
        assert _near_miss_verdict({"ic": 0.018, "icir": 0.3, "factor_coverage": 0.5}) is False
        # 过线的不属于 near_miss
        assert _near_miss_verdict({"ic": 0.020, "icir": 0.3, "factor_coverage": 0.99}) is False

    def test_dispatch_helper_fundamental_mode(self):
        # fundamental 与 technical_monthly 共用 20d 档（门槛只由 label 决定，2026-10-08 统一）
        # 候选线 0.053 → near_miss 带 [0.8×0.053, 0.053) = [0.0424, 0.053)
        assert _near_miss_verdict(
            {"ic": 0.045, "icir": 0.5, "factor_coverage": 0.99, "research_mode": "fundamental"}
        ) is True
        assert _near_miss_verdict(
            {"ic": 0.030, "icir": 0.5, "factor_coverage": 0.99, "research_mode": "fundamental"}
        ) is False  # 0.030 < 0.8×0.053=0.0424：该 IC 对 20d 尺度太低，已是 weak
        assert _near_miss_verdict(
            {"ic": 0.030, "icir": 0.5, "factor_coverage": 0.99, "research_mode": "technical"}
        ) is False  # 0.030 >= technical 线 0.02 → 已过线（非 near_miss）
        assert _near_miss_verdict(
            {"ic": 0.016, "icir": 0.3, "factor_coverage": 0.99, "research_mode": "technical"}
        ) is True  # 0.016 ∈ [0.8×0.02, 0.02)
        assert _near_miss_verdict(
            {"ic": 0.014, "icir": 0.3, "factor_coverage": 0.99, "research_mode": "technical"}
        ) is False  # 0.014 < 0.8×0.020=0.016

    def test_memory_classify_near_miss(self):
        from alphaagent.factor.mining.memory.schema import SchemaMixin

        result = {"ok": True, "split": "train"}
        metrics = {"ic": 0.018, "icir": 0.35, "factor_coverage": 0.99}
        verdict, conclusion = SchemaMixin._classify(
            "evaluate_factor", result, metrics, error=""
        )
        assert verdict == "near_miss"
        assert "接近海选线" in conclusion
        # 档位感知（2026-10-08）：海选线按 run 档位取（technical_monthly/fundamental 20d 档共用
        # 0.053，technical 1d 档 0.02），否则慢档/基本面档的 train_passed 与 near_miss 会被错标。
        metrics_f = {"ic": 0.045, "icir": 0.40, "factor_coverage": 0.99,
                     "research_mode": "fundamental"}
        verdict_f, _ = SchemaMixin._classify(
            "evaluate_factor", result, metrics_f, error=""
        )
        assert verdict_f == "near_miss"  # 0.045 ∈ [0.8×0.053, 0.053)
        metrics_f_low = {"ic": 0.020, "icir": 0.30, "factor_coverage": 0.99,
                         "research_mode": "fundamental"}
        verdict_low, _ = SchemaMixin._classify(
            "evaluate_factor", result, metrics_f_low, error=""
        )
        assert verdict_low == "weak"  # 0.020 < 0.8×0.053=0.0424：低于本档 near_miss 带
        metrics_t = {"ic": 0.030, "icir": 0.30, "factor_coverage": 0.99,
                     "research_mode": "technical"}
        verdict_t, _ = SchemaMixin._classify(
            "evaluate_factor", result, metrics_t, error=""
        )
        assert verdict_t == "train_passed"  # 同一 IC 在 technical（线 0.02）已过线 → 档位确已生效

    def test_memory_classify_promising_unchanged(self):
        from alphaagent.factor.mining.memory.schema import SchemaMixin

        result = {"ok": True, "split": "train"}
        metrics = {"ic": 0.025, "icir": 0.35, "factor_coverage": 0.99}
        verdict, _ = SchemaMixin._classify(
            "evaluate_factor", result, metrics, error=""
        )
        assert verdict == "train_passed"


class TestConstants:
    def test_near_miss_not_positive(self):
        """near_miss 不得触发重复提交拦截（不在 POSITIVE_VERDICTS）。"""
        from alphaagent.factor.mining.memory.constants import (
            NEGATIVE_VERDICTS,
            POSITIVE_VERDICTS,
            VERDICT_WEIGHT,
        )

        assert "near_miss" in NEGATIVE_VERDICTS
        assert "near_miss" not in POSITIVE_VERDICTS
        assert VERDICT_WEIGHT["near_miss"] == -0.2


class TestYieldBlock:
    def test_yield_block_lists_zero_and_productive(self, tmp_path):
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        with store._open() as conn:
            rows = []
            # volume：30 次 weak（零产出）
            for i in range(30):
                rows.append((f"fp_vol_{i}", f"v_{i}", "f = TS_MEAN($volume,{i})",
                             "weak", "volume", "2026-09-05"))
            # gap_overnight：20 次，5 个 promising
            for i in range(20):
                rows.append((f"fp_gap_{i}", f"g_{i}", "f = TS_MEAN($open,{i})",
                             "train_passed" if i < 5 else "weak", "gap_overnight",
                             "2026-09-05"))
            conn.executemany(
                "INSERT INTO memory_entries (id, factor_name, expression, verdict, family, "
                "created_at, updated_at, attempts, structure_fingerprint) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, 1, ?)",
                [(r[0], r[1], r[2], r[3], r[4], r[5], r[5], r[0]) for r in rows],
            )
            conn.commit()
        block = store._yield_block(min_attempts=20)
        assert "信号族产出率" in block
        assert "gap_overnight" in block and "25.0%" in block
        assert "volume" in block and "0 过线" in block


class TestStructureStatsBlock:
    """交互结构命中率块：按结构算子统计过线率，矫正交互模板惯性（2026-09-06）。"""

    def _seed(self, store):
        with store._open() as conn:
            rows = []
            # 基线（无结构交互）：40 条，4 过线 → 10%
            for i in range(40):
                v = "train_passed" if i < 4 else "weak"
                rows.append((f"fp_base_{i}", f"b_{i}",
                             f"f = RANK(TS_MEAN($volume, {i + 3}))", v,
                             "volume", "2026-09-06"))
            # 分组条件：20 条 6 过线 → 30%（命中率最高，应排最前）
            for i in range(20):
                v = "train_passed" if i < 6 else "weak"
                rows.append((f"fp_grp_{i}", f"g_{i}",
                             "f = CS_GROUP_RANK(RANK($volume), CS_BUCKET($float_cap, 5))",
                             v, "liquidity", "2026-09-06"))
            # 分歧表达：20 条 2 过线 → 10%
            for i in range(20):
                v = "train_passed" if i < 2 else "weak"
                rows.append((f"fp_div_{i}", f"d_{i}",
                             "f = DIVERGENCE_RANK(RANK($volume), RANK($adj_close))",
                             v, "liquidity", "2026-09-06"))
            # 乘法：20 条 0 过线，15 条 rejected → 0%，拒 75%
            for i in range(20):
                v = "rejected" if i < 15 else "weak"
                rows.append((f"fp_mul_{i}", f"m_{i}",
                             "f = MULTIPLY(RANK($volume), RANK($adj_close))",
                             v, "volume", "2026-09-06"))
            conn.executemany(
                "INSERT INTO memory_entries (id, factor_name, expression, verdict, family, "
                "created_at, updated_at, attempts, structure_fingerprint) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, 1, ?)",
                [(r[0], r[1], r[2], r[3], r[4], r[5], r[5], r[0]) for r in rows],
            )
            conn.commit()

    def test_rates_sorted_and_baseline(self, tmp_path):
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        self._seed(store)
        block = store._structure_stats_block()
        assert "交互结构命中率" in block
        assert "无交互基线 10.0%(40)" in block
        assert "分组条件 30.0%(20)" in block
        assert "分歧表达 10.0%(20)" in block
        # 按命中率降序：分组条件在分歧表达之前
        assert block.index("分组条件") < block.index("分歧表达")
        # 样本 <20 的算子不出现（分段状态 0 条）
        assert "分段状态" not in block

    def test_multiply_reject_warning(self, tmp_path):
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        self._seed(store)
        block = store._structure_stats_block()
        assert "乘法(MULTIPLY)" in block
        assert "75% 被" in block
        assert "不要提交乘法结构" in block

    def test_fresh_store_returns_empty(self, tmp_path):
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        assert store._structure_stats_block() == ""

    def test_injected_in_context_for_core(self, tmp_path):
        """context_for 必须携带命中率块（核心预留，不靠次级预算）。"""
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        self._seed(store)
        text = store.context_for("A股挖掘", enable_factor_retrieval=False,
                                 enable_edit_patterns=False)
        assert "交互结构命中率" in text
        assert len(text) <= 2400 + 50

    def test_small_budget_opt_out(self, tmp_path):
        """预算 <4× 块长时命中率块自动退出，不挤占核心块。"""
        from alphaagent.factor.mining.memory.store import ResearchMemoryStore

        store = ResearchMemoryStore(str(tmp_path / "mem.db"))
        self._seed(store)
        text = store.context_for("A股挖掘", enable_factor_retrieval=False,
                                 enable_edit_patterns=False, max_inject_chars=600)
        assert "交互结构命中率" not in text
