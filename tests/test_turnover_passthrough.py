# -*- coding: utf-8 -*-
"""换手透传口径回归（2026-10-19）。

**缺陷**：``eval/service.py::_engine_result_to_legacy`` 只把换手写进**嵌套**
``out["quantile_portfolio"]``，而两条主力消费路径都读**顶层**：

- ``scripts/harness_mine.py::_extract`` → ``res.get("avg_rebalance_side_turnover")``
- ``alphaagent/mcp_server/tools.py`` → ``res.get("avg_daily_side_turnover")``

于是 harness 直驱 / MCP 路径拿到的 turn 恒为 None，而 ``harness_mine._flags``
的换手门是 ``if turn is None or turn > limit: fail`` —— **换手门结构性永不通过**，
任何因子都无法判定 stage_one 过门（2026-10-19 实测 15/15 因子全部额外报
``turnover>0.8`` 而 turn=None，掩盖了真实的 IC/ICIR 结论）。

修复：service 侧同时写顶层（与 agentscope 链路 response.py 同口径），
harness 侧 ``_extract`` 顶层优先、回落嵌套，防单边回归。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from alphaagent.factor.mining.eval.service import _engine_result_to_legacy
from alphaagent.factor.mining.research_spec import effective_research_spec

_ROOT = Path(__file__).resolve().parents[1]


def _load_harness_mine():
    """载入 scripts/harness_mine.py（非包模块，需按路径加载）。"""
    path = _ROOT / "scripts" / "harness_mine.py"
    spec = importlib.util.spec_from_file_location("_harness_mine_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _raw(qp: dict | None) -> dict:
    """最小 EvaluationEngine 结果，只关心 quantile_portfolio 段。"""
    metrics: dict = {
        "cross_sectional_core": {
            "ic": 0.06, "icir": 0.7, "rank_ic": 0.05,
            "n_days": 700, "n_instruments": 4000,
            "factor_coverage": 0.95, "cs_pearson_autocorr": 0.9,
        },
    }
    if qp is not None:
        metrics["quantile_portfolio"] = qp
    return {
        "ok": True, "split": "train", "date_range": ["2020-01-01", "2022-12-31"],
        "label_col": "label_20d_close_to_close", "timing_ms": {"total_ms": 1000},
        "metrics": metrics,
    }


class TestServiceWritesTopLevel:
    def test_turnover_written_both_levels(self):
        out = _engine_result_to_legacy(_raw({
            "avg_daily_side_turnover": 0.31,
            "avg_rebalance_side_turnover": 0.42,
            "depth_curve": [],
        }))
        # 顶层（harness/MCP 读这里）
        assert out["avg_daily_side_turnover"] == 0.31
        assert out["avg_rebalance_side_turnover"] == 0.42
        # 嵌套（向后兼容）
        assert out["quantile_portfolio"]["avg_daily_side_turnover"] == 0.31
        assert out["quantile_portfolio"]["avg_rebalance_side_turnover"] == 0.42

    def test_turnover_absent_when_qp_missing(self):
        out = _engine_result_to_legacy(_raw(None))
        assert "avg_daily_side_turnover" not in out
        assert "avg_rebalance_side_turnover" not in out

    def test_none_values_not_injected(self):
        """qp 存在但换手为 None 时不得写 None 键（避免下游误判为"有值"）。"""
        out = _engine_result_to_legacy(_raw({
            "avg_daily_side_turnover": None,
            "avg_rebalance_side_turnover": None,
            "depth_curve": [],
        }))
        assert "avg_daily_side_turnover" not in out
        assert "quantile_portfolio" not in out or "avg_daily_side_turnover" not in out["quantile_portfolio"]


class TestHarnessExtract:
    def test_extract_reads_top_level(self):
        hm = _load_harness_mine()
        got = hm._extract({
            "summary": {"ic": 0.06, "icir": 0.7, "factor_coverage": 0.95,
                        "cs_pearson_autocorr": 0.9, "n_days": 700},
            "avg_daily_side_turnover": 0.31,
            "avg_rebalance_side_turnover": 0.42,
        })
        assert got["turnover_daily"] == 0.31
        assert got["turnover_rebalance"] == 0.42

    def test_extract_falls_back_to_nested(self):
        """service 未修复/旧响应只有嵌套层时仍能取到（防单边回归）。"""
        hm = _load_harness_mine()
        got = hm._extract({
            "summary": {"ic": 0.06, "icir": 0.7},
            "quantile_portfolio": {
                "avg_daily_side_turnover": 0.31,
                "avg_rebalance_side_turnover": 0.42,
            },
        })
        assert got["turnover_daily"] == 0.31
        assert got["turnover_rebalance"] == 0.42

    def test_extract_zero_turnover_is_not_treated_as_missing(self):
        """0.0 是合法换手值，不能被 `or` 兜底吞掉。"""
        hm = _load_harness_mine()
        got = hm._extract({
            "summary": {},
            "avg_rebalance_side_turnover": 0.0,
            "quantile_portfolio": {"avg_rebalance_side_turnover": 0.42},
        })
        assert got["turnover_rebalance"] == 0.0


class TestHarnessDefaultsToFullEval:
    def test_lite_disabled_by_default(self, monkeypatch):
        """harness 直驱必须默认单段全量：lite 两段式在规则不过时无 quantile_portfolio
        → 换手不可得 → 换手门失败信号与"没测换手"混同。

        2026-12-05 修缺陷 DJ：这个默认值只在 **CLI 入口**（`_apply_cli_eval_defaults`）
        生效，import 模块不再改全局 env —— 否则任何 import 方（含测试）的评估口径
        会被静默改成单段。
        """
        import os

        monkeypatch.delenv("ALPHA_EVAL_LITE", raising=False)
        hm = _load_harness_mine()
        assert os.environ.get("ALPHA_EVAL_LITE") is None   # import 零副作用
        hm._apply_cli_eval_defaults()
        assert os.environ.get("ALPHA_EVAL_LITE") == "0"
        # setdefault 是普通 os.environ 写入，monkeypatch.delenv 撤不掉它；
        # 再 setenv 一次把该键纳入 monkeypatch 的复原范围（原状态=不存在 → 退出时删除），
        # 否则 ALPHA_EVAL_LITE=0 会泄漏给后续用例（实测让 test_turnover_prescreen 全红）。
        monkeypatch.setenv("ALPHA_EVAL_LITE", "0")

    def test_explicit_override_preserved(self, monkeypatch):
        """显式设置不被 setdefault 覆盖（确实要省算力时可退回 lite）。"""
        import os

        monkeypatch.setenv("ALPHA_EVAL_LITE", "1")
        hm = _load_harness_mine()
        hm._apply_cli_eval_defaults()
        assert os.environ.get("ALPHA_EVAL_LITE") == "1"


class TestFlagsUseRealTurnover:
    """`harness_mine._flags` 的换手判据。

    2026-12-05：换手门默认已禁用（`enforce_turnover_gate=False`、
    `turnover_gate_limit=inf`，2026-10-26 ML 终局口径），`_flags` 已改为**按开关分支**
    （此前无条件判，与 `delivery_checker` 不一致，且会印出 `turnover>inf`）。
    因此「超门要报 fail」「换手未知要 fail」这两条机制断言必须显式给一个**开了门**的 spec；
    同时补一条默认口径（门禁用）下不报换手门的断言，锁住当前交付真值。

    2026-12-09（缺陷 GT）：判据读数改回**日频** `turnover_daily`（= 
    `avg_daily_side_turnover`），因为门槛分档表是日频刻度；`turnover_rebalance`
    （每次调仓，实测为日频的 2.8 倍中位）只作诊断，不再参与判定。
    """

    @staticmethod
    def _gated_spec(limit: float = 0.8) -> dict:
        spec = effective_research_spec("technical_monthly")
        spec["delivery_policy"]["candidate"]["enforce_turnover_gate"] = True
        spec["delivery_policy"]["candidate"]["max_avg_daily_side_turnover"] = limit
        return spec

    def test_flags_pass_turnover_when_value_present(self):
        """换手有值且在门内 → 不再报 turnover 门。"""
        hm = _load_harness_mine()
        row = {"ic": 0.08, "icir": 0.9, "coverage": 0.95,
               "cs_autocorr": 0.95, "turnover_daily": 0.10}
        fails = hm._flags("technical_monthly", row, self._gated_spec())
        assert not any("turnover" in f for f in fails), fails

    def test_flags_fail_turnover_above_limit(self):
        hm = _load_harness_mine()
        row = {"ic": 0.08, "icir": 0.9, "coverage": 0.95,
               "cs_autocorr": 0.95, "turnover_daily": 5.0}
        fails = hm._flags("technical_monthly", row, self._gated_spec())
        assert any(f.startswith("avg_daily_side_turnover>") for f in fails), fails
        # 文案里不得出现 inf 魔法值
        assert not any("inf" in f for f in fails), fails

    def test_flags_ignore_rebalance_only_metric(self):
        """只有每次调仓口径时按「未知」保守拒绝，不拿它当分子（缺陷 GT）。

        `turnover_rebalance=0.05` 在门内（0.8）——若判据把它当日频读，这里会是 pass；
        实测仍 fail ⇒ 证明判定读的确实是 `turnover_daily`。
        """
        hm = _load_harness_mine()
        row = {"ic": 0.08, "icir": 0.9, "coverage": 0.95,
               "cs_autocorr": 0.95, "turnover_rebalance": 0.05}
        fails = hm._flags("technical_monthly", row, self._gated_spec())
        assert any(f.startswith("avg_daily_side_turnover>") for f in fails), fails

    def test_flags_still_fail_when_turnover_unknown(self):
        """取不到换手时仍应 fail（保守：不能把"未验证"当"通过"）。"""
        hm = _load_harness_mine()
        row = {"ic": 0.08, "icir": 0.9, "coverage": 0.95,
               "cs_autocorr": 0.95, "turnover_daily": None}
        fails = hm._flags("technical_monthly", row, self._gated_spec())
        assert any(f.startswith("avg_daily_side_turnover>") for f in fails), fails

    def test_flags_skip_turnover_when_gate_disabled(self):
        """默认口径（门禁用）：超门/未知都不报换手门，且不留 `turnover>inf` 这种文案。"""
        hm = _load_harness_mine()
        base = {"ic": 0.08, "icir": 0.9, "coverage": 0.95, "cs_autocorr": 0.95}
        for turn in (5.0, None):
            fails = hm._flags("technical_monthly", {**base, "turnover_daily": turn})
            assert not any("turnover" in f for f in fails), (turn, fails)
