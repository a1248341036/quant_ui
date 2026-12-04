"""可成交域深度门（缺陷 O 修复）回归测试。

背景：`quantile_portfolio` 每次全量评估都会算 `depth_curve_tradable`（先按引擎同源
规则收窄候选池，再算每期 k 只等权组合的净超额），但判定层长期不消费该字段。
实测 132 个已回测因子：`trad_k5` 对 `engine_gate.excess_annual>0` 的 AUC=0.739
（`ic` 仅 0.415），Spearman ρ=+0.470（p=1.3e-08）。以 `> 0` 为门槛后，152 个存量
候选的通过数从 124 降到 53，命中率从 29%（= 全池基准）升到 52%。

本测试锁死三件事：
1. 规则只编译进生产深度曲线的档位（train_screen），lite/turnover 不受影响；
2. `on_missing="skip"` 的缺失语义（缺 depth 判通过、expected 非法仍判失败）；
3. 配置三件套（默认值 / 覆盖生效 / None 关闭）。
"""

from __future__ import annotations

import pytest

from alphaagent.factor.evaluation.defaults import DEFAULT_EVALUATION_POLICY
from alphaagent.factor.evaluation.profile import resolve_profiles
from alphaagent.factor.evaluation.rules import evaluate_rules, metric_at

_DEPTH_PATH = "quantile_portfolio.tradable_depth_excess.k5"


def _metrics(*, k5=0.05, ic=0.05, icir=0.5, coverage=0.9):
    """构造规则可读的最小 metrics；k5=None 表示该 profile 未生产深度曲线。"""
    out = {
        "cross_sectional_core": {"ic": ic, "icir": icir, "factor_coverage": coverage},
    }
    if k5 is not None:
        out["quantile_portfolio"] = {"tradable_depth_excess": {"k5": k5}}
    return out


def _depth_rule(profile):
    return [r for r in profile.rules if r["metric"] == _DEPTH_PATH]


# ── 1. 规则编译范围 ───────────────────────────────────────────────────────

def test_train_screen_compiles_depth_rule():
    profiles = resolve_profiles(None)
    rules = profiles["train_screen"].rules
    assert len(rules) == 4
    depth = _depth_rule(profiles["train_screen"])
    assert len(depth) == 1
    assert depth[0]["op"] == "gte"
    assert depth[0]["on_missing"] == "skip"


@pytest.mark.parametrize("profile_id", ["train_screen_lite", "train_screen_turnover"])
def test_throughput_profiles_have_no_depth_rule(profile_id):
    """这两档刻意关掉深度曲线（depth_ks=[] / tradable_domain=False）以保吞吐。"""
    profiles = resolve_profiles(None)
    assert _depth_rule(profiles[profile_id]) == []


def test_lite_keeps_exactly_three_rules():
    profiles = resolve_profiles(None)
    paths = [r["metric"] for r in profiles["train_screen_lite"].rules]
    assert paths == [
        "cross_sectional_core.ic",
        "cross_sectional_core.icir",
        "cross_sectional_core.factor_coverage",
    ]


# ── 2. 配置三件套 ─────────────────────────────────────────────────────────

def test_default_value_is_zero():
    assert DEFAULT_EVALUATION_POLICY["min_tradable_depth5_excess"] == 0.0
    profiles = resolve_profiles(None)
    assert _depth_rule(profiles["train_screen"])[0]["value"] == 0.0


def test_spec_override_takes_effect():
    profiles = resolve_profiles({"evaluation_policy": {"min_tradable_depth5_excess": 0.08}})
    assert _depth_rule(profiles["train_screen"])[0]["value"] == 0.08


def test_spec_none_disables_rule():
    profiles = resolve_profiles({"evaluation_policy": {"min_tradable_depth5_excess": None}})
    assert _depth_rule(profiles["train_screen"]) == []
    assert len(profiles["train_screen"].rules) == 3


# ── 3. on_missing 语义 ────────────────────────────────────────────────────

def test_missing_depth_is_skipped_not_rejected():
    """depth 缺失（透镜异常/profile 未生产）不等于不合格，必须跳过。"""
    profiles = resolve_profiles(None)
    res = evaluate_rules(_metrics(k5=None), profiles["train_screen"].rules)
    depth = [r for r in res if r["metric"] == _DEPTH_PATH][0]
    assert depth["passed"] is True
    assert depth["skipped"] is True
    assert all(r["passed"] for r in res)


def test_nan_depth_is_skipped():
    profiles = resolve_profiles(None)
    res = evaluate_rules(_metrics(k5=float("nan")), profiles["train_screen"].rules)
    depth = [r for r in res if r["metric"] == _DEPTH_PATH][0]
    assert depth["passed"] is True and depth["skipped"] is True


def test_negative_depth_excess_is_rejected():
    profiles = resolve_profiles(None)
    res = evaluate_rules(_metrics(k5=-0.05), profiles["train_screen"].rules)
    depth = [r for r in res if r["metric"] == _DEPTH_PATH][0]
    assert depth["passed"] is False
    assert not depth.get("skipped", False)


def test_zero_depth_excess_passes():
    """门槛是 >=，恰好 0.0 通过。"""
    profiles = resolve_profiles(None)
    res = evaluate_rules(_metrics(k5=0.0), profiles["train_screen"].rules)
    assert [r for r in res if r["metric"] == _DEPTH_PATH][0]["passed"] is True


def test_bad_expected_still_fails_under_skip():
    """skip 只豁免 actual 缺失；expected 写错必须暴露（配置错误不可静默）。"""
    rule = ({"metric": _DEPTH_PATH, "op": "gte", "value": "not-a-number", "on_missing": "skip"},)
    out = evaluate_rules({}, rule)[0]
    assert out["passed"] is False
    assert not out.get("skipped", False)


def test_default_on_missing_is_fail():
    """未显式声明 on_missing 的规则保持历史行为（缺失即失败）。"""
    rule = ({"metric": _DEPTH_PATH, "op": "gte", "value": 0.0},)
    out = evaluate_rules(_metrics(k5=None), rule)[0]
    assert out["passed"] is False
    assert not out.get("skipped", False)


# ── 4. 点分路径解析 ───────────────────────────────────────────────────────

def test_metric_at_walks_nested_dict():
    m = _metrics(k5=0.123)
    assert metric_at(m, _DEPTH_PATH) == pytest.approx(0.123)
    assert metric_at(m, "quantile_portfolio.tradable_depth_excess") == {"k5": pytest.approx(0.123)}
    assert metric_at(m, "quantile_portfolio.nope") is None
    assert metric_at({"quantile_portfolio": 1}, _DEPTH_PATH) is None  # 中间层非 dict
