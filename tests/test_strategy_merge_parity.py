"""缺陷 KE（docs §70.180）：同一个策略名在两个入口必须是同一条策略。

修前两半对称地错着：

* **对比页表达不了**：`CompareRequest` 缺 `industry_cap` / `analyze` / `long_short` /
  `short_n` / `short_cost_rate` / `industry_neutral` 六个字段，pydantic v2 默认
  `extra="ignore"` ⇒ 请求体里写着 `long_short=true` 也被**静默丢弃**（实测四个旋钼
  在 `/backtest` 上改净值 8.3e-02~3.6e-01，在 `/backtest/compare` 上 **0.000e+00**，
  零告警）。
* **单策略页丢策略定义**：`_merge_strategy_params`（唯一合并规则）不含 `industry_cap`，
  而 `/backtest` 只读 `req.industry_cap`、对比页读 `strat.get("industry_cap")`
  ⇒ 内置策略 `冷门+行业分散`（定义就是 `industry_cap=1`）在两个入口跑出两套读数
  （实测 nav 末值 1.50 vs 1.32；显式传 cap=1 到 `/backtest` 才回到 1.32）。

验收口径是**纪律 59/115**：生效值只算一次、同一请求两个入口不许给出两条读数。
"""
from __future__ import annotations

import io
import re

import pytest

from backend.routers import backtest as bt


def _src() -> str:
    path = bt.__file__
    return io.open(path, encoding="utf-8").read()


def _compare_req(**kw):
    return bt.CompareRequest(start="2025-06-02", end="2025-08-29", **kw)


# ── 一、合并规则只许有一份（纪律 66） ────────────────────────────────────


def test_merge_rule_carries_industry_cap_and_requests_win():
    strat = {"industry_cap": 1}
    merged = bt._merge_strategy_params(_compare_req(), strat)
    assert merged["industry_cap"] == 1, "策略表定义的行业上限没有进合并结果"

    merged = bt._merge_strategy_params(_compare_req(industry_cap=3), strat)
    assert merged["industry_cap"] == 3, "请求显式值必须压过策略表（请求 > 策略表）"

    merged = bt._merge_strategy_params(_compare_req(), {})
    assert merged["industry_cap"] is None, "两边都没有时必须是 None（= 不过滤）"


def test_merge_rule_covers_every_knob_the_two_routes_used_to_read_separately():
    """修前 `/backtest` 读 `req.*`、对比页读 `strat.get(*)` —— 这 7 个键必须都在合并表里。"""
    merged = bt._merge_strategy_params(_compare_req(), {})
    for name in ("long_short", "short_n", "short_cost_rate", "industry_neutral",
                 "industry_cap", "adx_filter", "min_score"):
        assert name in merged, name


def test_strategy_supplied_ignores_merge_fallbacks():
    """`_strategy_supplied` 只报**真写在策略表里**的键。

    合并规则的兜底默认（`long_short=False` 之类）不是「策略表定义」，把它记成
    `forced` 会让每个策略都凭空多出四条改写说明（纪律 134：默认与显式要能区分）。
    """
    req = _compare_req()
    merged = bt._merge_strategy_params(req, {})
    assert bt._strategy_supplied(req, merged, {}) == {}

    merged = bt._merge_strategy_params(req, {"industry_cap": 1})
    assert bt._strategy_supplied(req, merged, {"industry_cap": 1}) == {"industry_cap": 1}

    # 请求显式设了值就与策略表一致，不需要解释
    req2 = _compare_req(industry_cap=1)
    merged2 = bt._merge_strategy_params(req2, {"industry_cap": 1})
    assert bt._strategy_supplied(req2, merged2, {"industry_cap": 1}) == {}


def test_caliber_reports_strategy_supplied_values_as_forced():
    req = _compare_req()
    merged = bt._merge_strategy_params(req, {"industry_cap": 1, "long_short": True})
    overrides = bt._strategy_supplied(req, merged, {"industry_cap": 1, "long_short": True})
    cal = bt._backtest_caliber(
        req, universe=req.universe, leg="stock",
        overrides=overrides,
        override_reasons={k: bt._STRATEGY_TABLE_NOTE for k in overrides},
        branch="vector",
    )
    # 请求侧是 null（没设），生效值是策略表给的 —— 画像必须说出这件事，
    # 否则 `rules.long_short=None` 与 `branch="vector"` 并排出现就是自相矛盾。
    assert cal["rules"]["long_short"]["value"] is True
    assert cal["forced"]["long_short"]["requested"] is None
    assert cal["forced"]["long_short"]["applied"] is True
    assert cal["forced"]["long_short"]["reason"] == bt._STRATEGY_TABLE_NOTE
    assert cal["forced"]["industry_cap"]["applied"] == 1


# ── 二、六个旋钮必须在两个请求模型里都有字段（缺字段 = 静默丢弃） ──────────


@pytest.mark.parametrize("name", ["industry_cap", "industry_neutral", "long_short",
                                  "short_n", "short_cost_rate", "analyze"])
def test_both_request_models_declare_the_six_knobs(name):
    assert name in bt.CompareRequest.model_fields, f"CompareRequest 缺 {name}"
    assert name in bt.BacktestRequest.model_fields, f"BacktestRequest 缺 {name}"


def test_compare_request_is_not_extra_ignore_for_engine_fields():
    """引擎旋钮全集必须被请求模型覆盖（`engine_only` 是探测器，不是修复）。"""
    missing = {n for n in bt._ENGINE_FIELDS
               if n not in bt.ENGINE_ROUTE_EXCLUDED
               and n not in bt.CompareRequest.model_fields}
    assert not missing, f"对比页请求模型仍缺引擎旋钮: {sorted(missing)}"


# ── 三、调用点结构守卫：三个入口都读同一个生效值（纪律 59/61） ──────────────


def test_backtest_route_reads_one_effective_industry_cap():
    src = _src()
    assert 'out["industry_cap"] = (req.industry_cap if req.industry_cap is not None' in src
    # 三处消费点都必须走 `eff_industry_cap`，不许再出现 `req.industry_cap` 的裸读
    assert src.count("industry_cap=eff_industry_cap") == 2  # 引擎实参 + 存档
    assert "if (eff_industry_cap or industry_neutral or req.risk_neutral) else None" in src
    # `/backtest` 的 ETF 前置拒绝也看生效值（策略表给的 1 也要拦）
    assert "if is_etf and (\n        eff_industry_cap or industry_neutral or req.risk_neutral" in src


def test_compare_route_passes_merged_knobs_to_engine():
    src = _src()
    assert 'industry_cap=merged["industry_cap"]' in src
    assert 'long_short=bool(merged["long_short"])' in src
    assert 'industry_neutral=bool(merged["industry_neutral"])' in src
    assert "analyze=req.analyze" in src
    # 对比页的支路判定与 unsupported 也必须读合并值（否则画像与引擎各说一套）。
    # 全文件只允许两处读策略表的 `long_short`：合并规则自己，以及 `/signals`
    # 那条链路（它的请求模型是另一套字段，见 `SignalsRequest`，不走本合并规则）。
    # 回测/对比/报告三个入口再各读一次就是第二份合并规则（纪律 66）。
    assert src.count('strat.get("long_short", False)') == 2
    assert 'bool(_strat.get("long_short", False))' in src
    assert src.count('else strat.get("industry_cap"))') == 1


def test_quantstats_route_reads_merged_industry_cap():
    src = _src()
    assert 'industry_cap=merged["industry_cap"],' in src
    assert "req.industry_cap or merged[\"industry_neutral\"]" not in src


def test_compare_archive_records_per_strategy_effectives():
    assert "effectives.append({" in _src()
    assert '"effectives": effectives' in _src()
