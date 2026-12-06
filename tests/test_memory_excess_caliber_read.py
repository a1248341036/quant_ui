"""回归：研究总结「年化超额」一列的读侧口径（缺陷 GO，docs §70.116）。

缺陷形态：写侧从 DH（§70.111）起就给规范键补 `*_source`，但存量记录没有标签，
而**读侧**（表格单元格 + CSV 导出各一份手写回落链
`?? long_group_annual_excess_return`）把「毛值十分组」和「引擎组合净值」渲染成
同一格数字；服务端排序链按登记表 COALESCE 混排。⇒ 显示与排序是两套口径，
且用户无法从界面知道这一格是谁。

修法：读侧统一走 `annotate_metric_calibers`（按 `EXCESS_CALIBERS` /
`RETURN_CALIBERS` 登记表补齐规范键 + 来源标签 + 退化读数 flag），前端只读规范键。

本文件锁三件事：
1. 登记表顺序即优先级，且 `0.0` 是合法读数（AGENTS 红线 2）；
2. 存量「有值无标签」只能标 `unknown`，不得凭空猜成某个口径；
3. 退化读数（|值| > `METRIC_SANITY_ABS_MAX`）只打 flag、不改值。
"""

from __future__ import annotations

import pytest

from alphaagent.factor.mining.memory.constants import (
    EXCESS_CALIBERS,
    METRIC_SANITY_ABS_MAX,
    RETURN_CALIBERS,
)
from alphaagent.factor.mining.memory.schema import (
    SchemaMixin,
    annotate_metric_calibers,
)

CANON = "annualized_excess_return"
LONG_GROUP = "long_group_annual_excess_return"


# ── 1. 登记表形状 ────────────────────────────────────────────────────────────


def test_registry_order_is_priority():
    """顺序即优先级：engine_gate 必须最靠前（交付门禁/实盘名单用的那一档）。"""
    assert [label for _key, label, _note in EXCESS_CALIBERS][0] == "engine_gate"
    assert [label for _key, label, _note in EXCESS_CALIBERS][-1] == "long_group"
    assert [label for _key, label, _note in RETURN_CALIBERS][0] == "engine_gate"
    # 登记表每项都是 (键, 标签, 语义)，语义非空——前端悬停文案的后端半份
    for table in (EXCESS_CALIBERS, RETURN_CALIBERS):
        for key, label, note in table:
            assert key and label and note and label != key


# ── 2. 补齐：显式键 → 规范键 + 来源 ──────────────────────────────────────────


def test_fills_canonical_from_engine_gate_first():
    metrics = {
        "excess_annual_engine_gate": 0.123,
        "excess_annual_quantile_top_group": 0.231,
        LONG_GROUP: 0.28,
    }
    out = annotate_metric_calibers(metrics)
    assert out[CANON] == pytest.approx(0.123)
    assert out[f"{CANON}_source"] == "engine_gate"


def test_fills_canonical_from_long_group_when_only_source():
    """存量 486 条就是这一形态：只有毛值口径，此前被前端回落链渲染成「年化超额」。"""
    out = annotate_metric_calibers({LONG_GROUP: 0.36})
    assert out[CANON] == pytest.approx(0.36)
    assert out[f"{CANON}_source"] == "long_group"  # 有标签，但标签是「毛值」不是「组合」


def test_return_caliber_same_path():
    out = annotate_metric_calibers(
        {"annualized_return_quantile_top_group": 0.41, "annualized_return_engine_gate": None}
    )
    assert out["annualized_return"] == pytest.approx(0.41)
    assert out["annualized_return_source"] == "quantile_top_group"


# ── 3. 红线 2：0.0 是读数，不是缺值 ─────────────────────────────────────────


def test_zero_canonical_is_a_value_not_missing():
    """规范键 0.0 + 毛值 0.36 ⇒ 必须保留 0.0（AGENTS 红线 2：`or` 会吃掉 0.0）。"""
    out = annotate_metric_calibers({CANON: 0.0, f"{CANON}_source": "engine_gate", LONG_GROUP: 0.36})
    assert out[CANON] == 0.0
    assert out[f"{CANON}_source"] == "engine_gate"


def test_zero_explicit_key_is_a_value():
    """显式键 0.0 参与补齐时同样不能被跳过。"""
    out = annotate_metric_calibers({"excess_annual_topn_portfolio": 0.0})
    assert out[CANON] == 0.0
    assert out[f"{CANON}_source"] == "topn_portfolio"


def test_none_means_missing():
    """None 才代表该来源没给：落到下一个非 None 来源。"""
    out = annotate_metric_calibers(
        {"excess_annual_engine_gate": None, "excess_annual_quantile_top_group": -0.05}
    )
    assert out[CANON] == pytest.approx(-0.05)
    assert out[f"{CANON}_source"] == "quantile_top_group"


# ── 4. 存量「有值无标签」只能标 unknown ─────────────────────────────────────


def test_legacy_value_without_source_labelled_unknown():
    out = annotate_metric_calibers({CANON: 0.21})
    assert out[CANON] == pytest.approx(0.21)
    assert out[f"{CANON}_source"] == "unknown"  # 不反推、不冒充 engine_gate


def test_known_source_passes_through_untouched():
    metrics = {CANON: 0.21, f"{CANON}_source": "payload", "ic": 0.03}
    out = annotate_metric_calibers(metrics)
    assert out[f"{CANON}_source"] == "payload"
    assert out["ic"] == 0.03


# ── 5. 退化读数：只打 flag，不改值 ─────────────────────────────────────────


def test_outlier_flagged_not_clipped():
    out = annotate_metric_calibers({"excess_annual_engine_gate": 24.0})
    assert out[CANON] == pytest.approx(24.0)  # 值原样保留
    assert out[f"{CANON}_flag"] == "outlier"


def test_boundary_value_not_flagged():
    out = annotate_metric_calibers({"excess_annual_engine_gate": METRIC_SANITY_ABS_MAX})
    assert f"{CANON}_flag" not in out  # 恰好等于界限不算越界


def test_no_flag_for_normal_value():
    out = annotate_metric_calibers({"excess_annual_engine_gate": -0.18})
    assert f"{CANON}_flag" not in out


def test_existing_flag_not_overwritten():
    """写侧已标的 flag（例如人工复核结论）必须保住：用 setdefault 而不是赋值。"""
    out = annotate_metric_calibers(
        {"excess_annual_engine_gate": 12.0, f"{CANON}_flag": "reviewed"}
    )
    assert out[f"{CANON}_flag"] == "reviewed"


# ── 6. 空输入 ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [None, {}, "not-a-dict", []])
def test_empty_or_invalid_input_does_not_raise(bad):
    out = annotate_metric_calibers(bad)
    assert isinstance(out, dict)
    if bad is None or not isinstance(bad, dict):
        assert out == {}  # 非 dict 输入不生成任何键
    else:
        assert CANON not in out  # 空 dict 不会凭空补键


# ── 7. 写侧 / 读侧同表（口径不同源就会漂）──────────────────────────────────


def test_every_registry_key_reads_back_as_its_own_label():
    """登记表里的每个显式键，读侧都必须认成它自己的标签（新增来源无法被这一层吞掉）。"""
    for table in (EXCESS_CALIBERS, RETURN_CALIBERS):
        for key, label, _note in table:
            canonical = (
                CANON if (key, label, _note) in EXCESS_CALIBERS else "annualized_return"
            )
            out = annotate_metric_calibers({key: 0.07})
            assert out[canonical] == pytest.approx(0.07)
            assert out[f"{canonical}_source"] == label


def test_compact_metrics_whitelist_covers_registry():
    """落库白名单必须覆盖登记表全量：漏一个键，那一档口径就永远读不回来。"""
    compact = SchemaMixin._compact_metrics
    payload: dict = {}
    for table in (EXCESS_CALIBERS, RETURN_CALIBERS):
        for key, _label, _note in table:
            payload[key] = 0.01
    payload[f"{CANON}_source"] = "engine_gate"
    payload[f"{CANON}_flag"] = "outlier"
    out = compact(payload)
    for table in (EXCESS_CALIBERS, RETURN_CALIBERS):
        for key, _label, _note in table:
            assert key in out, f"白名单漏了登记表键 {key}"
    # 字符串类元数据不能被 `_safe_float` 过滤掉
    assert out[f"{CANON}_source"] == "engine_gate"
    assert out[f"{CANON}_flag"] == "outlier"


def test_flatten_prefers_engine_gate_over_quantile():
    """嵌套插件 dict → 扁平：规范键落在「可交易组合净值」那一档，不是十分位组内。"""
    flat = SchemaMixin._flatten_backtest_metrics(
        {},
        {
            "quantile_portfolio": {"top_group_annualized_excess_return": 0.31},
            "engine_backtest": {"metrics": {"annualized_excess_return": 0.12}},
        },
    )
    assert flat["excess_annual_quantile_top_group"] == pytest.approx(0.31)
    assert flat["excess_annual_engine_gate"] == pytest.approx(0.12)
    assert flat[CANON] == pytest.approx(0.12)
    assert flat[f"{CANON}_source"] == "engine_gate"


def test_flatten_keeps_payload_value_but_labels_it():
    """payload 自带的规范值不覆盖（上游可能比我们更准），但要补标签。"""
    flat = SchemaMixin._flatten_backtest_metrics(
        {CANON: 0.20}, {"topn_portfolio": {"annualized_excess_return": 0.05}}
    )
    assert flat[CANON] == pytest.approx(0.20)
    assert flat[f"{CANON}_source"] == "payload"
