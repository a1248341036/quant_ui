"""换手两个量的口径标签必须能被读到（缺陷 LB，§70.199）。

背景：缺陷 GQ（§70.119）把 `annual_turnover` 拆成「年化规范键 + 日频旧键」两张登记表，
KZ（§70.197）给存量 1,817 条补了 `annual_turnover_source=legacy_daily` +
`annual_turnover_flag=daily_caliber`，LA（§70.198）又补齐了四个派生列。换手仍然是**半交付**：

| 消费面 | 修复前 |
|---|---|
| DB 扁平键 | ✅ `annual_turnover` + `_source` + `_flag`（1,817 条）+ `daily_side_turnover` |
| 服务端排序 | ✅ `advisory._RECENT_SORT_EXPRS` 按两张登记表 COALESCE |
| 研究总结列 | ✅ 读 `annual_turnover` + `_source` + `_flag`（KZ 之后能标「日频旧」） |
| **API `caliber`** | ❌ 只有口径块的 `avg_daily_side_turnover`，存量 1,817 条**0 命中** |
| **记忆层读侧标注** | ❌ `annotate_metric_calibers` 只循环超额/年化两张表，换手两张表**一张没接** |
| **因子库展示/导出** | ❌ 「日单边换手」只读 `portfolio_by_segment.avg_daily_side_turnover`（库内 0 条有值） |

标注缺口是真实风险而不只是洁癖：排序按登记表 COALESCE，显示只读规范键 ⇒ 只要某条记录
带显式键（`annual_turnover_quantile_top_group`）而规范键为空，就会出现「按这一列排序把它
排上去了、格子里却是空的」。本文件锁五件事：

1. `caliber` 结构锁：两个换手量的值 / 标签 / 标记键都在（缺标签时 None，不猜）；
2. 存量形状（扁平 `annual_turnover` + `legacy_daily` + `daily_caliber`）⇒ 年化列读得到值，
   日频列也读得到值（GQ 的键语义：被标成日频的 `annual_turnover` 就是日频事实）；
3. **单位守卫**：没有 `daily_caliber` 标记的年化值**不许**回落到日频列（差 244/持有天数 倍）；
4. 记忆层标注按登记表补规范键，且日频列同样带标记守卫；
5. 前端两个读面（因子库说明 + CSV 列）逐个 grep 到命中（纪律 205 的四个消费面）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaagent.factor.mining.memory.constants import (
    DAILY_TURNOVER_CALIBERS,
    TURNOVER_CALIBERS,
    TURNOVER_LEGACY_DAILY_FLAG,
)
from alphaagent.factor.mining.memory.schema import annotate_metric_calibers
from backend.alphaagent_service import _portfolio_view

ROOT = Path(__file__).resolve().parents[1]
LIB_VUE = ROOT / "static" / "src" / "components" / "alphaagent" / "FactorLibrary.vue"

CALIBER_KEYS = (
    "annual_turnover",
    "annual_turnover_source",
    "annual_turnover_flag",
    "daily_side_turnover",
    "daily_side_turnover_source",
)


def _legacy_metrics(**overrides):
    """存量形状：KZ 补过标签的那 1,817 条记录（值是日频单边换手）。"""
    metrics = {
        "annual_turnover": 0.3301,
        "annual_turnover_source": "legacy_daily",
        "annual_turnover_flag": TURNOVER_LEGACY_DAILY_FLAG,
        "daily_side_turnover": 0.3301,
    }
    metrics.update(overrides)
    return metrics


# ── 1. 结构锁：两个换手量的值 / 标签 / 标记都在 caliber 上 ──────────────


def test_turnover_keys_exist_in_caliber_and_top_level():
    pv = _portfolio_view(_legacy_metrics())
    for key in CALIBER_KEYS:
        assert key in pv["caliber"], f"caliber 缺 {key}"
    # 视图顶层摊平是前端 `metricCaliber(metrics, ...)` 的读法
    for key in CALIBER_KEYS:
        assert key in pv, f"视图顶层缺 {key}"


def test_caliber_does_not_replace_the_leg_avg_daily_side_turnover():
    """`avg_daily_side_turnover` 保留原义（该口径块的换手），不被扁平那一对顶掉。"""
    pv = _portfolio_view(_legacy_metrics())
    assert pv["avg_daily_side_turnover"] is None
    assert pv["avg_daily_side_turnover_source"] is None


# ── 2. 存量形状：年化列读得到值 + 「日频旧」标记，日频列也读得到 ────────


def test_legacy_record_reads_value_label_and_flag():
    pv = _portfolio_view(_legacy_metrics())
    assert pv["annual_turnover"] == pytest.approx(0.3301)
    assert pv["annual_turnover_source"] == "legacy_daily"
    assert pv["annual_turnover_flag"] == TURNOVER_LEGACY_DAILY_FLAG


def test_legacy_record_fills_daily_side_turnover_from_flagged_annual():
    """GQ 的键语义：被标成 `daily_caliber` 的 `annual_turnover` **就是**日频事实。"""
    metrics = _legacy_metrics()
    metrics.pop("daily_side_turnover")
    pv = _portfolio_view(metrics)
    assert pv["daily_side_turnover"] == pytest.approx(0.3301)
    assert pv["daily_side_turnover_source"] == "legacy_daily"


# ── 3. 单位守卫：没标记的年化值不许落到日频列 ─────────────────────────


def test_explicit_annual_value_is_not_copied_into_daily_column():
    """显式年化键（真年换手，如 12.5 倍/年）**不许**被当日频值读——差 244/持有天数 倍。"""
    metrics = {
        "annual_turnover_quantile_top_group": 12.5,
        "annual_turnover": 12.5,
        "annual_turnover_source": "quantile_top_group",
    }
    pv = _portfolio_view(metrics)
    assert pv["annual_turnover"] == pytest.approx(12.5)
    assert pv["daily_side_turnover"] is None, "年化值被当成日频值 = 单位错 49 倍（GQ 的反面）"
    assert pv["daily_side_turnover_source"] is None


def test_plain_annual_without_flag_is_not_copied_into_daily_column():
    """只有值、没有任何标记 ⇒ 日频列留空（不猜，纪律 204）。"""
    pv = _portfolio_view({"annual_turnover": 0.42})
    assert pv["annual_turnover"] == pytest.approx(0.42)
    assert pv["annual_turnover_source"] is None
    assert pv["daily_side_turnover"] is None


# ── 4. 显式年化键：按登记表点名取，标签跟着走 ──────────────────────────


def test_explicit_register_key_wins_over_flat_canonical():
    key, label, _note = TURNOVER_CALIBERS[0]
    pv = _portfolio_view({key: 9.25})
    assert pv["annual_turnover"] == pytest.approx(9.25)
    assert pv["annual_turnover_source"] == label


def test_zero_turnover_is_a_valid_reading():
    """0.0 是有效读数（红线 2：不许被 `or` 吃掉）。"""
    pv = _portfolio_view(_legacy_metrics(annual_turnover=0.0, daily_side_turnover=0.0))
    assert pv["annual_turnover"] == pytest.approx(0.0)
    assert pv["daily_side_turnover"] == pytest.approx(0.0)


# ── 5. 记忆层读侧标注：按登记表补齐，日频列带标记守卫 ──────────────────


def test_annotate_fills_canonical_from_explicit_register_key():
    key, label, _note = TURNOVER_CALIBERS[0]
    out = annotate_metric_calibers({key: 11.0})
    assert out["annual_turnover"] == pytest.approx(11.0)
    assert out["annual_turnover_source"] == label


def test_annotate_keeps_legacy_label_and_fills_daily_column():
    out = annotate_metric_calibers(
        {
            "annual_turnover": 0.25,
            "annual_turnover_source": "legacy_daily",
            "annual_turnover_flag": TURNOVER_LEGACY_DAILY_FLAG,
        }
    )
    assert out["annual_turnover_source"] == "legacy_daily"
    daily_key, _daily_label, _note = DAILY_TURNOVER_CALIBERS[0]
    assert out[daily_key] == pytest.approx(0.25)
    # 标签跟着**值的真实来源**走：这个 0.25 来自被标成日频的存量键，不是十分位组内那一腿
    # ——写成 `quantile_top_group` 会把「日频旧值」伪装成正规口径（纪律 199）。
    assert out[f"{daily_key}_source"] == "legacy_daily"


def test_annotate_does_not_fill_daily_column_without_legacy_flag():
    """标注面的同一条单位守卫：无 `daily_caliber` 标记 ⇒ 日频列不许被年化值填。"""
    out = annotate_metric_calibers({"annual_turnover": 12.5, "annual_turnover_source": "quantile_top_group"})
    assert out.get("daily_side_turnover") is None


def test_annotate_does_not_overwrite_existing_daily_value():
    out = annotate_metric_calibers({"daily_side_turnover": 0.18, "daily_side_turnover_source": "quantile_top_group"})
    assert out["daily_side_turnover"] == pytest.approx(0.18)
    assert out["daily_side_turnover_source"] == "quantile_top_group"


def test_annotate_leaves_absent_turnover_absent():
    out = annotate_metric_calibers({"annualized_return": 0.2})
    assert out.get("annual_turnover") is None
    assert out.get("daily_side_turnover") is None


# ── 6. 前端读面：因子库说明 + CSV 列 ────────────────────────────────────


def test_library_note_shows_turnover_and_legacy_flag():
    src = LIB_VUE.read_text(encoding="utf-8")
    assert "metricCaliber(d.metrics, 'annual_turnover')" in src, "因子库说明没有读组合年换手"
    assert "annual_turnover_flag === 'daily_caliber'" in src, "因子库没有把「日频旧」标出来"


def test_library_csv_exports_turnover_and_caliber():
    src = LIB_VUE.read_text(encoding="utf-8")
    assert "'组合年换手'" in src, "因子库 CSV 缺「组合年换手」列"
    assert "'换手口径'" in src, "因子库 CSV 缺「换手口径」列"
    assert "日频旧(不可按年读)" in src, "因子库 CSV 没有把日频旧值写成可见文字"
