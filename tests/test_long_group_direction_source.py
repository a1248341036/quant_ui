"""缺陷 KT（docs §70.191）：毛值十分组多头超额的建仓方向必须随读数返回。

`compute_ingest_metrics` 的 eval 区间就是 `train_start ~ val_end`（`IngestPolicy`），
所以 `long_group_annual_excess_return` 的默认方向是**被报告窗口自己的 IC** 定的
（in-sample 选择，与缺陷 KR/KS 同族）。修复不动读数（纪律 90：先标来源），
只做两件事：方向/来源/定号 IC 三个键随读数返回；调用方可显式传 direction 覆盖。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.ingest import compute_ingest_metrics
from alphaagent.factor.metrics import annualized_long_group_excess_return
from alphaagent.factor.metrics import st_mask as st_mask_mod
from alphaagent.factor.types import IngestPolicy

LABEL = "label_1d_open_to_open"
N_DAYS = 24
N_INST = 40  # ≥ annualized_long_group_excess_return 的 min_stocks=30，否则整窗 nan
DIR_KEYS = (
    "long_group_annual_excess_direction",
    "long_group_annual_excess_direction_source",
    "long_group_annual_excess_direction_ic",
)


@pytest.fixture(autouse=True)
def _clean_mask_cache():
    st_mask_mod.clear_cache()
    yield
    st_mask_mod.clear_cache()


def _panel_and_values(label_sign: float) -> tuple[pd.DataFrame, np.ndarray]:
    """24 个交易日 × 20 只：因子值 = 截面等距打分，标签与它同号或反号。

    每日再叠一个**按日独立**的共同收益项，否则多头组每日收益完全相同 ⇒
    被 `annualized_long_group_excess_return` 判成退化序列（返回 NaN）。
    """
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS)
    instruments = [f"{i:06d}.SZ" for i in range(1, N_INST + 1)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    cross = np.tile(np.linspace(-1.0, 1.0, N_INST), N_DAYS)
    day_wave = np.repeat(0.02 * np.sin(np.arange(N_DAYS)), N_INST)
    panel = pd.DataFrame(
        {
            "adj_close": 10.0 + cross,
            LABEL: label_sign * 0.002 * cross + day_wave,
        },
        index=index,
    )
    return panel, cross.astype(np.float32)


def _policy(panel: pd.DataFrame) -> IngestPolicy:
    dates = panel.index.get_level_values("datetime")
    return IngestPolicy(
        train_start=str(dates.min().date()),
        val_end=str(dates.max().date()),
        label_col=LABEL,
    )


def test_default_direction_is_labelled_in_sample():
    """默认仍是窗口自身 IC 定号（读数不变），但方向三件随读数返回。"""
    panel, values = _panel_and_values(+1.0)
    policy = _policy(panel)
    metrics = compute_ingest_metrics(values, panel, policy)

    assert float(metrics["ic"]) > 0.0
    assert set(DIR_KEYS) <= set(metrics)
    assert metrics["long_group_annual_excess_direction"] == 1
    assert metrics["long_group_annual_excess_direction_source"] == "in_sample_ic"
    assert metrics["long_group_annual_excess_direction_ic"] == pytest.approx(float(metrics["ic"]))
    # 读数与该方向直接调用**逐位相同**（默认口径一字未改）
    expected = annualized_long_group_excess_return(
        pd.Series(
            values, index=panel.index, dtype=np.float32
        ),
        panel[LABEL],
        direction=1,
        holding_days=1,
    )
    assert metrics["long_group_annual_excess_return"] == pytest.approx(expected, rel=1e-12)


def test_negative_window_ic_flips_direction_and_reading():
    """窗口 IC 为负 ⇒ 方向 -1（历史行为），来源照旧标 in_sample_ic。"""
    panel, values = _panel_and_values(-1.0)
    policy = _policy(panel)
    metrics = compute_ingest_metrics(values, panel, policy)

    assert float(metrics["ic"]) < 0.0
    assert metrics["long_group_annual_excess_direction"] == -1
    assert metrics["long_group_annual_excess_direction_source"] == "in_sample_ic"
    assert metrics["long_group_annual_excess_direction_ic"] == pytest.approx(float(metrics["ic"]))


def test_explicit_direction_overrides_and_is_labelled():
    """显式覆盖：读数按传入方向算，来源标 override，且不拿窗口 IC 冒充定号统计量。"""
    panel, values = _panel_and_values(+1.0)
    policy = _policy(panel)
    default = compute_ingest_metrics(values, panel, policy)

    overridden = compute_ingest_metrics(values, panel, policy, direction=-1)
    assert overridden["long_group_annual_excess_direction"] == -1
    assert overridden["long_group_annual_excess_direction_source"] == "override"
    assert np.isnan(overridden["long_group_annual_excess_direction_ic"])
    # 真的换了边（不是只改了标签）
    assert overridden["long_group_annual_excess_return"] != pytest.approx(
        default["long_group_annual_excess_return"], rel=1e-9
    )
    # 显式 -1 的读数 == 同一份数据直接按 -1 算（覆盖真的作用在读数上，不只改标签）
    direct = annualized_long_group_excess_return(
        pd.Series(values, index=panel.index, dtype=np.float32),
        panel[LABEL],
        direction=-1,
        holding_days=1,
    )
    assert overridden["long_group_annual_excess_return"] == pytest.approx(direct, rel=1e-12)


def test_direction_source_label_passes_through():
    """调用方可自定义来源名（例如 `train_ic`），用于诚实样本外方向。"""
    panel, values = _panel_and_values(+1.0)
    metrics = compute_ingest_metrics(
        values, panel, _policy(panel), direction=1, direction_source="train_ic"
    )
    assert metrics["long_group_annual_excess_direction_source"] == "train_ic"


def test_persisted_metrics_carry_direction_keys():
    """落库两道门：`_flatten_backtest_metrics` 造键 + `_compact_metrics` 白名单/字符串透传。"""
    from alphaagent.factor.mining.memory.schema import SchemaMixin

    payload = {
        "long_group_annual_excess_return": 0.12,
        "long_group_annual_excess_direction": -1,
        "long_group_annual_excess_direction_source": "in_sample_ic",
        "long_group_annual_excess_direction_ic": -0.041,
    }
    flat = SchemaMixin._flatten_backtest_metrics(dict(payload), {})
    assert flat["annualized_excess_return_source"] == "long_group"
    assert flat["annualized_excess_return_direction_source"] == "in_sample_ic"

    compact = SchemaMixin._compact_metrics(flat)
    assert compact["long_group_annual_excess_direction"] == pytest.approx(-1.0)
    assert compact["long_group_annual_excess_direction_ic"] == pytest.approx(-0.041)
    assert compact["long_group_annual_excess_direction_source"] == "in_sample_ic"


def test_direction_label_absent_when_canonical_is_another_caliber():
    """规范键落在别的口径时不许挂 long_group 的方向来源（同名量必须同源）。"""
    from alphaagent.factor.mining.memory.schema import SchemaMixin

    flat = SchemaMixin._flatten_backtest_metrics(
        {
            # 缺陷 KW（§70.194）：引擎那一档在 `engine_gate` 里；扁平 `excess_annual`
            # 是门禁前的读数，不再冒充门禁口径 ⇒ 这里必须用生产的那个键名。
            "engine_gate": {"excess_annual": 0.21},
            "long_group_annual_excess_return": 0.30,
            "long_group_annual_excess_direction": 1,
            "long_group_annual_excess_direction_source": "in_sample_ic",
        },
        {},
    )
    assert flat["annualized_excess_return_source"] == "engine_gate"
    assert "annualized_excess_return_direction_source" not in flat
    # 但 long_group 自己那一路的来源照旧留着
    assert flat["long_group_annual_excess_direction_source"] == "in_sample_ic"
