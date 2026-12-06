"""缺陷 EQ（§70.67）：面板 ``is_st`` 在 2018–2024 全为 0，α 面板缓存是唯一本地来源。

背景：``data/quant_dataset/<Y>/<Y>/day/stock_daily.parquet`` 的 ``is_st`` 在 2018–2024
**全为 0**（另有 5~8 万行 NULL），``up_limit``/``down_limit`` 同区间 **100% NULL**；
2025 年也只从 2025-04-03 起才有 ST 标记。于是：
①``_st_mask_from_panel`` 看到「列存在且非 NaN」就当成有效来源，返回**全 False** 掩码，
  把 CNE 后备源挡在外面，缺陷 ED 的「ST 按 5% 判涨跌停」在 UI 链路上整体空转；
②面板缺真实 ST 标记时没有任何可见提示。

修复：①``_finalize_stock_df`` 之后用 α 面板缓存（``artifacts/panel/cache/panel_v*_all``，
其 ``is_st`` 来自 Tushare ``stock_st``）补齐；②全 0 掩码按「缺值」处理并打可见告警。
两个 loader（``_load_panel_pg_parquet`` 与 ``core.cne_reader.load_stock_daily``）共用
``_backfill_is_st``，所以这里只测这个函数与掩码守卫。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.data import panel as P
from core.engine.prepare import _st_mask_from_panel


def _panel(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "code", "is_st"])
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype("category")
    return df


def _write_cache(tmp_path, rows: list[tuple[str, str, float]]):
    """写一个假的 α 面板缓存（列名/类型与真实缓存一致：datetime/instrument/is_st）。"""
    df = pd.DataFrame({
        "datetime": pd.to_datetime([r[0] for r in rows]),
        "instrument": [r[1] for r in rows],
        "is_st": [r[2] for r in rows],
        "close": [1.0] * len(rows),
    })
    f = tmp_path / "panel_v11_deadbeef_all.parquet"
    df.to_parquet(f, index=False)
    return f


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    f = _write_cache(tmp_path, [
        ("2023-06-01", "000001.SZ", 0.0),
        ("2023-06-01", "600000.SH", 1.0),
        ("2023-06-02", "000001.SZ", 1.0),
        ("2023-06-02", "600000.SH", 0.0),
    ])
    monkeypatch.setattr(P, "_st_cache_files", lambda: [f])
    monkeypatch.setattr(P, "_st_cache_span", {})
    return f


def test_backfill_replaces_all_zero_is_st(cache):
    """面板 is_st 全 0（2018–2024 的真实状态）时，缓存值必须补进来。"""
    panel = _panel([
        ("2023-06-01", "000001", 0.0),
        ("2023-06-01", "600000", 0.0),
        ("2023-06-02", "000001", 0.0),
        ("2023-06-02", "600000", 0.0),
    ])
    out = P._backfill_is_st(panel)
    out = out.sort_values(["date", "code"]).reset_index(drop=True)
    assert out["is_st"].tolist() == [0, 1, 1, 0]
    assert str(out["code"].dtype) == "category"


def test_backfill_keeps_rows_outside_cache_coverage(cache):
    """缓存没覆盖的日子按非 ST 处理，不丢行、不改别的列。"""
    panel = _panel([
        ("2023-06-01", "000001", 0.0),
        ("2024-01-02", "000001", 0.0),
    ])
    out = P._backfill_is_st(panel).sort_values("date").reset_index(drop=True)
    assert len(out) == 2
    assert out["is_st"].tolist() == [0, 0]


def test_backfill_keeps_panel_own_st_flag(cache):
    """面板自带的 is_st==1 不许被缓存覆盖掉（2025 起面板真的一手标记）。

    覆盖式回填会把 quant_dataset 2025/2026 的 ST 标记整体换成缓存口径；取并语义下
    两个来源任一说 ST 就是 ST。
    """
    panel = _panel([
        ("2023-06-01", "000001", 1.0),   # 面板说是 ST，缓存说 0
        ("2023-06-01", "600000", 0.0),   # 缓存说是 ST
        ("2023-06-02", "000001", 1.0),   # 两边都说 ST
        ("2023-06-02", "600000", 0.0),   # 两边都不是
    ])
    out = P._backfill_is_st(panel).sort_values(["date", "code"]).reset_index(drop=True)
    assert out["is_st"].tolist() == [1, 1, 1, 0]


def test_backfill_warns_when_cache_does_not_cover_tail(cache, capsys):
    """缓存只到 2023-06-02 而面板到更晚：未覆盖段落必须可见告警（不许静默清零）。"""
    panel = _panel([
        ("2023-06-01", "000001", 0.0),
        ("2023-06-09", "000001", 1.0),
    ])
    out = P._backfill_is_st(panel).sort_values("date").reset_index(drop=True)
    err = capsys.readouterr().err
    assert "缺陷 EQ" in err
    assert "2023-06-03~2023-06-09" in err
    # 面板自己的标记在无缓存段落里必须留着
    assert out["is_st"].tolist() == [0, 1]


def test_backfill_no_cache_warns_and_passthrough(monkeypatch, capsys):
    """缓存不可用时原样返回 + 可见告警（不许静默）。"""
    monkeypatch.setattr(P, "_st_cache_files", lambda: [])
    panel = _panel([("2023-06-01", "000001", 0.0)])
    out = P._backfill_is_st(panel)
    assert out["is_st"].tolist() == [0.0]
    assert "缺陷 EQ" in capsys.readouterr().err


def test_degenerate_all_zero_mask_is_treated_as_missing(capsys):
    """全 0 掩码按缺值处理（返回 None 交给 CNE 后备），并打告警。"""
    sub = _panel([
        ("2026-01-05", "000001.SZ", 0.0),
        ("2026-01-06", "000001.SZ", 0.0),
    ]).set_index(["date", "code"])
    cal = pd.DatetimeIndex(pd.to_datetime(["2026-01-05", "2026-01-06"]))
    mask = _st_mask_from_panel(sub, cal, pd.Index(["000001.SZ"]))
    assert mask is None
    assert "缺陷 EQ" in capsys.readouterr().err


def test_nonzero_mask_still_returned(capsys):
    """有 ST 的日子照常返回掩码（守卫不能把正常表打成缺值）。"""
    sub = _panel([
        ("2026-01-05", "000001.SZ", np.nan),
        ("2026-01-06", "000001.SZ", 1.0),
    ]).set_index(["date", "code"])
    cal = pd.DatetimeIndex(pd.to_datetime(["2026-01-05", "2026-01-06"]))
    mask = _st_mask_from_panel(sub, cal, pd.Index(["000001.SZ"]))
    assert mask is not None
    assert mask.iloc[:, 0].tolist() == [False, True]
    assert capsys.readouterr().err == ""
