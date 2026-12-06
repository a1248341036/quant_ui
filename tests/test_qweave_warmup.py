"""缺陷 FJ（§70.88）：qweave 研究窗口没有因子预热段。

修前：`core.qweave.load_panel` 只把 `start` 交给面板加载器，而
`_load_panel_pg_parquet` 自带 `FACTOR_BUFFER_DAYS=40` 自然日（≈27 个交易日）的
缓冲 < alpha158 最宽的窗口 60 个交易日 ⇒ 实测 58/158 个因子的 IC 序列在请求区间
头部缺失（最长 33 个交易日，117 天窗里只剩 84 天），且各因子缺失天数不同 ⇒
跨因子 IC 高低不可比。同时 `QweaveRunRequest.warmup_days` 这一格从未被读过
（`run_backtest(..., warmup_days=0)` 写死），是「有值但不生效」的第 15 次复现。

修法：加载时往前扩 `warmup_days` 自然日，评估前 `_clip_to_window` 裁回请求区间
⇒ 报出的区间长度不变，变的是「每个因子在起点就已经有值」。
"""
from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

import core.data as cdata
from core.qweave import QWEAVE_WARMUP_CALENDAR_DAYS, load_panel


def _spy(monkeypatch, name: str) -> list[dict]:
    calls: list[dict] = []

    def fake(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(cdata, name, fake)
    return calls


class TestLoadPanelWarmup:
    def test_stock_path_extends_start(self, monkeypatch):
        calls = _spy(monkeypatch, "_load_panel_pg_parquet")
        load_panel("2024-01-02", "2024-06-28", ["000001"],
                   asset_type="stock", warmup_days=90)
        assert calls[0]["start"] == "2023-10-04"
        assert calls[0]["end"] == "2024-06-28"
        assert calls[0]["adj"] == "qfq"  # qweave 侧必须保住前复权刻度（缺陷 EN）

    def test_zero_warmup_keeps_start(self, monkeypatch):
        calls = _spy(monkeypatch, "_load_panel_pg_parquet")
        load_panel("2024-01-02", "2024-06-28", ["000001"], warmup_days=0)
        assert calls[0]["start"] == "2024-01-02"

    def test_negative_warmup_keeps_start(self, monkeypatch):
        calls = _spy(monkeypatch, "_load_panel_pg_parquet")
        load_panel("2024-01-02", "2024-06-28", ["000001"], warmup_days=-30)
        assert calls[0]["start"] == "2024-01-02"

    def test_etf_path_extends_start(self, monkeypatch):
        calls = _spy(monkeypatch, "load_etf_panel")
        load_panel("2024-01-02", "2024-06-28", None,
                   asset_type="etf", warmup_days=90)
        assert calls[0]["start"] == "2023-10-04"

    def test_default_warmup_is_backward_compatible(self, monkeypatch):
        calls = _spy(monkeypatch, "_load_panel_pg_parquet")
        load_panel("2024-01-02", "2024-06-28", ["000001"])
        assert calls[0]["start"] == "2024-01-02"

    def test_constant_covers_widest_alpha_window(self):
        # alpha158 最宽窗口 60 个交易日；60 交易日 ≈ 87 自然日，留假期余量
        assert QWEAVE_WARMUP_CALENDAR_DAYS >= 87


class TestClipToWindow:
    def test_drops_prehistory_and_keeps_window(self):
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _clip_to_window

        frame = pl.DataFrame({
            "date": pd.to_datetime(["2023-10-04", "2023-12-29", "2024-01-02",
                                    "2024-06-28"]),
            "code": ["000001"] * 4,
            "ROC60": [None, None, 0.01, 0.02],
        })
        out = _clip_to_window(frame, "2024-01-02")
        assert out.height == 2
        assert out["date"].min() >= pd.Timestamp("2024-01-02")

    def test_none_start_keeps_frame(self):
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _clip_to_window

        frame = pl.DataFrame({"date": pd.to_datetime(["2024-01-02"]),
                              "code": ["000001"], "ROC60": [0.01]})
        assert _clip_to_window(frame, None).height == 1


class TestRunnerWiring:
    """纪律 69/70：`help` 行 / 字段有值都不算接线，要看调用点真的带了这个 kwarg。"""

    def test_load_panel_call_passes_warmup(self):
        import backend.qweave_runner as qr

        src = pathlib.Path(inspect.getfile(qr)).read_text(encoding="utf-8")
        assert 'req.get("warmup_days")' in src
        assert "warmup_days=warmup_days" in src
        assert "_clip_to_window(labeled, start)" in src

    def test_request_default_falls_back_to_constant(self):
        from backend.routers.code import QweaveRunRequest

        # None ⇒ runner 用 QWEAVE_WARMUP_CALENDAR_DAYS；不再默认吃 400 天的引擎口径
        assert QweaveRunRequest().warmup_days is None


class TestHeadLagSelfCheck:
    """纪律 74：预热不足的指纹是「各因子缺头天数不同」，自检必须落在产物里。

    90 自然日只够 alpha158（最宽 60 交易日）；用户自定义 `ALPHAS` 里出现
    `TS_MEAN(x, 250)` 这类窗口时预热仍不够，`max_lag > 0` 就是唯一可见信号。
    """

    def test_warmed_frame_has_no_lag(self, capsys):
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _head_lag_stats

        frame = pl.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "code": ["000001"] * 2,
            "ROC60": [0.01, 0.02],
            "MA20": [0.3, 0.4],
        })
        stats = _head_lag_stats(frame, ["ROC60", "MA20"], 90)
        assert stats["max_lag"] == 0
        assert stats["short_count"] == 0
        assert stats["short_factors"] == []
        assert "缺陷 FJ" not in capsys.readouterr().err

    def test_detects_per_factor_lags_and_warns(self, capsys):
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _head_lag_stats

        frame = pl.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03",
                                    "2024-01-04", "2024-01-05"]),
            "code": ["000001"] * 4,
            "FAST": [0.01, 0.02, 0.03, 0.04],
            "SLOW": [None, 0.02, 0.03, 0.04],
            "DEAD": [None, None, None, None],
        })
        stats = _head_lag_stats(frame, ["FAST", "SLOW", "DEAD"], 90)
        # FAST 缺 0 天、SLOW 缺 1 天、DEAD 整列无值 ⇒ 按「缺头到窗末」计 4 天
        assert stats["short_count"] == 2
        assert stats["max_lag"] == 4
        assert [row["factor"] for row in stats["short_factors"]] == ["DEAD", "SLOW"]
        assert stats["short_factors"][0]["missing_days"] == 4
        err = capsys.readouterr().err
        assert "缺陷 FJ" in err and "2/3" in err and "warmup_days" in err

    def test_lag_is_per_date_not_per_row(self):
        """一个 code 有值、另一个 code 还没值，不算缺头（截面只要有人就够算 IC）。"""
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _head_lag_stats

        frame = pl.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
            "code": ["000001", "600000", "000001"],
            "ROC60": [0.01, None, 0.02],
        })
        assert _head_lag_stats(frame, ["ROC60"], 90)["max_lag"] == 0

    def test_missing_factor_column_is_ignored(self):
        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _head_lag_stats

        frame = pl.DataFrame({"date": pd.to_datetime(["2024-01-02"]),
                              "ROC60": [0.01]})
        stats = _head_lag_stats(frame, ["ROC60", "NOT_THERE"], 90)
        assert stats["max_lag"] == 0

    def test_nan_counts_as_missing(self, capsys):
        """qweave 的缺头是 `float('nan')` 不是 null（实测 `null_count()==0`）——
        判据写成 `is_not_null()` 时自检恒报 0，缺陷静默回潮。
        """
        import math

        pl = pytest.importorskip("polars")
        from backend.qweave_runner import _head_lag_stats

        frame = pl.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "code": ["000001"] * 3,
            "ROC60": [float("nan"), float("nan"), 0.01],
        })
        assert frame["ROC60"].null_count() == 0  # NaN 不是 null
        stats = _head_lag_stats(frame, ["ROC60"], 90)
        assert stats["max_lag"] == 2
        assert stats["short_count"] == 1
        assert math.isfinite(stats["max_lag"])

    def test_stats_land_in_meta_and_payload(self):
        import backend.qweave_runner as qr

        src = pathlib.Path(inspect.getfile(qr)).read_text(encoding="utf-8")
        assert "_head_lag_stats(labeled, names, warmup_days)" in src
        assert src.count('"warmup_head_lag": head_lag') == 2  # meta.json + 响应
