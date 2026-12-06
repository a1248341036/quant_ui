"""pred 分数覆盖区间守卫（缺陷 FM）。

两条链路：
1. 写入侧 ``core.store.backup_pred_if_shrinking`` —— 不许把生产分数文件的
   覆盖区间悄悄改短（历史两次：冲成 2024-07~2024-12、只剩 3 天）。
2. 读取侧 ``core.engine.factors._inject_pred_factor`` —— reindex 后全 NaN
   必须打可见告警，而不是安静跑出「净值恒 1.0 / 超额 −28%」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine.factors import _inject_pred_factor
from core.store import backup_pred_if_shrinking


def _pred_frame(dates) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(dates),
                         "code": ["000001"] * len(dates),
                         "score": np.linspace(0.1, 0.9, len(dates))})


def test_backup_when_window_shrinks(tmp_path):
    path = tmp_path / "pred_demo.parquet"
    old = _pred_frame(pd.date_range("2024-07-01", periods=50, freq="B"))
    old.to_parquet(path, index=False)
    old_bytes = path.read_bytes()

    new_dates = pd.date_range("2026-11-25", periods=3, freq="B")
    backup = backup_pred_if_shrinking(path, new_dates)

    assert backup is not None
    assert backup.read_bytes() == old_bytes          # 字节复制，原件可回滚
    assert "bak-shrink" in backup.name


def test_no_backup_when_superset(tmp_path):
    path = tmp_path / "pred_demo.parquet"
    _pred_frame(pd.date_range("2026-11-25", periods=3, freq="B")).to_parquet(
        path, index=False)
    backup = backup_pred_if_shrinking(
        path, pd.date_range("2024-07-01", "2026-11-30", freq="B"))
    assert backup is None
    assert not list(tmp_path.glob("*.bak-shrink-*"))


def test_no_backup_when_identical(tmp_path):
    path = tmp_path / "pred_demo.parquet"
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    _pred_frame(dates).to_parquet(path, index=False)
    assert backup_pred_if_shrinking(path, dates) is None


def test_no_backup_when_missing(tmp_path):
    assert backup_pred_if_shrinking(tmp_path / "none.parquet",
                                    pd.date_range("2025-01-01", periods=3)) is None


def _close(ndays: int = 10) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=ndays, freq="B")
    return pd.DataFrame(100.0, index=idx, columns=["000001", "000002"])


def test_engine_warns_when_all_nan(capsys):
    close = _close()
    scores = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    out = _inject_pred_factor({}, close, "pred", None, external_scores=scores)

    assert out["pred"].isna().all().all()
    err = capsys.readouterr().err
    assert "没有任何一天" in err
    assert "从不交易" in err


def test_engine_warns_when_coverage_low(capsys):
    close = _close(10)
    scores = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    scores.iloc[:2, :] = 0.5                          # 只覆盖 2/10 = 20%
    _inject_pred_factor({}, close, "pred", None, external_scores=scores)

    err = capsys.readouterr().err
    assert "只覆盖回测窗口 2/10" in err
    assert "有效区间 2025-01-01~2025-01-02" in err


def test_engine_silent_when_coverage_ok(capsys):
    close = _close(10)
    scores = pd.DataFrame(0.5, index=close.index, columns=close.columns)
    _inject_pred_factor({}, close, "pred", None, external_scores=scores)
    assert "pred" not in capsys.readouterr().err


def test_engine_still_raises_when_file_missing(monkeypatch):
    """文件不存在时保持硬失败语义（不是本缺陷要改的行为）。"""
    import core.data as cdata
    monkeypatch.setattr(cdata, "load_pred_scores", lambda *a, **k: None)
    with pytest.raises(ValueError):
        _inject_pred_factor({}, _close(), "pred", None, external_scores=None)
