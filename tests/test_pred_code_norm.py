"""缺陷 HH（§70.160）：pred 分数读取的代码格式必须归一。

`load_pred_scores` 写入侧容忍 `'000001.SZ'`（`scripts/predict_ml_composite.py` 用正则
取 6 位），读取侧的请求代码却直接 `str(c).zfill(6)` —— 对 `'000001.SZ'` 是**空操作**
（长度 9 > 6）⇒ 与 pivot 出来的 6 位列名一个都对不上 ⇒ **整份分数矩阵变全 NaN**。
凡走 `core.panel_schema.alpha_panel_to_engine_frame`（instrument 带 `.SZ/.SH` 后缀）
的链路都会静默拿到「没有分数」。
"""
from __future__ import annotations

import pandas as pd
import pytest

from core.data.panel import load_pred_scores, pred_code_key


def _write_pred(tmp_path, monkeypatch, rows) -> None:
    df = pd.DataFrame(rows, columns=["date", "code", "score"])
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir(parents=True, exist_ok=True)
    path = stock_dir / "pred_demo.parquet"
    df.to_parquet(path, index=False)
    # pred_file() 走模块级 STOCK_DIR（import 时求值）⇒ 直接打补丁
    import core.store as store
    monkeypatch.setattr(store, "STOCK_DIR", stock_dir)
    monkeypatch.delenv("QUANT_PRED_CHANNEL", raising=False)


@pytest.fixture()
def pred_file(tmp_path, monkeypatch):
    rows = []
    for date in ("2024-07-01", "2024-07-02"):
        for code, score in (("000001", 0.5), ("600000", -0.25)):
            rows.append((date, code, score))
    _write_pred(tmp_path, monkeypatch, rows)
    return tmp_path / "pred_demo.parquet"


def test_pred_code_key_accepts_both_formats():
    assert pred_code_key("000001") == "000001"
    assert pred_code_key("000001.SZ") == "000001"
    assert pred_code_key("600000.SH") == "600000"
    assert pred_code_key(1) == "000001"


def test_suffixed_request_codes_get_real_scores(pred_file):
    """核心回归：带后缀的代码拿到的分数与 6 位代码逐位相同。"""
    plain = load_pred_scores(["000001", "600000"], None)
    suffixed = load_pred_scores(["000001.SZ", "600000.SH"], None)
    assert int(plain.notna().sum().sum()) == 4
    assert int(suffixed.notna().sum().sum()) == 4
    assert (plain.fillna(-9.0).to_numpy() == suffixed.fillna(-9.0).to_numpy()).all()


def test_suffixed_columns_keep_caller_labels(pred_file):
    """列名还原成调用方传入的标签——下游按 `close.columns` 对齐不能二次失配。"""
    suffixed = load_pred_scores(["000001.SZ", "600000.SH"], None)
    assert list(suffixed.columns) == ["000001.SZ", "600000.SH"]


def test_mixed_formats_collapse_to_one_column(pred_file):
    """同一只票两种写法混着传：折成一列（不重复、不静默丢）。"""
    mixed = load_pred_scores(["000001", "000001.SZ"], None)
    assert list(mixed.columns) == ["000001"]
    assert int(mixed.notna().sum().sum()) == 2
