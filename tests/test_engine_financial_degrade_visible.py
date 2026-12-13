"""财务表缺失时，降级必须可见（缺陷 OG，`docs/audit_platform_20261213.md` §1.34）。

修前三个读点全部静默：
- `core/engine/factor_matrix.py`  `try: ... except Exception: financial_frames = None`
- `core/engine/result.py`        同上（名单链路，下游 `factors[factor]` 抛裸 KeyError）
- `core/engine/factors.py`       `raise ValueError("未知因子: ep")` —— 把缺数据说成改名错

本文件锁住四件事：原因可取、告警可见、报错指路、`risk_neutral` 风格缺项不许静默。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from core import financial as fin
from core.engine.factor_matrix import (
    RISK_STYLE_FINANCIAL_KEYS,
    _warn_missing_risk_styles,
)
from core.engine.factors import build_composite_factor

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_cache():
    """财务模块用模块级 `_CACHE` 缓存 raw 表与原因，每条用例前后都清干净。"""
    fin._CACHE.clear()
    yield
    fin._CACHE.clear()


@pytest.fixture
def missing_tables(tmp_path, monkeypatch):
    """parquet 模式 + 目录里两张财务表都不在。"""
    monkeypatch.setattr(fin, "_pg_parquet", True)
    monkeypatch.setattr(fin, "PG_PARQUET_DIR", tmp_path)
    return tmp_path


def _cal(n: int = 5) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-07-01", periods=n)


def _close(index: pd.DatetimeIndex, codes=("000001.SZ",)) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=index, columns=list(codes))


# ---------------------------------------------------------------- ① 原因可取


def test_reason_is_filename_when_tables_missing(missing_tables):
    reason = fin.financial_unavailable_reason()
    assert reason is not None
    assert "fina_indicator.parquet" in reason and "income.parquet" in reason
    assert str(missing_tables) in reason


def test_no_warn_and_reason_none_when_frames_available(tmp_path, monkeypatch, capsys):
    """表可用时：告警一行都没有，原因必须是 `None`（第三态不被「正常」占用）。"""
    monkeypatch.setattr(fin, "_pg_parquet", True)
    monkeypatch.setattr(fin, "PG_PARQUET_DIR", tmp_path)
    fina = pd.DataFrame({
        "ts_code": ["000001.SZ"], "ann_date": ["20240101"],
        "end_date": ["20231231"], "bps": [10.0], "eps": [1.0],
        "roe_waa": [12.0], "grossprofit_margin": [30.0]})
    inc = pd.DataFrame({
        "ts_code": ["000001.SZ"], "ann_date": ["20240101"],
        "end_date": ["20231231"], "revenue": [1e9], "n_income_attr_p": [1e8]})
    fina.to_parquet(tmp_path / "fina_indicator.parquet", index=False)
    inc.to_parquet(tmp_path / "income.parquet", index=False)
    close = _close(_cal(10))
    frames = fin.load_financial_frames_or_warn(
        list(close.columns), close.index, close, purpose="用例")
    assert "pb" in frames  # 真加载出帧
    assert capsys.readouterr().err == ""
    assert fin.financial_unavailable_reason() is None


def test_reason_reports_read_error(tmp_path, monkeypatch, capsys):
    """表在但读不动 ⇒ 原因必须带异常 repr，不能退化成「表不在」。"""
    monkeypatch.setattr(fin, "_pg_parquet", True)
    monkeypatch.setattr(fin, "PG_PARQUET_DIR", tmp_path)
    (tmp_path / "fina_indicator.parquet").write_bytes(b"not parquet")
    (tmp_path / "income.parquet").write_bytes(b"not parquet")
    reason = fin.financial_unavailable_reason()
    assert "读取财务 parquet 失败" in reason
    # 带异常类型名（`repr` 形态），不是一句无信息量的「表不在」
    assert "ArrowInvalid" in reason or "Parquet" in reason


def test_reason_reports_non_parquet_source(monkeypatch):
    monkeypatch.setattr(fin, "_pg_parquet", False)
    monkeypatch.setattr(fin, "_SOURCE", "tushare-http")
    reason = fin.financial_unavailable_reason()
    assert "QUANT_DATA_SOURCE=tushare-http" in reason
    assert "parquet" in reason


def test_still_returns_empty_dict(missing_tables):
    """接口不变：`financial_factor_frames` 缺表仍返回 `{}`（旧调用方判真假照旧）。"""
    close = _close(_cal())
    assert fin.financial_factor_frames(list(close.columns), close.index, close) == {}


# ---------------------------------------------------------------- ② 告警可见


def test_warn_names_all_six_factors(missing_tables, capsys):
    close = _close(_cal())
    frames = fin.load_financial_frames_or_warn(
        list(close.columns), close.index, close, purpose="回测因子矩阵")
    err = capsys.readouterr().err
    assert frames == {}
    assert "回测因子矩阵" in err and "财务表不可用" in err
    for name in fin.FINANCIAL_FACTORS:
        assert name in err
    assert "不是因子名写错" in err


def test_warn_carries_reason(missing_tables, capsys):
    close = _close(_cal())
    fin.load_financial_frames_or_warn(
        list(close.columns), close.index, close, purpose="用例")
    err = capsys.readouterr().err
    assert "fina_indicator.parquet" in err


def test_warn_on_exception_keeps_repr(monkeypatch, capsys):
    """加载抛错也要留一行可见告警（修前是 `except Exception: None`）。"""
    def _boom(*a, **k):
        raise RuntimeError("磁盘掉线")

    monkeypatch.setattr(fin, "financial_factor_frames", _boom)
    close = _close(_cal())
    frames = fin.load_financial_frames_or_warn(
        list(close.columns), close.index, close, purpose="用例")
    err = capsys.readouterr().err
    assert frames == {}
    assert "磁盘掉线" in err and "RuntimeError" in err


def test_load_only_called_under_need_financial():
    """告警只属于「降级」：`need_financial` 为假时调用方根本不进加载函数。"""
    for rel in ("core/engine/factor_matrix.py", "core/engine/result.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert src.index("if need_financial:") < src.index(
            "load_financial_frames_or_warn("), rel


# ---------------------------------------------------------------- ③ 报错指路


@pytest.mark.parametrize("name", sorted(fin.FINANCIAL_FACTORS))
def test_composite_error_points_to_financial_table(name):
    close = _close(_cal())
    with pytest.raises(ValueError) as excinfo:
        build_composite_factor(close, close, close, {name: 1.0})
    msg = str(excinfo.value)
    assert "财务表" in msg and "未知因子" not in msg
    assert name in msg


def test_composite_error_keeps_unknown_name_wording():
    close = _close(_cal())
    with pytest.raises(ValueError) as excinfo:
        build_composite_factor(close, close, close, {"no_such_factor": 1.0})
    assert "未知因子: no_such_factor" in str(excinfo.value)


def test_missing_factor_message_is_shared():
    """报错文本只有一个实现，三处读点都走它。"""
    assert fin.missing_factor_message("ep") == fin.missing_factor_message("ep")
    for rel in ("core/engine/factors.py", "core/engine/factor_matrix.py",
                "core/engine/result.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "missing_factor_message(" in src, rel


# ---------------------------------------------------------------- ④ risk_neutral


def test_risk_neutral_warns_missing_styles(capsys):
    factors = {"liquidity": object(), "momentum": object(),
               "volatility": object(), "turnover": object()}
    missing = _warn_missing_risk_styles(factors)
    err = capsys.readouterr().err
    assert list(missing) == list(RISK_STYLE_FINANCIAL_KEYS)
    assert "risk_neutral" in err
    assert "4 个风格" in err
    for token in ("value", "quality", "growth"):
        assert token in err


def test_risk_neutral_silent_when_styles_present(capsys):
    factors = {k: object() for k in
               ("liquidity", "momentum", "volatility", "turnover",
                "pb", "roe", "rev_yoy")}
    assert _warn_missing_risk_styles(factors) == []
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------- ⑤ 源码结构锁


def test_no_silent_swallow_left():
    """两处 `except Exception: financial_frames = None` 都必须消失。"""
    for rel in ("core/engine/factor_matrix.py", "core/engine/result.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        code = [ln.strip() for ln in src.splitlines()
                if not ln.strip().startswith("#")]
        assert "financial_frames = None" not in code, rel
        assert "load_financial_frames_or_warn(" in src, rel


def test_financial_load_writes_stderr():
    """`financial.py` 的 except 体必须往 stderr 说话（纪律 427）。"""
    src = (REPO / "core" / "financial.py").read_text(encoding="utf-8")
    body = src[src.index("def load_financial_frames_or_warn"):]
    body = body[: body.index("def _pt_frame")]
    assert "sys.stderr" in body
    assert "raw_reason" in src


def test_warn_goes_to_stderr_not_stdout(missing_tables, capsys):
    """告警走 stderr，不许污染 stdout（CLI 输出会被脚本解析）。"""
    close = _close(_cal())
    fin.load_financial_frames_or_warn(
        list(close.columns), close.index, close, purpose="用例")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "财务表不可用" in captured.err
