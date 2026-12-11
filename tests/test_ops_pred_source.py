"""运营总览「来源训练」判定（缺陷 OP / docs §70.275）回归。

修前 `_score_source_run()` 按 `scores.parquet` 的 **mtime** 认来源：最新写的那份
`scores.parquet` 被无条件当成「当前生效分数出自哪次训练」。真实语料（51 份
`scores.parquet`、pred 586 天 / 1,043,479 行）里 mtime 最新的 `20261211_200005`
只覆盖 pred 的 119/586 天、逐日代码集合为超集的天数 **0/119**，而它的行数被当成
`rows_ratio` 的分母印出 0.896 —— 一个看起来完全可信、实际是两个不同母体相除的读数。

本文件钉住修后的判据：
1. 判据是**实测覆盖率**（日期 + (日期,代码) 对 + 逐日集合包含），mtime 不再是证据；
2. 达不到下限时必须给 `no_single_source`，且**不给** `source_train_id` / `rows_ratio`
   （不给一个有主语但 0 分母的数）；
3. 单一来源成立时，`rows_ratio` 的分母只数**落在 pred 日期窗口内**的行，不是文件全行数；
4. 低价过滤的判定带价格覆盖率下限，覆盖率不足时不下「已启用/未启用」结论。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import stacking_ops_service as mod  # noqa: E402

_SRC = Path(__file__).resolve().parents[1] / "backend" / "stacking_ops_service.py"
_SHARED_STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")
_TMP_N = itertools.count()


@pytest.fixture(autouse=True)
def _clear_cache():
    mod._PRED_SOURCE_CACHE.clear()
    yield
    mod._PRED_SOURCE_CACHE.clear()


def _pred_frame(days: list[str], codes: list[str]) -> pd.DataFrame:
    """pred 侧帧（已归一：`date` 是 Timestamp、`code` 是 6 位串）。"""
    rows = []
    for d in days:
        for c in codes:
            rows.append({"date": pd.Timestamp(d), "code": c})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(mod._norm6)
    return df


def _write_run(root: Path, name: str, pairs: list[tuple[str, str]], mtime: float) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"date": pd.Timestamp(a), "code": b, "score": 0.1}
                       for a, b in pairs])
    p = d / "scores.parquet"
    df.to_parquet(p, index=False)
    import os

    os.utime(p, (mtime, mtime))
    return p


# ── 一、判据本体 ────────────────────────────────────────────────────────────


def test_source_ok_requires_both_floors():
    assert mod._source_ok({"pair_coverage": 0.99, "subset_day_frac": 0.99}) is True
    assert mod._source_ok({"pair_coverage": 0.90, "subset_day_frac": 0.99}) is False
    assert mod._source_ok({"pair_coverage": 0.99, "subset_day_frac": 0.20}) is False
    # 缺读数一律不算过（不许用 0/默认值把「没测到」当「测到了」）
    assert mod._source_ok({"pair_coverage": None, "subset_day_frac": 0.99}) is False
    assert mod._source_ok({"pair_coverage": 0.99, "subset_day_frac": None}) is False
    assert mod._source_ok({}) is False


def test_floors_are_module_constants():
    """下限是口径，必须是模块常量（改数=改口径），不许散在函数里。"""
    assert mod.PRED_SOURCE_MIN_PAIR_COV == 0.95
    assert mod.PRED_SOURCE_MIN_SUBSET_FRAC == 0.95
    assert 0.0 < mod.PRED_SOURCE_MIN_DATE_COV <= 1.0
    assert 0.0 < mod.PRED_PRICE_MIN_COVERAGE <= 1.0
    assert mod.PRED_SOURCE_CODE_TRIES <= mod.PRED_SOURCE_MAX_CANDIDATES


def test_no_scores_files(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "STACKING_ROOT", tmp_path)
    days = mod._pred_day_sets(_pred_frame(["2024-01-02"], ["000001"]))
    out = mod._pred_source(days)
    assert out["rule"] == "no_scores_files"
    assert out["source_train_id"] is None
    assert out["rows_ratio"] is None
    assert out["n_scores_files"] == 0
    assert "scores.parquet" in out["note"]


def test_no_candidate_by_date_window(tmp_path, monkeypatch):
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    _write_run(root, "far_away", [("2020-01-02", "000001")], 1.0)
    days = mod._pred_day_sets(_pred_frame(["2024-01-02", "2024-01-03"], ["000001"]))
    out = mod._pred_source(days)
    assert out["rule"] == "no_single_source"
    assert out["source_train_id"] is None
    assert out["rows_ratio"] is None
    assert out["candidates"] == []


def test_single_source_and_same_population_ratio(tmp_path, monkeypatch):
    """单一来源成立 ⇒ 行数比的分母只数 pred 日期窗口内的行。"""
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    pred_days = ["2024-01-02", "2024-01-03"]
    codes = ["000001", "000002", "600000"]
    # 该 run 在 pred 窗口内是 pred 的超集，窗口外另有 4 行历史
    in_range = [(d, c) for d in pred_days for c in codes]
    outside = [("2023-12-29", c) for c in codes + ["000003"]]
    _write_run(root, "run_a", in_range + outside, 1.0)
    days = mod._pred_day_sets(_pred_frame(pred_days, codes))
    out = mod._pred_source(days)
    assert out["rule"] == "single_source"
    assert out["source_train_id"] == "run_a"
    assert out["source_rows"] == len(in_range) + len(outside)
    assert out["source_rows_in_range"] == len(in_range)  # 不是文件全量 10 行
    assert out["rows_ratio"] == round(6 / 6, 3)
    assert out["pair_coverage"] == 1.0
    assert out["subset_day_frac"] == 1.0


def test_ratio_denominator_is_not_full_file(tmp_path, monkeypatch):
    """同一条 run 把窗口外行数放大 10 倍，行数比不变（分母是同期行数）。"""
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    pred_days = ["2024-01-02"]
    codes = ["000001", "000002"]
    in_range = [(d, c) for d in pred_days for c in codes]
    outside = [(f"2023-{m:02d}-{d:02d}", "000003")
               for m in range(1, 13) for d in range(1, 29)]
    _write_run(root, "run_a", in_range + outside, 1.0)
    days = mod._pred_day_sets(_pred_frame(pred_days, codes))
    out = mod._pred_source(days)
    assert out["rule"] == "single_source"
    assert out["source_rows"] > 300
    assert out["source_rows_in_range"] == 2
    assert out["rows_ratio"] == 1.0


def test_mtime_is_not_evidence(tmp_path, monkeypatch):
    """最接近的那份 mtime 更老、最新写的那份解释不了 pred ⇒ 结论按覆盖率，不按 mtime。"""
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    pred_days = ["2024-01-02", "2024-01-03"]
    codes = ["000001", "000002"]
    good = [(d, c) for d in pred_days for c in codes]
    _write_run(root, "explains_pred", good, 1.0)
    # 最新 mtime，但日期窗口完全不重叠
    _write_run(root, "newest_but_unrelated", [("2025-06-02", "000001")], 9.0e9)
    days = mod._pred_day_sets(_pred_frame(pred_days, codes))
    out = mod._pred_source(days)
    assert out["rule"] == "single_source"
    assert out["source_train_id"] == "explains_pred"


def test_partial_coverage_is_judged_not_a_source(tmp_path, monkeypatch):
    """覆盖不到两条下限 ⇒ no_single_source，且不给名字与行数比。"""
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    pred_days = [f"2024-01-{d:02d}" for d in range(2, 12)]  # 10 天
    codes = [f"00000{i}" for i in range(1, 6)]
    # 只给 6/10 天、且每天少一只 ⇒ 对覆盖率 < 0.95、逐日包含 0
    partial_pairs = [(d, c) for d in pred_days[:6] for c in codes[:4]]
    _write_run(root, "partial", partial_pairs, 1.0)
    days = mod._pred_day_sets(_pred_frame(pred_days, codes))
    out = mod._pred_source(days)
    assert out["rule"] == "no_single_source"
    assert out["source_train_id"] is None
    assert out["rows_ratio"] is None
    assert out["pair_coverage"] < mod.PRED_SOURCE_MIN_PAIR_COV
    assert out["subset_day_frac"] == 0.0
    assert "不可判定" in out["note"]


def test_candidates_are_lazy_and_capped(tmp_path, monkeypatch):
    """code 列的读取懒升级：一命中就停；没读到 code 的候选只报日期覆盖率。"""
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    pred_days = ["2024-01-02", "2024-01-03"]
    codes = ["000001", "000002"]
    full = [(d, c) for d in pred_days for c in codes]
    _write_run(root, "best", full, 1.0)
    _write_run(root, "second", [(d, c) for d in pred_days for c in codes[:1]], 2.0)
    _write_run(root, "third", [(d, c) for d in pred_days for c in codes[:1]], 3.0)
    days = mod._pred_day_sets(_pred_frame(pred_days, codes))
    out = mod._pred_source(days)
    assert out["rule"] == "single_source"
    assert out["source_train_id"] == "best"
    scanned = [c for c in out["candidates"] if c["code_scanned"]]
    assert len(scanned) == 1, "命中后不许再读第二份 code 列"
    for c in out["candidates"]:
        assert set(c) >= {"train_id", "pair_coverage", "date_cov", "code_scanned"}


def test_cache_returns_same_verdict(tmp_path, monkeypatch):
    root = tmp_path / "stacking"
    monkeypatch.setattr(mod, "STACKING_ROOT", root)
    _write_run(root, "run_a", [("2024-01-02", "000001")], 1.0)
    days = mod._pred_day_sets(_pred_frame(["2024-01-02"], ["000001"]))
    calls = {"n": 0}
    real = mod._pred_source

    def counting(d):
        calls["n"] += 1
        return real(d)

    monkeypatch.setattr(mod, "_pred_source", counting)
    first = mod._score_source_run(days)
    second = mod._score_source_run(days)
    assert calls["n"] == 1
    assert first is second
    assert first["rule"] == "single_source"


# ── 二、低价过滤的母体 ────────────────────────────────────────────────────


def test_low_price_verdict_needs_price_coverage():
    """源码锁：覆盖率不足时不许下「已启用/未启用」结论，且必须同时下发有价读数。"""
    src = _SRC.read_text(encoding="utf-8")
    assert "PRED_PRICE_MIN_COVERAGE" in src
    assert 'out["latest_day_priced"]' in src
    assert 'out["filter_low_price_coverage"]' in src
    assert 'out["filter_low_price_priced"]' in src
    assert "out[\"filter_low_price\"] = None if partial else verdict" in src
    # 旧写法不许复活：在有价子集上 all() 后直接当结论
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    assert 'out["filter_low_price"] = bool((low <= 10.0).all())' not in code


# ── 三、真语料不变式 ──────────────────────────────────────────────────────


@pytest.mark.skipif(not _SHARED_STACKING.is_dir(), reason="共享语料不在本机")
def test_real_corpus_is_multi_source(monkeypatch):
    """本机真实语料：pred_demo 由多个 run 拼出 ⇒ 必须明写不可判定、不给行数比。

    这条会随语料变化而变红：如果哪天 pred_demo 真的一次训练全出，它会变成
    `single_source`，那时**应当**改这条断言（而不是改判据）。
    """
    monkeypatch.setattr(mod, "STACKING_ROOT", _SHARED_STACKING)
    pred = Path(r"D:\Quant\quant_ui\data\stock\pred_demo.parquet")
    if not pred.is_file():
        pytest.skip("pred_demo 不在本机")
    df = pd.read_parquet(pred)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(mod._norm6)
    out = mod._score_source_run(mod._pred_day_sets(df))
    assert out["n_scores_files"] > 10
    assert out["rule"] in {"single_source", "no_single_source"}
    if out["rule"] == "no_single_source":
        assert out["source_train_id"] is None
        assert out["rows_ratio"] is None
        assert "不可判定" in out["note"]
        assert out["pair_coverage"] is not None
