"""真样本外池（差距盘点 P0-1 / docs §70.239）。

修前 `report` 只有折内指标（`fold_metrics[*].ic_mean`），没有「跨折拼接后的连续序列」。
这两者**不是同一个量**：折内平均是「先按折算均值、再对折等权」，折长不等时等权；
池子是「把所有 OOS 行拼起来、逐日算 IC、再按天平均」。§70.25 的「86 个 run 裁决窗口
中位 0.50 年、98% |z|<2」正是建在前者上的。

本文件的断言分三层：
1. **合法性**（最要紧）：池子里每一行都必须晚于本折 `train_end`，且间隔 ≥1 交易日；
   违背就抛——宁可 run 失败，也不产出一条掺了样本内的「OOS」读数（纪律 218）。
2. **形状**：列名 / code 口径（6 位裸码，与 `write_pred_parquet` 同一份）/ 无重复 / fold_id 唯一。
3. **读数语义**：`pooled_differs_from_fold_avg` 必须能真的为 True（验收判据 ③：
   两条一样说明还在读折内），单折时必须是 False（否则就是这个标志在撒谎）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.stacking.model import WalkForwardFold


def _panel(days: pd.DatetimeIndex, codes=("000001.SZ", "600000.SH", "300750.SZ")):
    idx = pd.MultiIndex.from_product([days, list(codes)], names=["date", "instrument"])
    return pd.DataFrame({"close": 1.0}, index=idx)


def _fold(days: pd.DatetimeIndex, train_end_i: int, oos_lo: int, oos_hi: int) -> WalkForwardFold:
    """手工折：train 到 `train_end_i`（含），OOS = `[oos_lo, oos_hi)`。"""
    train = days[: train_end_i + 1]
    oos = days[oos_lo:oos_hi]
    gap = oos_lo - train_end_i - 1
    return WalkForwardFold(train_dates=train, oos_dates=oos, gap_days=int(gap))


class _Ctx:
    def __init__(self, n_days: int = 1600):
        self.days = pd.bdate_range("2019-10-01", periods=n_days)
        self.panel = _panel(self.days)
        self.dts = self.panel.index.get_level_values("date")
        self.n = len(self.panel)
        self.folds = [
            _fold(self.days, 300, 306, 800),
            _fold(self.days, 800, 806, 1200),
            _fold(self.days, 1200, 1206, min(1600, n_days)),
        ]


def _scores(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=n).astype(np.float64)


# ── 1. 合法性 ────────────────────────────────────────────────────────────────

def test_pool_only_contains_oos_rows():
    """in-sample 行（分数有限但日期不在任何折的 OOS 段里）必须被剔掉。"""
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    values = _scores(c.n)  # 全历史都有值
    pool, mask = build_oos_pool(values, c.panel, c.folds)
    assert pool is not None and mask is not None

    oos_days = set()
    for f in c.folds:
        oos_days |= set(pd.DatetimeIndex(f.oos_dates))
    got = set(pd.DatetimeIndex(pool["date"]))
    assert set(pd.DatetimeIndex(pool["date"])) <= oos_days, "池子里出现了非 OOS 日期"
    # 逐行判「不是**本折**的训练日」——扩展窗口下早折的 OOS 日就是后折的训练日，
    # 全局求交会误报（这里恰好是判据本身容易写错的地方）
    for _, row in pool.iterrows():
        own = pd.DatetimeIndex(c.folds[int(row["fold_id"])].train_dates)
        assert pd.Timestamp(row["date"]) not in set(own)
    assert int(mask.sum()) == len(pool)


def test_every_row_is_after_its_fold_train_end():
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    pool, _ = build_oos_pool(_scores(c.n), c.panel, c.folds)
    for _, row in pool.iterrows():
        assert pd.Timestamp(row["date"]) > pd.Timestamp(row["train_end"]), (
            "OOS 行早于本折 train_end ⇒ 这条读数是样本内"
        )
        assert int(row["gap_days"]) >= 1


def test_gap_days_reported_per_row_matches_calendar():
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    pool, _ = build_oos_pool(_scores(c.n), c.panel, c.folds)
    pos = pd.Series(np.arange(len(c.days)), index=c.days)
    for _, row in pool.iterrows():
        want = int(pos[pd.Timestamp(row["date"])]) - int(pos[pd.Timestamp(row["train_end"])]) - 1
        assert int(row["gap_days"]) == want


def test_adjacent_fold_raises():
    """train_end 紧邻 OOS 首日（gap=0）⇒ purge/embargo 没生效，必须抛。"""
    from scripts.train_ml_composite import build_oos_pool

    days = pd.bdate_range("2022-01-03", periods=200)
    panel = _panel(days)
    bad = WalkForwardFold(train_dates=days[:100], oos_dates=days[100:150], gap_days=0)
    with pytest.raises(ValueError, match="交易日"):
        build_oos_pool(_scores(len(panel)), panel, [bad])


def test_overlapping_oos_raises():
    from scripts.train_ml_composite import build_oos_pool

    days = pd.bdate_range("2022-01-03", periods=300)
    panel = _panel(days)
    f0 = WalkForwardFold(train_dates=days[:100], oos_dates=days[105:200], gap_days=4)
    f1 = WalkForwardFold(train_dates=days[:150], oos_dates=days[190:250], gap_days=39)
    with pytest.raises(ValueError, match="重叠"):
        build_oos_pool(_scores(len(panel)), panel, [f0, f1])


# ── 2. 形状 ──────────────────────────────────────────────────────────────────

def test_schema_and_code_normalization():
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    pool, _ = build_oos_pool(_scores(c.n), c.panel, c.folds)
    assert list(pool.columns) == [
        "date", "code", "score", "fold_id", "is_oos", "train_end", "gap_days", "row_pos",
    ]
    # 与 write_pred_parquet 同一份 code 口径：6 位裸码，不许带交易所后缀
    assert pool["code"].str.fullmatch(r"\d{6}").all()
    assert set(pool["code"]) == {"000001", "600000", "300750"}
    assert pool["is_oos"].all()


def test_no_duplicate_date_code():
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    pool, _ = build_oos_pool(_scores(c.n), c.panel, c.folds)
    assert not pool.duplicated(subset=["date", "code"]).any()


def test_fold_id_assigns_each_date_to_exactly_one_fold():
    from scripts.train_ml_composite import build_oos_pool

    c = _Ctx()
    pool, _ = build_oos_pool(_scores(c.n), c.panel, c.folds)
    per_date = pool.groupby("date")["fold_id"].nunique()
    assert (per_date == 1).all()
    for fid, f in enumerate(c.folds):
        sub = pool[pool["fold_id"] == fid]
        assert set(pd.DatetimeIndex(sub["date"])) == set(pd.DatetimeIndex(f.oos_dates))


def test_all_nan_scores_yield_empty_pool():
    from scripts.train_ml_composite import build_oos_pool, oos_pool_summary

    c = _Ctx()
    values = np.full(c.n, np.nan)
    pool, mask = build_oos_pool(values, c.panel, c.folds)
    assert pool is None and mask is None
    assert oos_pool_summary(pool, mask, values, values, c.dts) is None


# ── 3. 读数语义 ──────────────────────────────────────────────────────────────

def _score_with_ic(days_of_rows: np.ndarray, c: _Ctx, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """构造 label：fold 内 label = sign × score ⇒ 该段逐日 IC = sign（±1）。"""
    score = _scores(c.n, seed=11)
    label = np.full(c.n, np.nan)
    m = np.isin(np.asarray(c.dts), days_of_rows)
    label[m] = sign * score[m]
    return score, label


def test_pooled_reading_differs_from_fold_average():
    """验收判据 ③：折长不等 + 折内 IC 异号时，池子读数必须≠折内平均。

    这里 fold0 段 IC=+1、fold1 段 IC=−1，两段天数之比 3:2 ⇒ 池子 ≈ +0.2，
    折内平均恒为 0（等权）——两条读数必须不同，否则说明还在读折内。
    """
    from scripts.train_ml_composite import build_oos_pool, oos_pool_summary

    c = _Ctx()
    long_days = np.asarray(pd.DatetimeIndex(c.folds[0].oos_dates))
    short_days = np.asarray(pd.DatetimeIndex(c.folds[1].oos_dates))
    score, label = _score_with_ic(long_days, c, +1.0)
    _, label2 = _score_with_ic(short_days, c, -1.0)
    label = np.where(np.isnan(label), label2, label)

    pool, mask = build_oos_pool(score, c.panel, c.folds)
    s = oos_pool_summary(pool, mask, score, label, c.dts)
    assert s is not None
    assert s["pooled_ic"]["n_days"] > 0
    assert s["fold_ic_mean_of_means"] == pytest.approx(0.0, abs=1e-9)
    assert s["pooled_ic"]["ic_mean"] > 0.0
    assert s["pooled_differs_from_fold_avg"] is True


def test_single_fold_pool_equals_fold_reading():
    """单折时池子与折内读数必须相同（否则那个标志在自己撒谎）。"""
    from scripts.train_ml_composite import build_oos_pool, oos_pool_summary

    c = _Ctx()
    one = [c.folds[0]]
    score, label = _score_with_ic(np.asarray(pd.DatetimeIndex(one[0].oos_dates)), c, +1.0)
    pool, mask = build_oos_pool(score, c.panel, one)
    s = oos_pool_summary(pool, mask, score, label, c.dts)
    assert s["n_folds"] == 1
    assert s["pooled_differs_from_fold_avg"] is False
    assert s["pooled_ic"]["ic_mean"] == pytest.approx(s["fold_ic_mean_of_means"], abs=1e-12)


def test_summary_span_and_3y_criterion():
    from scripts.train_ml_composite import build_oos_pool, oos_pool_summary

    c = _Ctx()
    score, label = _score_with_ic(np.asarray(c.dts), c, +1.0)
    pool, mask = build_oos_pool(score, c.panel, c.folds)
    s = oos_pool_summary(pool, mask, score, label, c.dts)
    assert s["n_folds"] == 3
    assert s["span_years"] == pytest.approx(
        (pd.Timestamp(s["date_max"]) - pd.Timestamp(s["date_min"])).days / 365.25, abs=1e-3
    )
    assert s["meets_3y"] is True
    assert s["min_gap_days"] >= 1

    short_panel_days = c.days[:700]
    short_panel = _panel(short_panel_days)
    short_fold = [WalkForwardFold(train_dates=short_panel_days[:100],
                                  oos_dates=short_panel_days[106:400], gap_days=5)]
    sp, smask = build_oos_pool(_scores(len(short_panel)), short_panel, short_fold)
    ss = oos_pool_summary(sp, smask, _scores(len(short_panel)),
                          _scores(len(short_panel), seed=3),
                          short_panel.index.get_level_values("date"))
    assert ss["meets_3y"] is False


# ── 4. 接线（源头断言：产出了却不落盘 / 落了盘却没人读，都等于没做） ─────────

def test_script_wires_pool_to_parquet_and_report():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "train_ml_composite.py").read_text(
        encoding="utf-8"
    )
    # ① 调用点在平滑之后（分数一旦变了池子必须跟着变）
    assert src.count("build_oos_pool(") >= 2  # 定义 + 调用
    assert '"oos_pool.parquet"' in src
    # ② 两个 report 分支都要有 this 格（split / 非 split）
    assert src.count('"oos_pool": oos_pool_summary(') == 2
    # ③ 判据不许写成「有值就够」，必须真的落 differs 标志
    assert "pooled_differs_from_fold_avg" in src
