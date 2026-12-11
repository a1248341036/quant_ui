# -*- coding: utf-8 -*-
"""基本面插件 PIT 锚点 / 报告期单调性 / 初始状态种子的回归（§70.249 缺陷 NJ）。

四个被测口径（任何一条回归都会让面板重新出现前视或旧值回退）：

1. **锚点严格次一日**：``ann_date`` 当日不用（与离线路径
   ``panel.py::expand_quarterly_fundamentals_pit`` 的 ``np.searchsorted(side="right")`` 同口径）；
   ``ALPHA_FUNDAMENTAL_PIT_SAME_DAY=1`` 才回到旧口径，且 ``attrs["pit_anchor"]`` 必须如实标注。
2. **同一天公告两期**：按 ``end_date`` 排序取更晚那期，结果与物理行序无关。
3. **报告期单调**：晚公告一个**更老**报告期的更正/重述不许让展开值回退（``cum_max`` 过滤）。
4. **初始状态种子**：``start`` 前 400 天外的最后一份可见状态必须作为网格首日的初始值保留，
   否则公告节奏慢的票会整段缺值或回落到更老的报告期。

另外守两条工程纪律：curated 缺数据集必须抛错（除非显式允许部分），以及
``attrs`` 里带上数据集清单与缺失清单。
"""

from __future__ import annotations

import datetime

import pandas as pd
import polars as pl
import pytest

from alphaagent.data.adapters.plugins import fundamental


# ── 合成 curated 夹具 ────────────────────────────────────────────────

_DATE_COLS = ("end_date", "ann_date")

# 每个数据集的「代表列」：只写这一列，其余声明列会被 _select_and_rename 告警跳过
_DS_VALUE_COL = {
    "balancesheet": "total_assets",
    "income": "n_income_attr_p",
    "cashflow": "n_cashflow_act",
    "fina_indicator": "roe",
}


def _write_curated(root, rows_by_ds: dict[str, list[dict]]) -> None:
    for ds, rows in rows_by_ds.items():
        path = root / ds
        path.mkdir(parents=True, exist_ok=True)
        df = pl.DataFrame(rows).with_columns(
            [pl.col(c).str.to_date("%Y-%m-%d") for c in _DATE_COLS]
        )
        df.write_parquet(path / "part-merged.parquet")


def _record(symbol: str, end: str, ann: str, value: float) -> dict:
    """一条记录在四个数据集里同值出现（只需保证 total_assets 可控即可判定）。"""
    return {
        "symbol": symbol,
        "end_date": end,
        "ann_date": ann,
        "total_assets": value,
        "n_income_attr_p": value,
        "n_cashflow_act": value,
        "roe": value,
    }


@pytest.fixture()
def curated(tmp_path, monkeypatch):
    """把 curated 根指向临时目录，保证测试不碰真实数据。"""

    def _build(rows: list[dict]) -> None:
        root = tmp_path / "curated"
        by_ds = {ds: [] for ds in _DS_VALUE_COL}
        for rec in rows:
            for ds, col in _DS_VALUE_COL.items():
                by_ds[ds].append(
                    {
                        "symbol": rec["symbol"],
                        "end_date": rec["end_date"],
                        "ann_date": rec["ann_date"],
                        col: rec[col],
                    }
                )
        _write_curated(root, by_ds)
        monkeypatch.setenv("ALPHA_CURATED_ROOT", str(root))
        monkeypatch.delenv("ALPHA_FUNDAMENTAL_PIT_SAME_DAY", raising=False)
        monkeypatch.delenv("ALPHA_FUNDAMENTAL_ALLOW_PARTIAL", raising=False)

    return tmp_path, _build


def _ts(day: str | datetime.date):
    """日期列在输出里是 ``datetime64[ms]``：与 ``datetime.date`` 直接比较会**静默得到空集**
    （pandas 不在 ms 精度上与 date 对齐，也不报错），故一律经 Timestamp 比较。"""
    return pd.Timestamp(day)


def _row_on(pdf, symbol: str, day):
    hit = pdf[(pdf["ts_code"] == symbol) & (pdf["trade_date"] == _ts(day))]
    assert len(hit) <= 1, f"{symbol} {day} 出现多行"
    return None if hit.empty else hit.iloc[0]


def _load(**kw):
    return fundamental.load("fundamental", **kw)


# ── 1. 锚点严格次一日 ───────────────────────────────────────────────


def test_announcement_day_not_used_next_bar_is(curated):
    _, build = curated
    build([_record("000001.SZ", "2024-03-31", "2024-04-26", 111.0)])

    pdf = _load(start="2024-04-20", end="2024-05-10")
    # 2024-04-26 是周五，公告当日不得出现（整行被 drop_nulls 掉）
    assert _row_on(pdf, "000001.SZ", datetime.date(2024, 4, 26)) is None
    nxt = _row_on(pdf, "000001.SZ", datetime.date(2024, 4, 29))
    assert nxt is not None, "次一交易日必须生效"
    assert nxt["funda_total_assets"] == 111.0
    assert nxt["end_date"] == _ts(datetime.date(2024, 3, 31))


def test_same_day_env_restores_old_caliber(curated, monkeypatch):
    _, build = curated
    build([_record("000001.SZ", "2024-03-31", "2024-04-26", 111.0)])
    monkeypatch.setenv("ALPHA_FUNDAMENTAL_PIT_SAME_DAY", "1")

    pdf = _load(start="2024-04-20", end="2024-05-10")
    assert pdf.attrs["pit_anchor"] == "same_day"
    today = _row_on(pdf, "000001.SZ", datetime.date(2024, 4, 26))
    assert today is not None and today["funda_total_assets"] == 111.0


def test_default_attrs_anchor_and_datasets(curated):
    _, build = curated
    build([_record("000001.SZ", "2024-03-31", "2024-04-26", 111.0)])

    pdf = _load(start="2024-04-01", end="2024-05-10")
    assert pdf.attrs["pit_anchor"] == "strict_next_day"
    assert sorted(pdf.attrs["funda_datasets"]) == sorted(_DS_VALUE_COL)
    assert pdf.attrs["funda_datasets_missing"] == []


# ── 2. 同日两期：取报告期更晚的一期 ──────────────────────────────────


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_periods_same_day_keep_later_period(curated, order):
    _, build = curated
    recs = [
        _record("000001.SZ", "2023-12-31", "2024-04-29", 100.0),
        _record("000001.SZ", "2024-03-31", "2024-04-29", 200.0),
    ]
    build([recs[i] for i in order])

    pdf = _load(start="2024-04-20", end="2024-05-10")
    row = _row_on(pdf, "000001.SZ", datetime.date(2024, 4, 30))
    assert row is not None
    assert row["end_date"] == _ts(datetime.date(2024, 3, 31)), "同日两期应取更晚报告期"
    assert row["funda_total_assets"] == 200.0


# ── 3. 晚公告更老报告期：不许回退 ─────────────────────────────────────


def test_late_older_period_does_not_roll_back(curated):
    _, build = curated
    build(
        [
            _record("000002.SZ", "2023-09-30", "2024-01-10", 10.0),
            _record("000002.SZ", "2023-12-31", "2024-04-26", 20.0),
            # 更正/重述：更晚公告一个更老的报告期
            _record("000002.SZ", "2023-06-30", "2024-06-14", 30.0),
        ]
    )

    pdf = _load(start="2024-03-01", end="2024-07-01")
    row = _row_on(pdf, "000002.SZ", datetime.date(2024, 7, 1))
    assert row is not None
    assert row["end_date"] == _ts(datetime.date(2023, 12, 31)), "报告期不许回退"
    assert row["funda_total_assets"] == 20.0


# ── 4. start 之前的最后状态必须留作初始值 ────────────────────────────


def test_seed_row_before_lookback_window(curated):
    _, build = curated
    # 唯一一份公告在 start-400 天之外
    build([_record("000003.SZ", "2022-12-31", "2023-02-10", 7.0)])

    pdf = _load(start="2024-01-01", end="2024-02-01")
    first = _row_on(pdf, "000003.SZ", datetime.date(2024, 1, 2))
    assert first is not None, "start 前最后一份可见状态必须保留为初始值"
    assert first["funda_total_assets"] == 7.0
    assert first["end_date"] == _ts(datetime.date(2022, 12, 31))


def test_seed_keeps_latest_visible_period_not_older(curated):
    _, build = curated
    build(
        [
            _record("000004.SZ", "2021-03-31", "2021-09-30", 55.0),
            # 更晚公告但报告期更老 ⇒ 种子必须是 2021-03-31
            _record("000004.SZ", "2019-12-31", "2022-07-29", 44.0),
        ]
    )

    pdf = _load(start="2024-03-01", end="2024-03-15")
    row = _row_on(pdf, "000004.SZ", datetime.date(2024, 3, 1))
    assert row is not None
    assert row["end_date"] == _ts(datetime.date(2021, 3, 31))
    assert row["funda_total_assets"] == 55.0


# ── 5. 缺数据集：抛错而不是静默降级 ──────────────────────────────────


def test_missing_dataset_raises(curated, monkeypatch, tmp_path):
    _, build = curated
    build([_record("000001.SZ", "2024-03-31", "2024-04-26", 111.0)])
    import shutil

    shutil.rmtree(tmp_path / "curated" / "cashflow")

    with pytest.raises(ValueError, match="cashflow"):
        _load(start="2024-04-01", end="2024-05-10")


def test_missing_dataset_allowed_explicitly(curated, monkeypatch, tmp_path):
    _, build = curated
    build([_record("000001.SZ", "2024-03-31", "2024-04-26", 111.0)])
    import shutil

    shutil.rmtree(tmp_path / "curated" / "cashflow")
    monkeypatch.setenv("ALPHA_FUNDAMENTAL_ALLOW_PARTIAL", "1")

    pdf = _load(start="2024-04-01", end="2024-05-10")
    assert "cashflow" in pdf.attrs["funda_datasets_missing"]
    assert "cashflow" not in pdf.attrs["funda_datasets"]
    assert _row_on(pdf, "000001.SZ", datetime.date(2024, 4, 29)) is not None
