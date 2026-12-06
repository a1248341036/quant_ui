"""权重向量支路的成交日志（缺陷 GB，§70.104）。

修前 `trades["sold"]` 用 `(hold > 0) & (new_hold <= hold)`：**持有中的票只要当天没被
加仓就会被列进 sold**——「不动」「减仓」「彻底卖出」三件事混在一列里。平盘合成面板
（目标权重恰好等于现行权重）实测日均 **3.90 只 / 持仓 4.00 只**，修复后 **0.97 只**
（= 每天真正换掉的那一只）。

A/B 的守卫量：`turnover` 与 `nav` **逐位相同**（0.2564 / 1.000000 两臂一致）⇒ 只动了
报告列，没动成交路径。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = [f"60000{i}.SH" for i in range(8)]
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"


def _frame(levels: np.ndarray, dates) -> pd.DataFrame:
    out = []
    for i, c in enumerate(CODES):
        lv = levels[:, i]
        out.append(pd.DataFrame({
            "date": dates, "code": c,
            "open": lv, "high": lv, "low": lv, "close": lv,
            "turnover": np.full(len(dates), 0.05),
            "amount": np.full(len(dates), 1e9),
            "am20": np.full(len(dates), 1e9),
            "turn20": np.full(len(dates), 0.05),
            "adjfactor": np.ones(len(dates)),
            "is_st": np.zeros(len(dates)),
        }))
    return pd.concat(out, ignore_index=True)


def _scores(dates) -> pd.DataFrame:
    """逐日轮换 1 名：top4 每天只换 1 只，另 3 只留在名单里。"""
    return pd.DataFrame(
        {c: [float(-((j + i) % len(CODES))) for i in range(len(dates))]
         for j, c in enumerate(CODES)},
        index=pd.DatetimeIndex(dates),
    )


def _run(levels, dates, top_n: int = 4) -> dict:
    frame = _frame(levels, dates)
    return run_backtest(
        frame, codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=1_000_000.0, top_n=top_n, freq="daily", warmup_days=0,
        external_scores=_scores(dates),
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0, selection_mode="top_n",
        sell_down_to_target=False, reject_fallback=False,
        cash_mode=False, limit_flags=False,
    )


def _trades(res: dict) -> pd.DataFrame:
    tr = res["trades"]
    return pd.DataFrame(list(tr)) if not isinstance(tr, pd.DataFrame) else tr


def _codes(cell) -> set[str]:
    return {x for x in str(cell or "").split(",") if x}


@pytest.fixture(scope="module")
def flat_res() -> dict:
    dates = pd.bdate_range("2024-01-02", periods=12)
    levels = np.full((len(dates), len(CODES)), 10.0)
    return _run(levels, dates)


def test_sold_lists_only_exited_names_when_weights_are_flat(flat_res):
    """平盘：目标权重恰好等于现行权重 ⇒ sold 只能是真被换掉的那一只。"""
    tr = _trades(flat_res)
    counts = tr["sold"].fillna("").map(lambda s: len(_codes(s)))
    # 建仓日（第一行）没有卖出
    assert counts.iloc[0] == 0
    assert counts.iloc[1:].max() == 1
    assert counts.iloc[1:].mean() == pytest.approx(1.0)


def test_sold_never_contains_a_name_still_at_target_weight(flat_res):
    """留在名单里的票权重没变，不能被写进 sold（修前它们全在里面）。"""
    tr = _trades(flat_res)
    wh = flat_res["weight_history"]
    nav_dates = [pd.Timestamp(d) for d in flat_res["nav"].index]
    idx = {d: i for i, d in enumerate(nav_dates)}
    for _, row in tr.iterrows():
        i = idx[pd.Timestamp(row["date"])]
        if i == 0:
            continue
        prev = wh[i - 1] or {}
        now = wh[i] or {}
        kept = {c for c in prev if c in now}          # 两期都在 = 权重被重设
        sold = _codes(row["sold"])
        assert not (sold & kept), f"{row['date']} sold 里混进了仍在持仓的 {sold & kept}"


def test_bought_and_sold_are_symmetric_on_flat_prices(flat_res):
    tr = _trades(flat_res)
    row = tr.iloc[1]
    assert len(_codes(row["bought"])) == 1
    assert len(_codes(row["sold"])) == 1
    assert not (_codes(row["bought"]) & _codes(row["sold"]))


def test_report_column_does_not_touch_the_trade_path(flat_res):
    """守卫量：turnover 与 nav 与「只报 1 只」这条改动无关。"""
    tr = _trades(flat_res)
    turn = pd.to_numeric(tr["turnover"], errors="coerce")
    # 建仓 0.5（买一半）+ 之后每天换 1/4
    assert turn.iloc[0] == pytest.approx(0.5)
    assert turn.iloc[1:].tolist() == pytest.approx([0.25] * (len(tr) - 1))
    nav = np.asarray(pd.Series(flat_res["nav"]), dtype=float)
    assert nav[-1] == pytest.approx(1.0)     # 平盘 + 零费用 ⇒ 净值不动


def test_structural_guard_sold_uses_strict_comparison():
    """结构守卫：`new_hold <= hold` 会把「不动」写成「卖出」。"""
    src = SIMULATE.read_text(encoding="utf-8")
    loose = re.findall(r"^\s*sold_codes = .*new_hold <= hold.*$", src, re.MULTILINE)
    assert loose == []
    strict = re.findall(r"^\s*sold_codes = .*new_hold < hold.*$", src, re.MULTILINE)
    assert len(strict) == 1
