"""缺陷 JB（§70.162）：「最新名单」链路必须与回测/门禁同一个可买集合。

修前 `/signals` 与 `/signals/orders`（真隔夜单）只做
``am20 notna & turn>0 & close notna``，**不带** ST 剔除与 am20 分位收窄，
而回测页（``BACKTEST_EXCLUDE_ST`` / ``AMOUNT_Q``）与生产推分链路都带
⇒ 名单会落在实盘买不到的名字上（纪律 76 的第三次复现）。

本文件锁四件事：
1. `exclude_st` / `amount_q` 真能从名单里剔人（不是空转，纪律 63）；
2. 剔掉几只、阈值多少随名单一起交出去（`caliber`，纪律 190）；
3. 面板拿不到 `is_st` 时**告警但不静默失败**（纪律 79）；
4. 路由族三个入口都带上了这两个字段（纪律 61）。
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from core.engine import latest_signals

CODES = ["000001", "000002", "000003", "000004"]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _panel(st_code: str | None = "000003", with_st_col: bool = True,
           am_by_code: dict[str, float] | None = None) -> pd.DataFrame:
    """4 只票 × 80 个交易日；涨速不同以便 mom20 有确定排序。"""
    am_by_code = am_by_code or {"000001": 4e8, "000002": 3e8,
                                "000003": 2e8, "000004": 1e8}
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    rows = []
    for code, slope, base in (("000001", +0.02, 10.0), ("000002", +0.01, 20.0),
                              ("000003", +0.005, 30.0), ("000004", -0.01, 40.0)):
        path = base * np.cumprod(np.full(len(idx), 1 + slope))
        is_last = idx[-1]
        for d, c in zip(idx, path):
            row = {"date": d, "code": code, "close": c, "open": c, "high": c, "low": c,
                   "volume": 1e6, "amount": am_by_code[code],
                   "am20": am_by_code[code], "turn20": 0.02, "turnover": 0.02}
            if with_st_col:
                row["is_st"] = 1 if (code == st_code and d == is_last) else 0
            rows.append(row)
    return pd.DataFrame(rows)


def _run(panel, **kwargs):
    caliber: dict = {}
    sig, _ = latest_signals(panel, CODES, "mom20", False, top_n=4,
                            caliber_out=caliber, **kwargs)
    return sig, caliber


def test_exclude_st_drops_st_name_from_list():
    sig, cal = _run(_panel(), exclude_st=True)
    assert "000003" not in sig["code"].tolist()
    assert cal["st_applied"] is True
    assert cal["st_in_universe"] == 1
    assert cal["st_dropped"] == 1
    assert cal["exclude_st"] is True


def test_without_exclude_st_the_st_name_survives():
    sig, cal = _run(_panel(), exclude_st=False)
    assert "000003" in sig["code"].tolist()
    assert cal["st_dropped"] == 0
    assert cal["st_applied"] is False


def test_amount_q_drops_low_liquidity_half_and_reports_threshold():
    sig, cal = _run(_panel(), exclude_st=False, amount_q=0.5)
    # am20 = 4/3/2/1 亿 ⇒ 50% 分位 2.5 亿 ⇒ 剔掉 2 亿与 1 亿两只
    assert sorted(sig["code"].tolist()) == ["000001", "000002"]
    assert cal["am_threshold_yuan"] == 2.5e8
    assert cal["amount_q_dropped"] == 2
    assert cal["amount_q"] == 0.5


def test_amount_q_zero_is_a_caliber_not_a_fallback():
    """`amount_q=0` 是「不做流动性收窄」这个口径，不是缺值（红线 2）。"""
    sig, cal = _run(_panel(), exclude_st=False, amount_q=0.0)
    assert len(sig) == 4
    assert cal["am_threshold_yuan"] is None
    assert cal["amount_q_dropped"] == 0


def test_missing_is_st_column_warns_instead_of_silently_passing(capsys):
    panel = _panel(with_st_col=False)
    sig, cal = _run(panel, exclude_st=True)
    assert cal["st_applied"] is False          # 「没做」必须能被读出来
    assert len(sig) == 4                        # 但不静默崩、也不静默改名单
    assert "缺陷 JB" in capsys.readouterr().err


def test_caliber_out_is_optional():
    sig, _ = latest_signals(_panel(), CODES, "mom20", False, top_n=4,
                            exclude_st=True, amount_q=0.5)
    assert "000003" not in sig["code"].tolist()


def test_both_masks_compose():
    sig, cal = _run(_panel(), exclude_st=True, amount_q=0.5)
    # ST 先剔（000003）再按 2.5 亿分位剔（000004）⇒ 只剩 000001/000002；
    # 两只掩码各自只数「自己这一层剔掉的、且本来有分数的」，不重复计数。
    assert sig["code"].tolist() == ["000001", "000002"]
    assert cal["st_dropped"] == 1
    assert cal["amount_q_dropped"] == 1
    assert cal["am_threshold_yuan"] == 2.5e8


def test_router_family_exposes_buyable_knobs():
    """纪律 61：路由族（GET/POST /signals + /signals/orders）三个入口都要带。"""
    src = (ROOT / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")
    assert src.count("exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST") >= 2
    assert src.count("amount_q: float = trading_config.AMOUNT_Q") >= 2
    assert src.count("exclude_st=req.exclude_st, amount_q=req.amount_q") >= 2
    assert src.count("exclude_st=exclude_st, amount_q=amount_q") >= 1
    assert '"caliber": sig_caliber' in src
