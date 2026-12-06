"""缺陷 FX（§70.100）：向量化支路的名数硬门与两个丢弃的旋钮。

向量化支路 = `cash_mode=False` 或 `long_short=True`（`prepare.py:367`
``use_cash = bool(cash_mode) and not long_short``）。修前三件事都静默：

1. **名数硬门**：``if len(ordered_sel) >= min_cand``——而 ``industry_cap`` 与
   ``SelectionPolicy.gate`` 都会缩短可选队列 ⇒ 可投名数一旦小于请求名数，
   整条腿**空仓**（nav 恒 1.0、无成交、无拒单、无告警），与现金支路
   「有几只持几只」的语义相反。合成面板实测（6 只票 / top_n=4 /
   ``industry_cap=1`` / 两个行业）：现金支路持 2 只（nav 0.9888），
   向量化支路 nav 恒 1.0000。
2. **多空腿凑不齐**时同样跳过，但修前与「当天没有候选」长得一模一样。
3. **``weight_mode`` / ``max_weight`` 在向量化支路不生效**（该支路写死等权：
   ``new_hold[chosen] = remain_long / len(chosen)``），修前无任何提示。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = ["000001", "000002", "000003", "000004", "000005", "000006"]
# 两个行业 × 3 只：industry_cap=1 ⇒ 可投名数只有 2 < top_n=4
INDUSTRY = {c: ("银行" if i < 3 else "医药") for i, c in enumerate(CODES)}
DATES = pd.bdate_range("2024-01-02", periods=140)


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for code in CODES:
        base = 10.0 + int(code[-1])
        close = base * np.cumprod(1.0 + rng.normal(0, 0.01, len(DATES)))
        open_ = close * (1 + rng.normal(0, 0.002, len(DATES)))
        amount = rng.uniform(5e7, 2e8, len(DATES))
        frames.append(pd.DataFrame({
            "date": DATES, "code": code, "open": open_,
            "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997,
            "close": close, "amount": amount,
            "turnover": rng.uniform(0.5, 5.0, len(DATES)),
            "volume": amount / close,
            # 引擎 prepare 直接 pivot 这一列（`prepare.py` 的 turn20），缺了 KeyError
            "turn20": rng.uniform(0.5, 5.0, len(DATES)),
        }))
    panel = pd.concat(frames, ignore_index=True)
    panel["am20"] = panel.groupby("code")["amount"].transform(
        lambda s: s.rolling(20, min_periods=15).mean())
    return panel


BASE = dict(top_n=4, freq="monthly", warmup_days=0, amount_q=0.0,
            affordable=False, buffer_ratio=0.0, no_trade_band=0.0)
START = str(DATES[70].date())
END = str(DATES[-1].date())
# 因子取自引擎自算因子集（`build_factor_frames`），不依赖面板额外列
FACTOR = "turn20"


def _run(**kw):
    return run_backtest(_panel(), CODES, FACTOR, False, START, END, 1_000_000.0,
                        industry_map=INDUSTRY, **BASE, **kw)


def _last_holdings(res) -> dict:
    hist = res.get("positions_history") or []
    return hist[-1] if hist and isinstance(hist[-1], dict) else {}


# ── 1. 名数硬门：可投名数不足时按实际名数建仓 ──────────────

def test_vector_branch_holds_available_names_instead_of_going_flat() -> None:
    res = _run(cash_mode=False, industry_cap=1)
    held = _last_holdings(res)
    assert len(held) == 2, f"应按实际可投名数 2 建仓，实际 {held}"
    nav = pd.Series(res["nav"]).astype(float)
    assert not np.allclose(nav, 1.0), "修前该臂 nav 恒 1.0（整条腿空仓）"


def test_vector_branch_thin_universe_prints_warning(capsys) -> None:
    _run(cash_mode=False, industry_cap=1)
    err = capsys.readouterr().err
    assert "缺陷 FX" in err and "可投名数" in err


def test_cash_branch_thin_universe_unchanged() -> None:
    """现金支路本来就有「有几只持几只」的语义，不受本次改动影响。"""
    res = _run(industry_cap=1)
    assert len(_last_holdings(res)) == 2


# ── 2. 多空腿凑不齐：仍然跳过，但必须留痕 ──────────────────

def test_long_short_thin_universe_skips_with_warning(capsys) -> None:
    res = _run(long_short=True, short_n=2, industry_cap=1)
    err = capsys.readouterr().err
    assert "多空腿可投名数" in err and "缺陷 FX" in err
    # 语义保持不变：市场中性组合凑不齐两腿就空仓（不是缺陷，只是必须有痕）
    assert _last_holdings(res) == {}
    assert np.allclose(pd.Series(res["nav"]).astype(float), 1.0)


# ── 3. 两个丢弃的旋钮必须有可见告警 ────────────────────────

@pytest.mark.parametrize("kw", [
    {"weight_mode": "score"},
    {"max_weight": 0.2},
])
def test_vector_branch_warns_when_weight_mode_cannot_apply(kw, capsys) -> None:
    _run(cash_mode=False, **kw)
    err = capsys.readouterr().err
    assert "只做等权" in err and "缺陷 FX" in err


def test_cash_branch_weight_mode_still_live() -> None:
    """同一个旋钮在现金支路上必须真的改变净值（否则告警就失去意义）。"""
    equal = pd.Series(_run(weight_mode="equal")["nav"]).astype(float)
    score = pd.Series(_run(weight_mode="score")["nav"]).astype(float)
    assert not np.allclose(equal, score)


# ── 4. 默认口径不受影响：名数够时与修前逐位相同 ────────────

def test_enough_candidates_keeps_requested_name_count() -> None:
    res = _run(cash_mode=False)
    assert len(_last_holdings(res)) == BASE["top_n"]
    res_cash = _run()
    assert len(_last_holdings(res_cash)) == BASE["top_n"]
