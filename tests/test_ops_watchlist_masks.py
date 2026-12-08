"""运营总览页「最新名单」的可买集合（缺陷 KO / §70.185）。

修前 `backend/stacking_ops_service.py::_latest_watchlist` 自己写了一份弱掩码：
`sub[sub["code"].map(_is_mainboard)]` —— **只掩板块**，不剔 ST、不剔停牌、不送 caliber。
而生产推分 `predict_ml_composite._apply_st_mask` 恒剔 ST、回测引擎在 GG 之后也剔 ST
⇒ 同一批分数在「运营总览页名单」与「实盘名单」上是两个集合（纪律 76 的第四次命中），
且页面把名次原样展示，用户无法看出差异从哪来。

这些用例守五件事：
1. 掩码**先于**取前 top_n（顺序反了会产出「top_n=10 只列出 7 只」）；
2. ST / 板块 / 停牌三类掩码在该页生效，且计数随 `caliber` 返回；
3. 该页与 `/signals/alpha` 用**同一个构造点**（`core.buyable.signal_universe_mask`），
   不是「两份实现碰巧一致」；
4. `price_ceiling` 在该页保持关闭（低价池是产品口径，不是可买性口径）；
5. 面板加载失败时降级为「不掩 ST/停牌」并**显式披露**（纪律 79），不静默。
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPS = Path(__file__).resolve().parents[1] / "backend" / "stacking_ops_service.py"
_LAST = pd.Timestamp("2026-11-27")


def _ops_mod():
    from backend import stacking_ops_service as mod
    return mod


def _scores(rows: dict[str, float]) -> pd.DataFrame:
    """{code6: score} → 最新日期分数帧（与 `_load_score_frame` 同结构）。"""
    return pd.DataFrame({
        "date": [_LAST] * len(rows),
        "code": list(rows.keys()),
        "score": [float(v) for v in rows.values()],
    })


def _panel(rows: dict[str, dict]) -> pd.DataFrame:
    """{code6: {close, is_st, is_trade}} → 当日截面，index 为 (datetime, instrument)。"""
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index = pd.MultiIndex.from_product([[_LAST], list(df.index)],
                                          names=["datetime", "instrument"])
    return df


def _install_panel(monkeypatch, panel: pd.DataFrame | None):
    import alphaagent.data.adapters.cnequity as cne

    if panel is None:
        def _boom(*a, **kw):
            raise RuntimeError("面板不可用（测试注入）")
        monkeypatch.setattr(cne, "load_panel_from_cne", _boom, raising=False)
    else:
        monkeypatch.setattr(cne, "load_panel_from_cne", lambda *a, **kw: panel,
                            raising=False)


def _all_board_codes(n: int = 4) -> list[str]:
    """主板上真实存在的代码前缀（600/601/603/000/001/002…），避开创业板 300 与科创板 688。"""
    base = ["600001", "600002", "600003", "000001", "000002", "601001", "603001", "002001"]
    return base[:n]


def test_watchlist_masks_before_top_n(monkeypatch):
    """被剔掉的名字不得继续占名次：三名 ST 排在最前，名单应从第 4 名开始。"""
    codes = _all_board_codes(5)                      # 全是主板
    scores = {c: 10.0 - i for i, c in enumerate(codes)}
    panel = _panel({
        codes[0]: {"close": 5.0, "is_st": 1, "is_trade": 1},   # ST，第 1 名
        codes[1]: {"close": 5.0, "is_st": 1, "is_trade": 1},   # ST，第 2 名
        codes[2]: {"close": 5.0, "is_st": 0, "is_trade": 0},   # 停牌，第 3 名
        codes[3]: {"close": 5.0, "is_st": 0, "is_trade": 1},
        codes[4]: {"close": 5.0, "is_st": 0, "is_trade": 1},
    })
    _install_panel(monkeypatch, panel)
    out = _ops_mod()._latest_watchlist(_scores(scores), top_n=2)

    got = [r["code"] for r in out["items"]]
    assert got == codes[3:5], got
    assert out["caliber"]["dropped"]["st"] == 2
    assert out["caliber"]["dropped"]["halted"] == 1
    assert out["caliber"]["n_raw"] == 5
    assert out["caliber"]["n_kept"] == 2
    assert out["pool_size"] == 2


def test_watchlist_excludes_off_board_and_reports_board_caliber(monkeypatch):
    """创业板/科创板不进这份「可执行」名单，且板块剔除个数要计数披露。"""
    scores = {"300001": 9.0, "688001": 8.5, "600001": 8.0, "000001": 7.0}
    panel = _panel({c: {"close": 5.0, "is_st": 0, "is_trade": 1} for c in scores})
    _install_panel(monkeypatch, panel)
    out = _ops_mod()._latest_watchlist(_scores(scores), top_n=10)

    assert [r["code"] for r in out["items"]] == ["600001", "000001"]
    assert out["caliber"]["dropped"]["board"] == 2
    assert out["caliber"]["board"] == "main"


def test_watchlist_caliber_shape_and_low_price_pool_off(monkeypatch):
    """口径体字段齐备；低价池上界在这页恒为 0（产品口径不得混进可买性口径）。"""
    scores = {"600001": 9.0, "600002": 8.0}
    panel = _panel({c: {"close": 2.0, "is_st": 0, "is_trade": 1} for c in scores})
    _install_panel(monkeypatch, panel)
    out = _ops_mod()._latest_watchlist(_scores(scores), top_n=10)

    cal = out["caliber"]
    assert cal["price_ceiling"] == 0.0
    assert cal["dropped"]["price"] == 0, "价格上界关闭时不该剔任何名字"
    assert set(cal["dropped"]) == {"st", "board", "halted", "price"}
    assert cal["not_delivered"] == []
    assert isinstance(cal["boards"], list) and cal["boards"]
    # 2 元股仍进名单（关闭上界），一手金额可算
    assert out["items"][0]["lot_amount"] == pytest.approx(200.0)


def test_watchlist_degrades_visibly_when_panel_missing(monkeypatch):
    """面板取不到时：仍给出名单（只用板块掩码），并把做不到的项写进 not_delivered。"""
    scores = {"600001": 9.0, "300001": 8.0}
    _install_panel(monkeypatch, None)
    out = _ops_mod()._latest_watchlist(_scores(scores), top_n=10)

    assert [r["code"] for r in out["items"]] == ["600001"]
    nd = " ".join(out["caliber"]["not_delivered"])
    assert "exclude_st" in nd and "halted" in nd
    # 价格取不到也要说（否则一手金额静默变 null，用户会以为「不需要本金」）
    assert "close" in nd
    assert out["items"][0]["close"] is None


def test_watchlist_uses_single_mask_construction_point():
    """结构守卫：这一页必须调用 `signal_universe_mask`，且不再自带板块掩码。"""
    src = inspect.getsource(_ops_mod()._latest_watchlist)
    tree = ast.parse(textwrap.dedent(src))

    calls = [n.func.id for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "signal_universe_mask" in calls, calls

    # 自带掩码的特征是**调用** `_is_mainboard`（docstring 里提到它不算）
    assert "_is_mainboard" not in calls, "名单页又自己写了一份板块掩码（缺陷 KO 复发）"
    assert "_is_mainboard" not in [n.attr for n in ast.walk(tree)
                                   if isinstance(n, ast.Attribute)]

    # 「先掩码、后 head」顺序：mask 调用行号 < head 调用行号
    lines = src.split("\n")
    mask_ln = next(i for i, s in enumerate(lines) if "signal_universe_mask(" in s)
    head_ln = next(i for i, s in enumerate(lines) if ".head(top_n)" in s)
    assert mask_ln < head_ln, (mask_ln, head_ln)


def test_backtest_route_aliases_the_same_function():
    """`/signals/alpha` 那条链路用的是同一个函数对象，不是复制品。"""
    from backend.routers import backtest as bt
    from core.buyable import signal_universe_mask

    assert bt._signal_universe_mask is signal_universe_mask
    assert bt._SIGNAL_DROP_KEYS == ("st", "board", "halted", "price")


def test_buyable_module_is_side_effect_free():
    """`core.buyable` 不得在 import 期读面板/碰全局状态（它就是被多处 import 的）。"""
    import core.buyable as b

    src = inspect.getsource(b)
    assert "load_panel" not in src
    assert "trading_config" not in src
    sig = inspect.signature(b.signal_universe_mask)
    assert list(sig.parameters) == ["snap", "snap_panel", "exclude_st", "boards",
                                    "price_ceiling"]
    assert sig.parameters["exclude_st"].default is True
    assert sig.parameters["boards"].default == "main"
    assert sig.parameters["price_ceiling"].default == 0.0
