"""实时信号页的可买集合（缺陷 KM / §70.183）。

修前 `/api/signals/alpha` 只做 `raw.dropna().sort_values()[:top_n]`：先取前 N 名、
再没有任何掩码，而生产推分 `predict_ml_composite` 是「先剔 ST + 限板块，再取名次」。
两条链路因此是两个集合：信号页列出的名字实盘买不到，且页面上看不到这件事。

这些用例守四件事：
1. 掩码**先于**取前 top_n（顺序反了会产出「top_n=10 只买到 6 只」）；
2. ST / 板块 / 停牌 / 价格四类掩码各自生效且有计数；
3. 做不到的项写进 `not_delivered`（纪律 79：结构性不支持只能显式披露）；
4. 板块口径写错要报错，不静默退回全板池（纪律 78）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"


def _router_mod():
    from backend.routers import backtest as mod
    return mod


def _panel(rows: dict[str, dict]) -> pd.DataFrame:
    """rows: {code: {is_st, is_trade, close}} → 当日截面（index=code）。"""
    return pd.DataFrame.from_dict(rows, orient="index")


def _snap(scores: dict[str, float]) -> pd.Series:
    return pd.Series(scores, dtype="float64").sort_values(ascending=False)


def test_mask_applies_before_top_n_slice():
    """掩码在前、切片在后：被剔掉的名字不得继续占名次。"""
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0, "600003.SH": 7.0,
                  "600004.SH": 6.0, "600005.SH": 5.0})
    panel = _panel({
        "600001.SH": {"is_st": 1, "is_trade": 1, "close": 5.0},   # ST，第 1 名
        "600002.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
        "600003.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
        "600004.SH": {"is_st": 0, "is_trade": 0, "close": 5.0},   # 停牌
        "600005.SH": {"is_st": 0, "is_trade": 1, "close": 5.0},
    })
    mod = _router_mod()
    masked, cal = mod._signal_universe_mask(snap, panel, exclude_st=True, boards="main")

    top2 = list(masked.index[:2])
    assert top2 == ["600002.SH", "600003.SH"], top2
    assert cal["dropped"]["st"] == 1
    assert cal["dropped"]["halted"] == 1
    assert cal["n_raw"] == 5 and cal["n_kept"] == 3


def test_mask_excludes_off_board_names():
    snap = _snap({"688001.SH": 9.0, "300001.SZ": 8.0, "600001.SH": 1.0})
    panel = _panel({c: {"is_st": 0, "is_trade": 1, "close": 5.0} for c in snap.index})
    mod = _router_mod()
    masked, cal = mod._signal_universe_mask(snap, panel, exclude_st=False, boards="main")
    assert list(masked.index) == ["600001.SH"]
    assert cal["dropped"]["board"] == 2
    assert cal["boards"] == ["main"]

    # 换成 all 必须全都留下——口径真的在起作用，不是恒定全剔
    masked_all, cal_all = mod._signal_universe_mask(
        snap, panel, exclude_st=False, boards="all")
    assert len(masked_all) == 3 and cal_all["dropped"]["board"] == 0


def test_price_ceiling_off_by_default_and_opt_in():
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0})
    panel = _panel({"600001.SH": {"is_st": 0, "is_trade": 1, "close": 50.0},
                    "600002.SH": {"is_st": 0, "is_trade": 1, "close": 5.0}})
    mod = _router_mod()
    off, cal_off = mod._signal_universe_mask(snap, panel, exclude_st=False)
    assert len(off) == 2 and cal_off["price_ceiling"] == 0.0

    on, cal_on = mod._signal_universe_mask(
        snap, panel, exclude_st=False, price_ceiling=10.0)
    assert list(on.index) == ["600002.SH"]
    assert cal_on["dropped"]["price"] == 1


def test_missing_columns_are_disclosed_not_silently_ignored():
    """面板缺列 = 做不到，必须进 not_delivered（纪律 79）。"""
    snap = _snap({"600001.SH": 9.0})
    panel = pd.DataFrame({}, index=pd.Index(["600001.SH"], name="code"))
    mod = _router_mod()
    masked, cal = mod._signal_universe_mask(
        snap, panel, exclude_st=True, boards="all", price_ceiling=10.0)
    assert len(masked) == 1
    joined = " | ".join(cal["not_delivered"])
    assert "exclude_st" in joined and "is_trade" in joined and "close" in joined


def test_st_nan_counts_as_not_st_but_is_disclosed():
    """is_st 缺格 ≠ ST：按非 ST 处理，同时把缺格数报出来（纪律 53/54）。"""
    snap = _snap({"600001.SH": 9.0, "600002.SH": 8.0})
    panel = _panel({"600001.SH": {"is_st": np.nan, "is_trade": 1},
                    "600002.SH": {"is_st": 1, "is_trade": 1}})
    mod = _router_mod()
    masked, cal = mod._signal_universe_mask(snap, panel, exclude_st=True, boards="all")
    assert list(masked.index) == ["600001.SH"]
    assert cal["dropped"]["st"] == 1
    assert any("缺格" in s for s in cal["not_delivered"])


def test_unknown_board_raises():
    """板块口径写错必须抛错，不得静默退回全板池（纪律 78）。"""
    snap = _snap({"600001.SH": 9.0})
    panel = _panel({"600001.SH": {"is_st": 0, "is_trade": 1}})
    mod = _router_mod()
    with pytest.raises(ValueError):
        mod._signal_universe_mask(snap, panel, exclude_st=True, boards="mainbord")


def test_route_slices_after_mask():
    """结构守卫：`alpha_signals` 里掩码调用必须早于 `[:top_n]` 切片。"""
    src = _ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "alpha_signals")
    mask_line, slice_line = None, None
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_signal_universe_mask":
            mask_line = min(node.lineno, mask_line or node.lineno)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            if isinstance(node.slice.upper, ast.Name) and node.slice.upper.id == "top_n":
                slice_line = node.lineno if slice_line is None else min(node.lineno, slice_line)
    assert mask_line is not None, "alpha_signals 没调用 _signal_universe_mask"
    assert slice_line is not None, "alpha_signals 没按 top_n 切片"
    assert mask_line < slice_line, f"掩码在第 {mask_line} 行、切片在第 {slice_line} 行"


def test_route_declares_mask_params_with_config_defaults():
    """三只旋钮默认 None → 取配置中心；低价池口径默认关闭。"""
    src = _ROUTER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "alpha_signals")
    names = [a.arg for a in fn.args.args]
    defaults = dict(zip(names[len(names) - len(fn.args.defaults):], fn.args.defaults))
    for name in ("exclude_st", "board", "price_ceiling"):
        assert name in names, f"alpha_signals 缺 {name} 形参"
        assert ast.unparse(defaults[name]) == "None", (name, ast.unparse(defaults[name]))

    body = ast.get_source_segment(src, fn) or ""
    assert "BACKTEST_EXCLUDE_ST" in body and "GATE_BOARD" in body
    assert '"caliber"' in body or "'caliber'" in body
