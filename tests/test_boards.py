"""板块划分的**唯一真源**与门禁可买集合（缺陷 HC / HD，docs §70.130–§70.131）。

背景：同一套「沪深主板」判据在仓库里曾有**四份手写副本**，其中两处漏了名字——

  · `backend/stacking_ops_service.py`  `MAINBOARD_PREFIXES`（8 个前缀，对）
  · `scripts/push_pred_scores.py`      `MB_PREFIX`（对，但注释写了 302 而集合没体现）
  · `backend/services/common.py`       `startswith(("300","301","688","689"))` ⇒ **漏 302**
  · `alphaagent/.../delivery/engine_gate.py`  **一个都没有**（零过滤）

后果不是「参数没调好」，而是**读数的主语错了**：门禁在实盘买不到的名字上建仓
（同分数四窗实测：门禁前 10 名里 40~60% 非主板）。

本测试钉住四件事：
  1. 板块判定表本身（含 302→创业板、688/689→科创、8x/4x/9x→北交所、后缀归一）；
  2. `resolve_boards` 的 fail-closed 语义（未知值报错、空集合报错、缺省=主板）；
  3. **单源守卫**：四处消费者的前缀集合与 `core.boards` 逐位相同（漏一份就红）；
  4. 门禁过滤 `_filter_codes_by_board` 真的按 board 收窄，且 `"all"` 复现旧口径。
"""

from __future__ import annotations

import pytest

from core import boards


# ── 1. 板块判定 ──────────────────────────────────────────────────────────────

def test_board_of_covers_all_a_share_segments() -> None:
    cases = {
        "600519": "main", "601398": "main", "603288": "main", "605117": "main",
        "000001": "main", "001979": "main", "002594": "main", "003816": "main",
        "300750": "chinext", "301029": "chinext", "302132": "chinext",
        "688981": "star", "689009": "star",
        "832000": "bse", "430047": "bse", "871981": "bse", "920003": "bse",
    }
    for code, expect in cases.items():
        assert boards.board_of(code) == expect, code


def test_board_of_normalizes_suffix_and_non_str() -> None:
    """引擎面板给 `000001.SZ`，分数表给 `000001`，int 也可能出现 —— 必须同判。"""
    for raw in ("000001.SZ", "000001.SH", "000001", 1, "sz000001"):
        assert boards.board_of(raw) == "main", raw
    assert boards.board_of("600519.SH") == "main"


def test_board_of_unknown_returns_none_not_guess() -> None:
    """判不出就返回 None（不猜）：调用方要自己决定缺省，别让这里静默归到主板。"""
    assert boards.board_of("999999") is None


def test_is_mainboard_matches_mainboard_prefixes() -> None:
    assert boards.is_mainboard("600519") is True
    assert boards.is_mainboard("300750") is False
    assert boards.is_mainboard("688981") is False


# ── 2. resolve_boards 的 fail-closed 语义 ───────────────────────────────────

def test_resolve_boards_default_is_main_not_all() -> None:
    """**缺键 = 主口径**。这是缺陷 HD 的核心：旧行为（零过滤）没有任何地方声明过。"""
    assert boards.resolve_boards(None) == ("main",)
    assert boards.resolve_boards("main") == ("main",)
    assert boards.resolve_boards("all") == boards.ALL_BOARDS
    assert boards.resolve_boards("main_chinext") == ("main", "chinext")


def test_resolve_boards_rejects_unknown_and_empty() -> None:
    with pytest.raises(ValueError):
        boards.resolve_boards("mainboard")   # 拼错必须报错，不能静默当全板池
    with pytest.raises(ValueError):
        boards.resolve_boards(("main", "gem"))
    with pytest.raises(ValueError):
        boards.resolve_boards([])            # 空集合 = 一只都不许买，不是「不过滤」


def test_filter_codes_keeps_order_and_drops_non_mainboard() -> None:
    codes = ["600519", "300750", "688981", "000001", "302132"]
    assert boards.filter_codes(codes, "main") == ["600519", "000001"]
    assert boards.filter_codes(codes, "main_chinext") == ["600519", "300750", "000001", "302132"]
    assert boards.filter_codes(codes, "all") == codes


# ── 3. 单源守卫（四处消费者必须与板块表逐位相同）──────────────────────────────

def test_consumers_share_one_prefix_table() -> None:
    """手挑前缀必漏第 N+1 个（纪律 102）：每个曾经自带副本的地方都指向同一张表。"""
    from backend import stacking_ops_service
    from core.data import panel as panel_mod

    assert stacking_ops_service.MAINBOARD_PREFIXES == boards.MAINBOARD_PREFIXES
    assert panel_mod.BSE_PREFIXES == boards.BSE_PREFIXES
    assert panel_mod.KECHUANG_PREFIXES == boards.STAR_PREFIXES
    assert panel_mod.CHINEXT_PREFIXES == boards.CHINEXT_PREFIXES

    from alphaagent.data.adapters import cnequity
    assert cnequity.BSE_PREFIXES == boards.BSE_PREFIXES

    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_push_pred_scores_probe", root / "scripts" / "push_pred_scores.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)          # __main__ 守卫下 import 无副作用
    assert module.MB_PREFIX == boards.MAINBOARD_PREFIXES


def test_chinext_prefix_set_includes_302() -> None:
    """302 是创业板 2023 年启用的新段（本库面板真实存在）；旧副本漏了它。"""
    assert "302" in boards.CHINEXT_PREFIXES
    assert boards.board_of("302132") == "chinext"


# ── 4. 门禁过滤真生效（纪律 63：设 vs 不设必须不同）──────────────────────────

def _gate_filter(codes: list[str], **policy_kwargs):
    from alphaagent.factor.mining.delivery.engine_gate import _filter_codes_by_board
    return _filter_codes_by_board(codes, dict(policy_kwargs))


def test_gate_filter_defaults_to_mainboard(monkeypatch) -> None:
    import core.trading_config as trading_config

    monkeypatch.setattr(trading_config, "GATE_BOARD", "main")
    codes = ["600519", "000001", "300750", "688981", "302132", "832000"]
    kept, board, allowed = _gate_filter(codes)
    assert board == "main"
    assert allowed == ("main",)
    assert kept == ["600519", "000001"]


def test_gate_filter_all_restores_previous_behavior() -> None:
    """`"all"` = 2026-12-09 之前的门禁口径（零过滤），用于历史读数对账。"""
    codes = ["600519", "000001", "300750", "688981", "302132", "832000"]
    kept, board, _ = _gate_filter(codes, board="all")
    assert board == "all"
    assert kept == codes


def test_gate_filter_is_not_idle() -> None:
    """设 vs 不设必须给出不同结果 —— 否则这个开关是空转（纪律 63）。"""
    codes = ["600519", "000001", "300750", "688981"]
    main_only, _, _ = _gate_filter(codes, board="main")
    everything, _, _ = _gate_filter(codes, board="all")
    assert main_only != everything


def test_gate_filter_raises_when_pool_empty() -> None:
    """分数里只有非主板名字 + board="main" ⇒ 必须报错，不能静默退回全板池。"""
    with pytest.raises(ValueError):
        _gate_filter(["300750", "688981"], board="main")


def test_gate_ruler_records_board() -> None:
    """口径必须随读数落盘：`_ruler["board"]/["boards"]` 出现在 engine_gate 源码里，
    且 `EngineGateCriteria.board` 默认取配置中心常量（缺键不会静默变 "all"）。"""
    import inspect

    import core.trading_config as trading_config
    from alphaagent.factor.mining.delivery import engine_gate
    from alphaagent.factor.mining.delivery.delivery_criteria import (
        DeliveryCriteria,
        EngineGateCriteria,
    )

    src = inspect.getsource(engine_gate.run_engine_gate)
    assert '_ruler["board"]' in src
    assert '_ruler["boards"]' in src

    assert EngineGateCriteria().board == trading_config.GATE_BOARD
    assert DeliveryCriteria.defaults().engine_gate_dict()["board"] == trading_config.GATE_BOARD


def test_research_spec_validates_board_choices() -> None:
    """spec 三件套之「范围校验」：合法组合名通过，其他一律报错。"""
    import copy

    from alphaagent.factor.mining.research_spec import (
        build_run_research_spec,
        default_research_spec,
    )

    for good in sorted(boards.BOARD_SETS):
        spec = default_research_spec("technical")
        spec["delivery_policy"]["production"]["engine_gate"]["board"] = good
        built = build_run_research_spec(copy.deepcopy(spec))
        assert built["delivery_policy"]["production"]["engine_gate"]["board"] == good

    for bad in ("mainboard", "all,main", "", 1):
        broken = default_research_spec("technical")
        broken["delivery_policy"]["production"]["engine_gate"]["board"] = bad
        with pytest.raises(ValueError):
            build_run_research_spec(broken)
