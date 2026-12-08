"""股票池名展开口径（缺陷 JM，docs §70.168）。

修前 `build_codes` 只有「科技TMT / ETF / 场外基金」三个分支，其余任何池名都落进
`else` 读 `data/stock/universe.csv`（1800 只 = 沪深300+中证500+中证1000 成分并集）
⇒ 「全部股票」「全A主板」「全部A股」以及任何拼错的池名全部拿到同一个 1800 只池，
覆盖面板 5249 只的 34.3%，且静默不报错。

这里用假的池素材把四条口径钉住，不依赖真实数据文件：
全市场 / 主板 / 宽基 / 未知名（告警 + 回退）。
"""
from __future__ import annotations

import pandas as pd
import pytest

from backend.services import common as c
from core import store

PANEL = ["000001", "000002", "600000", "600001", "300001", "301002", "688001", "302001"]
WIDE = ["000001", "600000", "300001"]          # 指数成分快照只有 3 只
TECH = ["000002", "600001"]


def _fake_board_of(code: str) -> str:
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith(("300", "301", "302")):
        return "chinext"
    if code.startswith(("8", "4", "9")):
        return "bse"
    return "main"


@pytest.fixture()
def fake_pools(monkeypatch):
    monkeypatch.setattr(c, "load_universe",
                        lambda: pd.DataFrame({"code": WIDE, "name": list("xyz")}))
    monkeypatch.setattr(c, "load_tech",
                        lambda: pd.DataFrame({"code": TECH, "name": list("yz")}))
    monkeypatch.setitem(__import__("sys").modules, "core.data",
                        __import__("core.data", fromlist=["x"]))
    import core.data as cd
    monkeypatch.setattr(cd, "load_panel_codes", lambda: set(PANEL))
    monkeypatch.setattr(c.boards, "board_of", _fake_board_of)
    for name in ("QUANT_EXCLUDE_BSE", "QUANT_EXCLUDE_KECHUANG",
                 "QUANT_EXCLUDE_CHINEXT"):
        monkeypatch.delenv(name, raising=False)


def test_normalize_merges_legacy_all_a_names():
    assert store.normalize_universe("全部股票") == store.ALL_A_UNIVERSE
    assert store.normalize_universe(" 全部A股 ") == store.ALL_A_UNIVERSE
    assert store.normalize_universe("全A主板") == store.MAINBOARD_UNIVERSE


def test_all_a_is_panel_pool_not_index_snapshot(fake_pools):
    codes = c.build_codes("全部A股", False)
    assert codes == sorted(PANEL)
    # 「全部股票」是同一个口径的旧名
    assert c.build_codes("全部股票", False) == codes
    # 且与宽基不再重合（修前两者逐位相同）
    assert codes != sorted(set(WIDE) & set(PANEL))


def test_all_a_does_not_read_universe_csv(fake_pools, monkeypatch):
    """结构性守卫：全市场口径不许再经由 `universe.csv`（哪怕文件缺失也要能出池）。"""
    def _boom():
        raise AssertionError("全市场池不该读 universe.csv")

    monkeypatch.setattr(c, "load_universe", _boom)
    assert len(c.build_codes("全部A股", False)) == len(PANEL)


def test_mainboard_is_main_board_subset(fake_pools):
    codes = c.build_codes("全A主板", False)
    assert codes == ["000001", "000002", "600000", "600001"]
    # 与 paper 侧 `_jq_mainboard_codes` 同一真源，不再是第二份定义
    from backend.routers import paper
    paper._jq_codes_cache = None
    try:
        assert paper._jq_mainboard_codes() == codes
    finally:
        paper._jq_codes_cache = None


def test_wide_pool_is_index_snapshot(fake_pools):
    assert c.build_codes(store.WIDE_UNIVERSE, False) == sorted(set(WIDE) & set(PANEL))


def test_unknown_pool_warns_and_falls_back(fake_pools, capsys):
    codes = c.build_codes("乱写的池名XYZ", False)
    err = capsys.readouterr().err
    assert codes == sorted(set(WIDE) & set(PANEL)), "未知名必须显式回退宽基"
    assert "未知股票池" in err and "缺陷 JM" in err


def test_known_wide_pool_does_not_warn(fake_pools, capsys):
    c.build_codes(store.WIDE_UNIVERSE, False)
    assert "未知股票池" not in capsys.readouterr().err


def test_exclude_kechuang_applies_to_all_a(fake_pools):
    codes = c.build_codes("全部A股", True)
    assert codes == ["000001", "000002", "600000", "600001"]
    codes_no_kc = c.build_codes("全部A股", False)
    assert set(codes) < set(codes_no_kc)


def test_bse_default_excluded_for_all_a(fake_pools, monkeypatch):
    monkeypatch.setattr(c, "load_panel_codes", None, raising=False)
    import core.data as cd
    monkeypatch.setattr(cd, "load_panel_codes",
                        lambda: set(PANEL) | {"830001"})
    assert "830001" not in c.build_codes("全部A股", False)


def test_panel_argument_overrides_loader(fake_pools):
    panel = pd.DataFrame({"code": ["000001", "600000"]})
    assert c.build_codes("全部A股", False, panel=panel) == ["000001", "600000"]
