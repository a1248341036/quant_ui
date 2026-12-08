"""池名「单一真源 + 前后端对账」（缺陷 JN，docs §70.169）。

修前四个页面的股票池下拉各写一份手写字面量：

* `Backtest.vue` / `Dashboard.vue`（信号 + 对比）/ `Composite.vue` 只有
  「科技TMT / 沪深300+中证500+中证1000 / ETF / 场外基金」——**连全A都选不到**，
  于是页面无法复现生产推分（全A主板 + 低价池）与交付门禁（全A）的读数；
* `FactorBacktestDialog.vue` 默认是旧名「全部股票」；
* `Paper.vue` 又单独写「全A主板」。

而 `build_codes` 的 `else` 分支是「未知池名 ⇒ 静默回退 1800 只宽基」。两侧从来没有
对账机制 ⇒ 任一侧多写/写错一个字面量，读数会**换一个池**且不报错（缺陷 JM 就是这么
活下来的：下拉框里两个选项、实际一个池）。

这里钉四件事：
1. `core.store.UNIVERSE_CHOICES` 里的每个名字，`build_codes` 都必须**有实现分支**
   （不能落进 else 回退）；
2. 所有 `.vue` 里股票池下拉的选项值 ⊆ `KNOWN_UNIVERSES`，且四个主页面都提供全A/主板；
3. `GET /api/backtest/universes` 会把「两个名字同一个池」显式标成 `same_as`；
4. 遗留字面量（`paper.JQ_UNIVERSE`、请求模型默认值）与配置中心同源。
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from backend.services import common as c
from core import store

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "static" / "src"

PANEL = ["000001", "000002", "600000", "600001", "300001", "688001"]
WIDE = ["000001", "600000", "300001"]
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
    import core.data as cd
    monkeypatch.setattr(cd, "load_panel_codes", lambda: set(PANEL))
    monkeypatch.setattr(cd, "load_etf_panel_codes", lambda: set())
    monkeypatch.setattr(cd, "load_fund_nav_codes", lambda: set())
    monkeypatch.setattr(c, "load_etf", lambda: pd.DataFrame({"code": []}))
    monkeypatch.setattr(c, "load_fund", lambda: pd.DataFrame({"code": []}))
    monkeypatch.setattr(c.boards, "board_of", _fake_board_of)
    for name in ("QUANT_EXCLUDE_BSE", "QUANT_EXCLUDE_KECHUANG",
                 "QUANT_EXCLUDE_CHINEXT"):
        monkeypatch.delenv(name, raising=False)


# ── 1. 真源里的每个名字都必须有实现分支 ────────────────────────────────


def test_every_choice_resolves_without_fallback(fake_pools, capsys):
    """`UNIVERSE_CHOICES` 的每个名字都不许触发「未知股票池 ⇒ 回退宽基」告警。

    这是修完 JM 之后**唯一**能挡住下一处漂移的结构守卫：谁往真源里加一个名字却忘了
    在 `build_codes` 里加分支，这里立刻红。
    """
    for name in store.STOCK_UNIVERSE_CHOICES:
        capsys.readouterr()
        c.build_codes(name, False)
        err = capsys.readouterr().err
        assert "未知股票池" not in err, f"{name} 没有实现分支，落进了回退"


def test_unknown_name_is_the_only_one_that_warns(fake_pools, capsys):
    c.build_codes("乱写的池名XYZ", False)
    assert "未知股票池" in capsys.readouterr().err


def test_is_known_universe_accepts_legacy_names():
    assert store.is_known_universe("全部股票") is True      # 旧名归一后仍是已知池
    assert store.is_known_universe(" 全部A股 ") is True
    assert store.is_known_universe("乱写的池名XYZ") is False


# ── 2. 前端下拉框与后端真源对账 ────────────────────────────────────────

_OPTION_RE = re.compile(r"<option[^>]*>([^<]+)</option>")


def _universe_option_lines() -> list[tuple[str, str]]:
    """所有含 `universe` 的 select 行 → (文件, 选项文本)。"""
    out: list[tuple[str, str]] = []
    for path in sorted(SRC.rglob("*.vue")):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "universe" not in line or "<option" not in line:
                continue
            for label in _OPTION_RE.findall(line):
                out.append((path.name, label.strip()))
    return out


def test_vue_universe_options_are_known_to_backend():
    """UI 能送出的池名必须 ⊆ 后端真的实现了分支的名字。

    修前这条对账根本不存在：`FactorBacktestDialog.vue` 送「全部股票」而
    `build_codes` 没有分支，静默回退 1800 只（缺陷 JM 的观测形态）。
    """
    options = _universe_option_lines()
    assert options, "没扫到任何股票池下拉框，守卫失效"
    for fname, label in options:
        # 选项文本可能带括注（如「全部A股（旧名「全部股票」）」），取主名
        name = re.split(r"[（(]", label, maxsplit=1)[0].strip()
        assert store.is_known_universe(name), f"{fname} 提供了后端不认识的池名 {name!r}"


@pytest.mark.parametrize("vue", [
    "Backtest.vue", "Dashboard.vue", "Composite.vue", "Paper.vue",
])
def test_main_pages_offer_all_a_and_mainboard(vue):
    """主回测页/仪表盘/组合页/持仓页都必须能选全A与全A主板。

    修前这四个页面只有宽基（1800 只），页面读数与生产推分（全A主板 + close ≤ 10 元）
    的主语不同源 ⇒ 「页面看着好、实盘买不到」。
    """
    text = (SRC / "views" / vue).read_text(encoding="utf-8")
    assert store.ALL_A_UNIVERSE in text
    assert store.MAINBOARD_UNIVERSE in text


def test_factor_lab_dialog_no_longer_sends_legacy_name():
    text = (SRC / "components" / "alphaagent" /
            "FactorBacktestDialog.vue").read_text(encoding="utf-8")
    assert "universe: '全部A股'" in text
    assert 'value="全部股票"' not in text


# ── 3. `/universes` 把「两个名字一个池」显式标出来 ─────────────────────


def test_universes_endpoint_marks_identical_pools(monkeypatch):
    from backend.routers import backtest as bt

    monkeypatch.setattr(bt.services, "build_codes",
                        lambda name, kc=False: ["600000", "000001"])
    out = bt.universes(exclude_kechuang=True)
    stocks = out["stocks"]
    assert stocks[0].get("same_as") is None
    assert all(i.get("same_as") == stocks[0]["name"] for i in stocks[1:])
    assert all(i["n_codes"] == 2 for i in stocks)


def test_universes_endpoint_keeps_distinct_pools_apart(monkeypatch):
    from backend.routers import backtest as bt

    sizes = {store.TECH_UNIVERSE: 89, store.MAINBOARD_UNIVERSE: 3212,
             store.ALL_A_UNIVERSE: 5249, store.WIDE_UNIVERSE: 1800}
    monkeypatch.setattr(
        bt.services, "build_codes",
        lambda name, kc=False: [str(i) for i in range(sizes[name])])
    out = bt.universes(exclude_kechuang=False)
    assert all("same_as" not in i for i in out["stocks"])
    assert [i["n_codes"] for i in out["stocks"]] == [89, 3212, 5249, 1800]


def test_universes_endpoint_survives_missing_data(monkeypatch):
    from backend.routers import backtest as bt

    def _boom(name, kc=False):
        raise RuntimeError("池素材缺失")

    monkeypatch.setattr(bt.services, "build_codes", _boom)
    out = bt.universes(with_counts=True)
    assert out["stocks"][0]["n_codes"] is None
    assert "池素材缺失" in out["stocks"][0]["error"]


# ── 4. 遗留字面量与配置中心同源 ────────────────────────────────────────


def test_paper_jq_universe_is_store_constant():
    from backend.routers import paper
    assert paper.JQ_UNIVERSE == store.MAINBOARD_UNIVERSE


def test_request_models_default_to_store_default():
    from backend.routers.backtest import BacktestRequest
    assert BacktestRequest.model_fields["universe"].default == store.DEFAULT_UNIVERSE
    from backend.routers.alphaagent import BacktestFactorRequest
    assert (BacktestFactorRequest.model_fields["universe"].default
            == store.ALL_A_UNIVERSE)
