"""模拟盘「池名 → 代码表 / 面板」必须覆盖页面能选出的每个池（缺陷 JO，docs §70.170）。

修前 `backend/routers/paper.py::_stock_codes_by_universe()` 手写三个键
（科技TMT / 宽基 / 全A主板），而 `Paper.vue` 的「股票池」下拉有**四个**股票选项：

* `core.paper.rebalance._run_one_factor` / `_run_one_event` 第一句就是
  `codes = codes_by_universe.get(acc["universe"])`，取不到就
  `return {"processed": "error", "message": f"未知股票池: {...}"}`；
* `paper_run` 的分组也是手写字面量（`not in ("ETF", JQ_UNIVERSE)` / `== "ETF"`），
  于是「全部A股」账户先被塞进 normal 分组，再在代码表里查不到 ⇒ **户建得出来、
  每次运行都报错**，页面表现是「今天没成交」。

`Paper.vue` 在缺陷 JN 里刚被加进「全部A股」选项（之前连全A都选不到），
所以这条是 JN 的直接欠账：JN 只对账了「UI 字面量 ⊆ 后端认识的名字」，
没有对账「每个能选的名字，模拟盘这条链路是不是真的有实现分支」。

这里钉五件事：
1. 代码表的键集合 == `core.store.STOCK_UNIVERSE_CHOICES`（不许手写第二份）；
2. 每个池的代码表非空（`rebalance` 的 `if not codes` 分支不会命中）；
3. `Paper.vue` 的股票选项 ⊆ 代码表的键（页面能选的都能跑）；
4. 板块开关表与真源同集合，且「全部A股」不许把科创/创业剔掉（否则退化成全A主板）；
5. 分组判定从代码表派生：四个池分别落到预期的分组，且没有池被漏掉。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from core import store
from core.store import (ALL_A_UNIVERSE, ETF_UNIVERSE, MAINBOARD_UNIVERSE,
                        STOCK_UNIVERSE_CHOICES, TECH_UNIVERSE, WIDE_UNIVERSE)

ROOT = Path(__file__).resolve().parent.parent
PAPER_VUE = ROOT / "static" / "src" / "views" / "Paper.vue"

_OPTION_RE = re.compile(r"<option[^>]*>([^<]+)</option>")


@pytest.fixture()
def fake_paper_pools(monkeypatch):
    """把代码表换成受控小样本：4 个池各给不同的代码集合。"""
    from backend.routers import paper

    sizes = {TECH_UNIVERSE: 3, MAINBOARD_UNIVERSE: 5, ALL_A_UNIVERSE: 8,
             WIDE_UNIVERSE: 4, ETF_UNIVERSE: 2}
    calls: list[tuple[str, bool]] = []

    def _fake_build_codes(name, exclude_kechuang=False, **_kw):
        calls.append((name, bool(exclude_kechuang)))
        return [f"{i:06d}" for i in range(sizes[name])]

    monkeypatch.setattr(paper.services, "build_codes", _fake_build_codes)
    monkeypatch.setattr(paper, "_jq_codes_cache", None)
    monkeypatch.setattr(paper, "_jq_mainboard_codes",
                        lambda: [f"{i:06d}" for i in range(sizes[MAINBOARD_UNIVERSE])])
    return paper, sizes, calls


# ── 1/2. 代码表由真源派生，且每个池都非空 ─────────────────────────────


def test_codes_map_keys_are_the_single_source(fake_paper_pools):
    paper, _, _ = fake_paper_pools
    m = paper._stock_codes_by_universe()
    assert set(m) == set(STOCK_UNIVERSE_CHOICES)


def test_every_choice_has_non_empty_codes(fake_paper_pools):
    """每个页面上能选的池都必须拿到非空代码表（`rebalance` 会因空表整户报错）。"""
    paper, sizes, _ = fake_paper_pools
    m = paper._stock_codes_by_universe()
    for name in STOCK_UNIVERSE_CHOICES:
        assert m.get(name), f"{name} 没有代码表 ⇒ 该池账户每次运行都报「未知股票池」"
        assert len(m[name]) == sizes[name]


def test_exclude_flag_table_covers_choices_and_keeps_all_a_whole():
    from backend.routers import paper

    assert tuple(paper.PAPER_STOCK_EXCLUDE_KECHUANG) == STOCK_UNIVERSE_CHOICES
    # 「全部A股」若剔科创/创业就退化成「全A主板」（两个选项一个池）
    assert paper.PAPER_STOCK_EXCLUDE_KECHUANG[ALL_A_UNIVERSE] is False
    assert paper.PAPER_STOCK_EXCLUDE_KECHUANG[MAINBOARD_UNIVERSE] is False
    # 存量账户的池不许被这次改动换掉
    assert paper.PAPER_STOCK_EXCLUDE_KECHUANG[TECH_UNIVERSE] is True
    assert paper.PAPER_STOCK_EXCLUDE_KECHUANG[WIDE_UNIVERSE] is True


def test_map_passes_the_table_flag_to_build_codes(fake_paper_pools):
    paper, _, calls = fake_paper_pools
    paper._stock_codes_by_universe()
    got = dict(calls)
    for name in STOCK_UNIVERSE_CHOICES:
        if name == MAINBOARD_UNIVERSE:
            continue          # 走进程内缓存 helper，不重复调 build_codes
        assert got[name] == paper.PAPER_STOCK_EXCLUDE_KECHUANG[name]


# ── 3. 页面能选的池 ⊆ 代码表的键 ──────────────────────────────────────


def test_paper_vue_stock_options_are_runnable(fake_paper_pools):
    """`Paper.vue` 里每个**股票**选项都必须能在代码表里查到（缺陷 JO 的观测形态）。"""
    paper, _, _ = fake_paper_pools
    keys = set(paper._stock_codes_by_universe())
    text = PAPER_VUE.read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines()
                if "universe" in ln and "<option" in ln)
    options = [o.strip() for o in _OPTION_RE.findall(line)]
    assert ALL_A_UNIVERSE in options, "股票池下拉里没有全A，守卫失效"
    for name in options:
        if name == ETF_UNIVERSE:
            continue          # ETF 走独立面板路径（load_etf_panel）
        normalized = store.normalize_universe(name)
        if normalized == store.FUND_UNIVERSE:
            continue          # 建户时显式拒绝「场外基金尚未接入」
        assert normalized in keys, f"Paper.vue 提供的池 {name!r} 在代码表里没有键"


# ── 4. 分组判定从代码表派生（不许手写字面量） ─────────────────────────


def test_paper_run_partition_covers_every_choice(fake_paper_pools, monkeypatch):
    """四个股票池 + ETF + 场外基金 都要被分到某个分组，一个也不许落在外面。"""
    paper, _, _ = fake_paper_pools

    accounts = [{"id": i + 1, "universe": name, "strategy_type": "factor"}
                for i, name in enumerate(STOCK_UNIVERSE_CHOICES)]
    accounts.append({"id": 90, "universe": ETF_UNIVERSE, "strategy_type": "factor"})
    accounts.append({"id": 91, "universe": store.FUND_UNIVERSE,
                     "strategy_type": "factor"})

    monkeypatch.setattr(paper.paper_core, "list_accounts", lambda: accounts)
    seen: dict[str, list[int]] = {}

    def _fake_run(panel, codes_map, account_ids=None, **_kw):
        for aid in account_ids or []:
            acc = next(a for a in accounts if a["id"] == aid)
            assert codes_map.get(acc["universe"]), \
                f"分组把 {acc['universe']!r} 放进来了，但代码表里没有它"
            seen.setdefault(acc["universe"], []).append(aid)
        return {"run_date": "2026-12-08",
                "accounts": [{"id": a, "processed": "ok"} for a in (account_ids or [])]}

    monkeypatch.setattr(paper.paper_core, "run_paper_trade", _fake_run)
    monkeypatch.setattr(paper, "_stock_panel", lambda codes, end=None: None)
    monkeypatch.setattr(paper, "load_etf_panel", lambda **kw: None)
    monkeypatch.setattr(paper, "_jq_panel", lambda end=None: None)
    # 场外基金没有面板入口（建户阶段就被拒），这里让它走 stock 分组验证代码表，
    # 因此不动 `_is_stock_universe`——真实语义见 test_unknown_universe_is_rejected。

    paper.paper_run(paper.RunRequest())

    for name in STOCK_UNIVERSE_CHOICES:
        assert name in seen, f"{name} 没有被任何分组处理"
    assert ETF_UNIVERSE in seen
    assert store.FUND_UNIVERSE not in seen   # 基金不在这条链路里


def test_unknown_universe_is_rejected_at_creation(fake_paper_pools):
    """建户时就挡住不认识的池名（修前能建成功，错误延后到每次运行）。"""
    paper, _, _ = fake_paper_pools
    resp = paper.account_create(paper.AccountRequest(
        name="x", strategy_name="y", universe="乱写的池名XYZ"))
    assert "error" in resp and "不支持的股票池" in resp["error"]


def test_fund_universe_still_rejected_with_legacy_name(fake_paper_pools):
    paper, _, _ = fake_paper_pools
    resp = paper.account_create(paper.AccountRequest(
        name="x", strategy_name="y", universe=store.FUND_UNIVERSE_LEGACY))
    assert "error" in resp and "场外基金" in resp["error"]


def test_account_universe_normalizes_legacy_names():
    from backend.routers import paper

    assert paper._account_universe({"universe": "全部股票"}) == ALL_A_UNIVERSE
    assert paper._account_universe({"universe": "科技行业"}) == TECH_UNIVERSE
    assert paper._account_universe({}) == TECH_UNIVERSE
    assert paper._is_etf_account({"universe": " ETF "}) is True
    assert paper._is_mainboard_account({"universe": MAINBOARD_UNIVERSE}) is True
