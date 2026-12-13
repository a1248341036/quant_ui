"""缺陷 JV（docs §1.48）：AlphaAgent 因子驱动账户从建户到日结整条链路。

修前这条链路**每一段都断**，而且断法各不相同：

1. **建户**：`POST /api/paper/accounts` 的 alpha 分支（`a350e8c3`，2026-08-25 引入）
   穿了 `alpha_library=` 这个关键字，但 `create_account` 的形参表里没有它；白名单
   `("factor", "event")` 也是后加的（`9c3fe758`，2026-08-31）⇒ 后加的校验打死了既有
   功能。实测 `TypeError: create_account() got an unexpected keyword argument
   'alpha_library'`，而 `account_create` 只 `except ValueError` / `except OSError`
   ⇒ FastAPI 500。
2. **落盘**：`alpha_library` 从未进 INSERT、从未进 acc dict ⇒ 用户选 production 库
   建户后，运行侧 `acc.get("alpha_library", "candidate")` 永远读回 candidate，
   同名 id 在两个库里都存在时**静默取错因子**。
3. **运行**：路由层把 DSL 求值结果 melt 进 panel 造 `_alpha_<aid>` 列，再往
   `paper_core._accounts[aid]["_override_factor"]` 里塞列名 —— `_accounts` 这个模块
   属性**根本不存在**（全仓只有这一处引用），写入当场 AttributeError → 500；
   即使它存在也没用：`_override_factor` 没有任何读点，`_run_one_factor` 固定
   `factor=acc["factor"]`，而 `run_paper_trade` 每次都重新 `list_accounts()`
   （路由侧改的那个字典对它完全不可见）。三重死因叠加。

修法是把外部分数走**显式参数** → 引擎既成通道 `external_scores`（`factor="pred"`），
不熔面板、不写账户 dict、不落盘。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.paper import account as account_mod
from core.paper import rebalance as rebalance_mod
from core.paper import storage

ROOT = Path(__file__).resolve().parents[1]
PAPER_ROUTER = ROOT / "backend" / "routers" / "paper.py"


# ── 夹具：把账户存储换成纯内存，pg 一律未配置 ──────────────────────────


@pytest.fixture
def mem_store(monkeypatch):
    """`create_account` 的 JSON 分支落到内存 dict，不碰 `quant.db` / paper.json。"""
    state = {"accounts": {}}
    saved: list[dict] = []

    monkeypatch.setattr(account_mod.pg, "configured", lambda: False)
    monkeypatch.setattr(account_mod, "_ensure_columns", lambda: None)
    monkeypatch.setattr(account_mod, "_json_state", lambda: state)
    monkeypatch.setattr(account_mod, "_json_save", lambda s: saved.append(s))
    return state, saved


def _create_alpha(**kw):
    base = dict(
        name="alpha-1", strategy_name="因子A", factor="cand_factor_1",
        ascending=False, strategy_type="alpha",
    )
    base.update(kw)
    return account_mod.create_account(**base)


# ── 1. 建户放行 + 因子库落盘 ───────────────────────────────────────────


def test_alpha_account_is_accepted(mem_store):
    """白名单必须包含 `alpha`，且不得因 `alpha_library` 关键字抛 TypeError。"""
    acc = _create_alpha(alpha_library="production")
    assert acc["strategy_type"] == "alpha"
    assert acc["factor"] == "cand_factor_1"
    assert acc["alpha_library"] == "production"


def test_alpha_library_reaches_storage(mem_store):
    """两个库是分开的、同名 id 可以并存 ⇒ 不落盘就永远只能读 candidate。"""
    state, saved = mem_store
    _create_alpha(alpha_library="production")
    assert state["accounts"]["1"]["alpha_library"] == "production"
    assert saved and saved[-1]["accounts"]["1"]["alpha_library"] == "production"


def test_alpha_library_defaults_to_candidate(mem_store):
    acc = _create_alpha()
    assert acc["alpha_library"] == account_mod.ALPHA_DEFAULT_LIBRARY == "candidate"


def test_alpha_library_column_is_declared():
    """`_ensure_columns` 不补这一列，存量库上 alpha 账户的库别读回来就是 None。"""
    src = Path(storage.__file__).read_text(encoding="utf-8")
    assert '("alpha_library", "VARCHAR(16)")' in src, \
        "`alpha_library` 必须进 `_ensure_columns` 的加列清单（`_acc_row` 不白名单键）"


# ── 2. 校验仍在（修的是白名单，不是把校验删掉） ────────────────────────


def test_unknown_strategy_type_still_rejected(mem_store):
    with pytest.raises(ValueError, match="factor/event/alpha"):
        _create_alpha(strategy_type="unknown")


def test_alpha_requires_factor(mem_store):
    with pytest.raises(ValueError, match="需要 factor"):
        _create_alpha(factor="")


def test_alpha_rejects_unknown_library(mem_store):
    with pytest.raises(ValueError, match="candidate/production"):
        _create_alpha(alpha_library="shadow")


# ── 3. 运行侧：外部分数走 `external_scores` + `factor="pred"` ──────────


def _alpha_acc(**kw):
    acc = {
        "id": 7, "name": "alpha-1", "status": "active",
        "strategy_type": "alpha", "factor": "cand_factor_1",
        "alpha_library": "production", "universe": "科技TMT",
        "ascending": False, "capital": 100000.0, "top_n": 3,
        "freq": "monthly", "risk_config": {}, "start_date": "2026-01-05",
    }
    acc.update(kw)
    return acc


def _tiny_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=3)
    return pd.DataFrame({
        "date": [d for d in dates for _ in range(2)],
        "code": ["000001", "600000"] * 3,
        "close": [10.0] * 6,
    })


def test_run_one_factor_feeds_external_scores(monkeypatch):
    """`factor` 换成 `pred`、`external_scores` 原样透传（引擎侧 inject 通道）。"""
    seen: dict = {}

    def _fake_run_backtest(**kw):
        seen.update(kw)
        raise RuntimeError("stop-here")   # 只看入参，不跑引擎

    import core.engine as engine_pkg

    monkeypatch.setattr(engine_pkg, "run_backtest", _fake_run_backtest)

    scores = pd.DataFrame([[1.0, 2.0]], index=[pd.Timestamp("2026-01-05")],
                          columns=["000001", "600000"])
    acc = _alpha_acc()
    res = rebalance_mod._run_one_factor(
        acc, _tiny_panel(), {acc["universe"]: ["000001", "600000"]},
        pd.Timestamp("2026-01-07"), True, {"account_id": 7},
        alpha_scores=scores)

    assert seen["factor"] == "pred", "外部分数必须走引擎的 pred 通道"
    assert seen["external_scores"] is scores, "矩阵必须原样透传，不许 melt/重采样"
    assert seen["ascending"] == acc["ascending"]
    # 引擎被叫停 ⇒ 该账户必须报失败（不能静默当成功）
    assert res["processed"] in ("error", "failed") or "回放失败" in str(res.get("message"))


def test_run_one_factor_without_scores_fails_loudly(monkeypatch):
    """alpha 账户没拿到矩阵时必须报错，不许回落到 `factor=<因子库 id>` 硬跑。"""
    calls: list[dict] = []

    def _fake_run_backtest(**kw):
        calls.append(kw)
        raise RuntimeError("should-not-run")

    import core.engine as engine_pkg

    monkeypatch.setattr(engine_pkg, "run_backtest", _fake_run_backtest)

    acc = _alpha_acc()
    res = rebalance_mod._run_one_factor(
        acc, _tiny_panel(), {acc["universe"]: ["000001", "600000"]},
        pd.Timestamp("2026-01-07"), True, {"account_id": 7})

    assert not calls, "缺矩阵却把因子库 id 当引擎因子名硬跑 = 静默取错"
    assert "外部分数矩阵" in str(res.get("message"))


def test_factor_account_still_uses_its_factor(monkeypatch):
    """普通因子账户一个字段都不许变（`external_scores=None`、factor 原值）。"""
    seen: dict = {}

    def _fake_run_backtest(**kw):
        seen.update(kw)
        raise RuntimeError("stop-here")

    import core.engine as engine_pkg

    monkeypatch.setattr(engine_pkg, "run_backtest", _fake_run_backtest)

    acc = _alpha_acc(strategy_type="factor", factor="mom20")
    rebalance_mod._run_one_factor(
        acc, _tiny_panel(), {acc["universe"]: ["000001", "600000"]},
        pd.Timestamp("2026-01-07"), True, {"account_id": 7})

    assert seen["factor"] == "mom20"
    assert seen["external_scores"] is None


# ── 4. `run_paper_trade` 按账户 id 分派矩阵 ───────────────────────────


def test_run_paper_trade_dispatches_scores_per_account(monkeypatch):
    accounts = [_alpha_acc(id=7), _alpha_acc(id=8, name="alpha-2"),
                _alpha_acc(id=9, name="stock-1", strategy_type="factor")]
    monkeypatch.setattr(rebalance_mod, "list_accounts", lambda: accounts)
    got: dict[int, object] = {}

    def _fake_run_one(acc, panel, codes_by_universe, exec_ts, dry_run,
                      alpha_scores=None):
        got[acc["id"]] = alpha_scores
        return {"account_id": acc["id"], "processed": "ok"}

    monkeypatch.setattr(rebalance_mod, "_run_one", _fake_run_one)

    m7 = pd.DataFrame([[1.0]], index=[pd.Timestamp("2026-01-05")], columns=["000001"])
    m8 = pd.DataFrame([[2.0]], index=[pd.Timestamp("2026-01-05")], columns=["000001"])
    out = rebalance_mod.run_paper_trade(
        _tiny_panel(), {"科技TMT": ["000001", "600000"]},
        account_ids=[7, 8, 9], dry_run=True, alpha_scores={7: m7, 8: m8})

    assert got[7] is m7 and got[8] is m8
    assert got[9] is None, "没有矩阵的账户拿到别人的分数 = 串号"
    assert [a["account_id"] for a in out["accounts"]] == [7, 8, 9]


# ── 5. 源码结构锁：路由层不许再碰幽灵属性 / 不许熔面板 ────────────────


def _code_lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("#")]


def test_router_has_no_ghost_attribute_write():
    code = _code_lines(PAPER_ROUTER)
    assert not any("_accounts[" in ln for ln in code), \
        "`paper_core._accounts` 不存在，写它就是必然 AttributeError → 500"
    assert not any("_override_factor" in ln for ln in code), \
        "`_override_factor` 是幽灵键：写进账户 dict 无读点、还会经 GET 泄漏出去"
    assert not any(".melt(" in ln for ln in code), \
        "外部矩阵不该 melt 进 panel（那是 800 天全市场面板的一次全量复制）"


def test_router_passes_scores_explicitly():
    code = "\n".join(_code_lines(PAPER_ROUTER))
    assert "_eval_alpha_factor(" in code
    assert "alpha_scores=" in code, "矩阵必须以显式参数交给 run_paper_trade"
