"""缺陷 GF / docs §70.108：场外基金腿「不支持的旋钮」必须可见。

背景：`run_fund_backtest` 有 40 个形参，而 `BacktestRequest` 把股票腿的 70 个引擎
旋钮全暴露给页面。基金 universe 上，`chandelier_mult` / `min_score` / `industry_cap` /
`long_short` / `regime_*` / `screener_*` … 这些参数被 pydantic 收下、进存档、
**净值逐位不变、零告警**（纪律 63：参数有值 ≠ 生效）—— 同一请求换股票 universe
就真的生效，于是「同一策略换资产类别比」在基金腿上是静默的假比较（纪律 62）。

更隐蔽的一处：缺陷 ET 给 `FundNavExecutionAdapter` 加了「成本四项已忽略」的可见
告警，但入口没有形参、调用方按旧签名不敢传 ⇒ **那段告警代码永远不可达**。

本文件的守卫（都不是手挑清单，而是结构不变量）：
1. 成本四项必须有形参、且真的转交给引擎（monkeypatch 捕获）；
2. 非 0 成本四项时适配器的「已忽略」告警必须真的打出来，且 nav 逐位不变
   （基金腿按净值申赎，改成本不改成交路径 —— 这条同时也是口径守卫）；
3. `_fund_leg_unsupported`：默认请求空；设了哪一个就报哪一个；成本四项与
   `FUND_STOCK_ONLY_CALIBERS` 不误报；`_merge_strategy_params` 的生效值也参与判断；
4. 完整性不变量：凡是「请求模型 ∩ 股票引擎形参 − 基金腿形参 − 股票专用口径」里的
   名字，必须在 `_FUND_KNOB_NOTES` 里有说明（将来新增旋钮不许无声掉进通用文案）；
5. 路由结构：三处基金腿调用都传成本四项，且调用前都调了告警函数。
"""

from __future__ import annotations

import ast
import inspect
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import core.fund_engine as fund_engine
from core.engine import run_backtest
from core.fund_engine import FUND_STOCK_ONLY_CALIBERS, run_fund_backtest

ROUTER = Path(__file__).resolve().parents[1] / "backend" / "routers" / "backtest.py"
COST_FOUR = ("spread_bps", "min_commission", "impact_coef", "impact_vol")


# ── 1/2 基金腿入口与适配器告警 ────────────────────────────────────────────────


def test_fund_engine_signature_accepts_execution_cost_four():
    sig = inspect.signature(run_fund_backtest).parameters
    for name in COST_FOUR:
        assert name in sig, f"run_fund_backtest 缺执行成本形参: {name}"


def test_fund_engine_forwards_execution_cost_four(monkeypatch):
    """接住就丢是缺陷 ET 的老毛病：必须真的交给引擎，才会触发适配器告警。"""
    captured: dict = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(fund_engine, "build_fund_panel", lambda nav: pd.DataFrame())
    monkeypatch.setattr(fund_engine, "run_backtest", fake_run_backtest)

    run_fund_backtest(
        nav=pd.DataFrame(), codes=["000001.OF"], factor="composite",
        ascending=False, start="2024-01-01", end="2024-12-31",
        capital=100_000.0, top_n=10, freq="weekly",
        spread_bps=12.0, min_commission=5.0, impact_coef=0.4, impact_vol=0.03,
    )
    for name, value in (("spread_bps", 12.0), ("min_commission", 5.0),
                        ("impact_coef", 0.4), ("impact_vol", 0.03)):
        assert captured[name] == pytest.approx(value), f"{name} 没有转交给引擎"


def _synth_nav(n_codes: int = 6, n_days: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    frames = []
    for i in range(n_codes):
        rets = rng.normal(0.0004 * (i - 2), 0.011, n_days)
        frames.append(pd.DataFrame({
            "date": dates, "code": f"{i:06d}.OF", "nav": np.cumprod(1 + rets),
        }))
    return pd.concat(frames, ignore_index=True)


def test_fund_adapter_warning_is_reachable_and_nav_unchanged():
    """非 0 成本四项 ⇒ 适配器「已忽略」告警可达，且净值逐位不变。

    修前：`run_fund_backtest(spread_bps=...)` 直接 TypeError，路由按旧签名整组不传
    ⇒ 那句告警永远不可达、参数被静默丢弃（用户以为成本已计入）。
    """
    nav = _synth_nav()
    kwargs = dict(
        nav=nav, codes=sorted(nav["code"].unique()), factor="mom20",
        ascending=False, start="2024-03-01", end="2024-07-31",
        capital=100_000.0, top_n=3, freq="weekly", cash_mode=True,
        warmup_days=20,
    )
    buf0, buf1 = io.StringIO(), io.StringIO()
    with redirect_stdout(buf0):
        base = run_fund_backtest(**kwargs)
    with redirect_stdout(buf1):
        charged = run_fund_backtest(
            **kwargs, spread_bps=10.0, min_commission=5.0, impact_coef=0.3)
    assert "已忽略" in buf1.getvalue(), "成本四项被丢弃了（适配器告警不可达）"
    assert "已忽略" not in buf0.getvalue(), "默认口径不该打成本告警"
    assert np.array_equal(base["nav"].to_numpy(), charged["nav"].to_numpy()), (
        "基金腿按净值申赎，成本四项不该改成交路径/净值 —— 变了说明口径被动过"
    )


# ── 3/4 披露函数 ──────────────────────────────────────────────────────────────


def _req(**kw):
    from backend.routers.backtest import BacktestRequest

    base = dict(universe="场外基金", strategy="低换手冷门", top_n=3,
                start="2024-03-01", end="2024-07-31")
    return BacktestRequest(**base, **kw)


def _passed() -> set[str]:
    """基金腿真正传下去的 kwargs 键（以 `run_fund_backtest` 形参为保守上界）。"""
    return set(inspect.signature(run_fund_backtest).parameters)


def _reported(req, effective=None) -> list[str]:
    from backend.routers.backtest import _fund_leg_unsupported

    return [n for n, _, _ in _fund_leg_unsupported(req, _passed(), effective)]


def test_default_request_reports_nothing():
    assert _reported(_req()) == []


@pytest.mark.parametrize("knob,value", [
    ("chandelier_mult", 2.0),
    ("min_score", 0.5),
    ("industry_cap", 2),
    ("long_short", True),
    ("regime_adx", 18.0),
    ("regime_scale", 0.3),
    ("adx_filter", 20.0),
    ("use_screener", True),
    ("risk_neutral", True),
    ("short_n", 5),
])
def test_unsupported_knob_is_reported(knob, value):
    assert knob in _reported(_req(**{knob: value})), f"{knob} 被静默丢弃（零告警）"


def test_execution_cost_four_is_not_reported():
    """成本四项已经真的传给引擎（由适配器打告警），不该再报「不支持」。"""
    req = _req(spread_bps=10.0, min_commission=5.0, impact_coef=0.3, impact_vol=0.05)
    assert _reported(req) == []


def test_stock_only_calibers_are_not_reported():
    """股票专用口径由 `FUND_STOCK_ONLY_CALIBERS` 声明（唯一真源在 core/fund_engine）。"""
    assert {"statutory_stamp_duty", "statutory_fee_split",
            "bench_basis_cash", "adjust_corporate_actions"} <= FUND_STOCK_ONLY_CALIBERS
    req = _req(bench_basis_cash="open", statutory_stamp_duty=False,
               adjust_corporate_actions=False)
    assert _reported(req) == []


def test_exclude_st_is_stock_only_not_a_gap():
    """缺陷 GU / §70.122：`exclude_st` 是结构性不适用，不是漏项。

    场外基金面板由 `build_fund_panel` 从净值合成、**没有 `is_st` 列**，把开关传下去只会
    触发 `prepare._st_mask_from_panel` 的「掩码不可用」告警（缺陷 EQ 的退化判据）。
    修前它既不在 `FUND_STOCK_ONLY_CALIBERS`、也不进 `run_fund_backtest` 形参 ⇒
    基金 universe 上 `exclude_st=False` 会打出通用文案「基金腿入口未接这个旋钮」，
    并让 `test_every_unextendable_knob_has_a_reason` 变红（缺陷 GG 加旋钮时漏同步本表）。
    """
    assert "exclude_st" in FUND_STOCK_ONLY_CALIBERS
    assert "exclude_st" not in inspect.signature(run_fund_backtest).parameters
    # 两个方向都不许报：默认（True）当然不报，显式关掉（False）也是「不适用」而非「漏项」。
    assert _reported(_req(exclude_st=True)) == []
    assert _reported(_req(exclude_st=False)) == []


def test_stock_only_table_is_not_stale():
    """反向守卫：登记表里的每个名字都真的不在基金腿形参里。

    否则哪天基金腿真的接了某个旋钮，表里还留着就会把它从告警里**藏起来**
    （纪律 63 的镜像：登记表腐化 = 漏项静默）。
    """
    fundable = set(inspect.signature(run_fund_backtest).parameters)
    stale = sorted(FUND_STOCK_ONLY_CALIBERS & fundable)
    assert not stale, f"这些名字已进基金腿形参、却仍登记为「结构性不吃」：{stale}"


def test_effective_strategy_values_are_reported():
    """策略表给的生效值也算「用户设了」：`long_short` / `min_score` 请求里留空。"""
    reported = _reported(_req(), {"long_short": True, "min_score": 0.3})
    assert reported == ["long_short", "min_score"] or set(reported) == {"long_short", "min_score"}


def test_every_unextendable_knob_has_a_reason():
    """完整性不变量：候选集里基金腿吃不到的每个名字都要有说明（防第 N+1 个漏项）。"""
    from backend.routers.backtest import (
        _FUND_KNOB_NOTES, _engine_param_names, _request_field_names,
    )

    candidates = (set(_request_field_names(_req()))
                  & set(_engine_param_names(run_backtest))
                  - FUND_STOCK_ONLY_CALIBERS)
    fundable = set(inspect.signature(run_fund_backtest).parameters)
    gaps = sorted(candidates - fundable)
    assert gaps, "候选集为空 ⇒ 这条守卫在空转（基金腿已经能吃全部旋钮了？）"
    missing = [n for n in gaps if n not in _FUND_KNOB_NOTES]
    assert not missing, f"这些旋钮基金腿吃不到、也没有说明文案：{missing}"


def test_warning_names_the_knobs_and_the_defect():
    from backend.routers.backtest import _warn_fund_leg_unsupported

    err = io.StringIO()
    import contextlib
    with contextlib.redirect_stderr(err):
        dropped = _warn_fund_leg_unsupported(_req(chandelier_mult=2.0), _passed())
    text = err.getvalue()
    assert dropped == ["chandelier_mult"]
    assert "chandelier_mult=2" in text and "缺陷 GF" in text
    assert "不会生效" in text


# ── 5 路由结构守卫 ────────────────────────────────────────────────────────────


def _router_tree() -> tuple[ast.Module, str]:
    src = ROUTER.read_text(encoding="utf-8")
    return ast.parse(src), src


def _fund_calls() -> list[ast.Call]:
    tree, _ = _router_tree()
    return [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (getattr(n.func, "id", None) or getattr(n.func, "attr", None))
        == "run_fund_backtest"
    ]


def test_all_fund_calls_pass_execution_cost_four():
    tree, src = _router_tree()
    calls = _fund_calls()
    assert len(calls) == 3, f"预期 3 处基金腿调用，实际 {len(calls)}"
    for node in calls:
        names = {k.arg for k in node.keywords if k.arg}
        for kw in node.keywords:      # `f(**fund_kw)` 形态
            if kw.arg is None and isinstance(kw.value, ast.Name):
                assigns = [
                    a for a in ast.walk(tree)
                    if isinstance(a, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == kw.value.id
                            for t in a.targets)
                    and a.lineno < node.lineno
                ]
                value = max(assigns, key=lambda a: a.lineno).value
                if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict":
                    names |= {k.arg for k in value.keywords if k.arg}
        for name in COST_FOUR:
            assert name in names, (
                f"{ROUTER.name}:{node.lineno} 的基金腿调用没传 {name}"
                "（缺陷 GF：参数被静默丢弃、适配器告警不可达）"
            )


def test_all_fund_calls_warn_before_running():
    tree, src = _router_tree()
    lines_of_calls = sorted(n.lineno for n in _fund_calls())
    warn_lines = sorted(
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (getattr(n.func, "id", None) or getattr(n.func, "attr", None))
        == "_warn_fund_leg_unsupported"
    )
    assert len(warn_lines) == len(lines_of_calls) == 3, (
        f"基金腿调用 {len(lines_of_calls)} 处、告警 {len(warn_lines)} 处，必须一一对应"
    )
    for warn, call in zip(warn_lines, lines_of_calls):
        assert warn < call, "告警必须在跑引擎之前（跑完再说不生效太晚）"
