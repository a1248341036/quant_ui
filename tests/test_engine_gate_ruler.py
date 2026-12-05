"""`engine_gate.run_engine_gate` 的口径来源标签 `ruler` 单测。

## 背景（docs §33.7 待办 1 / §36 缺陷 AF + AP）

同一个因子在本仓库有**五个口径源**让 `excess_annual` 在 0.1622 ~ 0.5276 之间移动
（3.25 倍）：`freq`（monthly vs weekly 15.18pp）、ST mask（12.78pp）、物化方式
（分段 vs 全量 23.79pp）、`amount_q`（中位 5.86pp）、`min_daily_overlap`（只改判定）。

此前 registry 里的 `engine_gate` 数字**不带任何口径标注**，于是「同一因子两个数字」
无法判断谁对——§36 就差点因此把生产门槛改错（用 `pending_recheck` 子集当全池，
`max_drawdown` 的 Spearman 从 −0.10 翻成 +0.12）。

`ruler` 是纯诊断元数据：不参与判定，只回答「这个数出自哪条链路」。

## 本测试守的边界

1. 四种 source 值原样透出；缺省为 `"unknown"`；
2. `ruler_extra` 的键合入，但**不能覆盖 `source`**（source 由函数持有）；
3. `amount_q` 报**实际生效值**——policy 缺键时是 `trading_config.AMOUNT_Q`，
   **不是 `None`**（否则「两套默认」的缺陷 AH 会在标签里复现）；
4. 回测抛异常时，失败结果**也带 `ruler`**（否则「这批全挂」又不可追溯）；
5. 改 `ruler_source` **不改变裁决**（`passed` / `fail_reasons` 逐项相同）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import END, START
from alphaagent.factor.mining.delivery.engine_gate import _build_ruler, run_engine_gate


def _engine_panel(panel):
    """conftest 的 `panel` 是扁平表；`run_engine_gate` 要 MultiIndex(datetime, instrument)。

    与 `test_engine_gate_buffer_band._nav_gate_panel` 同一变换，但这里故意不返回
    mom20 因子（本测试的因子只需与行序对齐，不需要有经济含义）。
    """
    import pandas as pd

    mi = panel.copy()
    mi["datetime"] = pd.to_datetime(mi["date"].values)
    mi["instrument"] = mi["code"]
    mi = mi.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi["turnover_rate"] = mi["turnover"] / 100.0
    return mi


def _factor(panel) -> np.ndarray:
    """与 panel 同行的稳定打分：按行号取负，保证有区分度且不依赖随机。"""
    n = len(panel)
    return -np.arange(n, dtype=np.float64)


# 只放最宽松的门槛，让裁决结果为「通过」，便于断言「ruler 不影响裁决」
_LOOSE_POLICY = {
    "freq": "weekly",
    "top_n": 2,
    "capital": 100000.0,
    "min_excess_annual": -10.0,
    "min_excess_sharpe": -10.0,
    "max_drawdown": 10.0,
    "min_daily_overlap": 0.0,
    "min_invested_ratio": 0.0,
    "enforce_nav_gates": True,
}


def _run(panel, **kw):
    mi = _engine_panel(panel)
    return run_engine_gate(
        mi, _factor(mi), val_start=START, val_end=END,
        direction=1, policy=dict(_LOOSE_POLICY), **kw,
    )


def test_ruler_default_source_is_unknown(panel):
    """不传 ruler_source ⇒ "unknown"（旧脚本/临时探针的默认态，标为不可追溯）。"""
    res = _run(panel)
    assert res["ruler"]["source"] == "unknown"


@pytest.mark.parametrize("src", ["submit", "pool_screen", "promote_replay", "unknown"])
def test_ruler_source_passthrough(panel, src):
    res = _run(panel, ruler_source=src)
    assert res["ruler"]["source"] == src


def test_ruler_extra_merged(panel):
    """ruler_extra 的键并入 ruler，用于补物化/掩码这类函数自身不知道的信息。"""
    res = _run(
        panel,
        ruler_source="submit",
        ruler_extra={"st_mask": True, "materialize": "split_aware", "segment": "val"},
    )
    r = res["ruler"]
    assert r["source"] == "submit"
    assert r["st_mask"] is True
    assert r["materialize"] == "split_aware"
    assert r["segment"] == "val"


def test_ruler_extra_cannot_override_source(panel):
    """source 由函数持有；调用方企图用 ruler_extra 改它必须被忽略。

    否则「权威口径」可以被调用方随手自称成 submit，标签就失去意义。
    """
    res = _run(panel, ruler_source="pool_screen", ruler_extra={"source": "submit"})
    assert res["ruler"]["source"] == "pool_screen"


def test_ruler_amount_q_reports_effective_default(panel):
    """policy 缺 amount_q ⇒ 报实际生效的 trading_config.AMOUNT_Q，不是 None。

    缺陷 AH 的原始病就是「两套默认」；标签里再报 None 等于把这个问题藏起来。
    """
    from core import trading_config

    res = _run(panel)
    assert res["ruler"]["amount_q"] == pytest.approx(float(trading_config.AMOUNT_Q))
    assert res["ruler"]["amount_q"] is not None


def test_ruler_amount_q_reports_explicit_zero(panel):
    """显式 0.0（ML 门禁口径）必须报 0.0——不能被 `or 默认` 吃成 0.2。"""
    mi = _engine_panel(panel)
    res = run_engine_gate(
        mi, _factor(mi), val_start=START, val_end=END,
        direction=1, policy={**_LOOSE_POLICY, "amount_q": 0.0},
    )
    assert res["ruler"]["amount_q"] == 0.0


def test_ruler_present_on_backtest_error(panel, monkeypatch):
    """回测抛异常时失败结果也带 ruler——否则「这批全挂」无法归属到链路。

    注意 `panel_to_engine_frame` 在 try **之外**（engine_gate.py:164）：panel 格式错
    属于调用方编程错误，直接抛异常是正确行为，不进 `engine_backtest_error` 分支。
    所以这里让 `run_backtest` 本身抛错，才命中真正的异常路径。
    """
    import core.engine as engine_mod

    def _boom(*a, **kw):
        raise RuntimeError("synthetic backtest failure")

    # run_backtest 在 engine_gate 内部是函数级 import（engine_gate.py:197），
    # 模块上并无该属性，所以 patch 源模块 core.engine。
    monkeypatch.setattr(engine_mod, "run_backtest", _boom)

    res = _run(
        panel,
        ruler_source="submit",
        ruler_extra={"st_mask": True},
    )
    assert res["passed"] is False
    assert "engine_backtest_error" in res["fail_reasons"]
    assert res["ruler"]["source"] == "submit"
    assert res["ruler"]["freq"] == "weekly"
    assert res["ruler"]["amount_q"] is not None
    # ruler_extra 在错误路径上也应合入（st_mask 是链路自证的组成部分）
    assert res["ruler"]["st_mask"] is True


def test_ruler_does_not_change_verdict(panel):
    """换 ruler_source / ruler_extra 不得影响 passed 与 fail_reasons（纯元数据）。"""
    base = _run(panel)
    tagged = _run(
        panel,
        ruler_source="pool_screen",
        ruler_extra={"st_mask": False, "materialize": "full"},
    )
    assert base["passed"] == tagged["passed"]
    assert base["fail_reasons"] == tagged["fail_reasons"]
    assert base["metrics"]["excess_annual"] == pytest.approx(tagged["metrics"]["excess_annual"])
    # 唯一差异就是标签本身
    assert base["ruler"] != tagged["ruler"]


def test_ruler_window_days_marks_short_window():
    """窗口天数必须落进 ruler，且 <365 天标记 short_window（docs §40）。

    excess_annual 是年化指标，同一批 ML run 按窗口长度分档后中位值是
    92天 −48.32% / 183天 −17.37% / 224天 +13.72% / 592天 +3.78%。
    窗口本身不写下来，两个数字就无法比较。此标记纯诊断，不改裁决。
    """
    short = _build_ruler({}, ruler_source="t", ruler_extra=None,
                         val_start="2024-07-01", val_end="2024-12-31")
    long_ = _build_ruler({}, ruler_source="t", ruler_extra=None,
                         val_start="2025-01-27", val_end="2026-09-30")
    assert short["window_days"] == 183
    assert short["min_window_days"] == 365
    assert short["short_window"] is True
    assert long_["window_days"] == 611
    assert long_["short_window"] is False


def test_ruler_min_window_days_override():
    """policy 里的 min_window_days 生效；阈值改变只翻 short_window 标记。"""
    r = _build_ruler({"min_window_days": 100}, ruler_source="t", ruler_extra=None,
                     val_start="2024-07-01", val_end="2024-12-31")
    assert r["min_window_days"] == 100
    assert r["short_window"] is False  # 183 >= 100
    r2 = _build_ruler({"min_window_days": 400}, ruler_source="t", ruler_extra=None,
                      val_start="2024-07-01", val_end="2024-12-31")
    assert r2["short_window"] is True  # 183 < 400


def test_short_window_does_not_change_verdict(panel):
    """short_window 是标记，不得改变 passed / fail_reasons（缺陷 AT 的教训）。

    同一 panel、同一因子，只把 min_window_days 从 1 改到 10000：short_window
    必须翻转，而 passed 与 fail_reasons 必须逐字相同。
    """
    mi = _engine_panel(panel)
    vals = _factor(mi)
    wide = run_engine_gate(
        mi, vals, val_start=START, val_end=END, direction=1,
        policy={**_LOOSE_POLICY, "min_window_days": 1},
    )
    narrow = run_engine_gate(
        mi, vals, val_start=START, val_end=END, direction=1,
        policy={**_LOOSE_POLICY, "min_window_days": 10000},
    )
    assert wide["ruler"]["short_window"] is False
    assert narrow["ruler"]["short_window"] is True
    # 标记翻转，裁决不变
    assert wide["passed"] == narrow["passed"]
    assert wide["fail_reasons"] == narrow["fail_reasons"]


def test_ruler_sharpe_se_matches_lo2002():
    """夏普抽样误差落进 ruler，公式对 Lo(2002)：SE ≈ sqrt((1+SR²/2)/T)。

    docs §41（缺陷 BD）：excess_sharpe 不被窗口放大，但估计噪声极大。
    183 天 ≈ 122 交易日 ⇒ T=0.5 年 ⇒ SR=0 时 SE=1.41，是门槛 0.5 的 2.8 倍。
    这里只验证公式与换算，不涉及裁决。
    """
    r = _build_ruler({}, ruler_source="t", ruler_extra=None,
                     val_start="2024-07-01", val_end="2024-12-31",
                     nav_days=122, excess_sharpe=0.0)
    assert r["nav_days"] == 122
    assert r["excess_sharpe"] == 0.0
    # T = 122/244 = 0.5 ⇒ SE = sqrt(1/0.5) = 1.4142
    assert r["excess_sharpe_se"] == pytest.approx(1.4142, abs=1e-3)
    assert r["excess_sharpe_noise_floor"] == pytest.approx(2.8284, abs=1e-3)

    # SR 非零时 SE 变大：sqrt((1+0.5²/2)/0.5) = sqrt(2.25) = 1.5
    r2 = _build_ruler({}, ruler_source="t", ruler_extra=None,
                      val_start="2024-07-01", val_end="2024-12-31",
                      nav_days=122, excess_sharpe=0.5)
    assert r2["excess_sharpe_se"] == pytest.approx(1.5, abs=1e-3)


def test_ruler_se_is_none_without_nav():
    """异常/未跑回测的路径没有净值，SE 与 nav_days 必须是 None，不编造。"""
    r = _build_ruler({}, ruler_source="t", ruler_extra=None,
                     val_start="2024-07-01", val_end="2024-12-31")
    assert r["nav_days"] is None
    assert r["excess_sharpe"] is None
    assert r["excess_sharpe_se"] is None
    assert r["excess_sharpe_noise_floor"] is None

    # 只给 nav_days 不给 sharpe，同样不编造 SE
    r2 = _build_ruler({}, ruler_source="t", ruler_extra=None,
                      val_start="2024-07-01", val_end="2024-12-31",
                      nav_days=122, excess_sharpe=None)
    assert r2["nav_days"] == 122
    assert r2["excess_sharpe_se"] is None


def test_run_engine_gate_records_real_nav_days(panel):
    """成功路径必须把真值 nav_days / excess_sharpe / SE 一并落进 ruler。

    这条覆盖的是「指标只存点估计、无法回算置信区间」这个缺陷本身（§41 BD）：
    跑完 gate 后 ruler 里要有 n 和 SE，不能只有 excess_sharpe 一个数。
    """
    res = _run(panel)
    ruler = res["ruler"]
    assert ruler["nav_days"] is not None and ruler["nav_days"] > 0
    assert ruler["excess_sharpe"] is not None
    # 与 metrics 里的同名指标一致（同一来源，不允许各算各的）
    assert ruler["excess_sharpe"] == pytest.approx(res["metrics"]["excess_sharpe"])
    assert ruler["excess_sharpe_se"] is not None and ruler["excess_sharpe_se"] > 0
    # SE 与手动按 Lo(2002) 复算一致
    _expected = ((1.0 + ruler["excess_sharpe"] ** 2 / 2.0)
                 / (ruler["nav_days"] / 244.0)) ** 0.5
    assert ruler["excess_sharpe_se"] == pytest.approx(round(_expected, 4), abs=1e-4)


def test_diagnostics_records_excess_profile(panel):
    """diagnostics 必须带上不做年化的超额描述（§41.6 方案 B）。

    超额年化被窗口放大，累计超额不会；后者是让不同长度窗口的数字可比的
    唯一途径，所以必须落进报告，而不是只在诊断脚本里算。
    """
    res = _run(panel)
    prof = res["diagnostics"]["excess_profile"]
    assert prof is not None
    assert prof["累计超额"] is not None
    assert prof["超额最大回撤"] is not None and prof["超额最大回撤"] <= 0.0
    # 累计超额与 metrics 的超额年化同号（同一个 active_nav 的两种表达）
    ea = res["metrics"]["excess_annual"]
    if abs(ea) > 1e-6:
        assert (prof["累计超额"] > 0) == (ea > 0)
    # 月度数按窗口覆盖，最多不会超过窗口月数 + 1
    assert 0 <= prof["覆盖月数"] <= 12


def test_nav_out_path_writes_parquet(panel, tmp_path):
    """传 nav_out_path 就把净值序列落盘（docs §42.4，缺陷 BE）。

    历史 88 个 report.json 零个存 nav，任何口径变更都必须全量重跑。这里守
    三件事：文件确实写了、列名是契约（date/nav/bench）、路径回填到
    diagnostics 与 ruler。
    """
    out = tmp_path / "nested" / "nav.parquet"
    res = _run(panel, nav_out_path=str(out))
    assert out.exists(), "nav.parquet 未生成（父目录也应自动创建）"
    df = pd.read_parquet(out)
    assert list(df.columns) == ["nav", "bench"]
    assert len(df) > 0
    assert df["nav"].notna().any()
    # 路径回填两处
    assert res["diagnostics"]["nav_path"] == str(out)
    assert res["ruler"]["nav_path"] == str(out)
    # 落盘不得影响裁决
    assert res["passed"] == _run(panel)["passed"]


def test_nav_out_path_absent_by_default(panel, tmp_path):
    """不传路径 ⇒ 不写文件、nav_path 为 None，行为与旧版一致。"""
    res = _run(panel)
    assert res["diagnostics"]["nav_path"] is None
    assert res["ruler"]["nav_path"] is None
    assert not list(tmp_path.iterdir())


def test_nav_write_failure_does_not_change_verdict(panel, tmp_path):
    """写盘失败只记录，不把成功的回测变成失败（落盘是附加能力）。"""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir", encoding="utf-8")
    bad = blocker / "nav.parquet"     # 父路径是文件 ⇒ mkdir 必失败
    res = _run(panel, nav_out_path=str(bad))
    assert res["passed"] == _run(panel)["passed"]
    assert res["diagnostics"]["nav_path"] is None
    assert "nav_write_error" in res["diagnostics"]

# ---------------------------------------------------------------------------
# 判定条件入档（docs §46.3，缺陷 BR）
# ---------------------------------------------------------------------------
# 背景：88 个 report 里 thresholds 存了、metrics 存了、passed 存了，唯独
# 「用什么规则判的」没存。enforce_nav_gates 在 2e655e3(2026-10-22) ~
# bbe1716(2026-12-05) 之间恒 False，nav 类门槛整段跳过 ⇒ 47 个 passed=True
# 里 30 个（63.8%）按当前口径应 fail，下游却无法从任何字段分辨「这个 true 是
# 门根本没跑」还是「门跑了且通过」。
#
# 修法：把三个判定开关写进 ruler。数值口径错了还能看出数字怪（§37 的 3.25 倍），
# 判据口径错了完全看不出来 —— 所以必须显式落档。


def _run_p(panel, **over):
    """同 _run，但允许覆盖 policy 键（_run 把 policy 写死了）。"""
    mi = _engine_panel(panel)
    pol = {**_LOOSE_POLICY, **over}
    return run_engine_gate(
        mi, _factor(mi), val_start=START, val_end=END,
        direction=1, policy=pol,
    )


def test_ruler_records_enforce_switches(panel):
    """ruler 必须带 enforce_nav_gates / enforce_turnover_gate / 换手门值。"""
    res = _run(panel)
    r = res["ruler"]
    assert "enforce_nav_gates" in r
    assert "enforce_turnover_gate" in r
    assert "max_avg_daily_turnover" in r
    assert isinstance(r["enforce_nav_gates"], bool)
    assert isinstance(r["enforce_turnover_gate"], bool)
    assert r["enforce_nav_gates"] is True          # _LOOSE_POLICY 显式 True


def test_ruler_enforce_nav_gates_reflects_policy(panel):
    """policy 显式传的开关必须原样透出，不能被类默认盖掉（BI/BJ 的同一类问题）。"""
    on = _run_p(panel, enforce_nav_gates=True)
    off = _run_p(panel, enforce_nav_gates=False)
    assert on["ruler"]["enforce_nav_gates"] is True
    assert off["ruler"]["enforce_nav_gates"] is False


def test_ruler_enforce_turnover_gate_reflects_policy(panel):
    """换手门开关同理：传 True 必须透出 True（缺陷 BI 的回归守卫）。"""
    res = _run_p(panel, enforce_turnover_gate=True)
    assert res["ruler"]["enforce_turnover_gate"] is True
    # BI 修复后该开关应真的物化出门槛值（而不是留 None）
    assert res["ruler"]["max_avg_daily_turnover"] is not None


def test_ruler_judgment_keys_do_not_change_verdict(panel):
    """新增的三个字段是纯诊断，不得改变 passed / fail_reasons。

    _LOOSE_POLICY 的三道 nav 门都放到极宽（−10 / 10），所以开关开或关
    都不该翻 verdict —— 这里验的是「加字段没有副作用」。
    """
    a = _run_p(panel, enforce_nav_gates=True)
    b = _run_p(panel, enforce_nav_gates=False)
    assert a["passed"] == b["passed"]
    assert a["fail_reasons"] == b["fail_reasons"]


# ---------------------------------------------------------------------------
# 基准必须跟着超额一起落盘（docs §47.2，缺陷 BU）
# ---------------------------------------------------------------------------
# core/engine/result.py:113 早就算出 bench_metrics，但没有任何上游存下来。
# 后果：88 个 report 零个能回答「这条超额相对什么算的、对面年化多少」，于是
# 2024H2 那个 bench 等权年化 +71.94% 的窗口被读成「策略不行」（33 个里 8 个
# 跑赢，超额中位 −17.48%），而同策略在公允基准下超额中位 +9.18%。


def test_bench_metrics_present(panel):
    """run_engine_gate 必须返回 bench_metrics（不能只算不交）。"""
    res = _run(panel)
    bm = res.get("bench_metrics")
    assert isinstance(bm, dict), "bench_metrics 缺失（缺陷 BU 回归）"
    assert "年化收益" in bm


def test_ruler_carries_bench_annual(panel):
    """ruler.bench_annual 必须与 bench_metrics 的年化一致。"""
    res = _run(panel)
    r = res["ruler"]
    assert "bench_annual" in r
    assert r["bench_annual"] is not None
    assert r["bench_annual"] == pytest.approx(res["bench_metrics"]["年化收益"])


def test_bench_excess_identity_holds(panel):
    """恒等式：1+bench_geom = (1+annual)/(1+excess)。

    这个恒等式是 §47.2 反推 85 个 run 基准年化的依据。它在这里被实现级
    验证一次，避免以后有人改 active_nav 的定义却没同步 bench 的口径。
    """
    res = _run(panel)
    m = res["metrics"]
    bm = res["bench_metrics"]
    ar, ea, b = m["annual_return"], m["excess_annual"], bm["年化收益"]
    assert (1.0 + ar) / (1.0 + ea) == pytest.approx(1.0 + b, rel=1e-6)


def test_bench_metrics_does_not_change_verdict(panel):
    """落盘基准是纯附加信息，不得改变裁决。"""
    a = _run(panel)
    b = _run(panel, ruler_source="submit")
    assert a["passed"] == b["passed"]
    assert a["fail_reasons"] == b["fail_reasons"]

# ---------------------------------------------------------------------------
# 折数下限（docs §50，缺陷 CA）
# ---------------------------------------------------------------------------
# folds=1 的 8 个 run：OOS IC 中位 −0.0310，1/8 为正
# folds>=2 的 317 条：   OOS IC 中位 +0.0683，84/86 为正
# 同一个指标在 1 折上是负的。`--train-months 18` 是罪魁（吃掉 547 天只出 1 折）。
#
# 四个状态必须分开验：
#   ① min_folds=None       → 不检查（单因子链路没有 fold 概念，向后兼容）
#   ② n_folds < min_folds  → insufficient_folds
#   ③ n_folds >= min_folds → 不因折数失败
#   ④ min_folds 配了但 n_folds=None → folds_unknown（**不能默认通过**）


def _run_f(panel, n_folds=None, **over):
    """同 _run_p，但额外传 n_folds（折数是函数参数，不在 policy 里）。"""
    mi = _engine_panel(panel)
    pol = {**_LOOSE_POLICY, **over}
    return run_engine_gate(
        mi, _factor(mi), val_start=START, val_end=END,
        direction=1, policy=pol, n_folds=n_folds,
    )


def test_min_folds_absent_skips_check(panel):
    """① min_folds 不配 → 不产生折数类 fail_reasons（向后兼容）。"""
    res = _run_f(panel, n_folds=1)
    assert "insufficient_folds" not in res["fail_reasons"]
    assert "folds_unknown" not in res["fail_reasons"]
    assert res["thresholds"]["min_folds"] is None
    # 但折数本身仍要入档 —— 「没检查」和「检查通过」必须可区分（缺陷 BQ）
    assert res["thresholds"]["n_folds"] == 1
    assert res["ruler"]["n_folds"] == 1


def test_min_folds_rejects_single_fold(panel):
    """② n_folds < min_folds → insufficient_folds。"""
    res = _run_f(panel, n_folds=1, min_folds=2)
    assert "insufficient_folds" in res["fail_reasons"]
    assert res["passed"] is False
    assert res["thresholds"]["min_folds"] == 2
    assert res["thresholds"]["n_folds"] == 1


def test_min_folds_accepts_two_folds(panel):
    """③ n_folds >= min_folds → 不因折数失败。"""
    res = _run_f(panel, n_folds=2, min_folds=2)
    assert "insufficient_folds" not in res["fail_reasons"]
    assert "folds_unknown" not in res["fail_reasons"]


def test_min_folds_without_n_folds_fails(panel):
    """④ min_folds 配了但调用方没传折数 → folds_unknown。

    这一步是关键：如果 n_folds=None 时静默通过，这道门在忘记传参的链路上
    永远不生效 —— 与缺陷 BI（开关传了不生效）同一类。
    """
    res = _run_f(panel, n_folds=None, min_folds=2)
    assert "folds_unknown" in res["fail_reasons"]
    assert res["passed"] is False
    assert res["thresholds"]["n_folds"] is None
    assert res["ruler"]["n_folds"] is None


def test_min_folds_does_not_change_nav_verdict(panel):
    """折数门与净值门正交：折数够时净值门的结论不受影响。"""
    a = _run_f(panel, n_folds=3)
    b = _run_f(panel, n_folds=3, min_folds=2)
    assert a["passed"] == b["passed"]
    assert a["fail_reasons"] == b["fail_reasons"]


# ---------------------------------------------------------------------------
# docs §60（缺陷 CS）：夏普的可判定性三件套 nav_days / t_stat / t_max
# ---------------------------------------------------------------------------


def test_metrics_records_nav_days_t_stat_t_max(panel):
    """gate.metrics 必须落 nav_days / t_stat / t_max。

    历史 88 个 report.json 里 0 个有 nav_days，下游只能从 gate.window 的日历天
    折算交易日（会引入 ±1 交易日误差）。nav 就在手上，len(nav) 直接可得。
    """
    res = _run(panel)
    met = res["metrics"]
    for k in ("nav_days", "t_stat", "t_max"):
        assert k in met, f"gate.metrics 缺 {k}"
    assert isinstance(met["nav_days"], int) and met["nav_days"] > 0
    assert met["t_stat"] is not None
    assert met["t_max"] is not None


def test_t_max_equals_sqrt_2T(panel):
    """定理验证：t_max = sqrt(2T)，T = nav_days/244。

    t(SR) = SR*sqrt(T)/sqrt(1+SR²/2) 对 SR 单调递增，上界 sqrt(2T) —— 只由窗口
    长度决定，与策略好坏无关。这条上界此前未被识别，导致 86 个 run 里
    t>1.645 数量为 0 被读成"策略不够好"。
    """
    res = _run(panel)
    met = res["metrics"]
    T = met["nav_days"] / 244.0
    assert met["t_max"] == pytest.approx(np.sqrt(2.0 * T), abs=1e-4)


def test_t_stat_equals_sharpe_over_se(panel):
    """t_stat = excess_sharpe / SE，SE 对 Lo(2002)：sqrt((1+SR²/2)/T)。

    按构造 t_stat <= t_max（因为 SR 有限），且两者同为 None 或同为数值。
    """
    res = _run(panel)
    met = res["metrics"]
    sr = met["excess_sharpe"]
    if sr is None or met["t_stat"] is None:
        pytest.skip("本面板回测未产出 excess_sharpe")
    T = met["nav_days"] / 244.0
    se = np.sqrt((1.0 + sr * sr / 2.0) / T)
    assert met["t_stat"] == pytest.approx(sr / se, abs=1e-4)
    # 上界性质：t <= sqrt(2T)
    assert met["t_stat"] <= met["t_max"] + 1e-9


def test_t_max_is_one_year_half_window_bound():
    """把定理本身钉死：T=0.5 年 ⇒ t_max=1.0，永远达不到 5% 显著的 1.645。

    这是 §60.4 的关键数字：本项目 52% 的 run 窗口 T<=0.5 年，
    即"无论策略多好都拿不到 5% 显著"。
    """
    assert np.sqrt(2.0 * 0.5) == pytest.approx(1.0, abs=1e-9)
    assert np.sqrt(2.0 * 0.5) < 1.645
    # 反过来解：要多长窗口才够 t>1.645
    T_needed = 1.645 ** 2 / 2.0
    assert T_needed == pytest.approx(1.3530, abs=1e-3)
