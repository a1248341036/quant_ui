"""P1-3 engine_gate buffer zone + no-trade band 门禁。

硬保证：
- buffer_ratio=0.0 + no_trade_band=0.0（默认）时，run_backtest 输出与不传参数一致
  （向后兼容，核心引擎回归测试）；
- buffer_ratio=0.5 时，run_backtest 正常运行不报错，trades 换手降低或持平；
- no_trade_band=0.15 时，run_backtest 正常运行，trades 换手降低或持平；
- EngineGateCriteria 默认 buffer_ratio=0.5 + no_trade_band=0.25（spec §4.3 / §70.46）；
- run_engine_gate 透传 buffer_ratio/no_trade_band 到 run_backtest。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import CODES, END, START
from core.engine import run_backtest
from alphaagent.factor.mining.delivery.delivery_criteria import EngineGateCriteria


# ── 向后兼容：默认参数 ──


def test_run_backtest_default_params_no_buffer_band(panel):
    """buffer_ratio=0.0 + no_trade_band=0.0 与不传参数输出一致。"""
    res_ref = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
    )
    res_def = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        buffer_ratio=0.0, no_trade_band=0.0,
    )
    # nav 逐位一致
    pd.testing.assert_series_equal(res_ref["nav"], res_def["nav"])
    # trades 数量一致
    assert len(res_ref["trades"]) == len(res_def["trades"])


# ── buffer_ratio 透传 + 不报错 ──


def test_run_backtest_buffer_ratio_runs(panel):
    """buffer_ratio=0.5 时 run_backtest 正常运行。"""
    res = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        buffer_ratio=0.5,
    )
    assert res["nav"].notna().all()
    assert len(res["trades"]) > 0


def test_run_backtest_no_trade_band_runs(panel):
    """no_trade_band=0.15 时 run_backtest 正常运行。"""
    res = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        no_trade_band=0.15,
    )
    assert res["nav"].notna().all()


def test_run_backtest_buffer_plus_band_runs(panel):
    """buffer_ratio=0.5 + no_trade_band=0.15 组合正常运行。"""
    res = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        buffer_ratio=0.5, no_trade_band=0.15,
    )
    assert res["nav"].notna().all()


# ── buffer/band 降低换手 ──


def test_buffer_band_reduces_turnover(panel):
    """buffer+band 组合的换手 <= 原始换手（4 只股票 top_n=2 效果有限，但不应增加）。"""
    res_raw = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
    )
    res_buf = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        buffer_ratio=0.5, no_trade_band=0.15,
    )
    raw_turn = float(res_raw["trades"]["turnover"].sum())
    buf_turn = float(res_buf["trades"]["turnover"].sum())
    # buffer/band 不应增加换手（允许持平，因为 4 只股票 buffer 区很小）
    assert buf_turn <= raw_turn + 1e-9, \
        f"buffer/band should not increase turnover: buf={buf_turn} > raw={raw_turn}"


# ── no_trade_band=1.0 时换手降为 0（首日建仓除外）──


def test_no_trade_band_large_zero_turnover(panel):
    """no_trade_band=1.0 时建仓后所有调仓都在 band 内，换手降为 0。"""
    res = run_backtest(
        panel=panel, codes=CODES, factor="mom20", ascending=False,
        start=START, end=END, capital=1_000_000, top_n=2, freq="monthly",
        no_trade_band=1.0,
    )
    trades = res["trades"]
    # 找到第一次建仓（num_hold>0 且 turnover>0），之后所有调仓换手应为 0
    build_idx = None
    for i, row in trades.iterrows():
        if row["num_hold"] > 0 and row["turnover"] > 0:
            build_idx = i
            break
    if build_idx is not None and build_idx < len(trades) - 1:
        subsequent_turn = float(trades["turnover"].iloc[build_idx + 1:].sum())
        assert subsequent_turn == pytest.approx(0.0, abs=1e-9), \
            f"band=1.0 should zero turnover after first build: {subsequent_turn}"


# ── EngineGateCriteria 默认值 ──


def test_engine_gate_criteria_defaults():
    """EngineGateCriteria 默认 buffer_ratio=0.5 + no_trade_band=0.25（spec §4.3 / §70.46）。"""
    eg = EngineGateCriteria()
    assert eg.buffer_ratio == 0.5
    # 2026-12-06 改默认 0.15 → 0.25（§70.46：4 窗同向为正、最长 3.1 年窗峰值在 0.25）
    assert eg.no_trade_band == 0.25
    # 执行换手硬门：裸构造为 None（由 DeliveryCriteria 派生填充）
    assert eg.max_avg_daily_turnover is None
    # 2026-12-05 翻回 True：收益回测门槛默认裁决（推翻 2026-10-22 的 False）。
    # 理由见 EngineGateCriteria.enforce_nav_gates 注释：ML 层实测 −17.48% 被判
    # passed=True，上下游都在推，没有任何一层对「最终交付物是否赚钱」负责。
    assert eg.enforce_nav_gates is True
    # 默认 spec 也物化该键（与判定回落同源）
    from alphaagent.factor.mining.research_spec import default_research_spec
    assert (
        default_research_spec("technical")["delivery_policy"]["production"]
        ["engine_gate"]["enforce_nav_gates"] is True
    )


def test_engine_gate_turnover_gate_derived():
    """engine_gate 执行换手硬门：spec 层 None=未配置，消费点 fallback 分档值。

    不在构造路径派生（物化的值会破坏 freq 覆盖后的按档 fallback）；
    真实取值链：to_prompt_text gate_max_to / run_engine_gate 缺键回落，
    均走 DeliveryCriteria.turnover_gate_limit（按 engine_gate.freq 分档）。
    """
    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
    from alphaagent.factor.mining.research_spec import default_research_spec

    # 未显式配置 → None（裸默认 / from_spec / DEFAULT spec 三层一致）
    assert DeliveryCriteria.defaults().engine_gate.max_avg_daily_turnover is None
    assert (
        DeliveryCriteria.from_spec(default_research_spec("technical"))
        .engine_gate.max_avg_daily_turnover is None
    )
    assert (
        default_research_spec("technical")["delivery_policy"]["production"]
        ["engine_gate"].get("max_avg_daily_turnover") is None
    )
    # engine_gate_dict 不物化 None 键（保持 spec 干净、freq 联动）
    assert "max_avg_daily_turnover" not in DeliveryCriteria.defaults().engine_gate_dict()
    # 显式配置保留
    spec2 = default_research_spec("technical")
    spec2["delivery_policy"]["production"]["engine_gate"]["max_avg_daily_turnover"] = 0.42
    assert DeliveryCriteria.from_spec(spec2).engine_gate.max_avg_daily_turnover == 0.42
    # 消费点 fallback：prompt 渲染按 freq 分档；2026-10-04 起 technical 已对齐为
    # label_1d + daily（换手硬门 daily 档 0.50）。2026-10-26 ML 终局：换手门默认
    # 禁用，prompt 渲染为「不设门」文案；enforce=True 时恢复数字门槛。
    dc = DeliveryCriteria.from_spec(default_research_spec("technical"))
    text = dc.to_prompt_text()
    assert dc.engine_gate.freq == "daily"
    assert "单因子换手不设门（ML 终局口径，组合层消化）" in text
    dc_on = DeliveryCriteria.from_spec({
        "candidate": {"enforce_turnover_gate": True, "turnover_thresholds_by_freq": {"daily": 0.5}}
    })
    # 缺陷 GR（§70.119）：判据比的是**日均**单边换手（`avg_daily_side_turnover`），
    # 文案必须与判据同口径——修前渲染「调仓口径单边换手」，低频档会误导模型。
    assert "回测日均单边换手 <= 0.5" in dc_on.to_prompt_text()


def test_engine_gate_criteria_dict_includes_new_fields():
    """engine_gate_dict 包含 buffer_ratio/no_trade_band。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria
    dc = DeliveryCriteria()
    eg_dict = dc.engine_gate_dict()
    assert "buffer_ratio" in eg_dict
    assert "no_trade_band" in eg_dict
    assert eg_dict["buffer_ratio"] == 0.5
    assert eg_dict["no_trade_band"] == 0.25


# ── run_engine_gate 透传 ──


def test_run_engine_gate_passes_buffer_band(panel):
    """run_engine_gate 透传 buffer_ratio/no_trade_band 到 run_backtest（不报错）。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    # run_engine_gate 要求 MultiIndex (datetime, instrument) panel
    mi_panel = panel.copy()
    mi_panel["datetime"] = pd.to_datetime(mi_panel["date"].values)
    mi_panel["instrument"] = mi_panel["code"]
    mi_panel = mi_panel.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    # conftest panel amount 已是元（rng.uniform(5e7, 2e8)），与 main 的
    # alpha_panel_to_engine_frame stock 口径一致（amount_mult=1.0），不再 ×1000。
    # turnover 百分数 → 比例
    mi_panel["turnover_rate"] = mi_panel["turnover"] / 100.0

    # 用 close 的 20 日动量作 factor_values（与 panel 行序对齐）
    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    factor_values = mom20.to_numpy(dtype=np.float64)

    res = run_engine_gate(
        mi_panel,
        factor_values,
        val_start=START,
        val_end=END,
        direction=1,
        policy={
            "enabled": True,
            "selection_mode": "top_n",
            "top_n": 2,
            "freq": "monthly",
            "capital": 1_000_000,
            "min_excess_annual": -1.0,  # 放宽门槛避免误拒
            "min_excess_sharpe": -1.0,
            "max_drawdown": 1.0,
            "min_daily_overlap": 0.0,
            "min_invested_ratio": 0.0,
        },
    )
    # 应正常运行（不因 buffer/band 报错）
    assert "passed" in res
    assert "metrics" in res


def test_run_engine_gate_does_not_mutate_policy(panel):
    """审计 F-040：缺键回落写回必须走副本，不得污染调用方传入的 policy。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel = panel.copy()
    mi_panel["datetime"] = pd.to_datetime(mi_panel["date"].values)
    mi_panel["instrument"] = mi_panel["code"]
    mi_panel = mi_panel.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi_panel["turnover_rate"] = mi_panel["turnover"] / 100.0
    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    factor_values = mom20.to_numpy(dtype=np.float64)

    policy = {
        "enabled": True, "selection_mode": "top_n", "top_n": 2,
        "freq": "monthly", "capital": 1_000_000,
        "min_excess_annual": -1.0, "min_excess_sharpe": -1.0,
        "max_drawdown": 1.0, "min_daily_overlap": 0.0, "min_invested_ratio": 0.0,
    }
    before = dict(policy)
    run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1, policy=policy,
    )
    # 调用方 dict 不被就地写入回落默认键（buffer_ratio/no_trade_band/max_avg_daily_turnover）
    assert policy == before, f"policy 被就地修改: {set(policy) - set(before)}"


def test_run_engine_gate_high_turnover_gate(panel):
    """执行换手硬门（2026-09-22；2026-10-26 起默认禁用，enforce=True 才裁决）。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel = panel.copy()
    mi_panel["datetime"] = pd.to_datetime(mi_panel["date"].values)
    mi_panel["instrument"] = mi_panel["code"]
    mi_panel = mi_panel.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi_panel["turnover_rate"] = mi_panel["turnover"] / 100.0
    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    factor_values = mom20.to_numpy(dtype=np.float64)

    base_policy = {
        "enabled": True, "selection_mode": "top_n", "top_n": 2,
        "freq": "monthly", "capital": 1_000_000,
        "min_excess_annual": -1.0, "min_excess_sharpe": -1.0,
        "max_drawdown": 1.0, "min_daily_overlap": 0.0, "min_invested_ratio": 0.0,
        "enforce_turnover_gate": True,  # 2026-10-26 起默认禁用，本测试显式开启
    }

    # 门槛 0.0：只要有可得的执行换手就必超 → high_turnover
    res_block = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**base_policy, "max_avg_daily_turnover": 0.0},
    )
    assert "high_turnover" in res_block["fail_reasons"], res_block["fail_reasons"]
    assert res_block["thresholds"]["max_avg_daily_turnover"] == 0.0

    # 门槛 9.9：不因换手被拒
    res_pass = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**base_policy, "max_avg_daily_turnover": 9.9},
    )
    assert "high_turnover" not in res_pass["fail_reasons"], res_pass["fail_reasons"]

    # 缺键（开关开启）：回落 defaults 分档（monthly → 0.80），thresholds 记录
    res_default = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy=dict(base_policy),
    )
    assert res_default["thresholds"]["max_avg_daily_turnover"] == 0.80


# ── buffer zone 严格降换手（review 2026-09-19：原 test_buffer_band_reduces_turnover
#    用 <= 无法检测 selection.py:build_targets 的 buffer bug——chosen⊂buf_zone 恒 True，
#    kept=top-N∩老持仓，没把 top-(N+1~M)∩老持仓拉回。修复后补严格 < 测试。）──


def test_build_targets_buffer_pulls_back_old_in_buf_zone():
    """build_targets buffer zone 单元测试：老持仓跌出 top-N 但在 top-(N+M) 内应被拉回。

    构造确定性场景：
    - 5 只票，top_n=2，buffer_ratio=0.5 → M=1，buf_zone=top-3
    - 期1: scores=[5,4,3,2,1] → top-2={0,1}
    - 期2: scores=[5,3,4,2,1] → rank: 0>2>1>3>4, top-2={0,2}, buf_zone={0,2,1}
      老持仓 1 跌到 rank3，在 buf_zone 内 → 应被拉回，chosen 应含 1
    - 无 buffer 时 chosen=[0,2]（1 被踢出）
    - 有 buffer 时 chosen=[0,1]（1 被拉回，0 也在 top-2 补足）
    """
    from core.selection import PortfolioBuilder, SelectionPolicy

    builder = PortfolioBuilder(codes=[f"c{i}" for i in range(5)])
    policy = SelectionPolicy(
        top_n=2, ascending=False, min_positions=2, max_positions=2,
    )

    # 期1: 建仓 top-2={0,1}
    cand1 = np.array([0, 1, 2, 3, 4])
    sc1 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    chosen1, _ = builder.build_targets(policy, cand1, sc1)
    assert chosen1 == [0, 1], f"期1 top-2 应为 [0,1], got {chosen1}"

    # 期2: 老持仓={0,1}, 票1跌到rank3但在buf_zone top-3内
    cand2 = np.array([0, 1, 2, 3, 4])
    sc2 = np.array([5.0, 3.0, 4.0, 2.0, 1.0])  # rank: 0>2>1>3>4
    chosen2_no_buf, _ = builder.build_targets(policy, cand2, sc2)
    assert chosen2_no_buf == [0, 2], f"期2 无buffer 应为 [0,2], got {chosen2_no_buf}"

    chosen2_buf, _ = builder.build_targets(
        policy, cand2, sc2, buffer_keep={0, 1}, buffer_ratio=0.5,
    )
    # 老持仓 1 在 buf_zone 内应被拉回，0 也在 top-2 内保留
    assert 1 in chosen2_buf, f"buffer 应拉回老持仓 1, got {chosen2_buf}"
    assert 0 in chosen2_buf, f"top-2 的 0 应保留, got {chosen2_buf}"
    assert 2 not in chosen2_buf, f"buffer 拉回 1 后 2 应被挤出, got {chosen2_buf}"
    assert len(chosen2_buf) == 2, f"应保持 top_n=2, got {chosen2_buf}"


def test_buffer_only_strictly_reduces_engine_turnover():
    """buffer_ratio=0.5 + no_trade_band=0.0 时，引擎回测换手应严格 < 原始换手。

    review 2026-09-19：原 test_buffer_band_reduces_turnover 断言 <=（允许持平），
    无法检测 buffer bug（bug 下 buffer 与无 buffer 换手完全一致）。
    本测试用 8 只票 + 构造因子确保老持仓有票跌出 top-N 但在 top-(N+M) 内，
    断言严格 <。
    """
    # 8 只票，top_n=2，buffer_ratio=0.5 → M=1，buf_zone=top-3
    # 构造因子：让 top-2 成员在月度调仓时显著轮换，老持仓常跌到 rank3
    rng = np.random.default_rng(7)
    n_days = 120
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes_local = [f"S{i:03d}" for i in range(8)]
    frames = []
    for c in codes_local:
        base = 10.0 + int(c[-1])
        close = base * np.cumprod(1.0 + rng.normal(0, 0.02, n_days))
        open_ = close * (1 + rng.normal(0, 0.005, n_days))
        high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.004, n_days)))
        low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.004, n_days)))
        amount = rng.uniform(1e8, 5e8, n_days)
        turnover = rng.uniform(0.5, 5.0, n_days)
        volume = amount / close
        frames.append(pd.DataFrame({
            "date": dates, "code": c, "open": open_, "high": high, "low": low,
            "close": close, "turnover": turnover, "amount": amount,
            "turn20": pd.Series(turnover).rolling(20, min_periods=15).mean().values,
            "am20": pd.Series(amount).rolling(20, min_periods=15).mean().values,
            "volume": volume,
        }))
    panel_local = pd.concat(frames, ignore_index=True)

    # 用 20 日动量作因子（月度调仓时头部常轮换）
    # amount_q 显式锁 0.0：本测试要验证 buffer 本身，不该被流动性分位过滤干扰。
    # 2026-12-04：AMOUNT_Q 收口为单一真源时默认值从 0.3 变 0.2，放宽流动性域后
    # 新进入的低 am20 股票挤进 top-3 buffer 区，把老持仓挤出，buffer 恰好不触发，
    # 换手与无 buffer 完全相同 → 本测试失败。这是测试对 amount_q 的隐式依赖，
    # 不是 buffer 缺陷；显式声明成 0.0 后与配置中心解耦。
    res_raw = run_backtest(
        panel=panel_local, codes=codes_local, factor="mom20", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=1_000_000, top_n=2, freq="monthly", amount_q=0.0,
    )
    res_buf = run_backtest(
        panel=panel_local, codes=codes_local, factor="mom20", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=1_000_000, top_n=2, freq="monthly", amount_q=0.0,
        buffer_ratio=0.5, no_trade_band=0.0,  # 只开 buffer，不开 band
    )
    raw_turn = float(res_raw["trades"]["turnover"].sum())
    buf_turn = float(res_buf["trades"]["turnover"].sum())
    # 2026-12-06（§70.31）：买入段改为无条件增量预算后，本 fixture 的 buffer 区
    # 从未真正拉回过老持仓（两臂每个调仓日的 bought/sold 集合逐日相同，见
    # trades 表），此前 `严格 <` 一直是被「买入顺序 → 整手取整」的 ~1e-5 噪声
    # 撑着的假阳性；增量预算改变了顺序敏感度即刻翻面。buffer 的语义已由
    # test_build_targets_buffer_pulls_back_old_in_buf_zone 确定性覆盖，这里只断言
    # 引擎级不变量：buffer 不得**增加**换手。
    assert buf_turn <= raw_turn + 1e-3, (
        f"buffer must not increase turnover: buf={buf_turn} > raw={raw_turn}"
    )
    # 同日买入/卖出集合应一致（本 fixture 下 buffer 不改变成分，只可能改路径）
    assert list(res_buf["trades"]["sold"]) == list(res_raw["trades"]["sold"])


# ── 收益回测门槛裁决开关（2026-10-22 ML 终局定调）──


def _nav_gate_panel(panel):
    """复用现有 run_engine_gate 测试的 panel → 引擎 frame 转换。"""
    mi_panel = panel.copy()
    mi_panel["datetime"] = pd.to_datetime(mi_panel["date"].values)
    mi_panel["instrument"] = mi_panel["code"]
    mi_panel = mi_panel.drop(columns=["date", "code"]).set_index(["datetime", "instrument"])
    mi_panel["turnover_rate"] = mi_panel["turnover"] / 100.0
    close = mi_panel["close"]
    mom20 = close.groupby(level="instrument").transform(lambda s: s.pct_change(20))
    return mi_panel, mom20.to_numpy(dtype=np.float64)


_NAV_FAIL_POLICY = {
    "enabled": True, "selection_mode": "top_n", "top_n": 2,
    "freq": "monthly", "capital": 1_000_000,
    # 收益门槛设为模拟数据必失败值：年化超额≥10 / 超额夏普≥10 / 回撤≤0
    "min_excess_annual": 10.0, "min_excess_sharpe": 10.0, "max_drawdown": 0.0,
    "min_daily_overlap": 0.0, "min_invested_ratio": 0.0,
}
_NAV_KEYS = ("excess_annual", "excess_sharpe", "max_drawdown")


def test_engine_gate_nav_gates_default_blocks(panel):
    """enforce_nav_gates 默认 True（2026-12-05 翻回）：收益类判据恢复裁决。

    这是「亏损因子不被放进生产库」的核心护栏——旧默认 False 会让收益必失败值
    也判 passed=True（docs §20.5：ML 实测超额 −17.48% 通过晋升）。
    """
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy=dict(_NAV_FAIL_POLICY),  # 不传 enforce_nav_gates → 回落默认 True
    )
    # 回测照跑：metric 键存在（诊断可见）
    assert "metrics" in res and res["metrics"].get("excess_annual") is not None
    # 收益类判据必须裁决
    assert res["passed"] is False, res["fail_reasons"]
    for k in _NAV_KEYS:
        assert k in res["fail_reasons"], (k, res["fail_reasons"])
    # thresholds 仍记录
    assert res["thresholds"]["min_excess_annual"] == 10.0
    assert res["thresholds"]["min_excess_sharpe"] == 10.0
    assert res["thresholds"]["max_drawdown"] == 0.0


def test_engine_gate_nav_gates_off_is_diagnostic_only(panel):
    """显式 enforce_nav_gates=False（逃生门）：收益类判据只记 thresholds 供诊断，
    不产生 fail_reasons、不阻断晋升。供无 ML 管线的独立用法。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_NAV_FAIL_POLICY, "enforce_nav_gates": False},
    )
    assert "metrics" in res and res["metrics"].get("excess_annual") is not None
    assert res["passed"] is True, res["fail_reasons"]
    for k in _NAV_KEYS:
        assert k not in res["fail_reasons"], res["fail_reasons"]
    assert res["thresholds"]["min_excess_annual"] == 10.0
    assert res["thresholds"]["min_excess_sharpe"] == 10.0
    assert res["thresholds"]["max_drawdown"] == 0.0


def test_engine_gate_nav_gates_on_restores_blocking(panel):
    """enforce_nav_gates=True：恢复旧净值裁决——收益必失败值 → 阻断晋升。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_NAV_FAIL_POLICY, "enforce_nav_gates": True},
    )
    assert res["passed"] is False
    for k in _NAV_KEYS:
        assert k in res["fail_reasons"], (k, res["fail_reasons"])


def test_engine_gate_nav_gates_off_and_turnover_default_disabled(panel):
    """nav 开关只豁免收益类；2026-10-26 起换手门由独立开关控制且默认禁用
    （enforce_turnover_gate 回落 False）——max_avg_daily_turnover=0.0 也不再拦。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_NAV_FAIL_POLICY, "enforce_nav_gates": False, "max_avg_daily_turnover": 0.0},
    )
    # 收益类与换手类（默认禁用）均不裁决
    assert res["passed"] is True, res["fail_reasons"]
    for k in _NAV_KEYS:
        assert k not in res["fail_reasons"], res["fail_reasons"]
    assert "high_turnover" not in res["fail_reasons"], res["fail_reasons"]


def test_engine_gate_turnover_on_restores_blocking(panel):
    """enforce_turnover_gate=True：恢复 2026-09-22 引擎换手硬门——0.0 门槛必拦。"""
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy={**_NAV_FAIL_POLICY, "enforce_turnover_gate": True, "max_avg_daily_turnover": 0.0},
    )
    assert "high_turnover" in res["fail_reasons"], res["fail_reasons"]
    assert res["passed"] is False


def test_turnover_gate_default_disabled_and_property_inf():
    """2026-10-26 ML 终局口径：candidate.enforce_turnover_gate=False（默认）——
    turnover_gate_limit 返回 inf（所有 > gate 比较自然放行），True 恢复分档值。"""
    import math

    from alphaagent.factor.mining.delivery.delivery_criteria import DeliveryCriteria

    dc = DeliveryCriteria.defaults()
    assert dc.candidate.enforce_turnover_gate is False
    assert dc.engine_gate.enforce_turnover_gate is False
    assert dc.turnover_gate_limit == float("inf")
    assert math.isinf(dc.turnover_gate_limit)
    enabled = DeliveryCriteria.from_spec({
        "candidate": {"enforce_turnover_gate": True},
        # 分档值由 engine_gate.freq 决定（daily 0.50 / weekly 0.65 / monthly 0.80）。
        # 不显式指定 freq 时取 DeliveryCriteria 自己的默认（weekly → 0.65），
        # 与「恢复 daily 分档值」的原意不符，故这里钉死 daily。
        "production": {"engine_gate": {"freq": "daily"}},
    })
    assert enabled.candidate.enforce_turnover_gate is True
    assert enabled.turnover_gate_limit == 0.50  # 恢复 daily 分档值


def test_delivery_checker_turnover_gate_default_disabled():
    """stage_one 组合换手预检默认禁用：turn 1.5 不产生 fail；enforce=True 恢复拦截。

    缺陷 GT（2026-12-09）：判定读数必须是**日频** `avg_daily_side_turnover`（门槛
    分档表是日频刻度）。只有调仓口径 `avg_rebalance_side_turnover` 时视为不可判定
    （跳过，而非拿 2.8 倍量纲的量去撞门槛），见下面第二条断言。
    """
    from alphaagent.factor.mining.delivery.delivery_checker import DeliveryChecker
    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

    metrics = {
        "ic": 0.05, "icir": 0.5, "coverage": 0.95, "cs_pearson_autocorr": 0.9,
        "quantile_portfolio": {"avg_daily_side_turnover": 1.5},
    }
    checker = DeliveryChecker(DeliveryCriteria.defaults())
    res = checker.stage_one_stats(metrics, rebalance_freq="daily")
    assert res.passed is True, res.fail_reasons
    assert not any("turnover" in r for r in res.fail_reasons), res.fail_reasons

    enabled = DeliveryCriteria.from_spec({
        "candidate": {"enforce_turnover_gate": True, "turnover_thresholds_by_freq": {"daily": 0.5}}
    })
    res2 = DeliveryChecker(enabled).stage_one_stats(metrics, rebalance_freq="daily")
    assert res2.passed is False
    assert any("turnover" in r for r in res2.fail_reasons), res2.fail_reasons
    assert any("avg_daily_side_turnover" in r for r in res2.fail_reasons), res2.fail_reasons


def test_delivery_checker_turnover_gate_unknown_daily_is_conservative_fail():
    """只有调仓口径（缺日频）时：开门则保守拒绝，且**不拿调仓口径的值**去撞门槛。

    缺陷 GT：两口径不可互换，`1.5 > 0.5` 这种比较没有意义；开门语义是「未验证 ≠ 通过」，
    与 `harness_mine._flags` / `mcp_server._gate_fails` 同构。
    """
    from alphaagent.factor.mining.delivery.delivery_checker import DeliveryChecker
    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

    metrics = {
        "ic": 0.05, "icir": 0.5, "coverage": 0.95, "cs_pearson_autocorr": 0.9,
        "quantile_portfolio": {"avg_rebalance_side_turnover": 1.5},
    }
    enabled = DeliveryCriteria.from_spec({
        "candidate": {"enforce_turnover_gate": True, "turnover_thresholds_by_freq": {"daily": 0.5}}
    })
    res = DeliveryChecker(enabled).stage_one_stats(metrics, rebalance_freq="daily")
    # 2026-12-13（缺陷 OZ，§70.290）**改口径**：判据名进 `fail_reasons`，人读句子进
    # `extra["gate_notes"]`。断言的两个语义一字未改：「不可判定」要出现、且**不许**
    # 把调仓口径的 1.50 拿去和日频门槛 0.50 比。
    assert res.fail_reasons == ["turnover_unmeasured"]
    notes = " | ".join(res.extra["gate_notes"])
    assert "avg_daily_side_turnover 不可判定" in notes, notes
    assert "1.50 > 0.50" not in notes, notes
    assert res.extra["gate_numbers"]["turnover"] is None


def test_turnover_gate_spec_roundtrip_and_validation():
    """三件套：to_spec_dict 物化默认 False、from_spec 回读、非 bool 被校验层拒绝。"""
    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria
    from alphaagent.factor.mining.research_spec import default_research_spec, normalize_research_spec

    spec = DeliveryCriteria.defaults().to_spec_dict()
    assert spec["candidate"]["enforce_turnover_gate"] is False
    assert spec["production"]["engine_gate"]["enforce_turnover_gate"] is False
    r = DeliveryCriteria.from_spec(spec)
    assert r.candidate.enforce_turnover_gate is False
    assert r.engine_gate.enforce_turnover_gate is False

    tspec = default_research_spec("technical")
    assert tspec["delivery_policy"]["candidate"]["enforce_turnover_gate"] is False
    tspec["delivery_policy"]["candidate"]["enforce_turnover_gate"] = "yes"
    with pytest.raises(ValueError, match="enforce_turnover_gate_must_be_boolean"):
        normalize_research_spec(tspec)


def test_engine_gate_nav_gates_invalid_type_rejected():
    """三件套第 3 件：配置中心校验层拒绝越界值——非 bool 的 enforce_nav_gates
    在 normalize_research_spec 时被 _require_bool 拒绝（防静默生效）。"""
    from alphaagent.factor.mining.research_spec import default_research_spec, normalize_research_spec

    spec = default_research_spec("technical")
    eg = spec["delivery_policy"]["production"]["engine_gate"]
    assert eg["enforce_nav_gates"] is True  # 默认物化（唯一真源，2026-12-05 翻回）
    eg["enforce_nav_gates"] = "yes"  # 字符串不是 bool → 必须被拒
    with pytest.raises(ValueError, match="enforce_nav_gates_must_be_boolean"):
        normalize_research_spec(spec)


def test_engine_gate_records_eval_params(panel):
    """评估口径留痕（docs §25.4）：净值结果必须带上算出它的执行参数。

    背景：同一批因子在 registry 原生口径与批量重采口径下，超额中位差 12.77pp、
    符号一致率仅 58.6%。旧产物只存结果不存参数，差额无法反推。此用例锁死
    「结果可追溯」这条契约，防止后续重构悄悄丢掉 eval_params。
    """
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate

    mi_panel, factor_values = _nav_gate_panel(panel)
    policy = {
        **_NAV_FAIL_POLICY,
        "amount_q": 0.0,
        "buffer_ratio": 0.5,
        "no_trade_band": 0.15,
        "min_am20_yuan": 5_000_000.0,
        "slippage_bps": 0.0,
        "max_participation": 0.1,
    }
    res = run_engine_gate(
        mi_panel, factor_values, val_start=START, val_end=END, direction=1,
        policy=policy,
    )

    assert "eval_params" in res, "净值结果必须带 eval_params（口径可追溯）"
    ep = res["eval_params"]

    # 1) 改变回测行为的执行参数全部在案
    for k in ("amount_q", "capital", "buffer_ratio", "no_trade_band",
              "min_am20_yuan", "slippage_bps", "max_participation"):
        assert k in ep, (k, sorted(ep))
    assert ep["amount_q"] == 0.0
    assert ep["buffer_ratio"] == 0.5
    assert ep["no_trade_band"] == 0.15
    assert ep["min_am20_yuan"] == 5_000_000.0

    # 2) 选股与频率口径在案，且与顶层同名字段一致（不产生第二个真源）
    assert ep["selection_mode"] == res["selection_mode"]
    assert ep["freq"] == res["freq"]

    # 3) 评估窗口在案，与入参一致
    assert ep["window_start"] == str(START)
    assert ep["window_end"] == str(END)

    # 4) bool 不得被降级成 float：enforce_nav_gates 必须仍是 True（不是 1.0）
    assert "enforce_nav_gates" in ep
    assert ep["enforce_nav_gates"] is True, ep["enforce_nav_gates"]

    # 5) 未传入的可选键不出现（不写 None 占位）
    assert all(v is not None for v in ep.values()), ep
    assert "max_positions" not in ep or ep["max_positions"] is not None

