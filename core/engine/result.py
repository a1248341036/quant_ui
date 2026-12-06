"""阶段 4 收尾 + latest_signals 信号计算。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import (
    build_factor_frames,
    _inject_pred_factor,
    _ensure_ma_cross_factor,
    build_composite_factor,
    _compute_adx,
)
from ..metrics import compute_excess_metrics, compute_metrics, drawdown_series


def _risk_return_matrix(cfg, prep: dict):
    """风险模型用的日收益矩阵：与 `simulate` 的净值估值边界一致（缺陷 EJ 同型）。

    - 现金/整手支路（`use_cash`）且 `bench_basis_cash == "close"`（默认）⇒ c2c；
    - 其余（权重连续支路按 o2o 复利）⇒ o2o。

    旧实现无条件喂 `o2o`：现金支路的 `nav` 是收盘估值，而协方差吃的是「今日开盘 →
    次日开盘」，日内腿错开一天，特异性方差与因子协方差都错位。
    """
    use_cash = bool(prep.get("use_cash", True))
    bench_close = str(getattr(cfg, "bench_basis_cash", "close") or "close").strip().lower() == "close"
    if use_cash and bench_close:
        return prep["c2c"]
    return prep["o2o"]


def _finalize_result(cfg, prep: dict, fctx: dict, sim: dict) -> dict:
    """阶段 4 收尾:预热段切片、指标、持仓表、风险归因与结果字典。"""
    profile = prep["profile"]
    close = prep["close"]
    codes_used = prep["codes_used"]
    dates = prep["dates"]
    K = prep["K"]
    start_ts = prep["start_ts"]
    start_idx = prep["start_idx"]
    exec_set = prep["exec_set"]
    capital = prep["capital"]
    nav = sim["nav"]
    bench = sim["bench"]
    # 缺陷 HJ（§70.135）：候选池等权基准（第二套参照）。老调用方/老 sim 字典里没有这个键
    # ⇒ 只有明确拿到才报，绝不拿全池值冒充（纪律 79：结构性缺项要显式）。
    bench_cand = sim.get("bench_candidates")
    trades = sim["trades"]
    trades_detail = sim["trades_detail"]
    holdings_history = sim["holdings_history"]
    cash_history = sim["cash_history"]
    positions_history = sim["positions_history"]
    # 缺陷 GD（§70.106）：总敞口 Σ|w|，只有权重支路产出（现金支路为空列表）。
    gross_weight_history = sim.get("gross_weight_history") or []
    rejections = sim["rejections"]
    last_chosen = sim["last_chosen"]
    hold = sim["hold"]
    _X_risk = fctx.get("_X_risk")
    _risk_names = fctx.get("_risk_names") or []
    quality = fctx.get("quality")
    screener_log = fctx.get("screener_log", [])

    exec_in_out = sorted(e for e in exec_set if e > 0)
    last_signal_date = dates[exec_in_out[-1] - 1] if exec_in_out else None
    if start_idx > 0:
        # 预热段只用于因子计算，净值/成交从 start 开始输出
        nav = nav[start_idx:]
        bench = bench[start_idx:]
        # 兜底：基准必须从窗口起点归 1，避免前端 capital*bench 起点偏差
        if len(bench) and not np.isclose(bench[0], 1.0):
            bench = bench / bench[0]
        if bench_cand is not None:
            bench_cand = bench_cand[start_idx:]
            if len(bench_cand) and not np.isclose(bench_cand[0], 1.0):
                bench_cand = bench_cand / bench_cand[0]
        dates_out = dates[start_idx:]
        trades = [t for t in trades if t["date"] >= start_ts]
        holdings_history = holdings_history[start_idx - 1:] if start_idx > 0 else holdings_history
        cash_history = cash_history[start_idx - 1:] if start_idx > 0 else cash_history
        positions_history = positions_history[start_idx - 1:] if start_idx > 0 else positions_history
        if gross_weight_history:
            gross_weight_history = (gross_weight_history[start_idx - 1:]
                                    if start_idx > 0 else gross_weight_history)
        trades_detail = [t for t in trades_detail if t["date"] >= start_ts]
        rejections = [r for r in rejections if r["date"] >= start_ts.date().isoformat()]
    else:
        dates_out = dates
        # start_idx == 0：nav 有 T 个元素（含初始 nav[0]=1.0），
        # 但 cash_history/positions_history 只有 T-1 个（循环从 t=1 开始记录）。
        # 补齐初始状态，使长度与 nav/weight_history 一致。
        cash_history = [float(capital)] + cash_history
        positions_history = [{}] + positions_history
        if gross_weight_history:
            gross_weight_history = [0.0] + gross_weight_history

    if quality is not None:
        from ..performance import slice_quality
        quality = slice_quality(quality, dates_out)

    # 每日市值权重历史（供 Brinson/风险归因等下游使用）
    wh_list = holdings_history if start_idx > 0 else [np.zeros(K)] + holdings_history
    weight_history = [{codes_used[k]: float(v) for k, v in enumerate(h)
                       if abs(v) > 1e-9} for h in wh_list]

    nav_s = pd.Series(nav, index=dates_out, name="nav")
    bench_s = pd.Series(bench, index=dates_out, name="bench")
    # 缺陷 HJ（§70.135）：候选池基准序列 + 它与全池基准的**年化差**。
    # 两个口径分别报（纪律 125）：「是否一致」这种合成判断不由本层给。
    bench_cand_s = (pd.Series(bench_cand, index=dates_out, name="bench_candidates")
                    if bench_cand is not None else None)
    trades_df = pd.DataFrame(trades)

    last_hold = pd.Series(hold, index=codes_used)
    last_holdings = last_hold[last_hold != 0].sort_values(ascending=False)
    last_price = close.iloc[-1]
    holdings_df = pd.DataFrame({
        "code": last_holdings.index,
        "weight": last_holdings.values,
        "price": [last_price.get(c, np.nan) for c in last_holdings.index],
        "direction": ["空" if v < 0 else "多" for v in last_holdings.values],
    })
    holdings_df["market_value"] = holdings_df["weight"] * nav_s.iloc[-1] * capital
    holdings_df["weight_pct"] = holdings_df["weight"] * 100

    risk_attribution = None
    if _X_risk is not None:
        from ..risk_model import (covariance_from_exposures,
                                 portfolio_risk_attribution)
        # 风险归因的收益坐标必须与净值同边界（缺陷 EJ 的同型漏项）：现金/整手支路
        # 的 `nav` 按 close 估值 ⇒ 协方差取收盘对收盘 `c2c`；权重连续支路按 `o2o`
        # 复利 ⇒ 那里仍用 `o2o`。口径写在 `_risk_return_matrix` 里，与
        # `simulate._bench_close` 的判据逐字一致。
        risk_rets = _risk_return_matrix(cfg, prep)
        _, factor_cov, spec_var = covariance_from_exposures(_X_risk, risk_rets)
        last_w = np.zeros(K)
        for c, v in last_holdings.items():
            last_w[codes_used.index(str(c))] = v
        w_norm = last_w / (np.abs(last_w).sum() or 1.0)
        risk_attribution = portfolio_risk_attribution(
            w_norm, _X_risk, factor_cov, spec_var, _risk_names)

    metrics = compute_metrics(nav_s)
    metrics.update(compute_excess_metrics(nav_s, bench_s))

    # 缺陷 HL（§70.137）：成本随读数走。修前成本只进了净值——权重支路
    # （`cash_mode=False` / `long_short=True`）不产 `trades_detail`，于是
    # `sum(t.fee for t in trades_detail)` 恒为 0，UI/探针把年成本读成 0.00%，
    # 而这条支路的净值其实扣过佣金/印花税/滑点/点差。现在两条支路都在
    # `trades[*]["fee"]` 里报当日成交费，融券费单列（`borrow_fee_total`），
    # 这里只做汇总，不重算（纪律 116：成本只有一份实现，在 `simulate` 里）。
    cost = {
        "fee_total": (float(pd.to_numeric(trades_df["fee"], errors="coerce")
                             .fillna(0.0).sum())
                      if "fee" in trades_df.columns else 0.0),
        "borrow_fee_total": float(sim.get("borrow_fee_total") or 0.0),
        "fee_days": (int((pd.to_numeric(trades_df["fee"], errors="coerce")
                          .fillna(0.0) != 0.0).sum())
                     if "fee" in trades_df.columns else 0),
        "years": float(len(nav_s) / 244.0),
    }
    _yrs = cost["years"] or float("nan")
    # 年化口径：占比按初始资本算（与 §70.32 的事后分账同源，可直接对账）。
    cost["fee_annual_pct"] = (cost["fee_total"] / float(capital) / _yrs * 100.0
                              if _yrs == _yrs and capital else float("nan"))
    cost["fee_annual_pct_incl_borrow"] = (
        (cost["fee_total"] + cost["borrow_fee_total"]) / float(capital) / _yrs * 100.0
        if _yrs == _yrs and capital else float("nan"))
    # 缺陷 HO（§70.140）：成本必须与**换手**同屏。§70.39 实测 `max_swaps=1` 能把
    # 年成本 9.45%→0.04%，代价是组合被冻结（换手 0.196→0.001/日、超额两窗同向 −25.52pp
    # / −15.50pp）⇒ 只有成本列时，用户会把「不交易」读成「降本成功」。
    # 换手**不在这里重算**（纪律 116：只有一份实现），直接汇总 `simulate` 写在
    # `trades[*]["turnover"]` 的日均单边换手；缺列时显式 `turnover_available=False`
    # （纪律 134：结构性缺列 ≠ 换手为零）。
    _turn_col = (pd.to_numeric(trades_df["turnover"], errors="coerce")
                 if "turnover" in trades_df.columns else None)
    if _turn_col is not None and len(_turn_col) and _turn_col.notna().any():
        _turn = _turn_col.fillna(0.0)
        # 分母是**净值天数**，不是 `trades` 行数：`trades` 只在调仓日追加一行
        # （周频/免调带下比净值天数少一半以上），拿它当分母会把日均换手放大
        # 数倍，正好撞上纪律 58「参数有值≠生效」之外的第二类错读（单位对、分母错）。
        _nav_days = int(len(nav_s)) or int(len(_turn))
        cost["turnover_daily"] = float(_turn.sum() / _nav_days)
        # 年化口径与 §70.32 的事后分账同源：日均单边换手 × 244 交易日（不是日历天）。
        cost["turnover_annual"] = cost["turnover_daily"] * 244.0
        cost["turnover_trade_days"] = int((_turn > 0).sum())
        cost["turnover_days"] = _nav_days
        cost["turnover_available"] = True
    else:
        cost["turnover_daily"] = None
        cost["turnover_annual"] = None
        cost["turnover_trade_days"] = None
        cost["turnover_days"] = None
        cost["turnover_available"] = False
    # 口径标签随读数走（纪律 79）：现金支路的滑点/冲击被折进**成交价**，不进 `fee`，
    # 所以那一列的「成本」只是显性费用（佣金/印花税/过户费/最低佣金）；权重支路没有
    # 成交价，滑点与点差是显式费率项，因此两列的绝对量级不可直接比。这条差异必须由
    # 读数自己说出来，否则「成本率」会被当成同口径数字横向比较。
    _vector = bool(getattr(cfg, "long_short", False)
                   or not getattr(cfg, "cash_mode", True))
    cost["branch"] = "vector_weight" if _vector else "cash_lots"
    cost["fee_basis"] = ("explicit_fees_plus_spread_and_slippage" if _vector
                         else "explicit_fees_only")
    cost["fee_basis_note"] = (
        "权重支路：fee 含佣金/印花税/过户费 + 点差 + 滑点（均为显式费率项），不含融券"
        if _vector else
        "现金支路：fee 只含显性费用；滑点/冲击折进成交价，不在这一列"
    )

    return {
        "nav": nav_s,
        "bench": bench_s,
        # 缺陷 HJ（§70.135）：候选池等权基准；`None` 表示本引擎版本没产出（不是「一致」）。
        "bench_candidates": bench_cand_s,
        "bench_candidates_metrics": (compute_metrics(bench_cand_s)
                                     if bench_cand_s is not None else None),
        "drawdown": drawdown_series(nav_s),
        "metrics": metrics,
        "bench_metrics": compute_metrics(bench_s),
        # 缺陷 HL（§70.137）：成本汇总（`fee_total` / `fee_annual_pct` /
        # `borrow_fee_total`），两条支路同键同义；成交费明细仍在 `trades[*]["fee"]`。
        "cost": cost,
        "trades": trades_df,
        "holdings": holdings_df,
        "last_signal_date": last_signal_date,
        "capital": capital,
        "dates": dates_out,
        "last_chosen": last_chosen,
        "factor_quality": quality,
        "weight_history": weight_history,
        "trades_detail": trades_detail,
        "cash_history": cash_history,
        "positions_history": positions_history,
        # 缺陷 GC（§70.105）：单位随结果一起下发（恒为 "shares"），
        # 前置切片（`[{}] + ...` / `[start_idx-1:]`）不改变单位。
        "positions_unit": sim.get("positions_unit", "shares"),
        # 缺陷 GD（§70.106）：总敞口 Σ|w|（现金支路为空列表，多空/权重支路每日一项）。
        # 「现金 + Σ(持仓×收盘价) = 权益」在两条支路都成立（净口径），总敞口另列。
        "gross_weight_history": gross_weight_history,
        "rejections": rejections,
        "risk_attribution": risk_attribution,
        "asset_type": profile.asset_type,
        "execution_profile": profile,
        "screener_log": screener_log,
    }


def latest_signals(panel: pd.DataFrame, codes: list[str], factor: str,
                   ascending: bool, top_n: int = 10,
                   factor_weights: dict[str, float] | None = None,
                   factor_directions: dict[str, bool] | None = None,
                   long_short: bool = False,
                   short_n: int | None = None,
                   use_financial: bool = False,
                   adx_filter: float | None = None,
                   asset_type: str = "stock") -> pd.DataFrame:
    sub = panel[panel["code"].isin(codes)].copy()

    cal = pd.DatetimeIndex(sorted(sub["date"].unique()))

    # 与 _prepare_backtest.pivot 相同的快速路径：排序/去重/建索引一次共享。
    dup = sub.duplicated(["date", "code"], keep="last")
    if dup.any():
        sub = sub[~dup]
    sub = sub.sort_values(["date", "code"], kind="stable").set_index(["date", "code"])

    def pivot(col: str) -> pd.DataFrame:
        # 全 NaN 列丢弃（pivot_table 语义），全 NaN 行由 reindex(cal) 恢复交易日历
        return sub[col].unstack().dropna(axis=1, how="all").reindex(cal).sort_index()

    close = pivot("close")
    am20 = pivot("am20")
    turn20 = pivot("turn20")
    turnover = pivot("turnover")
    high = pivot("high") if "high" in sub.columns else None
    low = pivot("low") if "low" in sub.columns else None
    volume_sig = pivot("volume") if "volume" in sub.columns else None
    # 后复权因子（缺陷 EV）：预览路径与回测路径同一个口径，价格派生因子在
    # `close × adjfactor` 上算；面板没有该列时退回原始价（与旧读数可比）。
    adjf = pivot("adjfactor").reindex(index=close.index,
                                     columns=close.columns) if "adjfactor" in sub.columns else None
    if adjf is not None and not adjf.notna().to_numpy().any():
        adjf = None
    adx_row = None
    if adx_filter is not None and high is not None and low is not None:
        high = high.reindex(columns=close.columns)
        low = low.reindex(columns=close.columns)
        adx_row = _compute_adx(high, low, close).iloc[-1]
    from ..financial import FINANCIAL_FACTORS, financial_factor_frames
    need_financial = use_financial or factor in FINANCIAL_FACTORS
    if factor_weights:
        need_financial = need_financial or any(
            n in FINANCIAL_FACTORS for n in factor_weights)
    financial_frames = None
    if need_financial:
        try:
            financial_frames = financial_factor_frames(
                close.columns.tolist(), close.index, close)
        except Exception:
            financial_frames = None
    factors = build_factor_frames(close, am20, turn20,
                                  financial=financial_frames,
                                  asset_type=asset_type,
                                  volume=volume_sig,
                                  adjfactor=adjf)
    _inject_pred_factor(factors, close, factor, factor_weights)
    _ensure_ma_cross_factor(factors, close, factor, adjfactor=adjf)
    last_date = close.index[-1]
    if factor_weights:
        combo = build_composite_factor(
            close, am20, turn20, factor_weights, factor_directions,
            factor_builder=(lambda c, a, t: build_factor_frames(
                c, a, t, financial=financial_frames,
                asset_type=asset_type, adjfactor=adjf)),
            extra_factors={"pred": factors["pred"]} if "pred" in factors else None)
        row = combo.iloc[-1]
        factor = "composite"
    else:
        row = factors[factor].iloc[-1]
    am_row = am20.iloc[-1]
    turn_row = turnover.iloc[-1]
    close_row = close.iloc[-1]

    cand = row.dropna()
    valid = (am_row[cand.index].notna() & (turn_row[cand.index] > 0)
             & close_row[cand.index].notna())
    if adx_row is not None:
        valid = valid & (adx_row[cand.index] >= adx_filter)
    # ascending 就是「买低」：True 升序（分数最小的排前），False 降序（分数最大的排前）。
    # 排序方向与取头尾必须自洽——修前 `sort_values(ascending=ascending)` 配
    # `tail() if not ascending`，买高类因子取到的是分数**最低**的 top_n（缺陷 FN）。
    cand = cand[valid].sort_values(ascending=ascending)
    top = cand.head(top_n)
    if long_short:
        # 缺陷 FV：`short_n or top_n` 会把显式 `short_n=0`（不要空腿）抹成整条
        # top_n 空腿 —— 用户要的是纯多头，拿到的却是满额多空对冲。
        # 只有 None 才回落，0 原样生效（纪律 92 的 int 版）。
        short_count = top_n if short_n is None else max(0, int(short_n))
        bottom = cand.tail(short_count)
        bottom = bottom[~bottom.index.isin(top.index)]
        rows = []
        for c, s in top.items():
            rows.append({"code": c, "score": s, "side": "多"})
        for c, s in bottom.items():
            rows.append({"code": c, "score": s, "side": "空"})
        top_idx = pd.Index([r["code"] for r in rows])
        out = pd.DataFrame({
            "code": top_idx,
            "side": [r["side"] for r in rows],
            "score": [r["score"] for r in rows],
            "close": [close_row.get(c, np.nan) for c in top_idx],
            "turnover": [turn_row.get(c, np.nan) for c in top_idx],
        }).reset_index(drop=True)
        return out, last_date

    out = pd.DataFrame({
        "code": top.index,
        "score": top.values,
        "close": [close_row.get(c, np.nan) for c in top.index],
        "turnover": [turn_row.get(c, np.nan) for c in top.index],
    }).reset_index(drop=True)
    return out, last_date
