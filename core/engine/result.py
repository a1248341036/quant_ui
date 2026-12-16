"""阶段 4 收尾 + latest_signals 信号计算。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .factors import (
    build_factor_frames,
    _inject_pred_factor,
    _ensure_ma_cross_factor,
    build_composite_factor,
    _compute_adx,
)
from ..cost_report import build_cost_report, build_fee_caliber, label_branch
from ..metrics import compute_excess_metrics, compute_metrics, drawdown_series


# 缺陷 JD（§70.164）：名单最多回看多少个交易日去找「最后一个有分数的截面」。
# 取 20 个交易日≈一个月：再长的名单已经不该被当成「最新名单」交出去，
# 但也不该像修前那样直接拿面板右端贴日期标签（见 `_last_scored_pos`）。
MAX_SIGNAL_STALE_DAYS = 20


def _last_scored_pos(block: pd.DataFrame,
                     max_lookback: int = MAX_SIGNAL_STALE_DAYS) -> int:
    """最后一个**有分数**的截面在 `block` 里的行号（缺陷 JD，§70.164）。

    修前 `latest_signals` 一律取 `.iloc[-1]`（面板右端）。当 pred 右端比面板早几天
    （§70.159/§70.161 都是这个前提），最后一行整行为 NaN ⇒ 名单空着、日期却贴着
    面板右端，页面读出来是「今天没信号」，而真实原因是「分数停在 X 天前」。
    从右端往回扫到第一个有有限值的截面，把**日期主语**与**分数主语**对齐。

    扫不到（`max_lookback` 内全空）时返回 `n-1`，由调用处打可见告警——宁可空名单
    也不许悄悄拿一个陈截面冒充最新。
    """
    vals = np.asarray(block.to_numpy(dtype=float, na_value=np.nan))
    n = int(vals.shape[0])
    if n == 0:
        return 0
    for off in range(0, min(n, int(max_lookback) + 1)):
        pos = n - 1 - off
        if np.isfinite(vals[pos]).any():
            return pos
    return n - 1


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
    # 缺陷 HG（§70.159）：pred 分数相对窗口的覆盖画像（两端缺口/占比）。
    # 缺键 ⇒ None（老调用方/老 fctx 没这一项），与「用了 pred 且全覆盖」可区分。
    pred_coverage = fctx.get("pred_coverage")
    # 缺陷 JA（§70.161）：**最终分数矩阵**的覆盖画像（与 pred 素材层是两件事）。
    # 缺键 ⇒ None，同 pred_coverage。
    score_coverage = fctx.get("score_coverage")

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
    # 逐元素 `enumerate(h)` + `abs(v)` 是 O(days × K)：本窗口 82 × 4,970 = 407k 次
    # Python 级 `abs()`（实测占 `_finalize_result` 自身时间的一半以上），而每行真正
    # 非零的只有持仓那几只。改走 `np.nonzero` 先把候选位置压到 O(持仓)，再按位筛
    # `|w| > 1e-9`——`nonzero` 返回升序下标，与 `enumerate` 的 k 递增同序，
    # 字典插入顺序与阈值口径逐位不变（A/B 已验 `weight_history` 全等）。
    weight_history = []
    for h in wh_list:
        nz = np.nonzero(h)[0]
        if nz.size:
            vals = h[nz]
            keep = np.abs(vals) > 1e-9
            if not keep.all():
                nz = nz[keep]
                vals = vals[keep]
            weight_history.append(dict(zip([codes_used[k] for k in nz.tolist()],
                                           vals.tolist())))
        else:
            weight_history.append({})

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
    # `trades[*]["fee"]` 里报当日成交费，融券费单列（`borrow_fee_total`）。
    # 缺陷 HO（§70.140）：成本必须与**换手**同屏（§70.39：`max_swaps=1` 把年成本
    # 9.45%→0.04%，代价是组合被冻结、超额两窗 −25.52pp / −15.50pp）。
    # 缺陷 HP（§70.141）：装配收口到 `core.cost_report.build_cost_report`——事件腿
    # （`core.event_engine.runner`）此前连 `cost` 段都没有，同一份读数在两条引擎上
    # 一个带成本一个不带；两份实现必然只修好一份（纪律 116/141）。
    cost = build_cost_report(
        nav_days=len(nav_s),
        capital=capital,
        fees=(trades_df["fee"] if "fee" in trades_df.columns else None),
        turnover=(trades_df["turnover"] if "turnover" in trades_df.columns else None),
        # 缺陷 NP（§70.255）：融券费直传三态，不再 `or 0.0`（那会把「没有融券腿」
        # 写成 0）；同时给出净值均值，让成本率有一个与收益同基的分母。
        # **`nav_s` 是归一到 1.0 的倍数序列**（`sim["nav"]`），必须乘回 `capital`
        # 才是货币口径的净值均值——直接传 `nav_s.mean()` 会让分母变成 ~1 元，
        # 成本率被放大 5 个数量级（这正是本缺陷要防的「分母错」）。
        borrow_fee_total=sim.get("borrow_fee_total"),
        nav_mean=(float(nav_s.mean()) * float(capital)
                  if len(nav_s) and capital else None),
    )
    # 口径标签随读数走（纪律 79）：现金支路的滑点/冲击被折进**成交价**，不进 `fee`，
    # 所以那一列的「成本」只是显性费用（佣金/印花税/过户费/最低佣金）；权重支路没有
    # 成交价，滑点与点差是显式费率项，因此两列的绝对量级不可直接比。这条差异必须由
    # 读数自己说出来，否则「成本率」会被当成同口径数字横向比较。
    _vector = bool(getattr(cfg, "long_short", False)
                   or not getattr(cfg, "cash_mode", True))
    label_branch(
        cost,
        branch="vector_weight" if _vector else "cash_lots",
        note=("权重支路：fee 含佣金/印花税/过户费 + 点差 + 滑点（均为显式费率项），不含融券"
              if _vector else
              "现金支路：fee 只含显性费用；滑点/冲击折进成交价，不在这一列"),
    )

    # 费用口径的**生效值**（缺陷 IB，§70.152）：入参全部取自 `prep`——也就是
    # `prepare()` 真正交给撮合层的那一份，不是调用方传进来的参数。区别是实的：
    # `statutory_stamp_duty=True` 时 `prep["sell_cost"]` 已被替换成按日期解析的
    # 法定日程（2023-08-28 印花税减半），只记参数会把「每 1 元卖出少扣 0.0005」
    # 的两条 run 判成同口径（§70.151 对比器的盲区，纪律 160/161）。
    fee_caliber = build_fee_caliber(
        buy_cost=prep.get("buy_cost"),
        sell_cost=prep.get("sell_cost"),
        sell_commission=prep.get("sell_commission"),
        stamp_duty=prep.get("stamp_duty"),
        transfer_fee=prep.get("transfer_fee"),
        spread_bps=prep.get("spread_bps"),
        min_commission=prep.get("min_commission"),
        slippage_bps=prep.get("slippage_bps"),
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
        # 缺陷 NP（§70.255）：`fee_annual_pct` 分母是初始资本，`fee_annual_pct_nav`
        # 分母是平均净值（与 `metrics` 里的收益率同基）；`borrow_*` 是三态。
        "cost": cost,
        # 缺陷 IB（§70.152）：费用口径的生效值（法定日程 / 平坦费率、三项分解开关、
        # 点差 / 最低佣金 / 滑点）。成本读数离开它就不可归属：同一份 `sell_cost`
        # 参数在不同区间/不同开关下扣的不是同一笔钱。
        "fee_caliber": fee_caliber,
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
        # 缺陷 HG（§70.159）：pred 覆盖画像随读数走。`None` = 本引擎版本没产出
        # （不是「全覆盖」）；`used=False` = 本次读数没用 pred。
        "pred_coverage": pred_coverage,
        # 缺陷 JA（§70.161）：最终分数矩阵的覆盖画像（占比 / 两端缺口 / 首个有效日）。
        "score_coverage": score_coverage,
        # 缺陷 JY（§70.174）：名数缺口画像（请求名数 / 凑不满的天数 / 最差名数）。
        # `None` = 本引擎版本没产出；`applied=False` = 该支路不统计。
        "name_shortfall": sim.get("name_shortfall"),
        # 缺陷 QA（2026-12-16）：分数停更守卫画像。`None` = 本引擎版本没产出；
        # `applied=False` = 这段读数没遇到停更（不是「守卫生效且无异常」）。
        # 与 `trades[*]["stale_signal_hold"]` 互为分母与明细：画像给天数与最大缺口，
        # 逐行标记给「哪几天」。
        "stale_signal": sim.get("stale_signal"),
    }


def latest_signals(panel: pd.DataFrame, codes: list[str], factor: str,
                   ascending: bool, top_n: int = 10,
                   factor_weights: dict[str, float] | None = None,
                   factor_directions: dict[str, bool] | None = None,
                   long_short: bool = False,
                   short_n: int | None = None,
                   use_financial: bool = False,
                   adx_filter: float | None = None,
                   asset_type: str = "stock",
                   coverage_out: dict | None = None,
                   score_cov_out: dict | None = None,
                   exclude_st: bool = False,
                   amount_q: float = 0.0,
                   price_ceiling: float = 0.0,
                   caliber_out: dict | None = None) -> pd.DataFrame:
    """最新一期的选股名单。

    `coverage_out`：pred 素材的覆盖画像（缺陷 HG）。
    `score_cov_out`：**落点**覆盖——最后一个截面有几只票有分数（缺陷 JA）。
    两者分开：名单为空可能是「pred 停在旧日期」，也可能是「因子窗口长于历史」。

    `exclude_st` / `amount_q` / `caliber_out`（缺陷 JB，§70.162）：可买集合收窄。
    这两个开关在回测页/交付门禁（`trading_config.BACKTEST_EXCLUDE_ST` /
    `AMOUNT_Q`）与生产推分链路上都生效，而**预览/下单链路此前一条都不带**——
    `/signals` 的名单与 `/signals/orders` 的隔夜单因此可能落在实盘买不到的名字上。
    收窄了什么、剔掉几只票一律写进 `caliber_out`，随名单一起交出去（纪律 190）。

    `price_ceiling`（缺陷 JL，§70.167）：可买集合的**第三个**开关，同一个病根的第三次复现。
    生产推分（`predict_ml_composite --low-price-floor`，默认 10 元）与回测页/门禁
    （`trading_config.GATE_PRICE_CEILING`）都只留「当日 close ≤ 上界」的票，而
    `latest_signals` 修前**没有这个形参** ⇒ 名单与回测读数的主语不是同一个可买集合。
    实测（`artifacts/_tmp/probe_jl_ceiling2.py`，2026-12-07 截面）：科技TMT top10 有
    **7~9 只**越过 10 元上界，两臂名单重合只有 **1~3/10**；池内 ≤10 元的票只占 24%
    （科技TMT）/45%（沪深300+中证500+中证1000）。语义与引擎侧完全一致：
    **超上界的票分数置 NaN**（不是事后过滤），因此会由下一名补位。
    `0`/负值 = 不过滤（复现 2026-12-12 之前的名单读数）。
    """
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
    adx_full = None
    if adx_filter is not None and high is not None and low is not None:
        high = high.reindex(columns=close.columns)
        low = low.reindex(columns=close.columns)
        # 缺陷 JD：先算全表，取哪一行由下面的 `sig_pos` 决定（与分数同一个截面）。
        adx_full = _compute_adx(high, low, close)
    from ..financial import FINANCIAL_FACTORS, load_financial_frames_or_warn
    need_financial = use_financial or factor in FINANCIAL_FACTORS
    if factor_weights:
        need_financial = need_financial or any(
            n in FINANCIAL_FACTORS for n in factor_weights)
    # 缺陷 OG（§1.34）：名单链路与回测链路同病——修前 `except Exception: None` 让
    # 「财务表读不动」与「本次不要财务因子」在下游同形，随后 `factors[factor]` 抛一个
    # 光秃秃的 `KeyError: 'ep'`（页面 500）。降级照样降级，但要说得出原因（纪律 427）。
    financial_frames: dict = {}
    if need_financial:
        financial_frames = load_financial_frames_or_warn(
            close.columns.tolist(), close.index, close,
            purpose=f"最新名单链路（factor={factor}）")
    factors = build_factor_frames(close, am20, turn20,
                                  financial=financial_frames,
                                  asset_type=asset_type,
                                  volume=volume_sig,
                                  adjfactor=adjf)
    # 缺陷 HG（§70.159）：「最新名单」这条链路最容易撞上推分停在旧日期——
    # 名单读的是最后一个有分数的截面，若 pred 右端比面板右端早若干天，
    # 交出去的是陈名单。覆盖画像就地交给调用方，随名单一起走到页面上。
    _inject_pred_factor(factors, close, factor, factor_weights,
                        coverage_out=coverage_out)
    _ensure_ma_cross_factor(factors, close, factor, adjfactor=adjf)
    panel_edge = close.index[-1]
    if factor_weights:
        combo = build_composite_factor(
            close, am20, turn20, factor_weights, factor_directions,
            factor_builder=(lambda c, a, t: build_factor_frames(
                c, a, t, financial=financial_frames,
                asset_type=asset_type, adjfactor=adjf)),
            extra_factors={"pred": factors["pred"]} if "pred" in factors else None)
        score_block = combo
        factor = "composite"
    else:
        if factor not in factors:
            # 缺陷 OG（§1.34）：名单链路原本在这里抛裸 `KeyError: 'ep'`（页面 500，
            # 文本里读不出「财务表缺」）。真因写进异常，见 `missing_factor_message`。
            from ..financial import missing_factor_message
            raise ValueError(missing_factor_message(factor))
        score_block = factors[factor]
    # 缺陷 JD（§70.164）：日期主语与分数主语必须是同一个截面。修前恒取 `.iloc[-1]`
    # （面板右端），pred 停在旧日期时整行 NaN ⇒ 空名单被贴上「今天」的日期标签。
    sig_pos = _last_scored_pos(score_block)
    last_date = close.index[sig_pos]
    lag_days = int(len(close.index) - 1 - sig_pos)
    if lag_days > 0:
        print(f"警告: 名单链路最后一个有分数的截面是 {last_date.date()}，"
              f"面板右端是 {panel_edge.date()}（滞后 {lag_days} 个交易日）⇒ "
              f"本次名单的日期标签按分数截面走（缺陷 JD）", file=sys.stderr)
    row = score_block.iloc[sig_pos]
    if not np.isfinite(np.asarray(row.to_numpy(dtype=float, na_value=np.nan))).any():
        print(f"警告: 名单链路最后 {MAX_SIGNAL_STALE_DAYS} 个截面（截至 "
              f"{panel_edge.date()}）全无分数 ⇒ 本次名单为空。这不是「今天没信号」，"
              "是分数缺失（pred 未推 / 因子窗口长于历史，缺陷 JD）", file=sys.stderr)
    adx_row = None if adx_full is None else adx_full.iloc[sig_pos]
    # 缺陷 JA（§70.161）：名单链路的「落点覆盖」= 最后一个截面有几只票有分数。
    # 名单为空时页面只显示「无信号」，读不出是「当天全池被掩码剔空」还是
    # 「因子窗口长于历史长度」——这两个的处置完全不同，必须随名单一起交出去。
    if score_cov_out is not None:
        _row_vals = np.asarray(row.to_numpy(), dtype=float)
        # `last_date` = **分数截面**的日期（缺陷 JD 后与名单同源）；
        # `panel_edge` / `lag_trading_days` 让调用方看得出这份名单落后几天。
        score_cov_out["last_date"] = last_date
        score_cov_out["panel_edge"] = panel_edge
        score_cov_out["lag_trading_days"] = lag_days
        score_cov_out["last_row_finite"] = int(np.isfinite(_row_vals).sum())
        score_cov_out["last_row_total"] = int(_row_vals.size)
        score_cov_out["factor"] = str(factor)
    # 纪律 65：同一次读数里的「当日」必须是同一天——am20 / turnover / close /
    # is_st / adx 全部按 `sig_pos` 取，不许一半面板右端、一半分数截面。
    am_row = am20.iloc[sig_pos]
    turn_row = turnover.iloc[sig_pos]
    close_row = close.iloc[sig_pos]

    # 缺陷 JB（§70.162）：「可买集合」开关只在回测/门禁那条链路上（缺陷 GG 修的是那边），
    # 预览 `/signals` 与真下单 `/signals/orders` 这条链路一条都没有 ⇒
    # 名单里会出现 ST（5% 涨跌停带、多数券商需单独签风险书）与 am20 最低那档
    # （一手都吃不下 / 参与率超限）。这里就地收窄，并把剔掉多少只写进 caliber_out。
    # 注意：掩码只改 `row`（选股候选），**不动** score_cov_out（那是落点覆盖，修前口径）。
    jb_caliber: dict = {
        "exclude_st": bool(exclude_st),
        "amount_q": float(amount_q),
        "st_applied": False,
        "st_in_universe": None,
        "st_dropped": 0,
        "am_threshold_yuan": None,
        "amount_q_dropped": 0,
        # 缺陷 JL（§70.167）：第三个开关也进画像，缺键与「未生效」必须可区分（纪律 134）
        "price_ceiling": float(price_ceiling),
        "price_ceiling_applied": False,
        "price_ceiling_dropped": 0,
        # 缺陷 JY（§70.174）：名数缺口画像。三个数一起才读得出口径：
        # `universe_names`（有分数的票）→ `buyable_names`（过完 ST/流动性/价格上界/
        # 可交易性之后）→ `selected_names`（实际给几只）。修前只有最后一档，
        # 名单只有 4 只时读不出是「池里就 4 只有分数」还是「10 元上界把它削掉一半」。
        "requested_names": int(top_n),
        "universe_names": int(row.notna().sum()),
        "buyable_names": 0,
        "selected_names": 0,
        "name_shortfall": 0,
    }
    if exclude_st:
        if "is_st" in sub.columns:
            _st_raw = pd.to_numeric(
                pivot("is_st").reindex(index=close.index, columns=close.columns).iloc[sig_pos],
                errors="coerce")
            if _st_raw.notna().any():
                _st_flag = (_st_raw.fillna(0.0) > 0.5).reindex(row.index).fillna(False)
                jb_caliber["st_applied"] = True
                jb_caliber["st_in_universe"] = int(_st_flag.sum())
                jb_caliber["st_dropped"] = int((_st_flag & row.notna()).sum())
                row = row.where(~_st_flag)
            else:
                # `is_st` 列在但全 NaN：按「没有标记」处理，且必须让人看见（纪律 79）
                print("警告: 名单链路要剔 ST，但面板 is_st 全为空 ⇒ 本次名单仍含 ST"
                      "（缺陷 JB）", file=sys.stderr)
        else:
            print("警告: 名单链路要剔 ST，但面板没有 is_st 列 ⇒ 本次名单仍含 ST"
                  "（缺陷 JB）", file=sys.stderr)
    if amount_q and float(amount_q) > 0:
        _am_vals = np.asarray(am_row.to_numpy(), dtype=float)
        _finite = _am_vals[np.isfinite(_am_vals)]
        _thr = float(np.quantile(_finite, float(amount_q))) if _finite.size else float("nan")
        if np.isfinite(_thr):
            # 与引擎 `_liquidity_buyable` 同口径：阈值取**全截面**分位；
            # am20 缺失视为不可买（引擎侧 `~isnan(am20)` 已经把它挡在候选域外）。
            _low = (~(am_row >= _thr)).reindex(row.index).fillna(True)
            jb_caliber["am_threshold_yuan"] = _thr
            jb_caliber["amount_q_dropped"] = int((_low & row.notna()).sum())
            row = row.where(~_low)
        else:
            print(f"警告: 名单链路要按 am20 {float(amount_q):.0%} 分位剔流动性，"
                  "但当日 am20 全为空 ⇒ 本次名单未做流动性收窄（缺陷 JB）",
                  file=sys.stderr)
    # 缺陷 JL（§70.167）：可买集合的第三个开关。生产推分/回测页/门禁都只留当日
    # `close <= 上界` 的票（`trading_config.GATE_PRICE_CEILING`），本条链路此前
    # 没有这个形参 ⇒ 名单与回测读数的主语不是同一个可买集合（实测 top10 里 7~9 只越界）。
    # 与引擎 `factor_matrix` 同语义：**分数置 NaN**（不是事后截断），超界名字由下一名补位。
    if price_ceiling and float(price_ceiling) > 0:
        _ceil = float(price_ceiling)
        _too_high = (close_row > _ceil).reindex(row.index)
        _too_high = _too_high.fillna(False).infer_objects(copy=False).astype(bool)
        jb_caliber["price_ceiling"] = _ceil
        jb_caliber["price_ceiling_applied"] = True
        jb_caliber["price_ceiling_dropped"] = int((_too_high & row.notna()).sum())
        if not _too_high.any() and row.notna().any():
            # 上界设得比全池最高价还高＝这条掩码没起作用，必须让人看见（纪律 63）
            print(f"警告: 名单链路的价格上界 {_ceil:g} 元高于全池最高价 ⇒ 本次未收窄"
                  f"（缺陷 JL）", file=sys.stderr)
        row = row.where(~_too_high)

    # 注意：`caliber_out` 的 update 必须放到**算完名数之后**（缺陷 JY）——`jb_caliber`
    # 是字典、update 是浅拷贝快照；写在这里会让 `buyable_names`/`selected_names`/
    # `name_shortfall` 三个键停在初始化值上，与告警行里的数字不一致。

    cand = row.dropna()
    # 缺陷 S4：`am20`/`turnover`/`adx` 的宽表列集**各自独立**（`pivot()` 用
    # `dropna(axis=1, how="all")` 丢掉整列全 NaN 的代码），与 `close` 的列集不是同一个
    # ⇒ 修前 `am_row[cand.index]` 用 list 索引一个缺 label 的 Series 会直接
    # `KeyError: "['000020.SZ'] not in index"`（`/signals`、`/signals/orders` 500）。
    # 触发条件不罕见：窗口内一次都没算出 am20 的次新股（close/turnover 都有值）。
    # 口径：缺列 = 该票**不可买**（与上面 `amount_q` 分支的 `.reindex(...).fillna(True)`
    # 及引擎 `_liquidity_buyable` 的 `~isnan(am20)` 同义），由下一名补位。
    _am = am_row.reindex(cand.index)
    _turn = turn_row.reindex(cand.index)
    _missing = cand.index.difference(am_row.index)
    if len(_missing) > 0:
        print(f"警告: 名单链路可买集合里有 {len(_missing)} 只票在 am20 宽表里整列缺失"
              f"（窗口内无 am20，多为次新股）⇒ 按不可买处理（缺陷 S4）",
              file=sys.stderr)
    valid = (_am.notna() & (_turn > 0)
             & close_row.reindex(cand.index).notna())
    if adx_row is not None:
        valid = valid & (adx_row.reindex(cand.index) >= adx_filter)
    # ascending 就是「买低」：True 升序（分数最小的排前），False 降序（分数最大的排前）。
    # 排序方向与取头尾必须自洽——修前 `sort_values(ascending=ascending)` 配
    # `tail() if not ascending`，买高类因子取到的是分数**最低**的 top_n（缺陷 FN）。
    cand = cand[valid].sort_values(ascending=ascending)
    jb_caliber["buyable_names"] = int(cand.shape[0])
    top = cand.head(top_n)
    # 缺陷 JY（§70.174）：请求 N 只却只给出几只，必须当场可见（纪律 79）。
    # 修前 `head(top_n)` 在候选不足时静默返回短名单，页面/下单接口看到的是
    # 「今天只有 4 只」——而调 `price_ceiling` / `amount_q` / 剔 ST 的后果就是名数，
    # 名数变化本身又是仓位集中度与换手的直接原因，不能只在 caliber 里留个数字。
    _sel_n = int(len(top))
    jb_caliber["selected_names"] = _sel_n
    jb_caliber["name_shortfall"] = int(max(0, int(top_n) - _sel_n))
    if _sel_n < int(top_n) and jb_caliber["universe_names"] > 0:
        print(
            f"警告: 名单链路请求 {int(top_n)} 只 → 可买候选只有 {jb_caliber['buyable_names']} 只"
            f"（有分数 {jb_caliber['universe_names']} 只，剔 ST {jb_caliber['st_dropped']} / "
            f"流动性 {jb_caliber['amount_q_dropped']} / 价格上界 "
            f"{jb_caliber['price_ceiling_dropped']} 只）⇒ 本次名单只有 {_sel_n} 只，"
            f"单名权重被抬高（缺陷 JY）", file=sys.stderr)
    if caliber_out is not None:
        caliber_out.update(jb_caliber)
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
