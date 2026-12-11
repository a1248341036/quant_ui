from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ..cost_report import build_cost_report, build_fee_caliber, label_branch
from ..limit import build_limit_flags
from ..metrics import TRADING_DAYS_PER_YEAR, compute_excess_metrics, compute_metrics, drawdown_series
from ..assets import AssetExecutionProfile, STOCK_PROFILE
from .. import trading_config

from .context import Context, Bar, EventStrategy

# `amount_q`（am20 分位剔除）在事件引擎里**没有实现**（缺陷 FH，docs §70.86）：
# 主引擎 `core/engine/simulate.py` 每个执行日做 `nanquantile(am20, amount_q)` 再筛候选域，
# 事件引擎只把该值存进 `Context.amount_q` 就再没人读——聚宽模式的选股由用户代码决定，
# 本来也没有这个概念。这里只在**第一次**遇到非 0 值时打一行可见告警（纪律⑭/㉚），
# 不静默、不重复刷屏。
_AMOUNT_Q_WARNED = False


class BacktestAborted(Exception):
    """外部取消: 由进度回调抛出, 引擎循环立即终止。"""


def _load_st_mask_for(
    cal: pd.DatetimeIndex,
    codes_used: list[str],
    calc_start: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame | None:
    """读取事件回测窗口内逐日 ST 标记，失败时返回 None 并**打印可见告警**。

    这是缺陷 ED 在事件引擎里的第二处：主引擎 `core/engine/prepare.py` 已改成
    「面板 `is_st` 优先 → CNE 后备 → 显式告警」，而这里曾是裸
    `except (CneUnavailable, Exception): return None`，静默退回板块 10% 涨跌停判定
    （真实 ST 是 5%），于是 ST 涨停仍可买入、跌停仍可卖出（纪律⑭/㉚）。
    调用方应先试 `_st_mask_from_panel`，本函数只作为后备源。
    """
    try:
        from ..cne_reader import load_st_mask, CneUnavailable
        mask = load_st_mask(
            codes_used,
            start=calc_start.date().isoformat(),
            end=end_ts.date().isoformat(),
        )
        if mask is None or mask.empty:
            print("[event_engine] CNE trading_status 无 ST 数据，"
                  "涨跌停判定退回板块比例近似（ST 会被按 10% 判，缺陷 ED）",
                  file=sys.stderr)
            return None
        return mask.reindex(index=cal, columns=codes_used)
    except CneUnavailable:
        print("[event_engine] CNE trading_status 不可用，"
              "涨跌停判定退回板块比例近似（ST 会被按 10% 判，缺陷 ED）",
              file=sys.stderr)
        return None
    except Exception as exc:  # noqa: BLE001 - 降级不打断回测，但必须可见
        print(f"[event_engine] 读取 ST 标记失败（{exc}），"
              "涨跌停判定退回板块比例近似（缺陷 ED）", file=sys.stderr)
        return None


def run_event_backtest(
    panel: pd.DataFrame,
    codes: list[str],
    strategy_class: type[EventStrategy],
    start: str,
    end: str,
    capital: float,
    buy_cost: float = trading_config.BUY_COST,
    sell_cost: float = trading_config.SELL_COST,
    lot_size: int = 100,
    warmup_days: int | None = None,
    amount_q: float = trading_config.AMOUNT_Q,
    limit_flags: bool = True,
    slippage_bps: float = trading_config.SLIPPAGE_BPS,
    max_participation: float = trading_config.MAX_PARTICIPATION,
    short_rate: float = 0.0,
    min_commission: float = 0.0,
    buy_tax: float = 0.0,
    sell_tax: float = 0.0,
    execution_profile: AssetExecutionProfile | None = None,
    bench_basis: str = "close",
    adjust_corporate_actions: bool = True,
    progress=None,
) -> dict:
    """事件驱动回测。

    slippage_bps: 固定滑点（基点）。买入价=开盘×(1+bps/1e4)，卖出反向。
    max_participation: 流动性约束，单笔买入金额 <= 20日均成交额 × 该比例。
        0 表示不限。
    short_rate: 空头年化融券费率（占空头市值比例/年），每日按
        short_rate/TRADING_DAYS_PER_YEAR（244）扣。
    progress(done, total, date, nav): 每个交易日收盘估值后回调一次
        (done=t, total=T-1, 含窗口前预热段); 抛异常(如 BacktestAborted)即终止。
    bench_basis: 基准估值边界。本引擎的净值是**收盘对收盘**
        (`nav[t] = ctx.portfolio_value/capital`，持仓按 `close_mat[t]` 估值)，
        基准因此默认取 `"close"`(收盘对收盘等权池)；`"open"` 是老口径
        (开盘对开盘)，两者日内腿错开一天，混用会把超额 σ 撑大约 2.3 倍
        (缺陷 EJ 的第二处，详见 docs/alphaagent_effect_diagnosis_20261203.md §70.63)。
    adjust_corporate_actions: 除权除息记账（缺陷 EL）。面板 `close` 是未复权价，
        除权日跳空若不处理会被记成真实亏损且永不回补（主引擎侧 28441 个事件、
        等权全池年化被低估 2.92%/年，§70.43/§70.52）。做法与主引擎完全一致：
        除权日按 `r = adjfactor[t]/adjfactor[t−1]` 缩放持有股数，成交与估值仍走
        原始价；同时基准按 `(1+ret)·r−1` 换成总回报口径、涨跌停判定改用复权价。
        面板缺 `adjfactor` 时打印可见告警并退回旧口径（纪律⑭）。
    """
    profile = execution_profile or STOCK_PROFILE
    global _AMOUNT_Q_WARNED
    if amount_q and not _AMOUNT_Q_WARNED:
        _AMOUNT_Q_WARNED = True
        print(f"[event_engine] amount_q={amount_q!r} 在事件引擎里不生效（不做 am20 分位"
              "剔除，候选域=传入的 codes）——该过滤只在主引擎 "
              "`core/engine/simulate.py` 实现；聚宽模式的选股由用户代码决定"
              "（缺陷 FH，docs §70.86）", file=sys.stderr)
    if profile.asset_type == "etf":
        if buy_cost == STOCK_PROFILE.buy_cost:
            buy_cost = profile.buy_cost
        if sell_cost == STOCK_PROFILE.sell_cost:
            sell_cost = profile.sell_cost
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    calc_start = (start_ts - pd.Timedelta(days=warmup_days)
                  if warmup_days and warmup_days > 0 else start_ts)
    sub = panel[panel["code"].isin(codes)].copy()
    sub = sub[(sub["date"] >= calc_start) & (sub["date"] <= end_ts)]
    if sub.empty:
        raise ValueError("所选区间/股票池内没有数据")

    cal = pd.DatetimeIndex(sorted(sub["date"].unique()))

    for req_col in ("close", "open"):
        if req_col not in sub.columns:
            raise ValueError(f"事件回测需要列: {req_col}")

    # 排序/去重/建索引一次共享（这里逐数值列都 pivot，列数多，groupby-last 开销更显著）；
    # (date, code) 唯一时 unstack 与 pivot_table(aggfunc="last") 逐位等价，
    # 重复键保留最后一条，与 aggfunc="last" 语义一致。
    dup = sub.duplicated(["date", "code"], keep="last")
    if dup.any():
        sub = sub[~dup]
    sub = sub.sort_values(["date", "code"], kind="stable").set_index(["date", "code"])

    def pivot(col: str) -> pd.DataFrame:
        # 全 NaN 列丢弃（pivot_table 语义，codes_used 依赖这一点），
        # 全 NaN 行由 reindex(cal) 恢复交易日历
        return sub[col].unstack().dropna(axis=1, how="all").reindex(cal).sort_index()

    def pivot_aligned(col: str) -> pd.DataFrame:
        # 其余字段列集必须与 close 对齐: 某代码 close 有效但该字段全 NaN
        # (如窗口尾部次新股 am20 不足 min_periods) 时, 各自 dropna 会造成
        # 矩阵列数不一致 -> 下标越界; 统一 reindex 到 cols_ref, 无数据即 NaN。
        return sub[col].unstack().reindex(index=cal, columns=cols_ref).sort_index()

    close_df = pivot("close")
    cols_ref = close_df.columns.tolist()
    codes_used = cols_ref
    # 除日期/代码外，全部数值列转成矩阵，供 ctx.history 多字段查询
    field_mats: dict[str, np.ndarray] = {}
    for col in sub.columns:
        if col in ("date", "code"):
            continue
        try:
            arr = (pivot(col) if col == "close" else pivot_aligned(col)
                   ).to_numpy(dtype=np.float64)
        except Exception:
            continue
        if np.isfinite(arr).any():
            field_mats[col] = arr
    missing = [f for f in ("close", "open", "turnover", "am20") if f not in field_mats]
    if missing:
        raise ValueError(f"事件回测缺少字段: {missing}")

    close_mat = field_mats["close"]
    open_mat = field_mats["open"]
    turn_mat = field_mats["turnover"]
    am20_mat = field_mats["am20"]
    df_close = pd.DataFrame(close_mat, index=cal, columns=cols_ref)
    df_open = pd.DataFrame(open_mat, index=cal, columns=cols_ref)
    valid_close = ~np.isnan(close_mat)
    valid_open = ~np.isnan(open_mat)

    dates = close_df.index
    T, K = close_mat.shape
    if T < 5:
        raise ValueError("数据区间太短")

    open_ff = df_open.ffill()
    o2o = np.nan_to_num(open_ff.pct_change().values, nan=0.0)
    # 收盘对收盘收益（与 nav 同估值边界）：停牌日按 ffill 价格补 0 收益，
    # 与本文件 o2o 的约定一致；有效集合仍在循环里按 valid_close 逐日重算。
    close_ff = df_close.ffill()
    c2c = np.nan_to_num(close_ff.pct_change().values, nan=0.0)

    # ── 除权除息比值矩阵（缺陷 EL，与主引擎 EC 同一套口径）──
    # 面板 close/open 是**未复权**原始价，adjfactor 是后复权因子，
    # r[t] = adjfactor[t]/adjfactor[t−1] 就是「企业行为带来的总回报倍数」
    # （现金分红全额再投资 + 送转扩股合一）。除权日把持有股数乘以 r，
    # 价值路径即等于总回报路径，成交/估值仍走原始价，全程一条记账链。
    corp_ratio_mat = None
    adjf_mat = None
    code_idx = {c: k for k, c in enumerate(cols_ref)}
    if adjust_corporate_actions:
        if "adjfactor" not in field_mats:
            print("[event_engine] 面板无 adjfactor，除权除息记账被跳过"
                  "（raw 口径下净值会被低估，缺陷 EL 未生效；"
                  "前复权 qfq 面板无需该记账）", file=sys.stderr)
        else:
            adjf = pd.DataFrame(field_mats["adjfactor"], index=cal, columns=cols_ref)
            if np.isfinite(field_mats["adjfactor"]).any():
                adjf = adjf.ffill()
                arr = (adjf / adjf.shift(1)).to_numpy(dtype=float)
                bad = (~np.isfinite(arr)) | (arr <= 0.0) | (arr > 10.0)
                arr[bad] = 1.0
                corp_ratio_mat = arr
                # NaN（上市首日之前）按 1.0：那几天本来没有持仓可调
                adjf_mat = adjf.fillna(1.0).to_numpy(dtype=float)
            else:
                print("[event_engine] adjfactor 列全为 NaN，除权除息记账被跳过",
                      file=sys.stderr)
    if corp_ratio_mat is not None:
        # 基准同口径：总回报收益率 = (1+ret)·r − 1，**不是** ret·r（缺陷 EM）。
        c2c = (1.0 + c2c) * corp_ratio_mat - 1.0
        o2o = (1.0 + o2o) * corp_ratio_mat - 1.0
    _basis = str(bench_basis or "close").strip().lower()
    if _basis not in ("close", "open"):
        print(f"[event_engine] 未知 bench_basis={bench_basis!r}，回退 'close'（与净值同边界）")
        _basis = "close"
    bench_is_close = _basis == "close"
    start_idx = int(np.argmax(dates >= start_ts)) if (dates >= start_ts).any() else 0

    limit_up = limit_down = None
    if limit_flags:
        # ST 标记：面板 is_st 优先（覆盖率满），CNE trading_status 后备，
        # 两者都没有时打印可见告警再降级（缺陷 ED 的第二处）。
        from ..engine.prepare import _st_mask_from_panel

        st_mask = _st_mask_from_panel(sub, cal, pd.Index(cols_ref))
        if st_mask is None:
            st_mask = _load_st_mask_for(cal, codes_used, calc_start, end_ts)
        if st_mask is None:
            print("[event_engine] 无 ST 标记来源（面板无 is_st 且 CNE trading_status "
                  "不可用），ST 涨跌停按板块比例近似 → 可成交性偏乐观", file=sys.stderr)
        px_close, px_open = df_close, df_open
        if adjf_mat is not None:
            # 涨跌停判定改用复权价：除权日不再被误判跌停（§70.44 记 1478 次误判）
            px_close = pd.DataFrame(close_mat * adjf_mat, index=cal, columns=cols_ref)
            px_open = pd.DataFrame(open_mat * adjf_mat, index=cal, columns=cols_ref)
        limit_up, limit_down, _, _ = build_limit_flags(px_close, px_open, st_mask=st_mask)

    ctx = Context(
        codes=codes_used, close_mat=close_mat, open_mat=open_mat,
        valid_close=valid_close, valid_open=valid_open,
        turnover_mat=turn_mat, am20_mat=am20_mat,
        limit_up=limit_up, limit_down=limit_down,
        dates=dates, capital=capital, buy_cost=buy_cost,
        sell_cost=sell_cost, lot_size=lot_size, amount_q=amount_q,
        slippage=slippage_bps / 1e4, max_participation=max_participation,
        min_commission=min_commission,
        buy_tax=buy_tax, sell_tax=sell_tax,
        field_mats=field_mats,
    )
    strategy = strategy_class()
    strategy.init(ctx)

    nav = np.ones(T)
    bench = np.ones(T)
    holdings_history: list[dict[str, float]] = []
    weight_history: list[dict[str, float]] = []
    cash_history: list[float] = []
    trades: list[dict] = []
    trades_detail: list[dict] = []
    last_chosen: list[str] = []

    for t in range(1, T):
        prev = t - 1
        ctx.t = t
        ctx.sig = prev
        ctx.orders = []

        if t == start_idx and warmup_days:
            # 预热段只用于积累策略状态，窗口起点持仓清零、净值归 1
            ctx.reset()
            nav[t] = 1.0
            bench[t] = 1.0
            holdings_history.append({})
            weight_history.append({})
            cash_history.append(ctx.cash)
            if progress is not None:
                progress(t, T - 1, dates[t], 1.0)
            continue

        # 基准：股票池等权。默认收盘对收盘（与 nav 同估值边界，缺陷 EJ）；
        # "open" = 老口径开盘对开盘，日内腿与净值错开一天，仅供对账历史读数。
        if bench_is_close:
            elig = valid_close[prev] & valid_close[t]
            bench_ret = float(np.nanmean(np.where(elig, c2c[t], np.nan))) if elig.any() else 0.0
        else:
            elig = valid_close[prev] & valid_open[prev] & valid_open[t]
            bench_ret = float(np.nanmean(np.where(elig, o2o[t], np.nan))) if elig.any() else 0.0

        # 构造信号日截面
        bar = Bar(
            date=dates[prev],
            exec_date=dates[t],
            close={c: float(close_mat[prev, k]) for k, c in enumerate(codes_used)
                   if valid_close[prev, k]},
            open={c: float(open_mat[t, k]) for k, c in enumerate(codes_used)
                  if valid_open[t, k]},
            turnover={c: float(turn_mat[prev, k]) for k, c in enumerate(codes_used)
                      if np.isfinite(turn_mat[prev, k])},
            am20={c: float(am20_mat[prev, k]) for k, c in enumerate(codes_used)
                  if np.isfinite(am20_mat[prev, k])},
            tradable={c for c in codes_used if ctx.is_tradable(c)},
        )

        # 估值基准更新为信号日收盘后，再让策略下单
        ctx.mark_to_market(prev, close_mat[prev])
        # ── 除权除息：除权日开盘前按 r 缩放持有股数（缺陷 EL，同主引擎 EC）──
        # 只动股数，成交与估值继续走原始价（不换 adj_close 坐标系）。
        # 缩放后的股数可能不是整手：向下取整到整手，零股按昨收折成现金
        # （真实市场就是「现金分红/零股入账」），否则残股永久 <=1 手、
        # 会一直被 `positions` 当成持仓 —— 实测把 GoldenCross 卡死、三年只成交 6 笔。
        # 折不掉的零股价值 < 1 手，不影响口径；关键是不留下非整手残留。
        if corp_ratio_mat is not None and ctx.positions:
            ratio_row = corp_ratio_mat[t]
            lot = ctx.lot_size or 1
            for code, shares in list(ctx.positions.items()):
                k = code_idx.get(code)
                if k is None:
                    continue
                rr = float(ratio_row[k])
                if not np.isfinite(rr) or rr <= 0.0 or abs(rr - 1.0) < 1e-12:
                    continue
                raw = shares * rr
                new_sh = float(int(raw // lot) * lot)
                dust = raw - new_sh
                px_prev = float(ctx._last_close.get(code) or 0.0)
                if dust > 0.0 and px_prev > 0.0:
                    ctx.cash += dust * px_prev
                if new_sh > 0.0:
                    ctx.positions[code] = new_sh
                else:
                    del ctx.positions[code]
        try:
            strategy.on_bar(ctx, bar)
        except Exception as exc:
            raise RuntimeError(f"策略在 {dates[prev].date()} 出错: {exc}") from exc

        stats = ctx.execute()
        hold_count = len(ctx.positions)
        if ctx.fills:
            for f in ctx.fills:
                trades_detail.append({
                    "date": dates[t], "signal_date": dates[prev],
                    **f,
                })
        if stats["trades"]:
            buys = [c for c, _, s in stats["trades"] if s == "buy"]
            sells = [c for c, _, s in stats["trades"] if s == "sell"]
            total_val = ctx.portfolio_value or 1.0
            turn = (stats["buy"] + stats["sell"]) / 2.0 / total_val
            trades.append({
                "date": dates[t],
                "signal_date": dates[prev],
                "num_hold": hold_count,
                "turnover": float(turn),
                "bought": ",".join(buys[:12]),
                "sold": ",".join(sells[:12]),
            })
            last_chosen = buys

        # 执行日收盘估值
        ctx.mark_to_market(t, close_mat[t])
        if short_rate > 0:
            short_val = sum(max(0.0, -sh * ctx._last_close.get(c, 0.0))
                            for c, sh in ctx.positions.items())
            # 缺陷 NR（§70.257）：日费率分母 = 一年实际交易日（244），修前写死 252
            # ⇒ 一年 244 个交易日只收标称年费率的 96.8%（同报表其它年化都是 244 基）。
            ctx.cash -= short_val * short_rate / TRADING_DAYS_PER_YEAR
        nav[t] = ctx.portfolio_value / capital
        bench[t] = bench[t - 1] * (1.0 + bench_ret)
        if progress is not None:
            progress(t, T - 1, dates[t], float(nav[t]))
        holdings_history.append(dict(ctx.positions))
        cash_history.append(ctx.cash)
        pv = ctx.portfolio_value or 1.0
        weight_history.append({c: sh * ctx._last_close.get(c, 0.0) / pv
                               for c, sh in ctx.positions.items()})

    if start_idx > 0:
        nav = nav[start_idx:]
        bench = bench[start_idx:]
        dates_out = dates[start_idx:]
        trades = [t for t in trades if t["date"] >= start_ts]
        trades_detail = [t for t in trades_detail if t["date"] >= start_ts]
        holdings_history = holdings_history[start_idx - 1:] if start_idx > 0 else holdings_history
        weight_history = weight_history[start_idx - 1:] if start_idx > 0 else weight_history
        cash_history = cash_history[start_idx - 1:] if start_idx > 0 else cash_history
    else:
        dates_out = dates

    nav_s = pd.Series(nav, index=dates_out, name="nav")
    bench_s = pd.Series(bench, index=dates_out, name="bench")
    trades_df = pd.DataFrame(trades)

    last_hold = ctx.positions
    if last_hold:
        last_close_vals = [ctx._last_close.get(c, np.nan) for c in last_hold]
        weights = [sh * px / nav_s.iloc[-1] / capital for sh, px in
                   zip(last_hold.values(), last_close_vals)]
        holdings_df = pd.DataFrame({
            "code": list(last_hold.keys()),
            "weight": weights,
            "price": last_close_vals,
            "direction": ["空" if sh < 0 else "多" for sh in last_hold.values()],
        })
        holdings_df["market_value"] = holdings_df["weight"] * nav_s.iloc[-1] * capital
        holdings_df["weight_pct"] = holdings_df["weight"] * 100
        holdings_df = holdings_df.sort_values("weight", ascending=False).reset_index(drop=True)
    else:
        holdings_df = pd.DataFrame(columns=["code", "weight", "price",
                                            "market_value", "weight_pct"])

    metrics = compute_metrics(nav_s)
    metrics.update(compute_excess_metrics(nav_s, bench_s))

    # 缺陷 HP（§70.141）：事件腿此前**没有 `cost` 段**——净值扣过佣金/印花税，读数却
    # 一个字不提，于是同一个「参数稳健性」表里，事件格与引擎格一半带成本一半不带，
    # 而选参依据（均值夏普/均值收益）是净额 ⇒ 无法判断某个臂是赚的、还是靠少交易。
    # 装配与主引擎共用 `core.cost_report.build_cost_report`（纪律 116/141）。
    # 费用明细在 `trades_detail[*]["fee"]`（逐笔成交，`date` 用于数「有费天数」，
    # 按行数会数成笔数）；换手仍在 `trades[*]["turnover"]`（单边，口径与主引擎同键）。
    cost = build_cost_report(
        nav_days=len(nav_s),
        capital=capital,
        fees=[t.get("fee") for t in trades_detail],
        fee_dates=[t.get("date") for t in trades_detail],
        turnover=(trades_df["turnover"] if "turnover" in trades_df.columns else None),
        # 缺陷 NP（§70.255）：事件腿**没有**融券腿 ⇒ 融券费落 `None`（不写 0.0，
        # 那会让「含融券」列与「不含」列逐位相等，读侧看不出这一腿没算）；同时给
        # 净值均值，让成本率也能按「占净值」口径出数，与收益同基。
        borrow_fee_total=None,
        # `nav_s` 同样是归一到 1.0 的倍数序列 ⇒ 乘回 `capital` 才是货币净值均值。
        nav_mean=(float(nav_s.mean()) * float(capital)
                  if len(nav_s) and capital else None),
    )
    label_branch(
        cost, branch="cash_lots",
        note=("事件腿（现金账本）：fee 为显性费用（佣金/印花税/最低佣金）；"
              "滑点按 `slippage_bps` 折进成交价，不在这一列"),
    )

    # 缺陷 IB（§70.152）：费用口径的生效值。事件腿**没有**法定印花税日程与三项分解
    # （`core/engine/prepare.py` 独有），`sell_cost` 就是执行时用的那个常数 ⇒ 归档
    # 落 `flat`。这正是要落盘的原因：归因页读数与主引擎读数在费用口径上本来就不同，
    # 「都写着万12.5」时无法从产物里看出来（纪律 144：守卫要覆盖全部消费者）。
    fee_caliber = build_fee_caliber(
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        spread_bps=profile.spread_bps,
        min_commission=min_commission,
        slippage_bps=slippage_bps,
    )

    return {
        "nav": nav_s,
        "bench": bench_s,
        "drawdown": drawdown_series(nav_s),
        "metrics": metrics,
        "bench_metrics": compute_metrics(bench_s),
        "cost": cost,
        "fee_caliber": fee_caliber,
        "trades": trades_df,
        "trades_detail": trades_detail,
        "holdings": holdings_df,
        "last_signal_date": dates_out[-2] if len(dates_out) >= 2 else None,
        "capital": capital,
        "dates": dates_out,
        "weight_history": weight_history,
        "positions_history": holdings_history,
        "cash_history": cash_history,
        "last_chosen": last_chosen,
        "factor_quality": None,
    }
