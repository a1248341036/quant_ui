"""阶段 3 主循环：现金/整手模型与旧权重连续模型（含多空）。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ..execution import ETFExecutionAdapter, FundNavExecutionAdapter, StockExecutionAdapter
from ..metrics import TRADING_DAYS_PER_YEAR
from ..selection import PortfolioBuilder
from .stale_signal import (
    ACTION_HOLD,
    signal_row_state,
    stale_hold_decision,
    summarize_holds,
    warn_if_stale,
)


# 缺陷 GE（§70.107）：权重向量支路（`long_short=True` 或 `cash_mode=False`）**没有消费**
# 的功能型旋钮。此表是「父旋钮」——子参数（`chandelier_period` / `regime_scale` /
# `vol_target_lo/hi/window`）只在父旋钮打开时有意义，单独列它们等于刷屏。
#
# 为什么必须清单明写而不是靠「谁忘了读」：修前这四族在权重支路上**有值、进 cfg、
# 无异常、无告警、净值逐位不变**（纪律 63「参数有值 ≠ 生效」）。FZ 已经给
# `min_commission`/`impact_coef` 留了告警，FX 给 `weight_mode`/`max_weight` 留了告警，
# 但漏了这四族——正是「手挑字段必然漏第 N+1 个」。故这里改成**单一来源的清单 + 统一告警**：
# 新增一个权重支路吃不下的功能旋钮，只加一行进这张表；`tests/test_engine_vector_dead_knobs.py`
# 会逐项验证「改动它净值逐位不变 + 必须打出告警」，旋钮哪天真的实现了，那条测试立刻翻红。
_VECTOR_DEAD_KNOBS: tuple[tuple[str, object, str], ...] = (
    ("chandelier_mult", 0.0, "Chandelier/ATR 追踪止损"),
    ("regime_adx", None, "弱市 regime 降仓（regime_adx/regime_scale）"),
    ("vol_target_annual", None, "波动率目标仓位（vol_target_lo/hi/window）"),
    ("max_swaps", 0, "硬换手上限"),
)

# 缺陷 KB（docs §70.177）：页面要随读数返回「这条支路吃不下哪些旋钮」，它必须读**同一张表**
# 而不是再抄一份名字（纪律 100）。这里给一个公开别名，值就是上面这个 tuple 本身。
VECTOR_DEAD_KNOBS = _VECTOR_DEAD_KNOBS


def _requested_dead_knobs(cfg) -> list[tuple[str, object, str]]:
    """返回权重支路上「被显式请求却不会生效」的旋钮清单。

    判据是 `值 ≠ 默认`：只有用户真的传了才值得告警，没人碰的默认值不该刷屏。
    """
    out: list[tuple[str, object, str]] = []
    for name, default, note in _VECTOR_DEAD_KNOBS:
        value = getattr(cfg, name, default)
        if value is None and default is None:
            continue
        if value is not None and default is None:
            out.append((name, value, note))
            continue
        try:
            differs = float(value) != float(default)
        except (TypeError, ValueError):
            differs = value != default
        if differs:
            out.append((name, value, note))
    return out


def _resolve_scale(cfg) -> float:
    """读取策略仓位 position_scale，夹到 [0, 1]。

    唯一读取入口，别在业务处写 `getattr(cfg, "position_scale", 1.0) or 1.0`
    ——那个写法会把 0.0（清仓）变成 1.0（满仓）。None 按满仓处理。
    """
    raw = getattr(cfg, "position_scale", 1.0)
    if raw is None:
        return 1.0
    return min(max(float(raw), 0.0), 1.0)


def _resolve_weight_band(cfg) -> float:
    """读取减仓容差带 `weight_band`（缺陷 HX，docs §70.147）。

    唯一读取入口，别在业务处写 `getattr(cfg, "weight_band", 0.15) or 0.0`
    ——那句里声明的默认 **0.15 永远不会生效**：`None` 被 `or` 吃掉变成 **0.0**，
    而 0.0 的语义是「一超目标就卖」（最严），方向与 0.15 相反且静默。
    这也是 AGENTS 红线 2 的同一族（`or <默认>` 吃掉 0/None）。
    """
    raw = getattr(cfg, "weight_band", 0.15)
    if raw is None:
        return 0.15
    return float(raw)


def _liquidity_buyable(am_row: np.ndarray, turn_row: np.ndarray,
                       amount_q: float) -> tuple[np.ndarray, float]:
    """`am20` 非缺 + 成交额截面分位下限 + 当日有成交（缺陷 HK，docs §70.136）。

    这是「策略真能给它排上名」的那半个可买集合**唯一一份**判据（纪律 116）：
    ①选股候选掩码（`valid`，现金支路与权重支路各一处）用它；
    ②第二套基准参照 `bench_candidates`（缺陷 HJ）也用它。
    修前②只带了 `~isnan(fmat)`（= `exclude_st` / `board` / `min_am20_yuan`），
    漏了引擎自己的流动性收窄（`amount_q` 默认 0.2 ⇒ 再剔 20% 名数）与停牌
    （`turn_mat` 缺失/为 0）⇒ 「分子可买、分母全池」这条缺陷在分母侧只修了三分之一。

    刻意**不含**（不是漏，是分层，写清楚免得以后又被当成同一判据）：
    · `valid_open[t]` / `limit_up[t]`——买入当日的执行约束（当日停牌、当日涨停买不到），
      不是「可买集合」的静态属性；`bench`（全池）本身也不带这两条，加进来会把
      执行噪声混进「分母口径」这一个变量里（方向已知偏乐观，见 §70.44）。
    · `adx_filter`——技术择时门，与可买性无关。
    · `min_am20_yuan`——脚本层把分数掩成 NaN，已经在 `fmat` 里。

    返回 `(mask, thr)`：`thr` 是该日的分位阈值（无有限值时 `nan`），
    选股侧复用同一个 `thr`（原先它自己算了一遍，第二份副本）。
    """
    finite = am_row[~np.isnan(am_row)]
    thr = float(np.nanquantile(am_row, amount_q)) if finite.size else float("nan")
    mask = ~np.isnan(am_row) & (turn_row > 0)
    if not np.isnan(thr):
        mask &= am_row >= thr
    return mask, thr


def _simulate(cfg, prep: dict, fctx: dict) -> dict:
    """阶段 3 主循环:现金/整手模型与旧权重连续模型(含多空)。"""
    codes_used = prep["codes_used"]
    profile = prep["profile"]
    close = prep["close"]
    open_ = prep["open_"]
    turnover = prep["turnover"]
    am20 = prep["am20"]
    high = prep["high"]
    low = prep["low"]
    dates = prep["dates"]
    close_mat = prep["close_mat"]
    close_fill_mat = prep["close_fill_mat"]
    corp_ratio_mat = prep.get("corp_ratio_mat")
    open_mat = prep["open_mat"]
    turn_mat = prep["turn_mat"]
    am20_mat = prep["am20_mat"]
    valid_close = prep["valid_close"]
    valid_open = prep["valid_open"]
    o2o = prep["o2o"]
    c2c = prep["c2c"]
    T = prep["T"]
    K = prep["K"]
    start_idx = prep["start_idx"]
    exec_set = prep["exec_set"]
    limit_up = prep["limit_up"]
    limit_down = prep["limit_down"]
    use_cash = prep["use_cash"]
    # 缺陷 JY（§70.174）：现金支路「请求名数凑不满」的计数与留痕。权重支路在
    # `n_avail < min_cand` 处已有一次告警（缺陷 FX），现金支路此前**完全没有**：
    # `price_ceiling`（门禁默认 10 元）/ `amount_q`（默认 0.2）/ `industry_cap` /
    # `SelectionPolicy.gate` 任一收缩都可能让当日可买候选少于 top_n，引擎按实际
    # 名数建仓、读数看起来像「本来就要买 4 只」——名数掉一半而没人说一句话。
    _name_shortfall = {
        "requested_names": 0,
        "thin_days": 0,
        "empty_days": 0,
        "thin_days_ratio": 0.0,
        "min_selected_names": None,
        "last_selected_names": 0,
        "rebalance_days": 0,
    }
    _warned_name_shortfall = False
    # 缺陷 QA（2026-12-16）：分数停更守卫的留痕。`hold_events` 逐次记录，
    # `once_flag` 只控告警刷屏——「连续 10 天」这种事实必须能从读数里数出来。
    _stale_hold_events: list[dict] = []
    _stale_warn_once: list = [False]
    # 只有 pred 类分数才有「外部推分停更」这个成因：其他因子（mom20/vol20/财务）
    # 的分数由面板现算，整行无分数只可能是池子/掩码收窄，那是正常截面收窄。
    # 判据取 `pred_coverage["used"]`（`_inject_pred_factor` 就地写的既有读数，
    # 纪律 116：不另造一份判断）。
    _pred_like = bool((fctx.get("pred_coverage") or {}).get("used"))
    # 基准口径（缺陷 EJ）：现金/整手支路的净值按 close 估值 ⇒ 基准默认收盘对收盘。
    # 权重连续支路按 o2o 复利，那里继续用 o2o 基准（同口径），不受本开关影响。
    _bench_close = str(getattr(cfg, "bench_basis_cash", "close") or "close").strip().lower() == "close"
    stop_mat = prep["stop_mat"]
    adx_mat = prep["adx_mat"]
    selection_policy = prep["selection_policy"]
    portfolio_builder = prep["portfolio_builder"]
    capital = prep["capital"]
    top_n = prep["top_n"]
    # 「请求名数」= 池子满额时**本该**选出几只（缺陷 JY 的语义核心）。
    # 必须按池大小 `K` 算，不能用「当日可买候选数」：`price_ceiling` / `amount_q` /
    # 剔 ST 全都在 `build_targets` 看到候选之前就把分数置 NaN 了，候选数本身
    # 已经被收缩过——拿它算 N 会得到「永远凑得满」（`selection_count` 末尾
    # `min(candidate_count, count)` 会把这个缺口吃掉，实测 4 只池 + 上界只剩 3 只时
    # 返回 3），这就是修前「名数掉一半却没人说话」的机关所在。
    _req_names = int(PortfolioBuilder.selection_count(
        int(K), int(top_n), selection_policy.count_mode, selection_policy.pct,
        selection_policy.min_positions, selection_policy.max_positions))
    _name_shortfall["requested_names"] = _req_names
    warmup_days = prep["warmup_days"]
    amount_q = prep["amount_q"]
    affordable = prep["affordable"]
    lot_size = prep["lot_size"]
    buy_cost = prep["buy_cost"]
    sell_cost = prep["sell_cost"]
    slippage_bps = prep["slippage_bps"]
    max_participation = prep["max_participation"]
    spread_bps = prep["spread_bps"]
    min_commission = prep["min_commission"]
    # 法定费用分解（缺陷 EZ）：佣金 / 印花税 / 过户费三项分量。缺失时为 None/0，
    # 执行器走合并口径（与 2026-12-06 之前逐位相同）。
    sell_commission = prep.get("sell_commission")
    stamp_duty = prep.get("stamp_duty")
    transfer_fee = float(prep.get("transfer_fee") or 0.0)
    impact_coef = prep["impact_coef"]
    impact_vol = prep["impact_vol"]
    max_weight = prep["max_weight"]
    share_classes = prep["share_classes"]
    long_short = prep["long_short"]
    short_n = prep["short_n"]
    short_cost_rate = prep["short_cost_rate"]
    selection_mode = prep["selection_mode"]
    selection_pct = prep["selection_pct"]
    min_positions = prep["min_positions"]
    max_positions = prep["max_positions"]
    ascending = cfg.ascending
    adx_filter = prep["adx_filter"]
    fmat = fctx["fmat"]

    nav = np.ones(T)
    bench = np.ones(T)
    # 缺陷 HJ（§70.135）+ HK（§70.136）：**第二套基准参照**——「策略真能排上名」的子集等权。
    # 修前 `bench` 是**全池**等权（`elig_c` 只问「有没有收盘价」），而超额分子是
    # `exclude_st` / `board` / `min_am20_yuan` / `amount_q` / 停牌 收窄后的可买集合。
    # 分子可买、分母全池 ⇒ 超额被系统性地读歪。
    # 判据与选股候选掩码**同源**：`~isnan(fmat[prev])`（score 侧收窄）
    # `& _liquidity_buyable(...)`（引擎侧流动性收窄 + 有成交），两处都只有一份实现
    # （纪律 116）。刻意**不含** `valid_open[t]` / `limit_up[t]`（当日执行约束，
    # 见 `_liquidity_buyable` docstring）与 `adx_filter`（择时门）。
    # 双参照**分开报**、不合成一个「是否一致」（纪律 125）；`bench` 一步不改，
    # 存量读数逐位不变。
    bench_cand = np.ones(T)
    hold = np.zeros(K)
    holdings_history = []
    trades: list[dict] = []
    trades_detail: list[dict] = []
    cash_history: list[float] = []
    positions_history: list[dict[str, float]] = []
    # 缺陷 GD（§70.106）：权重支路的**总敞口** Σ|w|。多空对冲下净权重 Σw≈0，
    # 此时 `cash_history`（净口径）等于权益，「仓位利用率 = 1 − cash/权益」天然是 0
    # ——那是「净敞口为 0」的正确读数，却被 `engine_gate.min_invested_ratio`（语义是
    # 「多头打满没有」）读成「资金一天都没投出去」。缺的就是这个量，故单列一支。
    gross_weight_history: list[float] = []
    rejections: list[dict] = []
    last_chosen = []
    # 缺陷 HL（§70.137）：成本必须随读数一起出来。修前两条支路都是「成本进了净值、
    # 不进读数」——权重支路（`cash_mode=False` / `long_short=True`）压根不产出
    # `trades_detail`（它按权重向量撮合，没有逐笔成交），于是下游任何
    # `sum(t.fee for t in trades_detail)` 的“事后分账”（`scripts/probe_trade_cost.py`、
    # 回合盈亏 `core/metrics.py`、UI 成交明细）在这条支路上恒为 0：净值已经扣过
    # 佣金/印花税/滑点/点差，读数却说年成本 0.00%。多空腿的融券费按日计、没有逐笔
    # 成交可挂，单列一支累计值，不摊进任何一天的成交费（两套口径分开报，纪律 125）。
    borrow_fee_total = 0.0
    # 缺陷 NP（§70.255）：融券费是**三态**——`None` 表示这条 run 没有融券腿、
    # 一次都没计过费；`0.0` 表示计过且为零。修前出口恒为 0.0，读侧分不出
    # 「没算」与「算了是零」（`fee_annual_pct_incl_borrow` 因此恒等于不含融券的那列）。
    borrow_charged = False

    def _fee_since(start: int) -> float:
        """当日已发生成交费的**唯一来源**：`trades_detail[start:]` 的 `fee` 之和。

        不手挑字段（纪律 102）：`execute_stop_losses`（Chandelier 止损）与
        `execute_targets`（常规调仓）都往同一个 `trades_detail` 追加，将来任何新增
        成交类型自动被计入；若改成「累加 execute_targets 的返回值」就会漏掉止损那一路。
        """
        return float(sum(float(d.get("fee") or 0.0) for d in trades_detail[start:]))

    def _record_holdings(day: int, cash_: float, pos: dict[int, float]) -> float:
        eq = float(cash_)
        for k, sh in pos.items():
            if np.isfinite(close_fill_mat[day, k]):
                eq += sh * float(close_fill_mat[day, k])
        w = np.zeros(K)
        for k, sh in pos.items():
            px = float(close_fill_mat[day, k]) if np.isfinite(close_fill_mat[day, k]) else 0.0
            w[k] = sh * px / eq if eq > 0 else 0.0
        holdings_history.append(w)
        cash_history.append(float(cash_))
        positions_history.append({codes_used[k]: float(sh)
                                  for k, sh in pos.items() if abs(sh) > 1e-9})
        # 缺陷 GD（§70.106）：总敞口 Σ|w|。两支路同一个键、同一个单位（权重），
        # 权重支路在行情循环里另行追加（那条支路没有逐笔成交账户）。
        gross_weight_history.append(float(np.abs(w).sum()))
        return eq

    if use_cash:
        cash = float(capital)
        positions: dict[int, float] = {}
        if profile.asset_type == "etf":
            adapter_cls = ETFExecutionAdapter
        elif profile.asset_type == "fund_nav":
            adapter_cls = FundNavExecutionAdapter
        else:
            adapter_cls = StockExecutionAdapter
        adapter_kwargs = dict(
            codes=codes_used, open_mat=open_mat, valid_open=valid_open,
            am20_mat=am20_mat, turnover_mat=turn_mat,
            limit_up=limit_up, limit_down=limit_down, dates=dates,
            buy_cost=buy_cost, sell_cost=sell_cost, lot_size=lot_size,
            slippage_bps=slippage_bps,
            max_participation=max_participation,
            spread_bps=spread_bps,
            min_commission=min_commission,
            impact_coef=impact_coef, impact_vol=impact_vol,
        )
        if adapter_cls is not FundNavExecutionAdapter:
            # 场外基金按净值申赎（无佣金/印花税/过户费），执行器签名也不收这三项，
            # 只有现金撮合的股票/ETF 腿带法定分解分量（缺陷 EZ）。
            adapter_kwargs.update(
                commission_rate=sell_commission,
                stamp_duty=stamp_duty,
                transfer_fee=transfer_fee,
            )
        if adapter_cls is FundNavExecutionAdapter:
            # 传入 A/C 类信息，供申购费率判断
            if share_classes:
                adapter_kwargs["share_classes"] = share_classes
        execution_adapter = adapter_cls(**adapter_kwargs)

        def _portfolio_value(day: int) -> float:
            v = cash
            for k, sh in positions.items():
                if np.isfinite(close_fill_mat[day, k]):
                    v += sh * float(close_fill_mat[day, k])
            return v

        for t in range(1, T):
            prev = t - 1
            # 缺陷 HL：当日成交费的切片起点（止损与调仓都会往 trades_detail 追加）。
            _td_start = len(trades_detail)
            if corp_ratio_mat is not None and positions:
                # 除权除息（缺陷 EC）：开盘前按 adjfactor 比值缩放持有股数。
                # r 已在 prepare 归一到 1.0（非除权日/异常值），这里只处理真事件。
                # 与下面「窗口起点清仓」不冲突：清仓发生在 start_idx，之后才建仓。
                row = corp_ratio_mat[t]
                adjusted: dict[int, float] = {}
                for k, sh in positions.items():
                    r = float(row[k])
                    adjusted[k] = sh * r if r > 0.0 and abs(r - 1.0) > 1e-9 else sh
                positions = adjusted
            if use_cash and stop_mat is not None:
                # Chandelier/ATR 追踪止损：收盘跌破止损线，次日开盘卖出
                stopped = execution_adapter.execute_stop_losses(
                    cash, positions, close_mat, valid_close, stop_mat, prev, t,
                )
                cash, positions = stopped.cash, stopped.positions
                trades_detail.extend(stopped.trades_detail)
            if t == start_idx:
                # 窗口起点：清空预热段持仓，与模拟盘/旧口径一致从零开始
                positions.clear()
                cash = float(capital)
                bench[t] = 1.0
                bench_cand[t] = 1.0
            elig = valid_close[prev] & valid_open[prev] & valid_open[t]
            # 基准估值边界必须与净值一致（缺陷 EJ）：本支路 `nav[t]` 用 close 估值
            # ⇒ 基准取收盘对收盘 c2c。旧口径取 o2o，两者日内腿错开一天，
            # 超额 σ 被撑大 2.27 倍、z 被压到不足一半（§70.61）。
            if _bench_close:
                elig_c = valid_close[prev] & valid_close[t]
                bench_ret = float(np.nanmean(np.where(elig_c, c2c[t], np.nan))) if elig_c.any() else 0.0
            else:
                bench_ret = float(np.nanmean(np.where(elig, o2o[t], np.nan))) if elig.any() else 0.0
            # 缺陷 HJ（§70.135）+ HK（§70.136）：候选池参照。掩码 =
            # 基准可交易/可估值掩码 & `~isnan(fmat[prev])`（`exclude_st` / `board` /
            # `min_am20_yuan` 已把票写成 NaN）& 流动性可买性（`_liquidity_buyable`：
            # `am20` 非缺 + `amount_q` 分位下限 + 当日有成交）。
            _hj_base = elig_c if _bench_close else elig
            _hj_ret_mat = c2c[t] if _bench_close else o2o[t]
            _liq_row = am20_mat[prev]
            _liq_mask, _am_thr_prev = _liquidity_buyable(
                _liq_row, turn_mat[prev], amount_q)
            _hj_mask = _hj_base & ~np.isnan(fmat[prev]) & _liq_mask
            bench_cand_ret = (float(np.nanmean(np.where(_hj_mask, _hj_ret_mat, np.nan)))
                              if _hj_mask.any() else 0.0)

            if t in exec_set:
                sig = prev
                # 分位阈值与 `bench_candidates` 同源（缺陷 HK：原处自算一份，纪律 116）。
                am_thr = _am_thr_prev
                adx_ok = (adx_mat[sig] >= adx_filter) if adx_mat is not None else None
                valid = (valid_close[sig] & valid_open[t]
                         & ~np.isnan(fmat[sig])
                         & ~np.isnan(turn_mat[sig])
                         & ~np.isnan(am20_mat[sig])
                         & (am20_mat[sig] >= am_thr)
                         & (turn_mat[sig] > 0))
                if adx_ok is not None:
                    valid = valid & adx_ok
                cand = np.where(valid)[0]
                if limit_up is not None and len(cand):
                    cand = cand[~limit_up[t, cand]]
                targets: dict[int, float] = {}
                chosen_list: list[int] = []
                if len(cand) > 0:
                    scores = fmat[sig, cand]
                    market_adx = (float(np.nanmedian(adx_mat[sig]))
                                  if (selection_policy.regime_adx is not None
                                      and adx_mat is not None) else None)
                    # P1-1 Buffer Zone：老持仓在 top-(N+M) 内则保留
                    buf_ratio = float(getattr(cfg, "buffer_ratio", 0.0) or 0.0)
                    # P1-3 硬换手上限：只在 max_swaps>0 时需要老持仓集合
                    max_swaps = int(getattr(cfg, "max_swaps", 0) or 0)
                    buf_keep = (set(positions.keys())
                                if (buf_ratio > 0.0 or max_swaps > 0) else None)
                    chosen_list, sel_targets = portfolio_builder.build_targets(
                        selection_policy, cand, scores, market_adx,
                        buffer_keep=buf_keep, buffer_ratio=buf_ratio,
                        max_swaps=max_swaps, as_of=dates[sig])
                    targets.update(sel_targets)
                    # 策略仓位缩放：剩余 (1-scale) 留作现金（按 0 收益计）。
                    # 只在 < 1.0 时介入，1.0 路径与历史回测逐位一致。
                    _scale = _resolve_scale(cfg)
                    if _scale < 1.0 and targets:
                        targets = {k: v * _scale for k, v in targets.items()}
                    if chosen_list:
                        last_chosen = [codes_used[k] for k in chosen_list]

                # 缺陷 JY（§70.174）：请求名数 vs 实际名数。**每个调仓日**都统计，
                # 不只统计被收缩的那些天——只有同时给出分母才读得出「偶发一天」
                # 与「整段凑不满」的区别（纪律 54：「有值」与「覆盖」分开报）。
                _req = _req_names
                _got = len(chosen_list)
                _name_shortfall["rebalance_days"] += 1
                _name_shortfall["last_selected_names"] = _got
                if _req > 0 and _got < _req:
                    if _got == 0:
                        # 「一只都没买」与「只买到几只」是两件事：前者不是等权问题，
                        # 是空仓/预热不足（因子暖机、全池停牌），混进 thin_days 会
                        # 让「单名权重被抬高」这句话出现在一个 0 仓的组合上。
                        _name_shortfall["empty_days"] += 1
                    else:
                        _name_shortfall["thin_days"] += 1
                        _cur_min = _name_shortfall["min_selected_names"]
                        _name_shortfall["min_selected_names"] = (
                            _got if _cur_min is None else min(int(_cur_min), _got))
                    if not _warned_name_shortfall:
                        # 只报第一次，但读数（thin_days / min_selected_names）累计全程
                        _warned_name_shortfall = True
                        _pc_v = float(getattr(cfg, "price_ceiling", 0.0) or 0.0)
                        _why = ("当日无一只有效候选 ⇒ 空仓一天"
                                if _got == 0 else
                                "按实际名数等权建仓，单名权重被抬高")
                        print(
                            f"警告: 现金支路可买候选 {len(cand)} 只 → 选出 {_got} 只 < "
                            f"请求名数 {_req}（price_ceiling={_pc_v:g} / "
                            f"amount_q={float(amount_q or 0.0):g} / industry_cap="
                            f"{getattr(portfolio_builder, 'industry_cap', None)}）⇒ "
                            f"{_why}（缺陷 JY）",
                            file=sys.stderr)

                # ── P1-2 No-Trade Band：权重偏离 ≤ band 则不调（沿用老持仓）──
                band = float(getattr(cfg, "no_trade_band", 0.0) or 0.0)
                skip_rebalance = False
                if band > 0.0 and positions and chosen_list:
                    old_members = set(positions.keys())
                    new_members = set(chosen_list)
                    # 等权组合下权重偏离 ≈ 成员变化比例
                    changed = len(new_members - old_members) / max(len(new_members), 1)
                    if changed <= band:
                        skip_rebalance = True

                pv = _portfolio_value(sig)
                signal_d = dates[sig].date().isoformat()
                exec_d = dates[t].date().isoformat()
                bought_codes: list[str] = []
                sold_codes: list[str] = []
                buy_amt = 0.0
                sell_amt = 0.0

                # ── 分数停更守卫（缺陷 QA，2026-12-16）──
                # 判据只看「信号日整行有没有分数」，且**只对 pred 类分数启用**
                # （其他因子由面板现算，整行空只可能是掩码收窄，那是正常截面）。
                # 命中时**跳过 execute_targets**：卖出段的
                # `if targets.get(k, 0.0) > 0: continue` 会把空目标读成空仓并清仓，
                # 那是「数据没到位」被记账成「策略决定空仓」。
                # 不调仓日仍要记 `trades` 一行（换手 0、持仓照旧），否则持仓天数
                # 与调仓日历在读数上对不齐。
                _stale_action = "proceed"
                _stale_msg = ""
                _row = None
                if _pred_like and not skip_rebalance:
                    _row = signal_row_state(fmat, sig, dates)
                    _stale_action, _stale_msg = stale_hold_decision(
                        _row, bool(positions))
                    if _stale_action == ACTION_HOLD:
                        _stale_hold_events.append({
                            "date": exec_d, "signal_date": signal_d,
                            "gap_days": _row.gap_days,
                            "last_covered": (None if _row.last_covered is None
                                             else _row.last_covered.date().isoformat()),
                            "num_hold": int(sum(1 for v in positions.values() if v > 0)),
                        })

                if skip_rebalance:
                    # band 内不调：沿用老持仓，换手记 0
                    trades.append({
                        "date": dates[t],
                        "signal_date": dates[sig],
                        "num_hold": int(sum(1 for v in positions.values() if v > 0)),
                        "turnover": 0.0,
                        "bought": "",
                        "sold": "",
                        # 缺陷 HL：不调仓也可能有成本（当日 Chandelier 止损卖出）
                        "fee": _fee_since(_td_start),
                    })
                elif _stale_action == ACTION_HOLD:
                    # 分数停更：保持原持仓、不成交、换手 0。止损已在上面执行过，
                    # 所以成本仍要记（`_fee_since`），与 band 分支同口径。
                    warn_if_stale(_row, _stale_action, _stale_msg,
                                  once_flag=_stale_warn_once)
                    trades.append({
                        "date": dates[t],
                        "signal_date": dates[sig],
                        "num_hold": int(sum(1 for v in positions.values() if v > 0)),
                        "turnover": 0.0,
                        "bought": "",
                        "sold": "",
                        "fee": _fee_since(_td_start),
                        "stale_signal_hold": True,
                        "stale_gap_days": _row.gap_days,
                    })
                else:
                    # sell-down-to-target 开关透传（getattr 兜底：旧 cfg 对象安全默认关）
                    # position_scale < 1 时必须开启：否则买入段不扣已有市值，
                    # 每次调仓按满额重复买入，仓位会一路顶回 100%。
                    _ps = _resolve_scale(cfg)
                    sell_down_on = bool(getattr(cfg, "sell_down_to_target", False)) or _ps < 1.0
                    sell_band = _resolve_weight_band(cfg)
                    # 拒单顺延补位：候选全序由 builder 旁路提供（关闭时不读取）
                    rf_on = bool(getattr(cfg, "reject_fallback", False))
                    rf_fallback = (list(portfolio_builder.last_ordered)
                                   if rf_on else None)
                    executed = execution_adapter.execute_targets(
                        cash, positions, targets, chosen_list, pv, am_thr, sig, t,
                        max_weight=max_weight,
                        sell_down_to_target=sell_down_on, weight_band=sell_band,
                        fallback_list=rf_fallback, reject_fallback=rf_on,
                    )
                    cash, positions = executed.cash, executed.positions
                    buy_amt, sell_amt = executed.buy_amount, executed.sell_amount
                    bought_codes = executed.bought_codes
                    sold_codes = executed.sold_codes
                    trades_detail.extend(executed.trades_detail)
                    rejections.extend(executed.rejections)

                    turn = (buy_amt + sell_amt) / 2.0 / pv if pv else 0.0
                    trades.append({
                        "date": dates[t],
                        "signal_date": dates[sig],
                        "num_hold": int(sum(1 for v in positions.values() if v > 0)),
                        "turnover": float(turn),
                        "bought": ",".join(bought_codes[:12]),
                        "sold": ",".join(sold_codes[:12]),
                        # 缺陷 HL：当日成交费（含止损那一路），与 `trades_detail` 同源。
                        "fee": _fee_since(_td_start),
                    })

            eq = _record_holdings(t, cash, positions)
            nav[t] = eq / capital
            if t != start_idx:
                bench[t] = bench[t - 1] * (1.0 + bench_ret)
                bench_cand[t] = bench_cand[t - 1] * (1.0 + bench_cand_ret)

        hold = np.zeros(K)
        final_eq = float(cash)
        for k, sh in positions.items():
            px = float(close_fill_mat[-1, k]) if np.isfinite(close_fill_mat[-1, k]) else 0.0
            final_eq += sh * px
        for k, sh in positions.items():
            px = float(close_fill_mat[-1, k]) if np.isfinite(close_fill_mat[-1, k]) else 0.0
            hold[k] = sh * px / final_eq if final_eq > 0 else 0.0
    else:
        # 缺陷 FX（§70.100）：向量化支路的名数硬门告警只打一次。
        _warned_thin_universe = False
        _warned_ignored_weights = False
        # 缺陷 GC（§70.105）：权重→隐含股数换算时缺价（停牌）的 (票,日) 计数。
        _px_missing = 0
        # 缺陷 FZ（§70.102）：滑点与点差是「每边线性费率」，与现金支路的定价口径同构
        # （买 (1+sl+spr)、卖 (1−sl−spr)），在权重口径下可以直接进成本；
        # 最低佣金与冲击成本依赖整手撮合/成交额占比，权重向量表达不了 ⇒ 可见告警。
        _side_cost = (float(slippage_bps) + float(spread_bps)) / 1e4
        if float(min_commission) > 0.0 or float(impact_coef) > 0.0:
            print(
                f"警告: 向量化支路（long_short 或 cash_mode=False）按权重向量撮合，"
                f"min_commission={float(min_commission):g} / "
                f"impact_coef={float(impact_coef):g} 无法表达（需要整手与成交额占比），"
                f"本支路不计这两项；slippage_bps / spread_bps 已按每边线性费率计入"
                f"（缺陷 FZ）", file=sys.stderr)
        # 缺陷 GE（§70.107）：功能型旋钮在权重支路上**根本没人读**。
        # 修前它们既不改净值也不告警——「参数有值 ≠ 生效」（纪律 63）里最坏的一种：
        # 用户以为自己在测「加止损/加 regime 降仓/加波动率目标/限换手」，实际跑的是
        # 满仓等权。清单只有一个来源（`_VECTOR_DEAD_KNOBS`），子参数随父旋钮一起报。
        _dead = _requested_dead_knobs(cfg)
        if _dead:
            _desc = "、".join(
                f"{name}={value if not isinstance(value, float) else f'{value:g}'}"
                f"——{note}" for name, value, note in _dead)
            print(
                f"警告: 向量化支路（long_short 或 cash_mode=False）只按权重向量撮合，"
                f"以下旋钮在此支路**没有任何实现**、本次回测完全不生效: {_desc}。"
                f"要测这些功能请走现金支路（cash_mode=True 且 long_short=False），"
                f"或把读数当作「无此功能」的基线（缺陷 GE）", file=sys.stderr)
        for t in range(1, T):
            prev = t - 1
            # 缺陷 HL：本支路没有逐笔成交，当日成本只能在记账处按「买/卖权重 ×
            # 每边费率 + 融券费」就地算出，随 `trades` 一起下发（否则净值扣了成本、
            # 读数却是 0.00%）。注意这里 `buy/sell` 是**权重**（raw 是收益率），
            # 所以成本先出「占权益比例」，上报时再乘当期权益换成**金额**——单位必须
            # 与现金支路（`trades_detail.fee` 是元）一致，否则同一列两种量纲（缺陷 GC 同型）。
            _cost_trade = 0.0
            _borrow_today = 0.0
            _eq_prev = float(capital) * float(nav[t - 1])
            if t == start_idx and warmup_days:
                # 窗口起点：持仓清零、净值归 1，只输出预热段之后的净值
                hold = np.zeros(K)
                nav[t] = 1.0
                bench[t] = 1.0
                bench_cand[t] = 1.0
                holdings_history.append(hold.copy())
                cash_history.append(float(capital))
                positions_history.append({})
                continue
            rr = o2o[t]
            if long_short:
                # 多空：long/short 两腿按各自的加权收益分别再平衡，
                # 保持多头名义=1、空头名义=1、净敞口=0，避免共用分母导致敞口漂移。
                long_mask = hold > 0
                short_mask = hold < 0
                long_gross = float(hold[long_mask].sum()) if long_mask.any() else 0.0
                short_notional = float(-hold[short_mask].sum()) if short_mask.any() else 0.0
                long_ret = (float((rr[long_mask] * hold[long_mask]).sum()) / long_gross
                            if long_gross > 0 else 0.0)
                # 空头腿：标的加权收益 u_short，空头腿 P&L = -u_short。
                # 再平衡时多头按 (1+long_ret) 缩放，空头按 (1+u_short) 缩放，
                # 保持两腿名义各 1、净敞口为 0。
                short_base = -hold[short_mask] if short_mask.any() else np.zeros(0)
                u_short = (float((rr[short_mask] * short_base).sum()) / short_notional
                           if short_notional > 0 else 0.0)
                raw = long_gross * long_ret - short_notional * u_short
                new_hold = np.zeros(K)
                if long_gross > 0 and (1.0 + long_ret) > 0:
                    new_hold[long_mask] = (hold[long_mask] * (1.0 + rr[long_mask])
                                           / (1.0 + long_ret))
                if short_notional > 0 and (1.0 + u_short) > 0:
                    new_hold[short_mask] = (hold[short_mask] * (1.0 + rr[short_mask])
                                            / (1.0 + u_short))
                hold = new_hold
                # 缺陷 HL：融券费按日计（不随调仓发生），单列累计，不摊进成交费。
                # 缺陷 NR（§70.257）：分母从一个自然年**实际有几个交易日**（244）取，
                # 修前写死 252 ⇒ 一年只收 244 份日费 = 标称年费率的 96.8%，与同报表里
                # 244 口径的净值年化不一个基。
                _borrow_today = short_notional * short_cost_rate / TRADING_DAYS_PER_YEAR
                raw -= _borrow_today
            else:
                gross = float(np.abs(hold).sum())
                if gross > 0:
                    # 缺陷 GA（§70.103）：修前是 `float((rr*hold).sum()) / hold.sum()`
                    # ——按「已投资毛额」归一化，等价于**永远满仓**：`position_scale=0.5`
                    # 与 `1.0` 给出逐位相同的净值（合成面板实测末值 1.01373 vs 1.01373），
                    # 余量现金既不吃收益也不进波动。而 `position_scale` 是本仓库
                    # 唯一的回撤控制路径（AGENTS 代码红线 1）。
                    # 现金收益为 0 ⇒ 正确式子是 Σ(w_i·r_i)，**不除 gross**：权重和
                    # s<1 时新权重和 = (s+raw)/(1+raw) < 1，现金占比自然保留。
                    raw = float((rr * hold).sum())
                    hold = hold * (1.0 + rr) / (1.0 + raw)
                else:
                    raw = 0.0

            elig = valid_close[prev] & valid_open[prev] & valid_open[t]
            bench_ret = float(np.nanmean(np.where(elig, rr, np.nan))) if elig.any() else 0.0
            # 缺陷 HJ（§70.135）+ HK（§70.136）：候选池参照（本支路行情矩阵是 `rr = o2o[t]`），
            # 可买集合与选股候选掩码同源：`fmat` 非 NaN & 流动性可买性。
            _liq_mask, _am_thr_prev = _liquidity_buyable(
                am20_mat[prev], turn_mat[prev], amount_q)
            _hj_mask = elig & ~np.isnan(fmat[prev]) & _liq_mask
            bench_cand_ret = (float(np.nanmean(np.where(_hj_mask, rr, np.nan)))
                              if _hj_mask.any() else 0.0)

            if t in exec_set:
                sig = prev
                # 分位阈值与 `bench_candidates` 同源（缺陷 HK，纪律 116）。
                am_thr = _am_thr_prev
                adx_ok = (adx_mat[sig] >= adx_filter) if adx_mat is not None else None
                valid = (valid_close[sig] & valid_open[t]
                         & ~np.isnan(fmat[sig])
                         & ~np.isnan(turn_mat[sig])
                         & ~np.isnan(am20_mat[sig])
                         & (am20_mat[sig] >= am_thr)
                         & (turn_mat[sig] > 0))
                if adx_ok is not None:
                    valid = valid & adx_ok
                cand = np.where(valid)[0]
                # 缺陷 GA（§70.103）：跌停卖不出。现金支路在 `core/execution.py:253/298`
                # 拒单，权重口径下唯一等价表达是「保持原持仓不动」；修前这里只看
                # `valid_open`（停牌），`limit_flags` 在向量化支路里连标记都没算。
                _blocked_sell = ~valid_open[t]
                if limit_down is not None:
                    _blocked_sell = _blocked_sell | limit_down[t]
                cant_sell = np.where((hold != 0) & _blocked_sell)[0]
                # ── 分数停更守卫（缺陷 QA，2026-12-16）──
                # 权重支路同一判据：信号日整行无分数时**不按空目标清仓**，整体沿用老权重。
                # 与现金支路逐字同源（同一个 `signal_row_state` / `stale_hold_decision`），
                # 两条支路对同一个数据故障给出同一个动作（纪律 116）。
                _stale_hold_w = False
                if _pred_like:
                    _row_w = signal_row_state(fmat, sig, dates)
                    _act_w, _msg_w = stale_hold_decision(
                        _row_w, bool(np.abs(hold).sum() > 0))
                    if _act_w == ACTION_HOLD:
                        _stale_hold_w = True
                        warn_if_stale(_row_w, _act_w, _msg_w,
                                      once_flag=_stale_warn_once)
                        _stale_hold_events.append({
                            "date": dates[t].date().isoformat(),
                            "signal_date": dates[sig].date().isoformat(),
                            "gap_days": _row_w.gap_days,
                            "last_covered": (None if _row_w.last_covered is None
                                             else _row_w.last_covered.date().isoformat()),
                            "num_hold": int((np.abs(hold) > 1e-9).sum()),
                            "branch": "vector",
                        })
                new_hold = hold.copy() if _stale_hold_w else np.zeros(K)
                if len(cand) > 0 and not _stale_hold_w:
                    scores = fmat[sig, cand]
                    if affordable:
                        per_budget = capital / top_n
                        prices = close_mat[sig, cand]
                        afford = (prices * lot_size) <= per_budget
                        if afford.any():
                            cand = cand[afford]
                            scores = scores[afford]
                        else:
                            cand = np.array([], dtype=int)
                            scores = np.array([])
                    if len(cand) > 0:
                        # 位置掩码版门控（缺陷 S1/S3，§1.26）：修前用 `gate` 的值掩码再
                        # `isin` 反推分数，候选含重复 code_idx 时会静默错配；且无
                        # `min_score` 时 NaN 不过滤 ⇒ 降序排序把 NaN 甩到首位。
                        keep_mask = selection_policy.gate_mask(cand, scores)
                        if not keep_mask.all():
                            cand = cand[keep_mask]
                            scores = scores[keep_mask]
                    if len(cand) > 0:
                        long_n = PortfolioBuilder.selection_count(
                            len(cand), top_n, selection_mode, selection_pct,
                            min_positions, max_positions)
                        # 缺陷 FV：`short_n or long_n` 会把 `short_n=0` 抹成整条空腿
                        short_count = long_n if short_n is None else max(0, int(short_n))
                        min_cand = long_n + short_count if long_short else long_n
                        ordered = portfolio_builder.rank_select(
                            cand, scores, ascending, min_cand, "top_n", 0.10,
                            1, None, limit_count=min_cand,
                        )
                        ordered_sel = np.asarray(ordered, dtype=int)
                        # 缺陷 FX（§70.100）：修前判据是 `len(ordered_sel) >= min_cand`，
                        # 而 `industry_cap` 与 `SelectionPolicy.gate` 都会缩短可选队列
                        # ⇒ 可投名数一旦小于请求名数，整条腿**静默空仓**（nav 恒 1.0、
                        # 无成交、无拒单、无告警），与现金支路「有几只持几只」的语义相反。
                        # 合成面板实测：6 只票 / top_n=4 / industry_cap=1（两个行业）
                        # ⇒ 现金支路持 2 只（nav 0.9888），向量化支路 nav 恒 1.0000。
                        n_avail = int(len(ordered_sel))
                        long_take = min(long_n, n_avail)
                        if (long_short and n_avail > 0 and n_avail < min_cand
                                and not _warned_thin_universe):
                            # 多空腿凑不齐（可投名数 < 长腿 + 空腿）时只能跳过本次调仓，
                            # 但必须留痕：修前这种情形与「当天没有候选」长得一模一样。
                            _warned_thin_universe = True
                            print(
                                f"警告: 多空腿可投名数 {n_avail} 不足以同时建 "
                                f"长腿 {long_n} + 空腿 {short_count}，本次调仓跳过"
                                f"（缺陷 FX）", file=sys.stderr)
                        if long_take > 0 and (not long_short or n_avail >= min_cand):
                            if n_avail < min_cand and not _warned_thin_universe:
                                _warned_thin_universe = True
                                print(
                                    f"警告: 向量化支路可投名数 {n_avail} < 请求名数 "
                                    f"{min_cand}（industry_cap/gate 收缩），按实际名数"
                                    f"{long_take} 建仓，不再整条腿空仓（缺陷 FX）",
                                    file=sys.stderr)
                            _mw = max_weight
                            _mw_active = (_mw is not None
                                          and 0.0 < float(_mw) < 1.0)
                            _wm_live = str(getattr(cfg, "weight_mode", "equal")
                                           or "equal") != "equal"
                            if (not _warned_ignored_weights
                                    and (_wm_live or _mw_active)):
                                _warned_ignored_weights = True
                                print(
                                    "警告: 向量化支路（long_short 或 cash_mode=False）"
                                    "只做等权，weight_mode / max_weight 在此支路不生效"
                                    "（缺陷 FX）", file=sys.stderr)
                            chosen = ordered_sel[:long_take]
                            # ── P1-1 Buffer Zone：老持仓在 top-(N+M) 内则保留 ──
                            buf_ratio = float(getattr(cfg, "buffer_ratio", 0.0) or 0.0)
                            if buf_ratio > 0.0 and not long_short:
                                m_buf = int(round(long_n * buf_ratio))
                                if m_buf > 0 and len(ordered_sel) >= long_n:
                                    buf_zone = ordered_sel[:long_n + m_buf]
                                    old_holdings = np.where(hold > 0)[0]
                                    kept = np.intersect1d(old_holdings, buf_zone, assume_unique=False)
                                    # 保留的老持仓中，cant_sell 的（停牌不能卖）自然保留
                                    kept = np.setdiff1d(kept, cant_sell, assume_unique=False)
                                    deficit = long_n - len(kept)
                                    if deficit > 0:
                                        # 从严格 top-N 补足不在 kept 的
                                        refill_pool = np.setdiff1d(ordered_sel[:long_n], kept, assume_unique=False)
                                        refill = refill_pool[:deficit]
                                        chosen = np.concatenate([kept, refill]).astype(int)
                                    else:
                                        chosen = kept[:long_n].astype(int)
                            # ── P1-2 No-Trade Band：权重偏离 ≤ band 则不调 ──
                            band = float(getattr(cfg, "no_trade_band", 0.0) or 0.0)
                            if band > 0.0 and not long_short and (hold > 0).any():
                                old_members = np.where(hold > 0)[0]
                                # 等权组合下权重偏离 ≈ 成员变化比例
                                changed = len(np.setdiff1d(chosen, old_members)) / max(len(chosen), 1)
                                if changed <= band:
                                    # band 内不调：沿用老持仓
                                    new_hold = hold.copy()
                                    last_chosen = [codes_used[int(c)] for c in old_members]
                                    # 跳过下面的 chosen 赋值
                                    long_stuck = float(np.maximum(hold[cant_sell], 0).sum()) if len(cant_sell) else 0.0
                                    # 标记跳过
                                    chosen = None
                            if chosen is not None:
                                # 缺陷 GA（§70.103）：涨停买不进——现金支路在
                                # `core/execution.py:358-362` 拒单，权重向量支路修前
                                # 没有这道检查（`limit_up` 当时根本没被计算）。
                                # 被挡掉的那一档**留作现金**：不把它的权重摊给同组
                                # 其他名字（摊薄等于凭空加仓，与「买不进」相反）。
                                n_slot = len(chosen)
                                if limit_up is not None and n_slot:
                                    # 已持有的那一档只是「不能再加」，不是「卖掉」：
                                    # 保持原仓，且它占掉的名额不摊给别人（摊薄=凭空加仓）。
                                    _lu = limit_up[t][chosen]
                                    _pinned = chosen[_lu & (hold[chosen] > 0)]
                                    chosen = chosen[~_lu]
                                    if len(_pinned):
                                        new_hold[_pinned] = hold[_pinned]
                                    if len(chosen) == 0:
                                        chosen = None
                                        last_chosen = [codes_used[int(c)] for c in _pinned]
                            if chosen is not None:
                                long_stuck = float(np.maximum(hold[cant_sell], 0).sum()) if len(cant_sell) else 0.0
                                # 策略仓位缩放（权重向量口径）：总额 = scale，余量为现金
                                _scale = _resolve_scale(cfg)
                                remain_long = max(_scale - long_stuck, 0.0)
                                new_hold[chosen] = remain_long / max(n_slot, 1)
                                last_chosen = [codes_used[int(c)] for c in chosen]
                            if long_short and short_count > 0:
                                # `ordered_sel[-0:]` 等于 `ordered_sel[0:]`（切片 ≠ 负数索引），
                                # 不挡住 short_count=0 会把**整条全序**当空腿建仓。
                                shorts = ordered_sel[-short_count:]
                                # 缺陷 GA：开空腿＝卖出，跌停同样卖不出（与 cant_sell 同义）。
                                n_short_slot = len(shorts)
                                if limit_down is not None and n_short_slot:
                                    shorts = shorts[~limit_down[t][shorts]]
                                if n_short_slot and len(shorts) > 0:
                                    short_stuck = float(np.maximum(-hold[cant_sell], 0).sum()) if len(cant_sell) else 0.0
                                    remain_short = 1.0 - short_stuck
                                    new_hold[shorts] = -remain_short / max(n_short_slot, 1)
                new_hold[cant_sell] = hold[cant_sell]

                buy = float(np.maximum(new_hold - hold, 0).sum())
                sell = float(np.maximum(hold - new_hold, 0).sum())
                turn = float(np.abs(new_hold - hold).sum() / 2.0)
                # 卖出费率可能是逐日数组（印花税法定分段，缺陷 EY）。
                sell_rate_here = (float(sell_cost[t])
                                  if isinstance(sell_cost, np.ndarray)
                                  else float(sell_cost))
                # 缺陷 FZ（§70.102）：修前这里只扣 `buy_cost` / `sell_cost`，
                # `slippage_bps` 与 `spread_bps` 静默失效（ETF 档默认就有
                # spread=2bps、min_commission=5 元）⇒ 同分数同面板下改成本旋钮，
                # 本支路净值逐位不变。滑点与点差是每边线性费率，直接进成本即可，
                # 口径与现金支路一致（买 (1+sl+spr)、卖 (1−sl−spr)）。
                # 缺陷 HL（§70.137）：同一笔成本同时**记账**（净值）与**上报**（读数），
                # 只算一次、只写一处，避免两个数各算一遍后漂移。
                _cost_trade = (buy * (buy_cost + transfer_fee + _side_cost)
                               + sell * (sell_rate_here + transfer_fee + _side_cost))
                raw = raw - _cost_trade
                # 缺陷 GB（§70.104）：修前是 `(hold > 0) & (new_hold <= hold)` ⇒
                # **每一只持有中的票每天都被列进 sold**（减仓、不动、以及「只是没
                # 加仓」全算），只有当天被加仓的那几只被排除。现金支路的 `sold` 来自
                # `executed.sold_codes`（真实卖出），两支路口径必须一致；否则
                # 「日均换出 N 只」这类读数会退化成「持仓名数」（scripts/probe_trade_cost.py
                # 直接读这一列）。`bought` 是 `new_hold > hold`，卖出对称取 `new_hold < hold`。
                sold_codes = [codes_used[k] for k in np.where((hold > 0) & (new_hold < hold))[0]]
                bought_codes = [codes_used[k] for k in np.where(new_hold > hold)[0]]
                trades.append({
                    "date": dates[t],
                    "signal_date": dates[sig],
                    "num_hold": int((new_hold != 0).sum() if long_short
                                    else (new_hold > 0).sum()),
                    "turnover": turn,
                    "bought": ",".join(bought_codes[:12]),
                    "sold": ",".join(sold_codes[:12]),
                    # 缺陷 HL：本支路唯一的成本读数出口。单位换成**元**（× 当期权益），
                    # 与现金支路 `trades_detail.fee` 同量纲；`fee_pct` 保留占权益比例，
                    # 「成本拖累几个 pp」与「付了多少钱」两个问题各自有列可读。
                    # `fee` **不含**融券费（融券按日计、与调仓无关，只进
                    # `borrow_fee_total`），否则 `fee_total + borrow_fee_total` 会双算。
                    "fee": _cost_trade * _eq_prev,
                    "trade_fee": _cost_trade * _eq_prev,
                    "borrow_fee": _borrow_today * _eq_prev,
                    "fee_pct": _cost_trade,
                    # 缺陷 QA：本行是否因「信号整行缺失」而保持原持仓（权重支路）。
                    # 与现金支路同键，让「连续 N 天是数据没到还是策略空仓」可数。
                    "stale_signal_hold": bool(_stale_hold_w),
                    **({"stale_gap_days": _row_w.gap_days} if _stale_hold_w else {}),
                })
                hold = new_hold

            _borrow_ccy = _borrow_today * _eq_prev
            if long_short:
                borrow_fee_total += _borrow_ccy
                borrow_charged = True

            nav[t] = nav[t - 1] * (1.0 + raw)
            bench[t] = bench[t - 1] * (1.0 + bench_ret)
            bench_cand[t] = bench_cand[t - 1] * (1.0 + bench_cand_ret)
            holdings_history.append(hold.copy())
            # 缺陷 GD（§70.106）：修前这里落的是 `capital * nav[t]`，也就是**权益**，
            # 不是现金。同一个键在现金支路落的是真实现金（`_record_holdings` 的
            # `float(cash_)`）⇒ 「cash_history / 权益」在两条支路下一真一假：
            # 现金支路给 0.02（整手零头），权重支路给 **1.00**，而 `engine_gate.py:559-572`
            # 的公式是 `invested_ratio = 1 − cash/equity` ⇒ 权重支路恒得 **0.0**，
            # `days_below_half_invested` 恒等于全窗天数。这条诊断不是纯记录量：
            # `min_invested_ratio`（默认 0.8）会把它当硬门判 `execution_infeasible`
            # （`engine_gate.py:622-627`）⇒ 满仓组合被读成「资金一天都没打满」。
            # 权重支路没有逐笔现金账，唯一诚实的现金口径是**剩余权重**：
            # 组合当日收益按 Σw_i·r_i 计，未投出的部分隐含零收益 ⇒ 现金权重 = 1 − Σw。
            # 这样两支路都满足 `cash + Σ(持仓×价) = 权益`（GC 已让 positions_history
            # 在权重支路等于 w·权益/收盘价，两者互补，纪律 51 的派生状态反查成立）。
            _w_sum = float(np.sum(hold))
            cash_history.append(float(capital) * float(nav[t]) * (1.0 - _w_sum))
            gross_weight_history.append(float(np.abs(hold).sum()))
            # 缺陷 GC（§70.105）：`positions_history` 在现金支路落的是**股数**
            # （`_record_holdings` 里 `float(sh)`），修前这里直接落 `hold` 的**权重**
            # ⇒ 同一个键两种单位，且无告警。凡是「positions_history × 收盘价 = 市值」
            # 的消费方（`core/paper/rebalance.py::_normalize_positions`，以及所有按持仓
            # 反算权重/市值的探针，§70.34 的 EA 就是被这个键错过一次）在权重支路会拿到
            # 「权重当股数」。等价换算：隐含股数 = w·权益/收盘价（权益 = capital·nav[t]）
            # ⇒ Σ 股数·收盘价 = 权益·Σw，留现金的部分自然不被计入；权重支路每日连续
            # 再平衡，隐含股数天然不是整手（这条支路本来就没有整手语义）。
            _eq_now = float(capital) * float(nav[t])
            _px_now = close_mat[t]
            _pos_now: dict[str, float] = {}
            for k, v in enumerate(hold):
                if abs(v) <= 1e-9:
                    continue
                p = float(_px_now[k]) if np.isfinite(_px_now[k]) else 0.0
                if p <= 0.0:
                    # 停牌/缺价：没有可用的估值锚点，换算会写出 inf ⇒ 跳过并计数告警
                    _px_missing += 1
                    continue
                _pos_now[codes_used[k]] = float(v) * _eq_now / p
            positions_history.append(_pos_now)

        if _px_missing:
            print(
                f"警告: 向量化支路的 `positions_history` 按 w·权益/收盘价 换算隐含股数时，"
                f"有 {_px_missing} 个 (票,日) 缺收盘价（停牌/未上市），这些条目在该日"
                f"被跳过 ⇒ 该日 Σ股数·收盘价 会小于持仓权重对应的市值（缺陷 GC）",
                file=sys.stderr)
        # 缺陷 GD（§70.106）：多空支路的现金是**净口径** ⇒ 「仓位利用率 = 1 − cash/权益」
        # 恒为 0（净敞口为零的正确读数），但 `engine_gate.min_invested_ratio` 的语义是
        # 「多头打满没有」⇒ 这个门对多空臂没有意义。缺的量是总敞口，已在
        # `gross_weight_history` 里给出，这里把它说清（纪律 105）。
        if long_short and gross_weight_history:
            _net_last = float(np.sum(hold))
            _gross_last = gross_weight_history[-1]
            if abs(_net_last) < 0.5 and _gross_last > 0.5:
                print(
                    f"提示: 多空支路的 `cash_history` 是**净口径**（现金 = 权益·(1−Σw)），"
                    f"末净敞口 {_net_last:.4f}、末总敞口 {_gross_last:.4f} ⇒ "
                    f"「仓位利用率 = 1 − 现金/权益」读到的是净敞口而不是多头仓位；"
                    f"要用总敞口请读 `gross_weight_history`（缺陷 GD）",
                    file=sys.stderr)

    # 缺陷 JY（§70.174）：名数缺口画像随读数交出（纪律 190）。权重支路不统计
    # （那条支路的名数不足由缺陷 FX 的告警 + `num_hold` 表达），`applied=False`
    # 即「本支路没产出这个量」，与「没有缺口」明确区分（纪律 134）。
    _name_shortfall["applied"] = bool(use_cash)
    if _name_shortfall["rebalance_days"]:
        _name_shortfall["thin_days_ratio"] = round(
            _name_shortfall["thin_days"] / _name_shortfall["rebalance_days"], 4)

    return {
        "nav": nav, "bench": bench, "trades": trades,
        # 缺陷 JY（§70.174）：请求名数 / 凑不满的天数 / 最差名数。
        "name_shortfall": _name_shortfall,
        # 缺陷 HJ（§70.135）：第二套基准参照（候选池等权），供上层**并行**报出
        # 「全池超额」与「候选池超额」。两者都在，绝不由本层替调用方二选一。
        "bench_candidates": bench_cand,
        "trades_detail": trades_detail, "holdings_history": holdings_history,
        "cash_history": cash_history, "positions_history": positions_history,
        # 缺陷 GC（§70.105）：`positions_history` 的单位从修起固定为**股数**
        # （现金支路是成交股数、权重支路是 w·权益/收盘价的隐含股数）。
        # 消费方（paper 回放、归因、探针）可以据此断言，别再靠猜。
        "positions_unit": "shares",
        # 缺陷 GD（§70.106）：总敞口 Σ|w|（两支路同一单位：权重）。
        # 多空对冲下净权重≈0 ⇒ `cash_history` 的净口径会让「仓位利用率」恒为 0，
        # 要表达「一共用了多少仓位」只能用这个量。
        "gross_weight_history": gross_weight_history,
        # 缺陷 HL（§70.137）：融券费累计（只有多空支路会非零）。它与 `trades[*]["fee"]`
        # 里的成交费**分开报**：成交费挂在发生当天的调仓记录上，融券费按日计、没有
        # 逐笔成交可挂，混在一起会让「日均单笔费用」这类读数失真。
        # 缺陷 NP（§70.255）：三态——没融券腿（`long_short=False` 或从未计费）落
        # `None`，计过费落金额（真零也落 0.0）。修前恒 0.0 ⇒ 读侧把「没算」当「算了是零」。
        "borrow_fee_total": borrow_fee_total if borrow_charged else None,
        # 缺陷 QA（2026-12-16）：分数停更守卫的画像。`applied=False` 表示这段读数
        # **根本没遇到停更**（不是「守卫生效且无异常」），两者在盘上必须可区分。
        "stale_signal": summarize_holds(_stale_hold_events),
        "rejections": rejections, "last_chosen": last_chosen, "hold": hold,
    }
