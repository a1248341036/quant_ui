"""调仓 / 撮合 / 日结主流程 / 事件策略重放 / 因子策略重放 / 组合展示。"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from .storage import (
    DEFAULT_RISK, _load_module, _ensure_columns, risk_caliber, batch_writes,
)
from .account import (
    list_accounts, get_account, _clear_account_state, _update_account_start,
)
from .details import (
    account_orders, account_trades, account_positions, account_equity,
    _add_order, _add_trade, _set_position, _add_snapshot, _add_event,
    _update_account_dates, _name_map, account_staleness,
)
from .. import trading_config
from .. import boards as boards_mod
from .allocation import resolve_position_scale, resolve_regime_scale


# ---------- 日结主流程 ----------

def run_paper_trade(
    panel: pd.DataFrame,
    codes_by_universe: dict[str, list[str]],
    account_id: int | None = None,
    account_ids: list[int] | None = None,
    exec_date: str | None = None,
    dry_run: bool = False,
    alpha_scores: dict[int, pd.DataFrame] | None = None,
) -> dict:
    """对启用账户执行一次日级模拟盘。

    panel: 全市场日线面板；codes_by_universe: {universe: codes}。
    exec_date: 目标交易日（默认面板最新交易日）。
    dry_run: 只输出将要执行的订单，不落库。
    alpha_scores: {账户 id: date×code 因子矩阵}，AlphaAgent 因子账户的**外部分数**。
        缺陷 JV：修前路由层把 DSL 求值结果 melt 进 panel 造一列 `_alpha_<aid>`，再把
        列名塞进 `_accounts[aid]["_override_factor"]` —— 而 `_accounts` 这个模块属性
        **根本不存在**（写入当场 AttributeError），`_override_factor` 全仓也没有任何读点，
        且 `run_paper_trade` 每次都重新 `list_accounts()`（路由侧改字典对它不可见）。
        外部分数走显式参数（引擎侧就是 `external_scores` 那条既成通道），无隐式键、无落盘。
    """
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    if len(dates) == 0:
        raise ValueError("panel 无交易日")
    exec_ts = pd.Timestamp(exec_date) if exec_date else dates[-1]
    if exec_ts not in dates:
        prev = dates[dates <= exec_ts]
        if len(prev) == 0:
            raise ValueError(f"exec_date {exec_date} 早于数据范围")
        exec_ts = prev[-1]

    accounts = list_accounts()
    if account_id is not None:
        accounts = [a for a in accounts if a["id"] == int(account_id)]
    elif account_ids is not None:
        ids = set(int(x) for x in account_ids)
        accounts = [a for a in accounts if a["id"] in ids]
    if not accounts:
        raise ValueError("未找到可执行账户")

    out: list[dict] = []
    for acc in accounts:
        _scores = (alpha_scores or {}).get(int(acc["id"]))
        # 缺陷 OU：一个账户抛异常曾经会中断**整批**——`_run_one` 只兜住引擎调用那一段，
        # 落库段（`_replay_event_positions`/`_align_shares_with_engine`/`_add_snapshot`）
        # 抛出的异常会一路穿过 `run_paper_trade`：同批后面的账户一个都不跑，HTTP 层也只
        # `except ValueError` ⇒ 500。账户之间必须隔离，且失败要落事件（见 `_failed`）。
        try:
            out.append(_run_one(acc, panel, codes_by_universe, exec_ts, dry_run,
                                alpha_scores=_scores))
        except Exception as exc:
            msg = f"回放中断: {type(exc).__name__}: {exc}"
            print(f"[paper] 账户 {acc.get('id')} {msg}", flush=True)
            out.append(_failed(int(acc["id"]), exec_ts,
                               {"account_id": acc["id"], "name": acc.get("name"),
                                "status": acc.get("status")}, msg))
    return {"run_date": exec_ts.date().isoformat(), "accounts": out}


# ---------- 事件策略账户（重放模式） ----------

def _event_bt_start(panel: pd.DataFrame, start_date: str, warmup_days: int) -> str:
    """事件回测从 start_date 前一交易日启动，保证 start_date 当天产生成交。

    event_engine 把 start 参数当天视为预热重置日（跳过交易），
    因此把回测起点前移一个交易日，账户起始日即为正式交易首日。
    """
    start_ts = pd.Timestamp(start_date)
    if warmup_days and warmup_days > 0:
        dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
        prev = dates[dates < start_ts]
        if len(prev):
            return prev[-1].date().isoformat()
    return start_date


def _replay_event_positions(
    aid: int, trades_detail: list[dict], exec_dates: set[str],
    note: str = "事件策略",
) -> dict[str, dict]:
    """按逐笔成交回放持仓（含 avg_cost），并落订单/成交明细。"""
    positions: dict[str, dict] = {}
    for t in trades_detail:
        exec_d = pd.Timestamp(t["date"]).date().isoformat()
        if exec_d not in exec_dates:
            continue
        code = str(t["code"]).zfill(6)
        side = str(t["side"])
        shares = float(t["shares"])
        price = float(t["price"])
        fee = float(t.get("fee", 0.0))
        signal_d = pd.Timestamp(t["signal_date"]).date().isoformat()
        oid = _add_order(aid, {
            "code": code, "side": side, "target_pct": None,
            "signal_date": signal_d, "exec_date": exec_d,
            "shares": shares, "status": "filled",
            "fill_price": price, "fee": fee,
        })
        _add_trade(aid, {
            "order_id": oid or None, "exec_date": exec_d, "code": code,
            "side": side, "shares": shares, "price": price, "fee": fee,
            "note": note,
        })
        old = positions.get(code)
        old_sh = old["shares"] if old else 0.0
        old_cost = old["avg_cost"] if old else 0.0
        if side == "buy":
            new_sh = old_sh + shares
            cost = shares * price + fee
            new_cost = (old_sh * old_cost + cost) / new_sh if new_sh > 0 else 0.0
            positions[code] = {"account_id": aid, "code": code,
                               "shares": new_sh, "avg_cost": new_cost,
                               "updated_date": exec_d}
        elif side == "sell":
            new_sh = old_sh - shares
            if new_sh < -1e-9:
                raise ValueError(f"卖出 {code} 超过持仓，事件策略疑似做空")
            if abs(new_sh) <= 1e-9:
                positions.pop(code, None)
            else:
                positions[code] = {"account_id": aid, "code": code,
                                   "shares": new_sh,
                                   "avg_cost": old_cost if old else 0.0,
                                   "updated_date": exec_d}
    return positions


def _engine_pos_lookup(engine_positions: dict | None) -> dict[str, float]:
    """把引擎 `positions_history` 的一项归一成 {代码: 股数}，兼容带/不带交易所后缀。"""
    if not engine_positions:
        return {}
    out: dict[str, float] = {}
    for code, shares in engine_positions.items():
        key = str(code)
        out[key] = float(shares)
        out.setdefault(key.zfill(6), float(shares))
        out.setdefault(key[:6], float(shares))
    return out


def _align_shares_with_engine(
    positions: dict[str, dict],
    engine_positions: dict | None,
    exec_d: str,
) -> int:
    """把回放持仓的股数对齐到引擎最终持仓（缺陷 ER，纪律 51）。

    `_replay_event_positions` 只能从 `trades_detail` 逐笔还原股数，而**企业行为
    不产生成交记录**：除权除息/送转是引擎在除权日开盘前按 `r = adjfactor[t]/adjfactor[t−1]`
    直接缩放 `positions` 股数（`core/engine/simulate.py:147`，缺陷 EC/EL）。

    于是回放股数在除权日之后系统性偏小（10 转 10 差一倍），而净值来自 `nav` 是对的
    ⇒ 持仓表 `shares·close` 与 `market_value = equity − cash` 互相矛盾（缺陷 EJ 的同型
    错位：同一个账户的两条口径不在同一坐标里），持仓页市值/盈亏同时错。

    这里用引擎的 `positions_history[-1]`（含企业行为缩放）作股数真源，
    `avg_cost` 按同一比例反缩放，保持「持股总成本」不变；返回被修正的只数。
    """
    lookup = _engine_pos_lookup(engine_positions)
    if not lookup:
        return 0
    fixed = 0
    for code, pos in positions.items():
        eng_sh = lookup.get(str(code))
        if eng_sh is None or eng_sh <= 0:
            continue
        old_sh = float(pos["shares"])
        if old_sh <= 0:
            continue
        factor = eng_sh / old_sh
        if abs(factor - 1.0) <= 1e-9:
            continue
        pos["shares"] = eng_sh
        pos["avg_cost"] = float(pos["avg_cost"]) / factor
        pos["updated_date"] = exec_d
        fixed += 1
    if fixed:
        print(f"[paper] 持仓股数按引擎对齐 {fixed} 只（企业行为缩放，缺陷 ER）",
              file=sys.stderr)
    return fixed


def _failed(aid: int, exec_ts: pd.Timestamp, base: dict, msg: str,
            *, level: str = "error") -> dict:
    """回放失败：**先落一条事件**，再把错误返回给调用方（缺陷 OU）。

    修前十个失败分支都只返回一个 `processed="error"` 的字典：数据库里
    `paper_events` 只有成功那条 `info`（真实语料 42/42 全是 `info`）、账户 `status`
    仍是 `active`、`last_processed_date` 停在原地 ⇒ 「还在跑」与「十天没动」在页面上
    同形。失败必须留下与成功同一条链路上的痕迹。
    """
    try:
        _add_event(aid, exec_ts.date().isoformat(), level, msg)
    except Exception as exc:      # 事件写不进去也不许把错误本身吞掉
        print(f"[paper] 失败事件写入失败：{type(exc).__name__}: {exc}", flush=True)
    return {**base, "processed": "error", "message": msg}


def _run_one_event(
    acc: dict,
    panel: pd.DataFrame,
    codes_by_universe: dict[str, list[str]],
    exec_ts: pd.Timestamp,
    dry_run: bool,
    base: dict,
) -> dict:
    aid = acc["id"]
    codes = codes_by_universe.get(acc["universe"])
    if not codes:
        return _failed(aid, exec_ts, base, f"未知股票池: {acc['universe']}")

    last = acc.get("last_processed_date")
    if last and pd.Timestamp(last).date() >= exec_ts.date():
        return {**base, "processed": "already", "message": "该交易日已处理"}

    module_path = acc.get("module")
    event_name = acc.get("event_strategy")
    if not module_path or not event_name:
        return _failed(aid, exec_ts, base,
                       "事件策略账户缺少 module/event_strategy 配置")
    module_path = str(module_path)
    if not os.path.exists(module_path):
        return _failed(aid, exec_ts, base, f"代码模块不存在: {module_path}")
    try:
        mod = _load_module(module_path)
    except Exception as exc:
        return _failed(aid, exec_ts, base,
                       f"加载代码模块失败: {type(exc).__name__}: {exc}")
    event_strategies = getattr(mod, "EVENT_STRATEGIES", None) or {}
    strategy_class = event_strategies.get(event_name)
    if strategy_class is None:
        return _failed(aid, exec_ts, base, f"模块中没有事件策略: {event_name}")

    risk = {**DEFAULT_RISK, **(acc.get("risk_config") or {})}
    # 缺陷 FV：`int(risk.get("warmup_days", 400) or 400)` 把显式 warmup_days=0
    # （不预热、直接按起始日取数）抹成 400 天 ⇒ 账户重放的起点被静默前移。
    warmup_days = 400 if risk.get("warmup_days") is None else max(0, int(risk["warmup_days"]))
    start_date = acc.get("start_date")
    if not start_date:
        start_date = exec_ts.date().isoformat()
    start_ts = pd.Timestamp(start_date).date()
    if start_ts > exec_ts.date():
        start_ts = exec_ts.date()
        start_date = start_ts.isoformat()

    try:
        from ..event_engine import run_event_backtest
        from ..assets import ETF_PROFILE, STOCK_PROFILE
        is_etf = acc.get("universe") == "ETF"
        res = run_event_backtest(
            panel=panel,
            codes=codes,
            strategy_class=strategy_class,
            start=_event_bt_start(panel, start_date, warmup_days),
            end=exec_ts.date().isoformat(),
            capital=float(acc["capital"]),
            buy_cost=float(risk.get("buy_cost", trading_config.BUY_COST)),
            sell_cost=float(risk.get("sell_cost", trading_config.SELL_COST)),
            lot_size=int(risk.get("lot_size", trading_config.LOT_SIZE)),
            warmup_days=warmup_days,
            amount_q=float(risk.get("amount_q", trading_config.AMOUNT_Q)),
            limit_flags=not is_etf,
            # 缺陷 FR 同族：显式 slippage_bps=0.0（零滑点）也不许被配置中心值覆盖（原为 `or`）。
            slippage_bps=(float(risk["slippage_bps"]) if risk.get("slippage_bps") is not None
                          else float(trading_config.SLIPPAGE_BPS)),
            max_participation=float(risk.get("max_participation", 0.0) or 0.0),
            short_rate=0.0,
            # 缺陷 GJ：这两个形参一直在 `run_event_backtest` 里，模拟盘此前一个都没传
            # ⇒ 靠「恰好等于引擎默认」与页面一致。改成显式传（默认值仍等于引擎默认，
            # 历史账户重放逐位不变），账户写 `risk_config` 就真能覆盖。
            bench_basis=str(base["caliber"].get("bench_basis_cash")
                            or DEFAULT_RISK["bench_basis_cash"]),
            adjust_corporate_actions=bool(
                base["caliber"].get("adjust_corporate_actions")
                if base["caliber"].get("adjust_corporate_actions") is not None
                else DEFAULT_RISK["adjust_corporate_actions"]),
            execution_profile=ETF_PROFILE if is_etf else STOCK_PROFILE,
        )
    except Exception as exc:
        return _failed(aid, exec_ts, base,
                       f"事件回放失败: {type(exc).__name__}: {exc}")

    trades = [t for t in res.get("trades_detail", [])
              if pd.Timestamp(t["date"]).date() >= start_ts]

    # 模拟盘先限制多头：任何时点出现空头持仓都暂不支持落库
    short_codes: list[str] = []
    for pos_hist in (res.get("positions_history") or []):
        for c, sh in (pos_hist or {}).items():
            if float(sh) < -1e-9:
                short_codes.append(str(c))
    if short_codes:
        return _failed(aid, exec_ts, base,
                       f"事件策略出现空头持仓 {short_codes[:8]}，模拟盘暂不支持空头")

    if dry_run:
        exec_dates = {t["date"] for t in trades}
        return {**base, "processed": "ok",
                "rebalanced": bool(trades),
                "orders": len(trades),
                "filled": len(trades),
                "rejected": 0,
                "positions": len({str(t["code"]).zfill(6) for t in trades}),
                "start_date": start_date,
                "message": f"dry-run：事件回放预览（成交 {len(trades)} 笔，"
                           f"涉及执行日 {len(exec_dates)} 天），未落库"}

    # 缺陷 JX（§4 性能热点 ③）：整段落库收进一个连接 + 一个事务。
    # 修前每条语句都新开连接（实测 3.72ms/次），7~9 百条估值 + 上千条成交
    # ⇒ 纯连接开销十几秒；现在 COMMIT 一次，且失败整段回滚不留半成品。
    with batch_writes(f"事件账户 {aid} 重放落库"):
        # 重放落库：清空旧状态后整体重写，保证状态一致
        _clear_account_state(aid)
        if start_date != acc.get("start_date"):
            _update_account_start(aid, start_date)
            acc["start_date"] = start_date

        exec_dates = {pd.Timestamp(t["date"]).date().isoformat() for t in trades}
        positions = _replay_event_positions(aid, trades, exec_dates)
        _align_shares_with_engine(
            positions,
            (res.get("positions_history") or [{}])[-1],
            exec_ts.date().isoformat(),
        )

        capital = float(acc["capital"])
        n_snaps = 0
        dates_out = res.get("dates")
        if dates_out is None:
            dates_out = []
        cash_hist = res.get("cash_history") or []
        nav_s = res.get("nav")
        for i, dt in enumerate(dates_out):
            d = pd.Timestamp(dt).date()
            if d < start_ts:
                continue
            nav_v = float(nav_s.iloc[i]) if nav_s is not None else 1.0
            equity = nav_v * capital
            cash = float(cash_hist[i]) if i < len(cash_hist) else equity
            _add_snapshot(aid, {
                "date": d.isoformat(), "cash": cash,
                "market_value": max(0.0, equity - cash),
                "equity": equity, "pnl": equity - capital,
                "pnl_pct": (equity / capital - 1.0) if capital else 0.0,
            })
            n_snaps += 1

        for code, pos in positions.items():
            _set_position(aid, code, pos["shares"], pos["avg_cost"],
                          pos["updated_date"])

        _add_event(aid, exec_ts.date().isoformat(), "info",
                   f"事件策略回放完成：成交 {len(trades)} 笔，"
                   f"持仓 {len(positions)} 只，估值 {n_snaps} 条")
        _update_account_dates(aid, exec_ts.date().isoformat(),
                              exec_ts.date().isoformat())

    mv_display = 0.0
    for code, pos in positions.items():
        mv_display += pos["shares"] * _last_close(panel, exec_ts, code)
    return {
        **base, "processed": "ok", "rebalanced": bool(trades),
        "signal_date": None,
        "orders": len(trades), "filled": len(trades), "rejected": 0,
        "cash": round(float(cash_hist[-1]) if cash_hist else capital, 2),
        "market_value": round(mv_display, 2),
        "message": "OK",
    }


def _run_one_factor(
    acc: dict,
    panel: pd.DataFrame,
    codes_by_universe: dict[str, list[str]],
    exec_ts: pd.Timestamp,
    dry_run: bool,
    base: dict,
    alpha_scores: pd.DataFrame | None = None,
) -> dict:
    """因子账户：重放 core.engine.run_backtest(cash_mode=True) 的完整结果。

    每次执行都从账户起始日到 exec_date 重算一遍并整体重写状态，
    保证模拟盘与回测的成交/持仓/估值/拒单口径完全一致。
    """
    aid = acc["id"]
    last = acc.get("last_processed_date")
    last_ts = pd.Timestamp(last) if last else None
    if last_ts is not None and last_ts.date() >= exec_ts.date():
        return {**base, "processed": "already", "message": "该交易日已处理"}

    codes = codes_by_universe.get(acc["universe"])
    if not codes:
        return _failed(aid, exec_ts, base, f"未知股票池: {acc['universe']}")

    risk = {**DEFAULT_RISK, **(acc.get("risk_config") or {})}
    # 缺陷 GI：生效调仓口径 + 与回测页默认的差异（随读数返回，见文件 `_run_one`）。
    caliber = risk_caliber(acc.get("risk_config"))
    # 缺陷 HF（§70.133）：账户的可买板块集合此前**从未生效**——`codes` 直接来自
    # `codes_by_universe`（全板池），而门禁自 HD 起默认只买主板。过滤放在
    # `run_backtest` 之前，与 `engine_gate._filter_codes_by_board` 同一判据
    # （`core.boards` 唯一真源），这样「名字在不在候选域」这件事只有一处实现。
    _codes_all = list(codes)
    codes = boards_mod.filter_codes(codes, caliber["board"])
    if len(codes) != len(_codes_all):
        print(f"[paper] 账户 {acc.get('id')} 可买板块 {caliber['board']}："
              f"候选 {len(_codes_all)} → {len(codes)} 只（剔除 "
              f"{len(_codes_all) - len(codes)} 只，缺陷 HF）", flush=True)
    if not codes:
        return _failed(aid, exec_ts, base,
                       f"可买板块 {caliber['board']} 下没有可用标的")
    if not caliber["matches_backtest_default"]:
        # 缺陷 GJ：差异可能是布尔/字符串键，不再硬编码 `:.2f` 两个键。
        _diff_txt = "、".join(
            f"{k} {v['account']} vs {v['backtest_default']}"
            for k, v in caliber["differences"].items())
        print(f"[paper] 账户 {acc.get('id')}「{acc.get('name')}」口径与回测页默认不一致"
              f"（{_diff_txt}，缺陷 GI/GJ）"
              f"——该账户净值与同参数回测不可同表", flush=True)
    if not caliber["matches_prod_caliber"]:
        # 缺陷 HI（§70.134）：`amount_q` 的**生产口径**（AGENTS 定调 `--gate-amount-q 0`）
        # 与页面默认 0.2 是两个候选域。这一行与上面那条是**两套参照**：上面比「回测页默认」，
        # 这里比「生产 ML 门禁」。两处都要报，因为「与回测页一致」不等于「与生产一致」。
        _prod_txt = "、".join(
            f"{k} {v['account']} vs 生产 {v['prod']}"
            for k, v in caliber["prod_differences"].items())
        print(f"[paper] 账户 {acc.get('id')}「{acc.get('name')}」口径与**生产门禁**不一致"
              f"（{_prod_txt}，缺陷 HI）：am20 分位下限不同 ⇒ 候选域不同，"
              f"该账户净值与生产门禁读数不可同表（实测 20% 分位线切掉 ~430 只，"
              f"全序 top10 与保留域 top10 重合 0~3/10）", flush=True)
    # 缺陷 FV：`int(risk.get("warmup_days", 400) or 400)` 把显式 warmup_days=0
    # （不预热、直接按起始日取数）抹成 400 天 ⇒ 账户重放的起点被静默前移。
    warmup_days = 400 if risk.get("warmup_days") is None else max(0, int(risk["warmup_days"]))
    start_date = acc.get("start_date")
    if not start_date:
        dates_all = pd.DatetimeIndex(sorted(panel["date"].unique()))
        start_date = dates_all[0].date().isoformat()
    start_ts = pd.Timestamp(start_date).date()
    if start_ts > exec_ts.date():
        start_ts = exec_ts.date()
        start_date = start_ts.isoformat()

    # 缺陷 JV：AlphaAgent 因子账户的分数是**外部矩阵**（路由层按 DSL 在 CNE 面板上
    # 求值得到 date×code），引擎侧的既成通道是 `external_scores` + `factor="pred"`
    # —— `core/engine/factors.py::_inject_pred_factor` 把它 reindex 到 close 索引后
    # 写进 `factors["pred"]`，覆盖率画像（`pred_cov`）与尾部缺口告警都是现成的。
    # 修前路由层走的是另一条路（melt 进 panel 造 `_alpha_<aid>` 列 + 把列名塞进
    # 账户 dict 的 `_override_factor`），那条路三个环节全死：`_accounts` 属性不存在、
    # `_override_factor` 无读点、`run_paper_trade` 内部重新 `list_accounts()`。
    if (acc.get("strategy_type") or "factor") == "alpha" and alpha_scores is None:
        return _failed(
            aid, exec_ts, base,
            f"AlphaAgent 因子账户缺少外部分数矩阵（factor={acc['factor']}）："
            "调用方必须经 run_paper_trade(alpha_scores={账户 id: date×code 矩阵}) 传入")
    external_scores = alpha_scores
    factor_name = "pred" if external_scores is not None else acc["factor"]
    try:
        from ..engine import run_backtest
        from ..assets import ETF_PROFILE, STOCK_PROFILE
        is_etf = acc.get("universe") == "ETF"
        res = run_backtest(
            panel=panel,
            codes=codes,
            factor=factor_name,
            # 缺陷 JV：外部分数（仅 alpha 账户非空）。引擎把它 inject 成 `factors["pred"]`。
            external_scores=external_scores,
            ascending=bool(acc["ascending"]),
            start=start_date,
            end=exec_ts.date().isoformat(),
            capital=float(acc["capital"]),
            top_n=int(acc["top_n"]),
            freq=str(acc.get("freq", "monthly")),
            buy_cost=float(risk.get("buy_cost", trading_config.BUY_COST)),
            sell_cost=float(risk.get("sell_cost", trading_config.SELL_COST)),
            lot_size=int(risk.get("lot_size", trading_config.LOT_SIZE)),
            # 缺陷 HI：走 `caliber`（= PAPER_CALIBER_KEYS 的生效值）而不是再写一遍
            # `risk.get(...)`——同一判据的第二份副本必然漏第 N+1 个键（纪律 116/123）。
            amount_q=float(caliber["amount_q"]),
            warmup_days=warmup_days,
            cash_mode=True,
            limit_flags=bool(risk.get("limit_flags", True)) and not is_etf,
            # 缺陷 FR 同族：显式 slippage_bps=0.0（零滑点）也不许被配置中心值覆盖（原为 `or`）。
            slippage_bps=(float(risk["slippage_bps"]) if risk.get("slippage_bps") is not None
                          else float(trading_config.SLIPPAGE_BPS)),
            max_participation=float(risk.get("max_participation", 0.0) or 0.0),
            spread_bps=(float(risk["spread_bps"]) if risk.get("spread_bps") is not None
                        else None),
            min_commission=(float(risk["min_commission"]) if risk.get("min_commission") is not None
                            else None),
            max_weight=(float(risk["max_weight"])
                        if risk.get("max_weight") is not None else None),
            adx_filter=(float(risk["adx_filter"])
                        if risk.get("adx_filter") is not None else None),
            chandelier_mult=float(risk.get("chandelier_mult", 0.0) or 0.0),
            chandelier_period=int(risk.get("chandelier_period", 22)),
            regime_adx=(float(risk["regime_adx"])
                        if risk.get("regime_adx") is not None else None),
            # 缺陷 FR（§70.94）：这里原为 `float(risk.get("regime_scale", 0.5) or 0.5)`，
            # `or` 会把 regime_scale=0.0（弱市 ADX 门触发时**清仓**）静默改成 0.5（半仓）。
            # 统一走 allocation.resolve_regime_scale（AGENTS 红线 2 的 `or` 家族第三次）。
            regime_scale=resolve_regime_scale(risk),
            vol_target_annual=(float(risk["vol_target_annual"])
                               if risk.get("vol_target_annual") is not None
                               else None),
            vol_target_lo=(float(risk["vol_target_lo"])
                           if risk.get("vol_target_lo") is not None else 0.3),
            vol_target_hi=(float(risk["vol_target_hi"])
                           if risk.get("vol_target_hi") is not None else 1.5),
            vol_target_window=(int(risk["vol_target_window"])
                               if risk.get("vol_target_window") is not None
                               else 60),
            sell_down_to_target=bool(risk.get("sell_down_to_target", False)),
            reject_fallback=bool(risk.get("reject_fallback", False)),
            # 调仓规则（缺陷 FC）：模拟盘此前没有这两个入口，只能吃引擎默认 0.0/0.0
            # = 严格 top-N 每次重排，而交付口径是 0.50/0.25。这里**只补入口不改默认**
            # （默认仍 0.0，历史账户重放逐位不变），需要量产口径的账户在
            # risk_config 里显式写 no_trade_band / buffer_ratio。
            # 缺陷 GI：口径不再就地 `.get(k, 0.0)` 猜，统一走 `storage.risk_caliber()`
            # ——同一份合并顺序、同一份参照值，且下面把它随读数返回 + 不一致时告警。
            buffer_ratio=caliber["buffer_ratio"],
            no_trade_band=caliber["no_trade_band"],
            # 缺陷 GJ（§70.113）：可买集合与记账口径。修前 `core/paper/` 对这三个键
            # grep 命中 0，模拟盘吃的是引擎 dataclass 默认 —— `exclude_st` 恰好是
            # **False**，而页面/门禁是 **True**（`BACKTEST_EXCLUDE_ST`）⇒
            # 模拟盘在实盘买不到的名字上建仓（GG 四窗：超额差 12~29pp，4/4 同号）。
            # 另两项只是「碰巧一致」，账户想复现老读数而显式写 False/"open" 时同样被丢掉。
            exclude_st=bool(caliber["exclude_st"]),
            adjust_corporate_actions=bool(caliber["adjust_corporate_actions"]),
            bench_basis_cash=str(caliber["bench_basis_cash"]),
            # 缺陷 HU（§70.144）：选股池价格上界。修前这条链路只有引擎默认 0.0，
            # 而页面/门禁/实盘推分自 HS 起默认 10.0 元 ⇒ 同一份分数，
            # 模拟盘会在「页面买不到」的高价票上建仓（纪律 145）。
            # **ETF 腿传 0.0**：10 元是**个股** close 的门槛（HS 的判据来自
            # `predict_ml_composite._apply_low_price_floor`，实盘推分只推个股），
            # 基金净值量级与个股不可比，且 `/api/backtest/*` 三条 `run_backtest`
            # 调用点里 ETF 一律传 0.0（`req.price_ceiling if not _is_etf(...) else 0.0`）
            # ⇒ 这里必须与页面同口径，不自己发明。
            price_ceiling=0.0 if is_etf else float(caliber["price_ceiling"]),
            # 缺陷 HV（§70.145）：硬换手上限。页面/门禁都有入口，模拟盘没有 ⇒
            # 账户存档里写 `max_swaps` 静默无效（纪律 63）。它不是省钱旋钮：
            # `=1` 等于冻结组合（§70.39 两窗超额 −25.52/−15.50pp），所以必须可从
            # 账户配置、且差异要能被 `risk_caliber()` 报出来。
            max_swaps=int(caliber["max_swaps"]),
            weight_band=(float(risk["weight_band"])
                         if risk.get("weight_band") is not None else 0.15),
            position_scale=resolve_position_scale(risk),
            execution_profile=ETF_PROFILE if is_etf else STOCK_PROFILE,
        )
    except Exception as exc:
        return _failed(aid, exec_ts, base,
                       f"因子回放失败: {type(exc).__name__}: {exc}")

    trades = [t for t in res.get("trades_detail", [])
              if pd.Timestamp(t["date"]).date() >= start_ts]
    rejects = [r for r in res.get("rejections", [])
               if pd.Timestamp(r["date"]).date() >= start_ts]

    if dry_run:
        exec_d = exec_ts.date().isoformat()
        day_trades = [t for t in trades
                      if pd.Timestamp(t["date"]).date().isoformat() == exec_d]
        day_rejects = [r for r in rejects if str(r.get("date")) == exec_d]
        chosen = res.get("last_chosen") or []
        _eqw = resolve_position_scale(risk)
        preview_targets = {str(c).zfill(6): _eqw / len(chosen)
                           for c in chosen} if chosen else {}
        return {**base, "processed": "ok",
                "rebalanced": bool(day_trades or day_rejects),
                "orders": len(day_trades) + len(day_rejects),
                "filled": len(day_trades),
                "rejected": len(day_rejects),
                "positions": len({str(t["code"]).zfill(6) for t in day_trades
                                  if t["side"] == "buy"}),
                "targets": {k: round(v, 4) for k, v in preview_targets.items()},
                "start_date": start_date,
                "message": f"dry-run：因子回放预览（当日成交 {len(day_trades)} 笔，"
                           f"拒单 {len(day_rejects)} 笔；最近信号 {len(chosen)} 只），未落库"}

    # 缺陷 JX（§4 性能热点 ③）：整段落库收进一个连接 + 一个事务。
    # 修前每条语句都新开连接（实测 3.72ms/次），7~9 百条估值 + 上千条成交
    # ⇒ 纯连接开销十几秒；现在 COMMIT 一次，且失败整段回滚不留半成品。
    with batch_writes(f"因子账户 {aid} 重放落库"):
        # 重放落库：清空旧状态后整体重写，保证状态与回测引擎一致
        _clear_account_state(aid)
        if start_date != acc.get("start_date"):
            _update_account_start(aid, start_date)
            acc["start_date"] = start_date

        exec_dates = {pd.Timestamp(t["date"]).date().isoformat() for t in trades}
        positions = _replay_event_positions(aid, trades, exec_dates, note="因子策略")
        _align_shares_with_engine(
            positions,
            (res.get("positions_history") or [{}])[-1],
            exec_ts.date().isoformat(),
        )

        # 拒单也写入订单表，保持与引擎口径可见
        for r in rejects:
            rdate = pd.Timestamp(r["date"]).date().isoformat()
            signal_d = (pd.Timestamp(r["signal_date"]).date().isoformat()
                        if r.get("signal_date") else rdate)
            _add_order(aid, {
                "code": str(r.get("code", "")).zfill(6),
                "side": r.get("side", "buy"),
                "target_pct": None, "signal_date": signal_d, "exec_date": rdate,
                "shares": 0, "status": "rejected",
                "reject_reason": r.get("reason", ""),
            })

        capital = float(acc["capital"])
        n_snaps = 0
        dates_out = res.get("dates")
        if dates_out is None:
            dates_out = []
        cash_hist = res.get("cash_history") or []
        nav_s = res.get("nav")
        for i, dt in enumerate(dates_out):
            d = pd.Timestamp(dt).date()
            if d < start_ts:
                continue
            nav_v = float(nav_s.iloc[i]) if nav_s is not None else 1.0
            equity = nav_v * capital
            cash = float(cash_hist[i]) if i < len(cash_hist) else equity
            _add_snapshot(aid, {
                "date": d.isoformat(), "cash": cash,
                "market_value": max(0.0, equity - cash),
                "equity": equity, "pnl": equity - capital,
                "pnl_pct": (equity / capital - 1.0) if capital else 0.0,
            })
            n_snaps += 1

        for code, pos in positions.items():
            _set_position(aid, code, pos["shares"], pos["avg_cost"],
                          pos["updated_date"])

        n_filled = len(trades)
        n_rejected = len(rejects)
        _add_event(aid, exec_ts.date().isoformat(), "info",
                   f"因子策略回放完成：成交 {n_filled} 笔，拒单 {n_rejected} 笔，"
                   f"持仓 {len(positions)} 只，估值 {n_snaps} 条")
        _update_account_dates(aid, exec_ts.date().isoformat(),
                              exec_ts.date().isoformat())

    mv_display = 0.0
    for code, pos in positions.items():
        mv_display += pos["shares"] * _last_close(panel, exec_ts, code)
    return {
        **base, "processed": "ok", "rebalanced": bool(trades),
        "signal_date": None,
        "orders": n_filled + n_rejected, "filled": n_filled,
        "rejected": n_rejected,
        "cash": round(float(cash_hist[-1]) if cash_hist else capital, 2),
        "market_value": round(mv_display, 2),
        "message": "OK",
    }


def _run_one(
    acc: dict,
    panel: pd.DataFrame,
    codes_by_universe: dict[str, list[str]],
    exec_ts: pd.Timestamp,
    dry_run: bool,
    alpha_scores: pd.DataFrame | None = None,
) -> dict:
    aid = acc["id"]
    is_event = str(acc.get("strategy_type") or "factor") == "event"
    # 缺陷 GI：口径随读数走——每一条返回（含 error / dry-run）都带「这个账户跑的是哪套规则」。
    # 缺陷 GJ：事件腿对 5 个参照口径键**逐个**回答「有没有落点」，不再笼统写一条 note
    # （纪律 79：结构性不支持只能「显式不支持 + 随读数走」）。事件腿的现实是：
    #   · buffer_ratio / no_trade_band：无对应规则（候选域由策略 `on_bar` 决定）；
    #   · exclude_st：候选域是 `codes`（策略自己选），引擎侧没有可买集合过滤器；
    #   · adjust_corporate_actions / bench_basis_cash：`run_event_backtest` **有**这两个形参，
    #     所以它们是真生效的（下面 `_run_one_event` 会透传），不是 unsupported。
    if is_event:
        event_caliber = {
            "engine": "event_replay",
            "buffer_ratio": None,
            "no_trade_band": None,
            "exclude_st": None,
            # 缺陷 HF：事件腿候选域同样由策略决定，引擎侧没有板块过滤器。
            "board": None,
            "adjust_corporate_actions": bool(
                (acc.get("risk_config") or {}).get(
                    "adjust_corporate_actions",
                    DEFAULT_RISK["adjust_corporate_actions"])),
            "bench_basis_cash": str(
                (acc.get("risk_config") or {}).get(
                    "bench_basis_cash", DEFAULT_RISK["bench_basis_cash"])),
            "unsupported": {
                "buffer_ratio": "事件腿无免调带/缓冲位规则：候选域由策略决定",
                "no_trade_band": "事件腿无免调带/缓冲位规则：候选域由策略决定",
                "exclude_st": "事件腿候选域=传入 codes（策略自选），引擎侧无选股集合过滤器",
                "board": "事件腿候选域=传入 codes（策略自选），引擎侧无板块过滤器（缺陷 HF）",
            },
            "note": "事件腿：可买集合/调仓规则由策略代码决定，其余记账口径按 risk_config 生效",
        }
    else:
        event_caliber = risk_caliber(acc.get("risk_config"))
    base = {
        "account_id": aid, "name": acc["name"], "status": acc["status"],
        "caliber": event_caliber,
    }
    if acc["status"] != "active":
        return {**base, "processed": "skipped", "message": "账户已暂停"}
    if is_event:
        return _run_one_event(acc, panel, codes_by_universe, exec_ts,
                              dry_run, base)
    return _run_one_factor(acc, panel, codes_by_universe, exec_ts,
                           dry_run, base, alpha_scores=alpha_scores)


def _last_close(panel: pd.DataFrame, exec_ts: pd.Timestamp, code: str) -> float:
    sub = panel[(panel["code"] == code) & (panel["date"] <= exec_ts)]
    if sub.empty:
        return 0.0
    return float(sub["close"].iloc[-1])


# ---------- 组合展示 ----------

def enrich_positions(account_id: int, panel: pd.DataFrame) -> list[dict]:
    """持仓 + 最新收盘价 + 市值 + 盈亏。"""
    rows = account_positions(account_id)
    nm = _name_map()
    last = panel[panel["date"] == panel["date"].max()]
    px_map = dict(zip(last["code"].astype(str).str.zfill(6), last["close"]))
    out = []
    for r in rows:
        code = str(r["code"]).zfill(6)
        px = float(px_map.get(code, np.nan))
        mv = r["shares"] * px if np.isfinite(px) else 0.0
        cost = r["shares"] * r["avg_cost"]
        out.append({
            **r, "code": code, "name": nm.get(code, ""),
            "price": px if np.isfinite(px) else None,
            "market_value": mv, "cost": cost,
            "pnl": mv - cost if np.isfinite(px) else None,
        })
    return out


def account_summary(account_id: int, panel: pd.DataFrame) -> dict | None:
    acc = get_account(account_id)
    if acc is None:
        return None
    snaps = account_equity(account_id)
    eq = snaps[-1] if snaps else None
    pos = enrich_positions(account_id, panel)
    # 缺陷 OU：账户摘要此前没有任何「读数停在哪一天」的字段 ⇒ 一条停在 34 个交易日前的
    # 净值曲线与当天的曲线在 JSON 里同形。这里的尺子用**面板交易日历**（绝对时钟），
    # 与 `list_accounts` 的 `paper_snapshot_calendar`（相对同库其他账户）分工不同、
    # 各自在 `calendar_basis` 里报名。
    cal = ([] if panel is None or panel.empty
           else sorted({pd.Timestamp(d).date().isoformat()
                        for d in panel["date"].unique()}))
    staleness = account_staleness(acc, calendar=cal,
                                  basis="panel_trading_calendar")
    return {
        "account": acc,
        "latest": eq,
        "positions": pos,
        "n_orders": len(account_orders(account_id)),
        "n_trades": len(account_trades(account_id)),
        "staleness": staleness,
    }
