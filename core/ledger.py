from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .atomicio import atomic_write_text
from . import sqldb as pg
from .store import DATA_DIR


ACCOUNT_DIR = DATA_DIR / "account"
TRANSACTIONS_FILE = ACCOUNT_DIR / "transactions.csv"
DEPOSITS_FILE = ACCOUNT_DIR / "deposits.csv"

_migrated = False


def _atomic_write_csv(target: Path, df: pd.DataFrame) -> None:
    """原子写入 CSV（newline='' 避免Windows双换行）。"""
    import io
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    atomic_write_text(target, buf.getvalue())


def _load_transactions_csv() -> pd.DataFrame:
    if not TRANSACTIONS_FILE.exists():
        return pd.DataFrame(columns=["date", "code", "name", "action",
                                     "shares", "price", "fee", "note"])
    df = pd.read_csv(TRANSACTIONS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df.sort_values("date").reset_index(drop=True)


def _load_deposits_csv() -> pd.DataFrame:
    if not DEPOSITS_FILE.exists():
        return pd.DataFrame(columns=["date", "amount", "note"])
    df = pd.read_csv(DEPOSITS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def migrate_legacy_csv() -> None:
    """一次性把旧 CSV 账本迁入 PG（PG 表为空且 CSV 有数据时执行）。"""
    global _migrated
    if _migrated or not pg.configured():
        return
    try:
        with pg.get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM ledger_transactions")
            tx_n = int(cur.fetchone()[0])
            cur.execute("SELECT count(*) FROM ledger_deposits")
            dep_n = int(cur.fetchone()[0])
            if tx_n == 0 and TRANSACTIONS_FILE.exists():
                df = _load_transactions_csv()
                if len(df):
                    for _, r in df.iterrows():
                        note = r.get("note", "")
                        if isinstance(note, float) and np.isnan(note):
                            note = ""
                        cur.execute(
                            "INSERT INTO ledger_transactions"
                            "(date, code, name, action, shares, price, fee, note)"
                            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                            (r["date"].date(), str(r["code"]).zfill(6), r.get("name", ""),
                             r["action"], float(r["shares"]), float(r["price"]),
                             float(r.get("fee", 0) or 0), note),
                        )
            if dep_n == 0 and DEPOSITS_FILE.exists():
                df = _load_deposits_csv()
                if len(df):
                    for _, r in df.iterrows():
                        note = r.get("note", "")
                        if isinstance(note, float) and np.isnan(note):
                            note = ""
                        cur.execute(
                            "INSERT INTO ledger_deposits (date, amount, note)"
                            " VALUES (%s,%s,%s)",
                            (r["date"].date(), float(r["amount"]), note),
                        )
        _migrated = True
    except Exception as exc:  # 迁移失败不阻断后续
        print(f"[ledger] CSV->PG 迁移失败: {exc}", flush=True)


def load_transactions() -> pd.DataFrame:
    migrate_legacy_csv()
    if pg.configured():
        try:
            df = pg.query_df(
                "SELECT date, code, name, action, shares, price, fee, note"
                " FROM ledger_transactions ORDER BY date, id")
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                df["code"] = df["code"].astype(str).str.zfill(6)
                return df.reset_index(drop=True)
        except Exception as exc:
            print(f"[ledger] PG 读取失败，回退 CSV: {exc}", flush=True)
    return _load_transactions_csv()


def add_transaction(date, code, name, action, shares, price, fee=0.0, note="") -> None:
    migrate_legacy_csv()
    if pg.configured():
        try:
            with pg.get_conn() as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ledger_transactions"
                    "(date, code, name, action, shares, price, fee, note)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    (pd.Timestamp(date).date(), str(code).zfill(6), name, action,
                     float(shares), float(price), float(fee), note),
                )
            return
        except Exception as exc:
            print(f"[ledger] PG 写入失败，回退 CSV: {exc}", flush=True)
    df = _load_transactions_csv()
    row = pd.DataFrame([{
        "date": pd.Timestamp(date), "code": str(code).zfill(6), "name": name,
        "action": action, "shares": float(shares), "price": float(price),
        "fee": float(fee), "note": note,
    }])
    _atomic_write_csv(TRANSACTIONS_FILE, pd.concat([df, row], ignore_index=True))


def load_deposits() -> pd.DataFrame:
    migrate_legacy_csv()
    if pg.configured():
        try:
            df = pg.query_df(
                "SELECT date, amount, note FROM ledger_deposits ORDER BY date, id")
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                return df.reset_index(drop=True)
        except Exception as exc:
            print(f"[ledger] PG 读取失败，回退 CSV: {exc}", flush=True)
    return _load_deposits_csv()


def add_deposit(date, amount, note="") -> None:
    migrate_legacy_csv()
    if pg.configured():
        try:
            with pg.get_conn() as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ledger_deposits (date, amount, note)"
                    " VALUES (%s,%s,%s)",
                    (pd.Timestamp(date).date(), float(amount), note),
                )
            return
        except Exception as exc:
            print(f"[ledger] PG 写入失败，回退 CSV: {exc}", flush=True)
    df = _load_deposits_csv()
    row = pd.DataFrame([{
        "date": pd.Timestamp(date), "amount": float(amount), "note": note,
    }])
    _atomic_write_csv(DEPOSITS_FILE, pd.concat([df, row], ignore_index=True))


_EPS_SHARES = 1e-6
_TX_ACTIONS = ("buy", "sell")
_WARN_SAMPLE = 5
_EQUITY_COLS = ["date", "cash", "market_value", "equity",
                "net_deposit", "pnl", "pnl_pct", "n_unpriced"]
_POSITION_COLS = ["code", "name", "shares", "avg_cost", "price",
                  "market_value", "cost", "pnl", "pnl_pct"]


def _warn_ledger(msgs: list[str], tag: str) -> None:
    """账本降级一律可见（纪律 427）：不阻断接口，但必须留下日志行。

    修前这几类情况（方向写错 / 超卖 / 缺价 / 日期带时刻）全部静默，
    唯一能看到的是「净值曲线不对」，而线本身是自洽的，查不出来。
    """
    if not msgs:
        return
    for m in msgs[:_WARN_SAMPLE]:
        print(f"[ledger] {tag} {m}", flush=True)
    if len(msgs) > _WARN_SAMPLE:
        print(f"[ledger] {tag} 另有 {len(msgs) - _WARN_SAMPLE} 条同类告警未列出",
              flush=True)


def _num(value, default: float = 0.0) -> float:
    """CSV 手工编辑后 `fee` 可能是空串/NaN/`'-'` ⇒ 当 0 处理，不要污染整条现金链。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _day_key(value) -> pd.Timestamp:
    """流水/入金日期一律规整到「日」（缺陷 IA / §1.35）。

    估值侧的 `dates` 取自面板 `close.index`（恒为 00:00），而流水日期可能是
    `2026-08-16 15:00:00`（前端传 datetime、CSV 手工编辑、`add_transaction`
    直接收到带时刻的 Timestamp）⇒ 修前 `tx_by_date.get(d)` 整天查不到，
    整笔成交静默消失：现金不减、持仓不建、净值一条直线。
    实测同一笔 1000 股买入：00:00 成交 cash 9995 / mv 10000；15:00 成交
    cash 20000 / mv 0，且零告警。
    """
    return pd.Timestamp(value).normalize()


def _apply_tx(holdings: dict[str, dict], cash: float, row, warn: list[str]) -> float:
    """单笔流水记账 —— `compute_equity` 与 `current_positions` 共用这一条记账链。

    规则（两处必须一致，否则「账户盈亏」与「持仓盈亏」是两套账）：

    * 方向按 `lower().strip()` 归一，只认 `buy` / `sell`：`"BUY"` / `" Sell "`
      现在被正确记账；而 `"买入"` / `"B"` / 空串一律不记账并告警。修前
      `if action == "buy"` 之外的一切都走卖出分支 —— 大写 `"BUY"` 会变成
      「卖出 1000 股」：现金反向增加 +9995、持仓变负、市值归零，全程零告警。
    * 卖出超过持仓 ⇒ 截到持仓量并告警（修前凭空生成现金：持 1000 股卖 5000 股，
      现金 +50500，无任何提示）。
    * 数量非正 ⇒ 跳过并告警。
    * `cost` 恒为**含费成本**（买入累加 `shares*price+fee`，卖出按比例摊销），
      于是 `market_value - Σcost` 与 `equity - 累计净流入` 是同一个盈亏口径
      （修前 positions 的 cost 减掉了 fee、pnl 不含费，与 equity 差一个累计费用）。
    """
    code = str(row["code"]).zfill(6)
    action = str(row["action"]).strip().lower()
    price = _num(row["price"])
    fee = _num(row.get("fee", 0.0))
    shares = _num(row["shares"])
    if action not in _TX_ACTIONS:
        warn.append(f"方向非法 action={row['action']!r}（code={code}），本笔未记账")
        return cash
    if shares <= 0:
        warn.append(f"数量非正 shares={shares:g}（code={code}），本笔未记账")
        return cash

    h = holdings.setdefault(code, {"shares": 0.0, "cost": 0.0})
    if action == "buy":
        cash -= shares * price + fee
        h["shares"] += shares
        h["cost"] += shares * price + fee
        return cash

    held = h["shares"]
    if shares > held + _EPS_SHARES:
        warn.append(f"卖出超过持仓（code={code} 持有 {held:g} / 卖出 {shares:g}），"
                    f"按 {max(held, 0.0):g} 股记账")
        shares = max(held, 0.0)
        if shares <= 0:
            return cash
    ratio = shares / held
    h["cost"] -= h["cost"] * ratio
    h["shares"] = held - shares
    if h["shares"] <= _EPS_SHARES:
        h["shares"] = 0.0
        h["cost"] = 0.0
    return cash + shares * price - fee


def _group_by_day(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    if frame.empty:
        return {}
    keyed = frame.assign(_day=frame["date"].map(_day_key))
    return {k: g for k, g in keyed.groupby("_day")}


def compute_equity(panel: pd.DataFrame,
                   transactions: pd.DataFrame | None = None,
                   deposits: pd.DataFrame | None = None) -> pd.DataFrame:
    """按交易流水逐日估值，返回 equity 明细。

    约定：交易按当日收盘价成交，用于估值和盈亏展示。

    盈亏口径（缺陷 IA / §1.35）：`pnl = equity - net_deposit`（累计净流入），
    `pnl_pct = pnl / net_deposit`。修前是 `equity - equity.iloc[0]` ——
    出现在首个估值日之后的任何一笔入金都被整笔读成盈利：实测首日入金 2 万、
    中途再入 1 万，末值 `pnl` 印 **+10745**（真实 +740，差额正好 10005）、
    `pnl_pct` 从 0.25% 跳到 **53.74%**，而账户一分钱没赚。

    `n_unpriced` 记当日「有持仓但面板里查不到收盘价」的名数（市值按 0 计）。
    修前这类持仓直接不入市值、且不告警：**一次缺价就凭空少一块净资产**。
    """
    transactions = load_transactions() if transactions is None else transactions
    deposits = load_deposits() if deposits is None else deposits
    if transactions.empty and deposits.empty:
        return pd.DataFrame(columns=_EQUITY_COLS)

    close = panel.pivot_table(index="date", columns="code", values="close",
                              aggfunc="last").sort_index()
    all_dates = close.index
    if transactions.empty:
        first = _day_key(deposits["date"].min())
    else:
        first = min(_day_key(deposits["date"].min()) if not deposits.empty else all_dates[0],
                    _day_key(transactions["date"].min()))
    dates = all_dates[all_dates >= first]
    if len(dates) == 0:
        # 出入金日期晚于面板数据范围：返回完整空表，避免下游取列报错
        return pd.DataFrame(columns=_EQUITY_COLS)
    close = close.reindex(dates).ffill()

    tx_by_date = _group_by_day(transactions)
    dep_by_date = _group_by_day(deposits)

    holdings: dict[str, dict] = {}
    cash = 0.0
    net_deposit = 0.0
    warn: list[str] = []
    rows = []
    for d in dates:
        dep = dep_by_date.get(_day_key(d))
        if dep is not None:
            amount = _num(dep["amount"].sum())
            cash += amount
            net_deposit += amount
        tx = tx_by_date.get(_day_key(d))
        if tx is not None:
            for _, t in tx.iterrows():
                cash = _apply_tx(holdings, cash, t, warn)

        mv = 0.0
        unpriced = 0
        for code, h in holdings.items():
            if h["shares"] <= _EPS_SHARES:
                continue
            px = close.loc[d, code] if code in close.columns else np.nan
            if np.isnan(px):
                unpriced += 1
                warn.append(f"{pd.Timestamp(d).date()} 持仓 {code} 无收盘价"
                            f"（{h['shares']:g} 股按 0 计市值）")
                continue
            mv += h["shares"] * float(px)
        rows.append({"date": d, "cash": cash, "market_value": mv,
                     "equity": cash + mv, "net_deposit": net_deposit,
                     "n_unpriced": unpriced})

    out = pd.DataFrame(rows)
    out["pnl"] = out["equity"] - out["net_deposit"]
    base = out["net_deposit"].where(out["net_deposit"] > 0)
    out["pnl_pct"] = out["pnl"] / base
    _warn_ledger(warn, "估值")
    return out[_EQUITY_COLS]


def current_positions(panel: pd.DataFrame,
                      transactions: pd.DataFrame | None = None) -> pd.DataFrame:
    """当前持仓（**含费**摊薄成本）。

    成本口径（缺陷 IA / §1.35）：`cost` 是含费成本、`pnl = market_value - cost`，
    与 `compute_equity` 的 `equity - 净流入` 同源。修前 `cost` 减掉了累计费用、
    `pnl` 不含费 ⇒ 同一账户两个页面差一个累计费用（实测两笔各 5 元手续费时
    positions 印 **+750**、equity 印 **+740**，谁也不报错）。
    """
    transactions = load_transactions() if transactions is None else transactions
    if transactions.empty:
        return pd.DataFrame(columns=_POSITION_COLS)
    close = panel.pivot_table(index="date", columns="code", values="close",
                              aggfunc="last").sort_index()
    last_px = close.iloc[-1]

    holdings: dict[str, dict] = {}
    warn: list[str] = []
    for _, t in transactions.iterrows():
        _apply_tx(holdings, 0.0, t, warn)

    rows = []
    for code, h in holdings.items():
        if h["shares"] <= _EPS_SHARES:
            continue
        px = last_px.get(code, np.nan) if code in last_px.index else np.nan
        cost_total = h["cost"]
        avg_cost = cost_total / h["shares"] if h["shares"] else np.nan
        mv = h["shares"] * px if not np.isnan(px) else np.nan
        pnl = mv - cost_total if not np.isnan(mv) else np.nan
        if np.isnan(px):
            warn.append(f"持仓 {code} 无收盘价（{h['shares']:g} 股），市值/盈亏留空")
        rows.append({
            "code": code, "name": "",
            "shares": h["shares"], "avg_cost": avg_cost, "price": px,
            "market_value": mv, "cost": cost_total, "pnl": pnl,
            "pnl_pct": pnl / cost_total if cost_total else np.nan,
        })

    names = dict(zip(transactions["code"], transactions["name"]))
    for r in rows:
        r["name"] = names.get(r["code"], "")
    _warn_ledger(warn, "持仓")
    return pd.DataFrame(rows, columns=_POSITION_COLS)
