from __future__ import annotations

import pandas as pd

from fastapi import APIRouter, HTTPException
from backend.validation import StrictRequestModel

from backend import services
from core.ledger import (LedgerWriteError, add_deposit, add_transaction,
                         compute_equity, current_positions, load_deposits,
                         load_transactions)
from core.jsonutil import json_safe


router = APIRouter()

_EMPTY_PANEL_COLS = ["date", "open", "high", "low", "close", "turnover",
                     "amount", "code", "turn20", "am20", "volume"]


def _ledger_panel() -> pd.DataFrame:
    """账本估值只涉及持仓股票代码，按交易起始日前移 60 天拉取，避免全量面板。"""
    tx = load_transactions()
    dep = load_deposits()
    from core.instruments import normalize_code
    codes: set[str] = set()
    first = None
    if tx is not None and len(tx):
        codes |= {normalize_code(c) for c in tx["code"].astype(str)}
        first = pd.Timestamp(tx["date"].min())
    if dep is not None and len(dep):
        d = pd.Timestamp(dep["date"].min())
        first = d if first is None else min(first, d)
    if not codes:
        return pd.DataFrame(columns=_EMPTY_PANEL_COLS)
    start = (first - pd.Timedelta(days=60)).date().isoformat()
    return services.load_data(start=start, end=None, codes=sorted(codes),
                              need_panel=True, need_heavy=False)["panel"]


class TransactionRequest(StrictRequestModel):
    date: str
    code: str
    name: str = ""
    action: str
    shares: float
    price: float
    fee: float = 0.0
    note: str = ""


class DepositRequest(StrictRequestModel):
    date: str
    amount: float
    note: str = ""


@router.get("/transactions")
def transactions():
    nm = services.get_name_map()
    rows = json_safe(load_transactions().to_dict(orient="records"))
    for r in rows:
        if not r.get("name"):
            r["name"] = nm.get(str(r.get("code", "")), "")
    return rows


@router.post("/transactions")
def add_tx(req: TransactionRequest):
    """记一笔成交。**写失败必须返回错误**：修前无论 `add_transaction` 抛不抛都回
    `{"status":"ok"}`（缺陷 IZ / §1.36），前端于是把「没记上」当成功。"""
    try:
        add_transaction(req.date, req.code, req.name, req.action,
                        req.shares, req.price, req.fee, req.note)
    except LedgerWriteError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok"}


@router.get("/deposits")
def deposits():
    return json_safe(load_deposits().to_dict(orient="records"))


@router.post("/deposits")
def add_dep(req: DepositRequest):
    try:
        add_deposit(req.date, req.amount, req.note)
    except LedgerWriteError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok"}


@router.get("/equity")
def equity():
    panel = _ledger_panel()
    eq = compute_equity(panel)
    if eq.empty:
        return {"items": [], "summary": None}
    return {
        # 缺价（停牌/退市/面板切片不含该票）时 compute_equity 的 market_value 是
        # NaN ⇒ 修前 response 直接 500；数值一律走 json_safe，summary 走 _to_float。
        # 逐行 `to_dict` 必须紧贴 `json_safe(`（出口清洗结构锁只看上一行，
        # 列清单跨行时不要把 `.to_dict` 甩到第 3 行之外）。
        "items": json_safe(eq[["date", "cash", "market_value", "equity", "net_deposit",
                               "pnl", "pnl_pct", "n_unpriced"]].to_dict(orient="records")),
        "summary": {
            "latest_equity": services._to_float(eq["equity"].iloc[-1]),
            "cash": services._to_float(eq["cash"].iloc[-1]),
            "market_value": services._to_float(eq["market_value"].iloc[-1]),
            "pnl": services._to_float(eq["pnl"].iloc[-1]),
            "pnl_pct": services._to_float(eq["pnl_pct"].iloc[-1]),
            # pnl = equity - net_deposit（累计净流入）。修前 pnl 是
            # "equity - 首个估值日权益"，中途入金会被整笔读成盈利，
            # 把 net_deposit 一并下发，前端才能自证这条等式（缺陷 IA / §1.35）。
            "net_deposit": services._to_float(eq["net_deposit"].iloc[-1]),
            "n_unpriced": services._to_float(eq["n_unpriced"].iloc[-1]),
        },
    }


@router.get("/positions")
def positions():
    panel = _ledger_panel()
    pos = current_positions(panel)
    rows = services.clean_records(pos.to_dict(orient="records"))
    nm = services.get_name_map()
    for r in rows:
        if not r.get("name"):
            r["name"] = nm.get(str(r.get("code", "")), "")
    return rows
