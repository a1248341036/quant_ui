"""明细读取与写入。"""
from __future__ import annotations

import math
from datetime import datetime

import pandas as pd

from .storage import (
    _q, _ex, _ex_id, _json_state, _json_save, _json_next_id,
    _ensure_columns,
)
from .. import sqldb as pg
from .. import trading_config


# ---------- 明细读取 ----------

#: 明细派生列的唯一数值取值器（缺陷 JW，审记 §1.49）。
#:
#: 修前 `details.py` 里同一件事有四种写法：`account_orders_with_names` 判了
#: `sh is not None and px is not None`、`fills_by_order` 只判 `shares` 不判 `price`、
#: `account_trades_with_names` 一个都不判（`float(r["shares"]) * float(r["price"])`）、
#: `account_positions` 的 JSON 回退**过滤**用 `p.get("shares", 0)` 而**排序**用
#: `p["shares"]`。四种写法在「缺值 / NaN / 空串 / 非数字」上给出四个不同答案：
#: 订单页 `amount=None`、成交页直接抛 `TypeError`（接口 500）、持仓页 `KeyError`
#: 或 `-str` 抛 `TypeError`，而 `nan` 会一路写进 JSON 变成非法字面量 `NaN`。
#:
#: 纪律 463：**同一个派生量只许有一个取值器**——兄弟分支各写一套守卫，等价于没有守卫；
#: 判据是「把同一个缺值喂进去，所有分支回同一个答案」。
def _finite(v) -> float | None:
    """数值收口：`None` / 布尔 / 不可解析 / `±inf` / `NaN` 一律回 `None`。

    `0.0` 是合法读数，必须原样返回（纪律 403：缺省值不许往坏侧落，也不许把真 0
    折成缺测）。布尔不是读数（`True` 是 `int` 的子类，会静默变成 1 股）。
    """
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _shares_of(pos: dict) -> float:
    """持仓股数的唯一读取口径（过滤与排序共用；缺键/坏值 → 0.0）。"""
    f = _finite(pos.get("shares"))
    return 0.0 if f is None else f


def account_orders(account_id: int) -> list[dict]:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_orders WHERE account_id=%s"
                    " ORDER BY exec_date DESC, id", (int(account_id),))
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    return [o for o in state.get("orders", []) if o.get("account_id") == account_id]


def account_trades(account_id: int) -> list[dict]:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_trades WHERE account_id=%s"
                    " ORDER BY exec_date DESC, id", (int(account_id),))
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    return [t for t in state.get("trades", []) if t.get("account_id") == account_id]


def account_positions(account_id: int) -> list[dict]:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_positions WHERE account_id=%s"
                    " ORDER BY shares DESC", (int(account_id),))
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    return sorted(
        [p for p in state.get("positions", {}).get(str(account_id), {}).values()
         if _shares_of(p) > 0], key=lambda p: -_shares_of(p))


def account_equity(account_id: int) -> list[dict]:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_equity_snapshots WHERE account_id=%s"
                    " ORDER BY date", (int(account_id),))
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    snaps = state.get("snapshots", {}).get(str(account_id), {})
    return [snaps[k] for k in sorted(snaps)]


def account_events(account_id: int) -> list[dict]:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_events WHERE account_id=%s"
                    " ORDER BY date DESC, id DESC", (int(account_id),))
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    return [e for e in state.get("events", []) if e.get("account_id") == account_id]


def _amount_of(shares, price, *, require_positive: bool = False) -> float | None:
    """`股数 × 价格` 的唯一算法（订单页与成交页共用）。

    任一侧缺测 ⇒ `None`，不是 `0`：`0` 元成交额是「真的没成交额」，缺测是「不知道」，
    两者在页面上长得一样但含义相反（纪律 403 的同族）。订单页额外要求 `shares > 0`
    ——历史订单里被拒的 `shares=0` 行不该算出 0 元成交额。
    """
    s = _finite(shares)
    p = _finite(price)
    if s is None or p is None:
        return None
    if require_positive and s <= 0:
        return None
    return s * p


def account_orders_with_names(account_id: int) -> list[dict]:
    rows = account_orders(account_id)
    # 历史订单在 shares 列加入前生成，用成交表按 order_id 回填股数/金额
    fills_by_order: dict[int, dict] = {}
    try:
        for tr in account_trades(account_id):
            oid = tr.get("order_id")
            sh = _finite(tr.get("shares"))
            px = _finite(tr.get("price"))
            # 修前只判 `shares` 不判 `price`，`price` 缺测时 `float(None)` 抛异常，
            # 外层 `except: fills_by_order = {}` 把**已经回填好的那些**一起丢掉。
            if oid is not None and sh is not None and px is not None:
                fills_by_order[int(oid)] = {"shares": sh, "price": px}
    except Exception as exc:
        print(f"[paper] 订单股数回填中断：{type(exc).__name__}: {exc}"
              f"（已回填 {len(fills_by_order)} 条，其余订单 amount 为空）", flush=True)
    nm = _name_map()
    for r in rows:
        r["name"] = nm.get(str(r.get("code", "")), "")
        sh = r.get("shares")
        px = r.get("fill_price")
        if (_finite(sh) is None or _finite(px) is None) and r.get("status") == "filled":
            fb = fills_by_order.get(int(r["id"])) if r.get("id") is not None else None
            if fb:
                sh, px = fb["shares"], fb["price"]
                r["shares"] = sh
                r["fill_price"] = px
        r["amount"] = _amount_of(sh, px, require_positive=True)
    return rows


def account_trades_with_names(account_id: int) -> list[dict]:
    rows = account_trades(account_id)
    nm = _name_map()
    for r in rows:
        r["name"] = nm.get(str(r.get("code", "")), "")
        # 修前是 `float(r["shares"]) * float(r["price"])`：`None` ⇒ TypeError（接口 500），
        # `nan` ⇒ 金额写成 `nan`，JSON 里变成非法字面量 `NaN`。
        r["amount"] = _amount_of(r.get("shares"), r.get("price"))
    return rows


def _name_map() -> dict[str, str]:
    """`代码 → 产品名`（订单/成交明细的 `name` 列）。

    修前三处病（缺陷 JW）：①`load_universe` / `load_tech` 没有独立 try，任一失败就
    跳进最外层 `except: return {}`，**把已经建好的部分一起丢掉**（名字整列为空）；
    ②所有失败路径**没有一行日志**，页面上「名字全空」与「这些代码本来就没名字」
    完全同形；③ETF/基金两个加载器各自 `except: continue`，与①②的不对称没人解释。

    现在的规矩：**局部失败局部降级 + 降级必须可见**（纪律 462）——每个池单独 try，
    其余池照常合入；失败打一行带池名的中文告警；四个池全空时额外打一行「整列为空」。
    """
    try:
        from ..data import load_etf, load_fund, load_tech, load_universe
    except Exception as exc:  # 只有 import 本身坏了才走这里
        print(f"[paper] 代码名映射不可用（数据层导入失败）："
              f"{type(exc).__name__}: {exc}", flush=True)
        return {}
    m: dict[str, str] = {}
    loaded = 0
    # (池名, 加载器, 是否覆盖已有键)
    # ETF/场外基金代码与股票池不重叠，后写覆盖保证模拟盘显示正确的产品名
    for pool, loader, overwrite in (("股票池", load_universe, False),
                                    ("行业池", load_tech, False),
                                    ("ETF", load_etf, True),
                                    ("场外基金", load_fund, True)):
        try:
            df = loader()
        except Exception as exc:
            print(f"[paper] 代码名映射缺 {pool}：{type(exc).__name__}: {exc}"
                  f"（该池的明细 name 列为空，其余池照常）", flush=True)
            continue
        if "code" not in df or "name" not in df:
            print(f"[paper] 代码名映射缺 {pool}：返回的列里没有 code/name"
                  f"（实际列：{list(df.columns)[:8]}）", flush=True)
            continue
        for c, n in zip(df["code"], df["name"]):
            c = str(c).zfill(6)
            if n and not pd.isna(n):
                if overwrite:
                    m[c] = str(n)
                else:
                    m.setdefault(c, str(n))
        loaded += 1
    if not m:
        print(f"[paper] 代码名映射为空（{loaded}/4 个池加载成功但一行 code/name 都没取到）"
              f"⇒ 明细表 name 列整列为空", flush=True)
    return m


# ---------- 写入明细 ----------
#
# 写失败不许换介质（缺陷 OV，审记 §2）。修前四处写路径（订单/成交/持仓/估值）都是
# 「pg 已配置但 INSERT 失败 ⇒ 打一行 print + 把记录写进 JSON」；而四处读路径只在
# **SQL 读失败**时才回落 JSON ⇒ 那条被改道写进 JSON 的记录，SQL 读得通、页面上永远
# 看不见：订单凭空消失、估值曲线断点、持仓与净值对不上，唯一的痕迹是一行 print
# （而且文案还写着「SQLite」，实际是 pg）。
#
# 更坏的是它把「存储层坏了」伪装成「今天没成交」——账户停在旧曲线上，`status` 仍是
# `active`。纪律 389：写失败不许换介质；换个地方存下去，等于用一个读不到的地方冒充成功。
#
# 现在的规矩：`pg.configured()` 时写失败就是真失败 ⇒ 先把上下文（表名/account/日期/
# 异常）best-effort 记成一条 `error` 事件（`_add_event` 自己的 DB→JSON 降级是既有行为），
# 然后抛 `PaperWriteError`，由上层整段回滚。JSON 只在 `not pg.configured()`（本地 JSON
# 模式）时写——那是另一套存储，不是降级。


class PaperWriteError(RuntimeError):
    """明细写库失败。带上表名/account/日期，供上层整段回滚并如实报错。"""

    def __init__(self, table: str, account_id, date, original: BaseException):
        self.table = table
        self.account_id = account_id
        self.date = None if date is None else str(date)[:10]
        self.original = original
        super().__init__(
            f"paper 明细写库失败: table={table} account_id={account_id} "
            f"date={self.date} error={type(original).__name__}: {original}")


def _fail_write(table: str, account_id, date, exc: BaseException):
    """记一条带上下文的 error 事件，然后抛出——绝不改落 JSON。"""
    err = PaperWriteError(table, account_id, date, exc)
    print(f"[paper] {err}（不再改落 JSON：读侧只在 SQL 读失败时才看 JSON）", flush=True)
    try:
        _add_event(account_id, err.date or "", "error", str(err)[:2000])
    except Exception:  # 事件本身也写不动时不再掩盖原始错误
        pass
    raise err


def _add_order(account_id: int, order: dict) -> int:
    if pg.configured():
        try:
            return _ex_id(
                "INSERT INTO paper_orders"
                "(account_id, code, side, target_pct, signal_date, exec_date,"
                " status, shares, fill_price, fee, reject_reason)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                (account_id, order["code"], order["side"],
                 order.get("target_pct"), order["signal_date"], order["exec_date"],
                 order["status"], order.get("shares"), order.get("fill_price"),
                 order.get("fee", 0),
                 order.get("reject_reason")),
            )
        except Exception as exc:
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                return 0  # 幂等：重复订单直接忽略
            _fail_write("paper_orders", account_id,
                        order.get("exec_date") or order.get("signal_date"), exc)
    state = _json_state()
    oid = _json_next_id(state, "orders")
    order = dict(order)
    order["id"] = oid
    order["account_id"] = account_id
    order["created_at"] = datetime.now().isoformat()
    state.setdefault("orders", []).append(order)
    _json_save(state)
    return oid


def _add_trade(account_id: int, trade: dict) -> None:
    if pg.configured():
        try:
            _ex("INSERT INTO paper_trades"
                "(account_id, order_id, exec_date, code, side, shares, price, fee, note)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (account_id, trade.get("order_id"), trade["exec_date"],
                 trade["code"], trade["side"], float(trade["shares"]),
                 float(trade["price"]), float(trade.get("fee", 0)),
                 trade.get("note")))
            return
        except Exception as exc:
            _fail_write("paper_trades", account_id, trade.get("exec_date"), exc)
    state = _json_state()
    trade = dict(trade)
    trade["id"] = _json_next_id(state, "trades")
    trade["account_id"] = account_id
    state.setdefault("trades", []).append(trade)
    _json_save(state)


def _set_position(account_id: int, code: str, shares: float,
                  avg_cost: float, date: str) -> None:
    if pg.configured():
        try:
            if shares <= 1e-6:
                _ex("DELETE FROM paper_positions WHERE account_id=%s AND code=%s",
                    (account_id, code))
            else:
                _ex("INSERT INTO paper_positions"
                    "(account_id, code, shares, avg_cost, updated_date)"
                    " VALUES (%s,%s,%s,%s,%s)"
                    " ON CONFLICT (account_id, code)"
                    " DO UPDATE SET shares=EXCLUDED.shares,"
                    " avg_cost=EXCLUDED.avg_cost, updated_date=EXCLUDED.updated_date",
                    (account_id, code, float(shares), float(avg_cost), date))
            return
        except Exception as exc:
            _fail_write("paper_positions", account_id, date, exc)
    state = _json_state()
    pos = state.setdefault("positions", {}).setdefault(str(account_id), {})
    if shares <= 1e-6:
        pos.pop(code, None)
    else:
        pos[code] = {"account_id": account_id, "code": code, "shares": float(shares),
                     "avg_cost": float(avg_cost), "updated_date": date}
    _json_save(state)


def _load_positions(account_id: int) -> dict[str, dict]:
    rows = account_positions(account_id)
    return {str(r["code"]).zfill(6): r for r in rows}


def _add_snapshot(account_id: int, snap: dict) -> None:
    if pg.configured():
        try:
            _ex("INSERT INTO paper_equity_snapshots"
                "(account_id, date, cash, market_value, equity, pnl, pnl_pct)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s)"
                " ON CONFLICT (account_id, date)"
                " DO UPDATE SET cash=EXCLUDED.cash, market_value=EXCLUDED.market_value,"
                " equity=EXCLUDED.equity, pnl=EXCLUDED.pnl, pnl_pct=EXCLUDED.pnl_pct",
                (account_id, snap["date"], float(snap["cash"]),
                 float(snap["market_value"]), float(snap["equity"]),
                 float(snap["pnl"]), float(snap["pnl_pct"])))
            return
        except Exception as exc:
            _fail_write("paper_equity_snapshots", account_id, snap.get("date"), exc)
    state = _json_state()
    snaps = state.setdefault("snapshots", {}).setdefault(str(account_id), {})
    snaps[str(snap["date"])] = dict(snap)
    _json_save(state)


def _add_event(account_id: int, date: str, level: str, msg: str) -> None:
    if pg.configured():
        try:
            _ex("INSERT INTO paper_events (account_id, date, level, msg)"
                " VALUES (%s,%s,%s,%s)",
                (account_id, date, level, msg[:2000]))
            return
        except Exception as exc:
            print(f"[paper] SQLite 事件写入失败: {exc}", flush=True)
    state = _json_state()
    ev = {"id": _json_next_id(state, "events"), "account_id": account_id,
          "date": date, "level": level, "msg": msg[:2000],
          "created_at": datetime.now().isoformat()}
    state.setdefault("events", []).append(ev)
    _json_save(state)


def _update_account_dates(account_id: int, processed: str | None,
                          rebalance: str | None) -> None:
    if pg.configured():
        try:
            _ex("UPDATE paper_accounts SET last_processed_date=%s,"
                " last_rebalance_date=%s WHERE id=%s",
                (processed, rebalance, account_id))
            return
        except Exception as exc:
            print(f"[paper] SQLite 账户日期更新失败: {exc}", flush=True)
    state = _json_state()
    acc = state["accounts"].get(str(account_id))
    if acc is not None:
        acc["last_processed_date"] = processed
        acc["last_rebalance_date"] = rebalance
        _json_save(state)


# ---------- 滞后读数（缺陷 OU） ----------
#
# 模拟盘账户的 `status` 只有 `active/paused` 两态，而**回放失败不会改状态**：账户停在
# 34 个交易日前的净值曲线上，页面照样给它标 `active`（真实语料：账户 6「模拟盘A」
# 最后估值 2026-10-26，其余三个账户 2026-12-11）。读数本身早就存在（`last_processed_date`
# / `paper_equity_snapshots`），只是**从来没有一个地方把它与「最近交易日」相减**。
#
# 纪律 388：裁决必须随身携带尺子——所以这里不返回一个裸布尔，而是连同
# `asof`（尺子的最近交易日）、`calendar_basis`（这把尺子是什么）、`threshold_days`
# 一起下发；三个键形状恒定的状态下，读侧不用猜这一格是 0 还是「没测到」。

_STALE_BASIS_SNAPSHOT = "paper_snapshot_calendar"
_STALE_BASIS_PANEL = "panel_trading_calendar"


def snapshot_last_dates() -> dict[int, str]:
    """每个账户最近一条估值日 {account_id: 'YYYY-MM-DD'}（只读）。"""
    out: dict[int, str] = {}
    if pg.configured():
        try:
            df = _q("SELECT account_id, MAX(date) AS d FROM paper_equity_snapshots"
                    " GROUP BY account_id")
            for r in df.to_dict(orient="records"):
                if r.get("d") is None:
                    continue
                out[int(r["account_id"])] = str(r["d"])[:10]
            return out
        except Exception as exc:
            print(f"[paper] 估值日读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    for aid, snaps in (state.get("snapshots") or {}).items():
        if snaps:
            try:
                out[int(aid)] = max(str(d)[:10] for d in snaps)
            except (TypeError, ValueError):
                continue
    return out


def snapshot_calendar() -> list[str]:
    """本库所有账户估值日的并集（升序）——「相对别的账户我落后多少」的尺子。

    它有一个**已知盲区**：整库一起停（调度器挂了、面板没更新）时这条尺子也停在原地，
    所有账户都会读成 0 天。所以 `account_summary` 另用面板交易日历做尺子
    （`calendar_basis=panel_trading_calendar`），两个尺子各自在字段里报名字。
    """
    dates: set[str] = set()
    if pg.configured():
        try:
            df = _q("SELECT DISTINCT date FROM paper_equity_snapshots")
            dates = {str(x)[:10] for x in df["date"].tolist() if x is not None}
        except Exception as exc:
            print(f"[paper] 估值日历读取失败，回退 JSON: {exc}", flush=True)
    if not dates:
        state = _json_state()
        for snaps in (state.get("snapshots") or {}).values():
            dates |= {str(d)[:10] for d in (snaps or {})}
    return sorted(d for d in dates if d)


def account_staleness(account: dict,
                      calendar: list[str] | None = None,
                      last_dates: dict[int, str] | None = None,
                      basis: str = _STALE_BASIS_SNAPSHOT) -> dict:
    """账户「读数停在哪一天、落后多少」的三态读数。

    返回键形状恒定：

    - ``last_snapshot`` / ``last_processed`` / ``asof``：三把日期，读不到是 ``None``；
    - ``days_behind``：``asof`` 之后该账户缺的交易日数（``int``）或 ``None``（测不到）；
    - ``stale``：``True`` 落后超过阈值 / ``False`` 在阈值内 / ``None`` 不可判读；
    - ``threshold_days`` / ``calendar_basis`` / ``staleness_note``：尺子与理由。

    ``stale=None`` 的三种来源必须能分辨（纪律 373）：没有估值记录、没有日历、
    账户本身已暂停（暂停账户的滞后不是异常，`days_behind` 照样给出供人肉看）。
    """
    aid = int(account.get("id"))
    cal = sorted({str(d)[:10] for d in (calendar if calendar is not None
                                        else snapshot_calendar()) if d})
    asof = cal[-1] if cal else None
    last = (last_dates.get(aid) if last_dates is not None
            else snapshot_last_dates().get(aid))
    rec: dict = {
        "last_snapshot": last,
        "last_processed": (str(account["last_processed_date"])[:10]
                           if account.get("last_processed_date") else None),
        "asof": asof,
        "calendar_basis": basis,
        "threshold_days": int(trading_config.PAPER_STALE_TRADING_DAYS),
        "days_behind": None,
        "stale": None,
        "staleness_note": None,
    }
    if last is None:
        rec["staleness_note"] = "无估值记录，滞后不可测"
        return rec
    if asof is None:
        rec["staleness_note"] = "无交易日历，滞后不可测"
        return rec
    behind = sum(1 for d in cal if d > last)
    rec["days_behind"] = behind
    status = str(account.get("status") or "")
    if status != "active":
        rec["staleness_note"] = f"账户已{('暂停' if status == 'paused' else status)}，滞后不判读"
        return rec
    rec["stale"] = bool(behind > rec["threshold_days"])
    if rec["stale"]:
        rec["staleness_note"] = (
            f"读数停在 {last}，落后 {behind} 个交易日（阈值 {rec['threshold_days']}）")
    return rec
