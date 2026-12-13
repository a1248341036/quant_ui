"""账户管理 CRUD。"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from .storage import (
    _q, _ex, _ex_id, _json_state, _json_save, _acc_row,
    _ensure_columns, DEFAULT_RISK, NEW_ACCOUNT_RISK_CALIBER, PAPER_DIR,
)
from ..store import TECH_UNIVERSE, normalize_universe
from .. import sqldb as pg


# 缺陷 JV：AlphaAgent 因子账户能用的因子库，与 `alphaagent_service.get_factor_detail`
# 的 `library` 参数同域。建户校验与运行侧读取共用这两个常量（纪律：可枚举的取值只有
# 一处真源），否则「建户时写 candidate、运行时可被改成别的」这类漂移无人发现。
ALPHA_LIBRARIES: tuple[str, ...] = ("candidate", "production")
ALPHA_DEFAULT_LIBRARY = "candidate"


def create_account(
    name: str,
    strategy_name: str,
    factor: str,
    ascending: bool,
    universe: str = TECH_UNIVERSE,
    capital: float = 100000.0,
    top_n: int = 3,
    freq: str = "monthly",
    risk_config: dict | None = None,
    strategy_type: str = "factor",
    module: str | None = None,
    event_strategy: str | None = None,
    start_date: str | None = None,
    alpha_library: str | None = None,
) -> dict:
    if not name.strip():
        raise ValueError("账户名称不能为空")
    universe = normalize_universe(universe)
    if freq not in ("daily", "weekly", "monthly", "semiannual"):
        raise ValueError("freq 仅支持 daily/weekly/monthly/semiannual")
    # 缺陷 JV：`alpha` 必须在白名单里。API 的 `POST /api/paper/accounts` 早在
    # `a350e8c3` 就支持「AlphaAgent 因子驱动账户」，白名单是 `9c3fe758` 后加的
    # ⇒ 后加的校验打死了既有功能：前端 `Paper.vue` 的 alpha 分支选完因子必然报
    # 「strategy_type 仅支持 factor/event」。
    if strategy_type not in ("factor", "event", "alpha"):
        raise ValueError("strategy_type 仅支持 factor/event/alpha")
    if strategy_type == "event" and (not module or not event_strategy):
        raise ValueError("事件策略账户需要 module 与 event_strategy")
    # alpha 账户的 `factor` 列存的是因子库 id（不是引擎内置因子名），运行时由路由层
    # 用 DSL 求值成 date×code 矩阵当外部分数喂给引擎；`alpha_library` 记它取自哪个库
    # ——两个库是分开的，同名 id 可以同时存在，不记就永远只能读 candidate。
    if strategy_type == "alpha":
        if not factor:
            raise ValueError("AlphaAgent 因子账户需要 factor（因子库 id）")
        alpha_library = str(alpha_library or ALPHA_DEFAULT_LIBRARY)
        if alpha_library not in ALPHA_LIBRARIES:
            raise ValueError(
                f"alpha_library 仅支持 {'/'.join(ALPHA_LIBRARIES)}")
    if start_date:
        pd.Timestamp(start_date)  # 校验格式
    _ensure_columns()
    # 缺陷 GI：新账户写入量产调仓口径（buffer_ratio / no_trade_band = 回测页默认），
    # 存量账户的 risk_config 里没有这两个键 ⇒ 仍走 0.0/0.0 重放，历史成交逐位不变。
    # 顺序不能反：调用方显式给了值就以显式值为准。
    risk = {**DEFAULT_RISK, **NEW_ACCOUNT_RISK_CALIBER, **(risk_config or {})}
    if universe == "ETF":
        from ..assets import ETF_PROFILE
        supplied = risk_config or {}
        if "spread_bps" not in supplied:
            risk["spread_bps"] = ETF_PROFILE.spread_bps
        if "min_commission" not in supplied:
            risk["min_commission"] = ETF_PROFILE.min_commission
    if pg.configured():
        try:
            aid = _ex_id(
                "INSERT INTO paper_accounts"
                "(name, status, strategy_type, strategy_name, factor, ascending,"
                " module, event_strategy, start_date, universe, capital, top_n,"
                " freq, risk_config, alpha_library)"
                " VALUES (%s,'active',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                " RETURNING id",
                (name.strip(), strategy_type, strategy_name, factor,
                 bool(ascending), module, event_strategy, start_date, universe,
                 float(capital), int(top_n), freq,
                 json.dumps(risk, ensure_ascii=False), alpha_library),
            )
            return get_account(aid)
        except Exception as exc:
            if "duplicate" in str(exc).lower() or "unique" in str(exc).lower():
                raise ValueError(f"账户名称已存在: {name}") from exc
            print(f"[paper] SQLite 写入失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    if any(str(a.get("name")) == name.strip()
           for a in state["accounts"].values()):
        raise ValueError(f"账户名称已存在: {name}")
    aid = 1
    while str(aid) in state["accounts"]:
        aid += 1
    acc = {
        "id": aid, "name": name.strip(), "status": "active",
        "strategy_type": strategy_type,
        "strategy_name": strategy_name, "factor": factor,
        "ascending": bool(ascending), "universe": universe,
        "module": module, "event_strategy": event_strategy,
        "start_date": start_date,
        # 缺陷 JV：因子库必须随账户落盘——运行侧 `paper_run` 读它去查因子表达式，
        # 不落盘就永远回落到 candidate，production 库的因子永远取不到。
        "alpha_library": alpha_library,
        "capital": float(capital), "top_n": int(top_n), "freq": freq,
        "risk_config": risk,
        "created_at": datetime.now().isoformat(),
        "last_processed_date": None, "last_rebalance_date": None,
    }
    state["accounts"][str(aid)] = acc
    _json_save(state)
    return acc


def list_accounts() -> list[dict]:
    _ensure_columns()
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_accounts ORDER BY id")
            rows = [_acc_row(r) for r in df.to_dict(orient="records")]
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
            state = _json_state()
            rows = [_acc_row(a) for a in state["accounts"].values()]
    else:
        state = _json_state()
        rows = [_acc_row(a) for a in state["accounts"].values()]
    return _with_staleness(rows)


def _with_staleness(rows: list[dict]) -> list[dict]:
    """给账户行补上「读数滞后」三态字段（缺陷 OU）。

    只读一次日历与一次「每个账户最近估值日」，N 个账户不放大成 N 次查询。
    日历取本库自已的估值日（`paper_snapshot_calendar`）：它的用途是「我比同库其他
    账户落后多少」，整库一起停时它跟着停——所以它只负责把**个别账户掉队**暴露出来，
    绝对时钟在 `account_summary`（面板交易日历）那一侧。
    """
    from .details import account_staleness, snapshot_calendar, snapshot_last_dates
    calendar = snapshot_calendar()
    last_dates = snapshot_last_dates()
    out = []
    for row in rows:
        acc = dict(row)
        acc["staleness"] = account_staleness(
            acc, calendar=calendar, last_dates=last_dates)
        acc["last_snapshot"] = acc["staleness"]["last_snapshot"]
        acc["days_behind"] = acc["staleness"]["days_behind"]
        acc["stale"] = acc["staleness"]["stale"]
        out.append(acc)
    return out


def get_account(account_id: int) -> dict | None:
    if pg.configured():
        try:
            df = _q("SELECT * FROM paper_accounts WHERE id=%s", (int(account_id),))
            if df.empty:
                return None
            return _acc_row(df.iloc[0])
        except Exception as exc:
            print(f"[paper] SQLite 读取失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    return _acc_row(state["accounts"].get(str(account_id)))


def set_account_status(account_id: int, status: str) -> dict | None:
    if status not in ("active", "paused"):
        raise ValueError("status 仅支持 active/paused")
    if pg.configured():
        try:
            _ex("UPDATE paper_accounts SET status=%s WHERE id=%s",
                (status, int(account_id)))
            return get_account(account_id)
        except Exception as exc:
            print(f"[paper] SQLite 写入失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    acc = state["accounts"].get(str(account_id))
    if acc is None:
        return None
    acc["status"] = status
    _json_save(state)
    return _acc_row(acc)


def update_account_strategy(
    account_id: int,
    strategy_name: str | None = None,
    factor: str | None = None,
    ascending: bool | None = None,
    universe: str | None = None,
    top_n: int | None = None,
    freq: str | None = None,
    risk_config: dict | None = None,
) -> dict | None:
    """在线切换账户策略/参数（factor 账户）。事件账户不支持在线切换。

    只更新调用方显式传入的字段；返回更新后的账户，账户不存在返回 None。
    调用方负责在切换后 reset_account() 清空旧策略产生的历史。
    """
    if freq is not None and freq not in ("daily", "weekly", "monthly", "semiannual"):
        raise ValueError("freq 仅支持 daily/weekly/monthly/semiannual")
    if universe is not None:
        universe = normalize_universe(universe)
    acc = get_account(account_id)
    if acc is None:
        return None
    if acc.get("strategy_type") == "event":
        raise ValueError("事件策略账户不支持在线切换，请新建账户")
    fields = (
        ("strategy_name", strategy_name),
        ("factor", factor),
        ("ascending", ascending),
        ("universe", universe),
        ("top_n", top_n),
        ("freq", freq),
        ("risk_config", risk_config),
    )
    if pg.configured():
        try:
            sets = []
            params = []
            for col, val in fields:
                if val is None:
                    continue
                sets.append(f"{col}=%s")
                params.append(
                    bool(val) if col == "ascending"
                    else json.dumps(val, ensure_ascii=False)
                    if col == "risk_config"
                    else val)
            if sets:
                params.append(int(account_id))
                _ex(f"UPDATE paper_accounts SET {', '.join(sets)} WHERE id=%s",
                    tuple(params))
            return get_account(account_id)
        except Exception as exc:
            print(f"[paper] SQLite 更新失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    a = state["accounts"].get(str(account_id))
    if a is None:
        return None
    for col, val in fields:
        if val is not None:
            a[col] = val
    _json_save(state)
    return _acc_row(a)


def delete_account(account_id: int) -> bool:
    if pg.configured():
        try:
            _ex("DELETE FROM paper_events WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_equity_snapshots WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_positions WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_trades WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_orders WHERE account_id=%s", (int(account_id),))
            with pg.get_conn() as conn, conn.cursor() as cur:
                cur.execute("DELETE FROM paper_accounts WHERE id=%s", (int(account_id),))
                return cur.rowcount > 0
        except Exception as exc:
            print(f"[paper] SQLite 删除失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    key = str(account_id)
    if key not in state["accounts"]:
        return False
    del state["accounts"][key]
    state["orders"] = [o for o in state.get("orders", [])
                       if o.get("account_id") != account_id]
    state["trades"] = [t for t in state.get("trades", [])
                       if t.get("account_id") != account_id]
    state["events"] = [e for e in state.get("events", [])
                       if e.get("account_id") != account_id]
    _json_save(state)
    return True


def reset_account(account_id: int) -> bool:
    """清空订单/成交/持仓/估值/事件，保留账户并恢复初始资金。"""
    if pg.configured():
        try:
            _ex("DELETE FROM paper_events WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_equity_snapshots WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_positions WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_trades WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_orders WHERE account_id=%s", (int(account_id),))
            _ex("UPDATE paper_accounts SET last_processed_date=NULL,"
                " last_rebalance_date=NULL WHERE id=%s", (int(account_id),))
            return True
        except Exception as exc:
            print(f"[paper] SQLite 重置失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    key = str(account_id)
    if key not in state["accounts"]:
        return False
    state["orders"] = [o for o in state.get("orders", [])
                       if o.get("account_id") != account_id]
    state["trades"] = [t for t in state.get("trades", [])
                       if t.get("account_id") != account_id]
    state["events"] = [e for e in state.get("events", [])
                       if e.get("account_id") != account_id]
    state["accounts"][key]["last_processed_date"] = None
    state["accounts"][key]["last_rebalance_date"] = None
    _json_save(state)
    return True


def _clear_account_state(account_id: int) -> None:
    """清空订单/成交/持仓/估值（保留账户与事件日志），供事件策略重放。"""
    if pg.configured():
        try:
            _ex("DELETE FROM paper_equity_snapshots WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_positions WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_trades WHERE account_id=%s", (int(account_id),))
            _ex("DELETE FROM paper_orders WHERE account_id=%s", (int(account_id),))
            return
        except Exception as exc:
            print(f"[paper] SQLite 清空失败，回退 JSON: {exc}", flush=True)
    state = _json_state()
    state["orders"] = [o for o in state.get("orders", [])
                       if o.get("account_id") != account_id]
    state["trades"] = [t for t in state.get("trades", [])
                       if t.get("account_id") != account_id]
    state.setdefault("positions", {}).pop(str(account_id), None)
    state.setdefault("snapshots", {}).pop(str(account_id), None)
    _json_save(state)


def _update_account_start(account_id: int, start_date: str) -> None:
    if pg.configured():
        try:
            _ex("UPDATE paper_accounts SET start_date=%s WHERE id=%s",
                (start_date, int(account_id)))
            return
        except Exception as exc:
            print(f"[paper] SQLite 账户起始日更新失败: {exc}", flush=True)
    state = _json_state()
    acc = state["accounts"].get(str(account_id))
    if acc is not None:
        acc["start_date"] = start_date
        _json_save(state)
