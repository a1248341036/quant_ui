"""底层读写：SQLite 优先 / JSON 回退。"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import sqldb as pg
from ..store import DATA_DIR, normalize_universe
from .. import trading_config


PAPER_DIR = DATA_DIR / "paper"
PAPER_FILE = PAPER_DIR / "paper_store.json"

DEFAULT_RISK = {
    "buy_cost": trading_config.BUY_COST,
    "sell_cost": trading_config.SELL_COST,
    "spread_bps": 0.0,
    "min_commission": 0.0,
    "lot_size": trading_config.LOT_SIZE,
    "amount_q": trading_config.AMOUNT_Q,
    "max_weight": 0.5,
    # 策略仓位（占账户总资产比例），剩余部分留现金/货基。
    # 这是唯一被实证有效的回撤控制手段：2026-11-29 实测 5 类内部择时门
    # （指数均线/宽度/风格动量/模型健康/成交额收缩）、4 种加权方式（逆波动/
    # 最小方差/低波子集）与分批建仓，全部劣于"同幅度直接降仓位"——降仓位
    # 是唯一让夏普单调上升（6 年 1.17→1.24、OOS 1.63→1.76）而回撤线性下降
    # 的机制。见 docs/drawdown_gate_research_20261129.md。
    # 1.0 = 满仓（向后兼容，历史账户行为不变）。
    "equity_weight": 1.0,
    # 反推仓位用的基准最大回撤：策略满仓口径的历史最大回撤（6 年真实成本）。
    # 仅用于 suggest_equity_weight()，不影响撮合。
    "hist_max_drawdown": 0.407,
    # 拒单顺延补位：某只标的因「买不起一手」被拒时，按候选全序顺延尝试下一只，
    # 直到买满目标只数。2026-11-29 实测这是**降仓位时的容量解药**：
    # 5 万本金 + top20 + 0.7 仓位时，每票预算约 1750 元、大量标的一手就超预算，
    # 不开补位实际仓位只有 64.6%（目标 70%），开补位后 71.8%。
    #   6 年：无补位 18.39%/夏普 1.012 → 有补位 22.18%/夏普 1.104
    #   OOS ：无补位  6.48%/夏普 0.498 → 有补位 10.98%/夏普 0.687
    # 满仓时几乎无影响（30.02% vs 29.98%），所以对满仓账户开它也是安全的。
    # 模拟盘默认开启；引擎默认仍为 False 以保持历史回测逐位可比。
    "reject_fallback": True,
}


def _q(sql: str, params: tuple | None = None) -> pd.DataFrame:
    return pg.query_df(sql, params)


def _ex(sql: str, params: tuple | None = None) -> None:
    with pg.get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)


def _ex_id(sql: str, params: tuple | None = None) -> int:
    with pg.get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        return int(row[0])


def _json_state() -> dict:
    if not PAPER_FILE.exists():
        return {"accounts": {}, "orders": [], "trades": [], "events": []}
    try:
        return json.loads(PAPER_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"accounts": {}, "orders": [], "trades": [], "events": []}


def _json_save(state: dict) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(PAPER_DIR), prefix=".paper.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, PAPER_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _json_next_id(state: dict, key: str) -> int:
    items = state.get(key) or []
    ids = [int(x.get("id", 0)) for x in items]
    return (max(ids, default=0) + 1)


def _acc_row(r: Any) -> dict:
    d = dict(r)
    for k, v in list(d.items()):
        if isinstance(v, np.integer):
            d[k] = int(v)
        elif isinstance(v, np.floating):
            d[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            d[k] = bool(v)
        elif isinstance(v, (pd.Timestamp, datetime)):
            d[k] = v.isoformat()
        elif hasattr(v, "isoformat") and not isinstance(v, str):
            d[k] = v.isoformat()
    if isinstance(d.get("risk_config"), str):
        try:
            d["risk_config"] = json.loads(d["risk_config"])
        except (json.JSONDecodeError, TypeError):
            d["risk_config"] = {}
    if "universe" in d:
        d["universe"] = normalize_universe(d["universe"])
    return d


def _jsonable(obj: Any) -> Any:
    """把 numpy/日期等类型转成可 JSON 序列化的原生类型。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        return obj.isoformat()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _load_module(path: str):
    """加载用户代码模块（与代码实验室一致，支持 EVENT_STRATEGIES）。"""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("paper_strategy", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载代码模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_cols_checked = False


def _ensure_columns() -> None:
    """SQLite 迁移：老表补策略/订单字段列。"""
    global _cols_checked
    if _cols_checked or not pg.configured():
        return
    try:
        # SQLite 不支持 ADD COLUMN IF NOT EXISTS：先读现有列，缺哪列补哪列
        with pg.get_conn() as conn, conn.cursor() as cur:
            cur.execute("PRAGMA table_info(paper_accounts)")
            have = {row[1] for row in cur.fetchall()}
            for col, ddl in (
                ("strategy_type", "VARCHAR(16) NOT NULL DEFAULT 'factor'"),
                ("module", "TEXT"),
                ("event_strategy", "VARCHAR(64)"),
                ("start_date", "DATE"),
            ):
                if col not in have:
                    cur.execute(f"ALTER TABLE paper_accounts ADD COLUMN {col} {ddl}")
            cur.execute("PRAGMA table_info(paper_orders)")
            have = {row[1] for row in cur.fetchall()}
            if "shares" not in have:
                cur.execute("ALTER TABLE paper_orders ADD COLUMN shares DOUBLE PRECISION")
        _cols_checked = True
    except Exception as exc:
        print(f"[paper] 列迁移失败: {exc}", flush=True)
