from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from backend.validation import StrictRequestModel

from backend import services
from core.data import data_status, load_index


router = APIRouter()

_panel_info_cache: dict = {"ts": 0.0, "value": None}

# 缺陷 JA（§1.37）：`/api/data/panel-info` 的日期必须在出口收口成严格的 `YYYY-MM-DD`。
# 三条数据源分支原生形状各不相同（实测 CNE `str(Timestamp)` -> `'2009-01-05 00:00:00'`；
# PG 的 DATE 列与 parquet 回退的 `.date()` -> `'2009-01-05'`），而前端把这个值直接当
# `<input type="date">` 的 min/max 与 `new Date(x + 'T00:00:00Z')` 的输入：带时刻会被
# 浏览器判成非法日期（约束静默失效），并让 `toISOString()` 抛 `RangeError: Invalid time
# value` —— 对比页在「回看终点留空」时必然报「对比失败」。形状属于接口契约，不属数据源。
_ISO_DATE_RE = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})")
_MISSING_DATE_TOKENS = frozenset({"", "nat", "none", "null", "nan", "nanot"})

# 各分支 `n_codes` 的母体不同（缺陷 JA 第二病）：CNE 是 `count(DISTINCT ts_code)` 全历史
# 代码数、PG 是 `stock_basic` 主表行数、parquet 回退是面板帧内的代码数。同一个键读出
# 6119 / 5579 这种 540 只的差，下游（页头「代码 N 只」）读不出自己拿的是哪个母体，所以
# 出处必须随读数一起下发（纪律 400）。`n_codes_latest` 是与面板同母体的末日截面读数。
N_CODES_BASIS_ALL_HISTORY = "stock_daily_all"
N_CODES_BASIS_MASTER = "stock_basic"
N_CODES_BASIS_PANEL = "panel_frame"


def _iso_date(value: Any) -> str | None:
    """把任一数据源可能给出的日期形态归一到 ``YYYY-MM-DD``；缺测回 ``None``。

    接受 ``None`` / ``NaT`` / ``datetime`` / ``date`` / ``pandas.Timestamp`` / 字符串
    （``YYYY-MM-DD``、``YYYY-MM-DD HH:MM:SS``、``YYYYMMDD``、ISO8601 带时区）。
    解析不了的一律 ``None``，**不猜**当天、也不把原串透给前端。
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _MISSING_DATE_TOKENS:
            return None
        head = text.split("T", 1)[0].split(" ", 1)[0]
        match = _ISO_DATE_RE.match(head)
        if match:
            return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        match = _ISO_DATE_RE.match(text)
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else None
    if isinstance(value, (datetime, date)):
        try:
            if value != value:  # NaT 的自我不等
                return None
        except Exception:  # noqa: BLE001 - 比较失败即视为不可读，落到下面的试解析
            return None
        return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
    try:
        import pandas as pd

        stamp = pd.Timestamp(value)
    except Exception:  # noqa: BLE001 - 任何解析失败都是缺测，不是当天
        return None
    return None if pd.isna(stamp) else f"{stamp.year:04d}-{stamp.month:02d}-{stamp.day:02d}"


def _panel_info_payload(
    *,
    n_rows: Any,
    n_codes: Any,
    n_codes_latest: Any,
    first_date: Any,
    last_date: Any,
    source: str,
    n_codes_basis: str,
) -> dict[str, Any]:
    """面板读数的唯一构造点：形状、第三态与出处都只在这里决定。"""
    return {
        "n_rows": int(n_rows),
        "n_codes": int(n_codes),
        "n_codes_latest": None if n_codes_latest is None else int(n_codes_latest),
        "n_codes_basis": n_codes_basis,
        "first_date": _iso_date(first_date),
        "last_date": _iso_date(last_date),
        "source": source,
    }


def _with_alphaagent_panel_info(value: dict[str, Any]) -> dict[str, Any]:
    """Add the separate AlphaAgent panel date without loading its 1B parquet file.

    缺陷 JA 第三病：修前 `except Exception: value[...] = None` 把「文件不存在 / 查询失败 /
    超时」三种情况合成一个 `None`，页面上只显示 `-`，谁都不知道是哪一种。出处随读数下发。
    """
    value.setdefault("alphaagent_last_date", None)
    value.setdefault("alphaagent_last_date_source", "query_failed")
    try:
        import duckdb
        from pathlib import Path

        path = Path(__file__).resolve().parents[2] / "data" / "alphaagent" / "panel_1d.parquet"
        if not path.exists():
            value["alphaagent_last_date"] = None
            value["alphaagent_last_date_source"] = "missing_file"
            return value
        con = duckdb.connect()
        try:
            row = con.execute("SELECT max(datetime) FROM read_parquet(?)", [str(path)]).fetchone()
        finally:
            con.close()
        value["alphaagent_last_date"] = _iso_date(row[0] if row else None)
        value["alphaagent_last_date_source"] = "panel_parquet"
    except Exception:  # noqa: BLE001 - 查询失败是第三态，出处已经写进去了
        value["alphaagent_last_date"] = None
        value["alphaagent_last_date_source"] = "query_failed"
    return value


class UpdateRequest(StrictRequestModel):
    mode: str = "incremental"
    end: str | None = None


class ConfiguredUpdateRequest(StrictRequestModel):
    params: dict[str, Any] = {}


@router.get("/status")
def status():
    return data_status()


@router.get("/panel-info")
def panel_info():
    """面板统计走 CNE 年度日线/DuckDB 轻量聚合，不加载整张面板。"""
    now = time.time()
    if now - _panel_info_cache["ts"] < 300 and _panel_info_cache["value"] is not None:
        return _panel_info_cache["value"]

    def _publish(value: dict[str, Any]) -> dict[str, Any]:
        # 缺陷 JA 第四病：修前任何读数都会被缓存 300 秒，于是**瞬时故障被固化成 5 分钟
        # 的「空库」**（三路全失败时返回 n_rows=0，前端读作「没有数据」）。空读数不缓存，
        # 下一次请求必须重新探一次。
        if value.get("n_rows"):
            _panel_info_cache.update({"ts": now, "value": value})
        return value

    try:
        from core.data import _cne_daily_years
        from core.db import query as duck_query
        if _cne_daily_years():
            df = duck_query(
                "SELECT (SELECT count(*) FROM stock_daily) AS n_rows, "
                "(SELECT count(DISTINCT ts_code) FROM stock_daily) AS n_codes, "
                "(SELECT count(DISTINCT ts_code) FROM stock_daily WHERE trade_date = "
                "(SELECT max(trade_date) FROM stock_daily)) AS n_codes_latest, "
                "(SELECT min(trade_date) FROM stock_daily) AS first_date, "
                "(SELECT max(trade_date) FROM stock_daily) AS last_date ",
                [],
            ).iloc[0]
            value = _panel_info_payload(
                n_rows=df["n_rows"],
                n_codes=df["n_codes"],
                n_codes_latest=df["n_codes_latest"],
                first_date=df["first_date"],
                last_date=df["last_date"],
                source="cne",
                n_codes_basis=N_CODES_BASIS_ALL_HISTORY,
            )
            return _publish(_with_alphaagent_panel_info(value))
    except Exception:
        pass
    try:
        from core import sqldb as pg
        if pg.configured():
            df = pg.query_df(
                # n_codes 走 stock_basic，避免对 1160 万行 stock_daily
                # 做 count(DISTINCT ...)（实测约 27s，前端直接超时）
                "SELECT (SELECT count(*) FROM stock_daily) AS n_rows, "
                "(SELECT count(*) FROM stock_basic) AS n_codes, "
                "(SELECT min(trade_date) FROM stock_daily) AS first_date, "
                "(SELECT max(trade_date) FROM stock_daily) AS last_date "
            ).iloc[0]
            value = _panel_info_payload(
                n_rows=df["n_rows"],
                n_codes=df["n_codes"],
                # 与 CNE 分支对齐要再扫一次 1160 万行（这条路径当初就为省那次 27s 才换母体），
                # 所以这里如实缺测，而不是拿主表行数冒充末日截面。
                n_codes_latest=None,
                first_date=df["first_date"],
                last_date=df["last_date"],
                source="pg",
                n_codes_basis=N_CODES_BASIS_MASTER,
            )
            return _publish(_with_alphaagent_panel_info(value))
    except Exception:
        pass
    # 回退：parquet 列投影，仍不加载整张面板
    import pandas as pd
    from core.data import PANEL_FILE, PANEL_PATH
    path = PANEL_FILE if PANEL_FILE.exists() else PANEL_PATH
    if path.exists():
        cols = pd.read_parquet(path, columns=["date", "code"])
        last_day = cols["date"].max()
        value = _panel_info_payload(
            n_rows=len(cols),
            n_codes=cols["code"].nunique(),
            n_codes_latest=cols.loc[cols["date"] == last_day, "code"].nunique(),
            first_date=cols["date"].min(),
            last_date=last_day,
            source="parquet",
            n_codes_basis=N_CODES_BASIS_PANEL,
        )
        return _publish(_with_alphaagent_panel_info(value))
    # 三路全失败：形状与在场读数保持一致，靠 source/第三态说清「没读到」，
    # 而不是让 0 同时代表「空库」和「没查到」。空读数不缓存（见 `_publish`）。
    return _with_alphaagent_panel_info(_panel_info_payload(
        n_rows=0,
        n_codes=0,
        n_codes_latest=None,
        first_date=None,
        last_date=None,
        source="unavailable",
        n_codes_basis=N_CODES_BASIS_ALL_HISTORY,
    ))


@router.post("/update")
def update(req: UpdateRequest):
    if services.UPDATE_STATE.get("running"):
        return {"status": "running"}
    services.run_update_background(req.mode, req.end)
    return {"status": "started"}


@router.get("/update/status")
def update_status():
    return services.UPDATE_STATE


@router.get("/update-configs")
def update_configs() -> dict[str, Any]:
    return {"items": services.configured_update_tasks()}


@router.post("/update-configs/{task_id}")
def run_update_config(task_id: str, req: ConfiguredUpdateRequest) -> dict[str, Any]:
    try:
        return services.run_configured_update_background(task_id, req.params)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/indices")
def indices():
    """大盘指数基准列表（data/index.csv：上证/沪深300/科创50/中证500/中证1000/创业板指）。"""
    try:
        idx = load_index()
    except Exception:
        return {"items": []}
    seen: dict[str, str] = {}
    for _, row in idx.iterrows():
        seen.setdefault(str(row["code"]), str(row["name"]))
    return {"items": [{"code": c, "name": n} for c, n in sorted(seen.items(), key=lambda kv: kv[1])]}


@router.get("/indices/series")
def index_series(code: str, start: str, end: str):
    """单个大盘指数归一化收盘序列（窗口起点=1），用于叠加资金曲线基准。"""
    try:
        idx = load_index()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    sub = idx[idx["code"].astype(str) == str(code)]
    if sub.empty:
        return {"ok": False, "error": f"指数 {code} 无数据"}
    sub = sub.sort_values("date")
    sub = sub[(sub["date"] >= start) & (sub["date"] <= end)]
    if sub.empty:
        return {"ok": False, "error": f"指数 {code} 区间内无数据"}
    s = sub.set_index("date")["close"].astype(float)
    if s.iloc[0] == 0 or len(s) < 2:
        return {"ok": False, "error": f"指数 {code} 序列无效"}
    s = s / s.iloc[0]
    return {
        "ok": True,
        "code": str(code),
        "name": str(sub.iloc[0]["name"]),
        "items": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 6)}
                  for d, v in s.items()],
    }
