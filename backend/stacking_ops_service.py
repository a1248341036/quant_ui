"""ML 组合运营总览：当前生效分数 / 最新名单 / 模拟盘对照 / 训练历史摘要。

只读聚合，无副作用；各分块独立降级（某块失败不影响其余返回）。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core import boards

from .stacking_service import STACKING_ROOT, list_trainings

# 板块前缀的**唯一真源**是 `core.boards`（缺陷 HC，docs §70.130）。本模块此前自带一份
# `MAINBOARD_PREFIXES`，而 `scripts/push_pred_scores.py` 另有一份、`services/common.py`
# 又用四个 `startswith` 手写一份（且漏了 302）——四处口径各写一遍，必然不同步。
# 这里保留同名导出是为了不打断既有 import（`MAINBOARD_PREFIXES` / `_is_mainboard`）。
MAINBOARD_PREFIXES = boards.MAINBOARD_PREFIXES


def _norm6(c: Any) -> str:
    return boards.norm6(c)


def _is_mainboard(code: Any) -> bool:
    return boards.is_mainboard(code)


def _parquet_rows(path) -> int | None:
    """parquet 行数（仅读元数据，不解压数据列）。"""
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001
        return None


def _score_source_run() -> dict[str, Any]:
    """判定 pred_demo 的来源训练：最新含 scores.parquet 的 stacking 目录。"""
    best: dict[str, Any] | None = None
    if STACKING_ROOT.is_dir():
        for d in STACKING_ROOT.iterdir():
            if not d.is_dir():
                continue
            sp = d / "scores.parquet"
            if sp.is_file():
                mt = sp.stat().st_mtime
                if best is None or mt > best["mtime"]:
                    best = {"train_id": d.name, "mtime": mt,
                            "source_rows": _parquet_rows(sp)}
    return best or {}


def _score_overview(score_df: pd.DataFrame) -> dict[str, Any]:
    """生效分数概况：日期覆盖 / 股票数 / 低价过滤检测。"""
    from core.store import pred_file

    # 必须用 pred_file() 而非 store.PRED_FILE 常量：后者在 import 时求值，
    # 会永久绑死 pred_demo.parquet，使 QUANT_PRED_CHANNEL 对运营页无效——
    # 展示口径与执行口径（core/engine/factors.py 走 load_pred_scores）就此分裂。
    pred_path = pred_file()
    out: dict[str, Any] = {"exists": False, "channel_file": pred_path.name}
    if not pred_path.is_file():
        return out
    df = score_df
    out.update({
        "exists": True,
        "rows": int(len(df)),
        "date_min": df["date"].min().date().isoformat(),
        "date_max": df["date"].max().date().isoformat(),
        "n_codes": int(df["code"].nunique()),
        "days": int(df["date"].nunique()),
    })
    src = _score_source_run()
    if src:
        out["source_train_id"] = src["train_id"]
        out["source_rows"] = src["source_rows"]
        out["rows_ratio"] = round(len(df) / src["source_rows"], 3) if src["source_rows"] else None
    # 低价过滤检测：抽样最新日 join panel close。
    # 语义提示而非结论：仅当存在 >10 元股票才能断言"未过滤"；
    # 全部 ≤10 元也可能是当日行情使然；行情缺失（close 空）时返回 None=未知。
    try:
        from alphaagent.data.adapters.cnequity import load_panel_from_cne

        last = df["date"].max()
        p = load_panel_from_cne(start=str(last.date()), end=str(last.date()),
                                include_fundamentals=False)
        pday = p.xs(last, level="datetime")
        prices = pd.Series(pday["close"].to_numpy(float),
                           index=[_norm6(c) for c in pday.index])
        last_day = df[df["date"] == last].drop_duplicates("code")
        merged = last_day.merge(prices.rename("close"), left_on="code", right_index=True,
                                how="left")
        out["latest_day_codes"] = int(merged["code"].nunique())
        low = merged["close"].dropna()
        if low.empty:
            out["filter_low_price"] = None
        else:
            out["filter_low_price"] = bool((low <= 10.0).all())
    except Exception as exc:  # noqa: BLE001
        out["filter_low_price"] = None
        out["filter_check_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _latest_watchlist(score_df: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """最新分数日的 top N 名单（可执行视角：可买集合 / 价格 / 一手金额）。

    可买集合与生产名单同口径（缺陷 KO / docs §70.185）：修前这里只做
    `sub[sub["code"].map(_is_mainboard)]` 再取名次——**不剔 ST、不剔停牌、不送 caliber**，
    而生产推分 `predict_ml_composite._apply_st_mask` 恒剔 ST、回测引擎 GG 之后也剔 ST
    ⇒ 同一批分数在运营总览页与实盘名单上是两个集合（纪律 76 的第四次命中）。
    掩码走 `core.buyable.signal_universe_mask`（与 `/signals/alpha` 同一个构造点），
    **掩码先于取前 N 名**（顺序不可交换，缺陷 KM）；板块/ST 口径取配置中心默认值，
    **低价池的 `price_ceiling` 不在这里启用**（那是产品口径，不是可买性口径）。
    """
    from core.buyable import signal_universe_mask
    from core import trading_config as tc

    df = score_df
    last = df["date"].max()
    sub = df[df["date"] == last].copy()
    sub = sub.drop_duplicates("code")
    snap = pd.Series(sub["score"].to_numpy(float), index=pd.Index(sub["code"], name="code"))
    # 排序在掩码之前，但两者都只是筛/排，互不影响；先排序可让掩码后仍按分数降序
    snap = snap.sort_values(ascending=False)

    close_map: pd.Series = pd.Series(dtype=float)
    try:
        from alphaagent.data.adapters.cnequity import load_panel_from_cne

        p = load_panel_from_cne(start=str(last.date()), end=str(last.date()),
                                include_fundamentals=False)
        pday = p.xs(last, level="datetime")
        pday = pday.copy()
        pday.index = [_norm6(c) for c in pday.index]
        pday = pday[~pday.index.duplicated()]
        close_map = pd.Series(pday["close"].to_numpy(float), index=pday.index)
        snap_panel = pday
    except Exception:  # noqa: BLE001
        snap_panel = None

    masked, caliber = signal_universe_mask(
        snap, snap_panel,
        exclude_st=bool(tc.BACKTEST_EXCLUDE_ST),
        boards=str(tc.GATE_BOARD),
        price_ceiling=0.0,
    )
    pool_size = int(len(masked))
    # 价格/一手金额是这份名单的执行含义所在：取不到就说出来，别让它静默变成 null
    if snap_panel is None:
        caliber["not_delivered"].append("close（面板加载失败：价格与一手金额缺）")
    elif close_map.empty:
        caliber["not_delivered"].append(
            f"close（面板无 {last.date().isoformat()} 的收盘价：价格与一手金额缺）")
    top = masked.head(top_n).rename("score").to_frame()
    top.index.name = "code"
    top = top.reset_index()
    top["close"] = top["code"].map(close_map)
    top["lot_amount"] = (top["close"] * 100).round(0)
    top["affordable_700"] = top["close"].apply(
        lambda c: bool(pd.notna(c) and c * 100 <= 700)
    )
    rows = [{
        "rank": i + 1,
        "code": str(r["code"]),
        "score": round(float(r["score"]), 5),
        "close": None if pd.isna(r.get("close")) else round(float(r["close"]), 3),
        "lot_amount": None if pd.isna(r.get("lot_amount")) else float(r["lot_amount"]),
        "affordable_700": bool(r["affordable_700"]),
    } for i, (_, r) in enumerate(top.iterrows())]
    return {
        "exists": True,
        "score_date": last.date().isoformat(),
        "pool_size": pool_size,
        "items": rows,
        "total_lot_amount": float(top["lot_amount"].fillna(0).sum()),
        # 缺陷 KO：可买集合的口径随读数返回（纪律 79），否则「名次」无法复核
        "caliber": caliber,
    }


def _paper_accounts() -> list[dict[str, Any]]:
    """pred 因子驱动的模拟盘账户对照（轻量：不 enrich 持仓现价）。"""
    try:
        from core.paper import account_equity, account_positions, list_accounts
    except Exception as exc:  # noqa: BLE001
        return [{"error": f"{type(exc).__name__}: {exc}"}]
    out: list[dict[str, Any]] = []
    for a in list_accounts():
        if a.get("factor") != "pred" or a.get("universe") == "ETF":
            continue
        item: dict[str, Any] = {
            "id": a.get("id"),
            "name": a.get("name"),
            "universe": a.get("universe"),
            "freq": a.get("freq"),
            "top_n": a.get("top_n"),
            "capital": a.get("capital"),
            "status": a.get("status"),
            "start_date": a.get("start_date"),
        }
        try:
            eq = account_equity(a["id"])
            if eq:
                last_eq = eq[-1]
                item["equity"] = round(float(last_eq.get("equity") or 0), 2)
                item["pnl"] = round(float(last_eq.get("pnl") or 0), 2)
                item["pnl_pct"] = round(float(last_eq.get("pnl_pct") or 0) * 100, 2)
                item["last_date"] = last_eq.get("date")
        except Exception as exc:  # noqa: BLE001
            item["equity_error"] = f"{type(exc).__name__}: {exc}"
        try:
            item["n_positions"] = len(account_positions(a["id"]))
        except Exception:
            item["n_positions"] = None
        out.append(item)
    return out


def _weekly_rhythm() -> dict[str, Any]:
    today = pd.Timestamp.today().normalize()
    # 0 = 今天（若今天是周五/周一，即今天就是更新/调仓日）
    days_to_fri = (4 - today.weekday()) % 7
    days_to_mon = (0 - today.weekday()) % 7
    return {
        "today": today.date().isoformat(),
        "next_score_update": (today + pd.Timedelta(days=days_to_fri)).date().isoformat(),
        "next_rebalance": (today + pd.Timedelta(days=days_to_mon)).date().isoformat(),
        "note": "每周五收盘后更新分数并出名单；下周一开盘按名单每只一手执行",
    }


def _load_score_frame() -> pd.DataFrame | None:
    """当前通道的分数帧（date/code 归一），供各分块复用，单次读取。

    走 ``pred_file()`` 以尊重 ``QUANT_PRED_CHANNEL``，与执行侧
    （``core/engine/factors.py`` → ``load_pred_scores``）同源。
    """
    from core.store import pred_file

    pred_path = pred_file()
    if not pred_path.is_file():
        return None
    df = pd.read_parquet(pred_path)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(_norm6)
    return df


def get_ops_overview() -> dict[str, Any]:
    """聚合运营总览（各块独立降级）。"""
    try:
        score_df = _load_score_frame()
    except Exception as exc:  # noqa: BLE001
        score_df = None
        score_error = f"{type(exc).__name__}: {exc}"
    else:
        score_error = None

    blocks: dict[str, Any] = {}
    if score_df is None:
        blocks["score"] = ({"error": score_error} if score_error
                           else {"exists": False})
        blocks["watchlist"] = {"exists": False}
    else:
        for key, fn in (
            ("score", lambda: _score_overview(score_df)),
            ("watchlist", lambda: _latest_watchlist(score_df)),
        ):
            try:
                blocks[key] = fn()
            except Exception as exc:  # noqa: BLE001
                blocks[key] = {"error": f"{type(exc).__name__}: {exc}"}
    for key, fn in (
        ("paper_accounts", _paper_accounts),
        ("weekly_rhythm", _weekly_rhythm),
    ):
        try:
            blocks[key] = fn()
        except Exception as exc:  # noqa: BLE001
            blocks[key] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        blocks["trainings"] = list_trainings(limit=10)
    except Exception as exc:  # noqa: BLE001
        blocks["trainings"] = [{"error": f"{type(exc).__name__}: {exc}"}]
    return blocks
