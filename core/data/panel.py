"""股票面板加载：CNE/预计算/DuckDB 多路径，复权因子，单股详情。"""
from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

import pandas as pd

from .. import boards
from ..store import (
    DATA_DIR, PANEL_FILE, LEGACY_DATA_DIR,
    PG_PARQUET_DIR, QUANT_DATASET_DIR, SENTIMENT_DIR,
    load_meta,
)

# Legacy 预计算面板路径（兼容旧环境）
PANEL_PATH = LEGACY_DATA_DIR / "panel/turn20/turn20_fast_panel_cs800_2020-01-01_2026-08-13.parquet"

# 面板只拉该日期以来的行情，避免全表 1200 万行进入 pandas。
PANEL_START = os.getenv("QUANT_PANEL_START", "2020-01-01").strip()
# turn20/am20 滚动窗口在区间起点需要约 20 个交易日历史，查询起点统一前移自然日缓冲，
# 保证区间化加载与全量加载的因子口径一致。
FACTOR_BUFFER_DAYS = 40

# cne=读 CNEquity 管理的 quant_dataset 年度日频文件；panel=只用本地预计算文件。
# pg/pg_parquet 作为兼容别名保留，实际日线也读 CNE 年度档案。
DATA_SOURCE = os.getenv("QUANT_DATA_SOURCE", "cne").strip().lower()
# 全面迁移 CNE 数据源：QUANT_USE_CNE=1 时，日线读取优先走 CNE reader，
# 失败自动回退旧路径（panel.parquet / 年度 parquet），不影响可用性。
_USE_CNE = os.getenv("QUANT_USE_CNE", "").strip().lower() in ("1", "true", "yes", "on")
_panel_codes_cache: tuple[str, set] | None = None

# 信号因子最长只看 60 个交易日（ma_cross20_60），
# 保留 800 个自然日（约 550 个交易日）足够覆盖全部滚动窗口。
SIGNAL_LOOKBACK_DAYS = int(os.getenv("QUANT_SIGNAL_LOOKBACK_DAYS", "800"))

# 缺陷 JF（§70.166）：名单链路最多容忍行情源落后日线湖多少个**自然日**。
# 预计算 `data/stock/panel.parquet` 是每日刷新产物，刷新一停就静默变成陈面板——
# 实测该文件停在 2026-08-24，而本地日线湖已到 2026-12-04 ⇒ 「最新名单」实际是
# 三个月前的名单，页面把它当最新交出去（§70.159/§70.161/§70.164 都建立在这个前提上）。
# 超过阈值就改读日线湖（同一套 `_finalize_stock_df` 现算 turn20/am20）并打可见告警。
SIGNAL_PANEL_STALE_DAYS = int(os.getenv("QUANT_SIGNAL_STALE_DAYS", "7"))

# 板块代码前缀与过滤开关。
# **前缀表的唯一真源是 `core.boards`**（缺陷 HC，docs §70.130）：本文件此前自带三份
# 字面量，`alphaagent/data/adapters/cnequity.py` 又各抄一份，`backend/services/common.py`
# 再手写一遍（且漏了 302 = 创业板 2023 年启用的新段）——四处口径各写一次，必然不同步。
# 各板块投资者准入要求不同，回测/信号/股票池默认口径：
# - 北交所（92/83/87/43）：50 万 + 24 个月，默认排除（QUANT_EXCLUDE_BSE=1）
# - 科创板（688/689）：50 万 + 24 个月，默认包含（QUANT_EXCLUDE_KECHUANG=0）
# - 创业板（300/301/302）：10 万 + 24 个月，默认包含（QUANT_EXCLUDE_CHINEXT=0）
# 开关值：1/true/yes/on = 排除，0/false/no/off = 包含。
BSE_PREFIXES = boards.BSE_PREFIXES
KECHUANG_PREFIXES = boards.STAR_PREFIXES
CHINEXT_PREFIXES = boards.CHINEXT_PREFIXES


def _is_bse_code(code: str) -> bool:
    """判断 6 位代码是否属于北交所。"""
    return str(code).zfill(6).startswith(BSE_PREFIXES)


def _is_kechuang_code(code: str) -> bool:
    """判断 6 位代码是否属于科创板。"""
    return str(code).zfill(6).startswith(KECHUANG_PREFIXES)


def _is_chinext_code(code: str) -> bool:
    """判断 6 位代码是否属于创业板。"""
    return str(code).zfill(6).startswith(CHINEXT_PREFIXES)


def _env_flag(name: str, default: str) -> bool:
    """读环境变量布尔开关（1/true/yes/on=True，0/false/no/off=False）。"""
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


def _exclude_bse_enabled() -> bool:
    """北交所过滤开关（QUANT_EXCLUDE_BSE，默认开启）。"""
    return _env_flag("QUANT_EXCLUDE_BSE", "1")


def _exclude_kechuang_enabled() -> bool:
    """科创板过滤开关（QUANT_EXCLUDE_KECHUANG，默认关闭）。"""
    return _env_flag("QUANT_EXCLUDE_KECHUANG", "0")


def _exclude_chinext_enabled() -> bool:
    """创业板过滤开关（QUANT_EXCLUDE_CHINEXT，默认关闭）。"""
    return _env_flag("QUANT_EXCLUDE_CHINEXT", "0")


def _excluded_code_mask(codes: set[str]) -> set[str]:
    """按当前开关过滤掉应排除的板块代码。"""
    out = set(codes)
    if _exclude_bse_enabled():
        out = {c for c in out if not _is_bse_code(c)}
    if _exclude_kechuang_enabled():
        out = {c for c in out if not _is_kechuang_code(c)}
    if _exclude_chinext_enabled():
        out = {c for c in out if not _is_chinext_code(c)}
    return out

# CNEquity quant_dataset 日频按年存放：data/quant_dataset/YYYY/YYYY/day/stock_daily.parquet
_CNE_DAILY_GLOB = str(QUANT_DATASET_DIR / "*" / "*" / "day" / "stock_daily.parquet")


def _cne_daily_years() -> list[int]:
    """返回 quant_dataset 下已有日频数据的年份列表（升序）。"""
    if not QUANT_DATASET_DIR.is_dir():
        return []
    years = []
    for d in QUANT_DATASET_DIR.iterdir():
        f = d / d.name / "day" / "stock_daily.parquet"
        if d.is_dir() and d.name.isdigit() and f.is_file():
            years.append(int(d.name))
    years.sort()
    return years


def _cne_latest_year_file() -> Path | None:
    """最新年度的 stock_daily.parquet 路径。"""
    years = _cne_daily_years()
    if not years:
        return None
    y = years[-1]
    return QUANT_DATASET_DIR / str(y) / str(y) / "day" / "stock_daily.parquet"


_last_adj_cache: dict | None = None
_last_adj_lock = threading.Lock()


def _load_last_adj() -> pd.DataFrame | None:
    """从 cnequant_dataset 最新年度文件计算各股最新复权因子（进程内缓存）。

    qfq 价 = 不复权价 * adj_factor / last_adj。锚点取自最新年度数据，
    避免同一历史日在不同查询区间/不同刷新时间下显示不同的价格。
    """
    global _last_adj_cache
    if _last_adj_cache is not None:
        return _last_adj_cache
    latest = _cne_latest_year_file()
    if latest is None:
        return None
    with _last_adj_lock:
        if _last_adj_cache is not None:
            return _last_adj_cache
        try:
            df = pd.read_parquet(latest, columns=["ts_code", "trade_date", "adj_factor"])
            _last_adj_cache = (
                df.sort_values(["ts_code", "trade_date"])
                .groupby("ts_code", observed=True)["adj_factor"]
                .last()
                .reset_index()
                .rename(columns={"adj_factor": "last_adj"})
            )
            return _last_adj_cache
        except Exception as exc:
            print(f"从 cne 数据计算复权因子锚点失败: {exc}", file=sys.stderr)
            return None


def reset_last_adj_cache() -> None:
    """数据导出后清掉进程内复权锚点缓存。"""
    global _last_adj_cache
    _last_adj_cache = None


def _finalize_stock_df(df: pd.DataFrame, last_adj: pd.DataFrame | None = None,
                       adj: str = "qfq") -> pd.DataFrame:
    """复权价 + turn20/am20 因子 + 类型压缩（PG stock_daily -> 面板口径）。

    adj: qfq=前复权（默认，锚点为导出快照的最新因子）；
         hfq=后复权（不复权价 * 当日因子，历史值永不随新分红漂移，但绝对价格
             不是真实成交价，仅适合研究/回测收益率口径）；
         raw=不复权原始价（真实成交价，除权日会有跳空）。

    输出列（缺陷 EN，§70.65）：**只有 raw 口径才带 `adjfactor`**。原因：
    `adjfactor` 的语义是「要乘到这些价格上才得到总回报序列的因子」，
    价格已经前复权时再交给引擎就会**双算**企业行为（`core/engine` 的 EC 修复
    和 `core/event_engine` 的 EL 修复都靠这一列判断要不要记账）。
    `is_st` 与价格口径无关，四个口径一律带出（ST 涨跌停幅度 5% 判定依赖它，
    缺陷 ED 的本地表来源）。
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["ts_code"].str[:6]
    # PG 统一存 %（0.4289），面板历史口径是比例（0.0043），转回比例保持一致。
    # 单位换算常量见 core/panel_schema（引擎面板契约的唯一事实来源）。
    from ..panel_schema import TURNOVER_PERCENT_TO_RATIO
    df["turnover"] = df["turnover"] / TURNOVER_PERCENT_TO_RATIO
    adj = (adj or "qfq").strip().lower()
    if adj == "qfq":
        if last_adj is None:
            snap = _load_last_adj()
            if snap is not None and len(snap):
                present = df["ts_code"].unique()
                last_adj = snap[snap["ts_code"].isin(present)]
            if last_adj is None or len(last_adj) == 0:
                # 无快照时回退：取查询区间内各股票最新因子（原逻辑）
                last_adj = (df.groupby("ts_code", observed=True)["adj_factor"]
                            .last().reset_index()
                            .rename(columns={"adj_factor": "last_adj"}))
            else:
                # 快照缺股票（如停牌未出现在最后交易日）时，用区间内最新因子补齐，
                # 避免 merge 后 last_adj 为 NaN 导致价格全部变成 NaN。
                range_last = (df.groupby("ts_code", observed=True)["adj_factor"]
                              .last().reset_index()
                              .rename(columns={"adj_factor": "last_adj"}))
                missing = range_last[~range_last["ts_code"].isin(last_adj["ts_code"])]
                if len(missing):
                    last_adj = pd.concat([last_adj[["ts_code", "last_adj"]], missing],
                                         ignore_index=True)
        df = df.merge(last_adj, on="ts_code", how="left")
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * df["adj_factor"] / df["last_adj"]
    elif adj == "hfq":
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * df["adj_factor"]
    # raw: 不复权原始价，不改动
    df = df.sort_values(["ts_code", "date"])
    g = df.groupby("ts_code", observed=True)
    df["turn20"] = g["turnover"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["am20"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    for c in ("turn20", "am20", "volume"):
        df[c] = df[c].astype("float32")
    df["code"] = df["code"].astype("category")
    out_cols = ["date", "open", "high", "low", "close", "turnover", "amount", "code",
                "turn20", "am20", "volume"]
    if "is_st" in df.columns:
        # 0/1 标记：ST/*ST 涨跌停幅度 5%（缺陷 ED 的本地表来源），与价格口径无关
        df["is_st"] = pd.to_numeric(df["is_st"], errors="coerce").fillna(0.0).astype("int8")
        out_cols.append("is_st")
    if adj == "raw" and "adj_factor" in df.columns:
        # 只有未复权价才带因子：引擎据此按 r=adjfactor[t]/adjfactor[t−1] 记账
        df["adjfactor"] = pd.to_numeric(df["adj_factor"], errors="coerce").fillna(1.0)
        out_cols.append("adjfactor")
    return df[out_cols]


_st_cache_span: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None] = {}


def _st_cache_files() -> list[Path]:
    """α 面板缓存文件（真实 ST 标记的唯一本地来源）。

    目录按序尝试：``QUANT_PANEL_CACHE_DIR`` → 仓库根 → 上一层仓库根
    （worktree 里本地没有 ``artifacts/``，真正缓存留在主工作区）。
    """
    from ..store import PROJECT_ROOT
    env = os.getenv("QUANT_PANEL_CACHE_DIR", "").strip()
    cands = [Path(env)] if env else []
    cands.append(PROJECT_ROOT / "artifacts" / "panel" / "cache")
    cands.append(PROJECT_ROOT.parents[1] / "artifacts" / "panel" / "cache")
    for cache_dir in cands:
        if cache_dir.is_dir():
            files = sorted(cache_dir.glob("panel_v*_all.parquet"))
            if files:
                return files
    return []


def _st_cache_span_of(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """单个缓存文件的日期覆盖（进程内缓存，避免重复扫描）。"""
    key = path.name
    if key in _st_cache_span:
        return _st_cache_span[key]
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None
    try:
        import duckdb
        con = duckdb.connect()
        try:
            row = con.execute(
                f"SELECT min(datetime), max(datetime) FROM read_parquet(['{path.as_posix()}'])"
            ).fetchone()
        finally:
            con.close()
        if row and row[0] is not None:
            span = (pd.Timestamp(row[0]).normalize(), pd.Timestamp(row[1]).normalize())
    except Exception:  # noqa: BLE001 - 读不到就当无覆盖
        span = None
    _st_cache_span[key] = span
    return span


def _load_is_st_from_cache(
    lo: pd.Timestamp, hi: pd.Timestamp
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]] | None:
    """从 α 面板缓存取 ``date/code/is_st``（缺陷 EQ，§70.67）。

    ``quant_dataset`` 年度 ``stock_daily.parquet`` 的 ``is_st`` 在 2018–2024 **全为 0**
    （另有 5~8 万行 NULL），2025 年也只从 2025-04-03 起才有值 ⇒ 引擎在这些区间拿不到
    ST 标记，缺陷 ED 的「ST 按 5% 判涨跌停」整体空转（面板列看着存在、值全是 0，
    ``_st_mask_from_panel`` 又只按「有没有非 NaN」判断，于是把全 0 当「全市场无 ST」）。

    α 面板缓存（``artifacts/panel/cache/panel_v*_all.parquet``）的 ``is_st`` 是建缓存时
    按 Tushare ``stock_st`` 落的，逐年有值（2019-10 起，占比 2.9~3.9%）⇒ 用它补。

    返回 None 表示没有可用缓存；否则返回 ``(长表, 文件实际覆盖区间)``——调用方要拿覆盖
    区间判断「有没有段落落在缓存之外」，那种段落会退回非 ST，必须可见告警。
    """
    files = _st_cache_files()
    if not files:
        return None
    # 取覆盖最宽的单个文件即可（不需要跨文件 union，重叠段同源）
    best: tuple[pd.Timestamp, pd.Timestamp] | None = None
    best_path: Path | None = None
    for f in files:
        span = _st_cache_span_of(f)
        if span is None or span[0] > lo or span[1] < hi:
            continue
        if best is None or (span[1] - span[0]) < (best[1] - best[0]):
            best, best_path = span, f
    if best_path is None:
        # 没有完整覆盖的文件：退一步用重叠最多的那个
        overlap_best = 0.0
        for f in files:
            span = _st_cache_span_of(f)
            if span is None:
                continue
            a, b = max(span[0], lo), min(span[1], hi)
            if b <= a:
                continue
            if (b - a).days > overlap_best:
                overlap_best = float((b - a).days)
                best_path, best = f, span
    if best_path is None or best is None:
        return None
    try:
        import duckdb
        con = duckdb.connect()
        try:
            df = con.execute(
                "SELECT CAST(datetime AS DATE) AS date, instrument AS ts_code, "
                "max(CASE WHEN is_st > 0.5 THEN 1 ELSE 0 END) AS is_st "
                f"FROM read_parquet(['{best_path.as_posix()}']) "
                "WHERE datetime >= ? AND datetime <= ? GROUP BY 1, 2",
                [lo, hi],
            ).df()
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - 缓存不可读时退回旧口径
        return None
    if df is None or df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["ts_code"].astype(str).str[:6]
    df["is_st"] = df["is_st"].astype("int8")
    return df[["date", "code", "is_st"]], best


def _backfill_is_st(panel: pd.DataFrame) -> pd.DataFrame:
    """把 ``is_st`` 补齐成「两路取并」（缺陷 EQ + FA）。

    ``quant_dataset`` 的 ``is_st`` 不能单独当来源：**2018–2024 每年 ``is_st=1`` 行数为 0**、
    2025 年只从 **2025-04-03** 起有值、2026 年只到 **2026-08-14**（之后又全 0）。两路来源：

    | 来源 | 有效区间 |
    |---|---|
    | 面板自带 ``is_st`` | 2025-04-03~2025-12-31、2026-01-05~2026-08-14 |
    | α 面板缓存 ``panel_v*_all`` | 2019-10-08~2026-11-25/27 |
    | 兜底：按非 ST | 区间落在上面之外时打可见告警 |

    **合并语义是「取并」而不是「覆盖」**（2026-12-06 订正，缺陷 FA）：任一路说是 ST 就是 ST。
    覆盖式回填有两处硬伤——①把面板 2025/2026 的一手标记整体丢掉、换成缓存口径（实测两路
    在 2026H1 有 **123** 格、2026-06~12 有 **229** 格只是面板为 ST）；②缓存右端（2026-11-25/27）
    之后的交易日会被**静默清零**，正好在最近的窗口上把缺陷 ED（ST 按 10% 判涨跌停）重新打开。

    第三路「用 ``up_limit/pre_close−1 ≈ ±5%`` 反推 ST」**已实测否掉、不要重复尝试**：
    ``up_limit`` 与 ``is_st`` 是同一个 ETL 写的、寿命逐日相同（2025 都是 04-03 起、
    2026 都是 01-05~08-14，2026-08-17 之后一起变 NULL/0）⇒ 它补不到缓存之外的尾部；
    在 2025 全年 964,280 个「``is_st`` 非 ST」格里只多认出 **184** 格（0.02%），
    且创业板/科创板的 ST 是 20% 板、这条路本来也识别不出。**没有本地第三源**，
    尾部缺口只能靠重建缓存（把 end 推到 2026-12-04）解决。
    """
    if panel is None or panel.empty or "date" not in panel.columns:
        return panel
    d = pd.to_datetime(panel["date"])
    lo, hi = d.min().normalize(), d.max().normalize()
    base = panel.copy()
    base["code"] = base["code"].astype(str).str.zfill(6)
    base["date"] = pd.to_datetime(base["date"])
    own = (
        pd.to_numeric(base["is_st"], errors="coerce").fillna(0).to_numpy() > 0.5
        if "is_st" in base.columns else None
    )
    base = base.drop(columns=[c for c in ("is_st",) if c in base.columns])
    got = _load_is_st_from_cache(lo, hi)
    if got is None:
        print(
            "警告: 面板 is_st 缺本地替代来源（artifacts/panel/cache 不可用或未覆盖 "
            f"{lo.date()}~{hi.date()}），只能用面板自带值（2018–2024 与 2026-08-17 之后"
            "全为 0，等于按板块比例近似），ST 涨跌停判定不可信（缺陷 EQ）",
            file=sys.stderr,
        )
        if own is None:
            return panel
    flags: list = []
    if got is not None:
        st, span = got
        hit = base.merge(st, on=["date", "code"], how="left")["is_st"]
        flags.append(hit.fillna(0).to_numpy() > 0)
        # 缓存没盖满请求区间时露出未覆盖段落（覆盖式回填下这些日子会被静默清零）
        gaps: list[str] = []
        if lo < span[0]:
            gaps.append(f"{lo.date()}~{min(hi, span[0] - pd.Timedelta(days=1)).date()}")
        if hi > span[1]:
            gaps.append(f"{max(lo, span[1] + pd.Timedelta(days=1)).date()}~{hi.date()}")
        if gaps:
            print(
                "警告: α 面板缓存的 is_st 只覆盖 "
                f"{span[0].date()}~{span[1].date()}，请求区间 {lo.date()}~{hi.date()} 的 "
                f"{'、'.join(gaps)} 无缓存标记（缺陷 EQ）——这些交易日退回面板自带 is_st，"
                "面板也为空时按非 ST 处理",
                file=sys.stderr,
            )
    if own is not None:
        flags.append(own)
    total = flags[0].copy()
    for f in flags[1:]:
        total = total | f
    merged = base.copy()
    merged["is_st"] = total.astype("int8")
    merged["code"] = merged["code"].astype("category")
    # 列序稳定：is_st 追加在末尾（与 _finalize_stock_df 的契约一致）
    ordered = [c for c in panel.columns if c != "is_st"]
    return merged[ordered + ["is_st"]]


def _finalize_panel_df(df: pd.DataFrame) -> pd.DataFrame:
    """把 DuckDB 查询结果整理成引擎面板口径（与 _finalize_stock_df 输出一致）。"""
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"])
    for c in ("turn20", "am20", "volume"):
        if c in df.columns:
            df[c] = df[c].astype("float32")
    df["code"] = df["code"].astype("category")
    cols = [c for c in ("date", "open", "high", "low", "close", "turnover",
                        "amount", "code", "turn20", "am20", "volume")
            if c in df.columns]
    return df[cols]


def _duck_query(sql: str, params: list) -> pd.DataFrame | None:
    """DuckDB 查询；不可用/失败返回 None，由调用方回退。"""
    try:
        from ..db import query as duck_query
        return duck_query(sql, params)
    except Exception:
        return None


def _panel_sql_where(start: str | None, end: str | None,
                     codes: list[str] | None) -> tuple[str, list]:
    conds: list[str] = []
    params: list = []
    if start:
        conds.append("date >= CAST(? AS DATE)")
        params.append(start)
    if end:
        conds.append("date <= CAST(? AS DATE)")
        params.append(end)
    if codes:
        six = sorted({str(c).zfill(6) for c in codes})
        marks = ", ".join(["?"] * len(six))
        conds.append(f"code IN ({marks})")
        params.extend(six)
    else:
        # 未显式指定股票池时按开关排除板块（北交所/科创板/创业板）
        excluded: list[str] = []
        if _exclude_bse_enabled():
            excluded += ["92", "83", "87", "43"]
        if _exclude_kechuang_enabled():
            excluded += ["688", "689"]
        if _exclude_chinext_enabled():
            excluded += ["300", "301"]
        if excluded:
            like = " OR ".join(f"code LIKE '{p}%'" for p in excluded)
            conds.append(f"NOT ({like})")
    return (" AND ".join(conds) if conds else "1=1"), params


def _duck_panel_slice(start: str | None = None, end: str | None = None,
                      codes: list[str] | None = None) -> pd.DataFrame:
    """用 DuckDB 在预计算 panel.parquet 上做区间/股票池过滤。

    因子（turn20/am20）已由每日刷新预计算好，这里只做 pyarrow/DuckDB
    下推读取，返回筛选后的小 DataFrame；不在请求路径上对 1170 万行
    stock_daily 现算窗口因子（实测窗口 SQL 在 3.6G 机器上峰值 3GB+）。
    """
    where, params = _panel_sql_where(start, end, codes)
    sql = f"""
    SELECT date, open, close, turnover, amount, code, turn20, am20, volume
    FROM panel
    WHERE {where}
    ORDER BY code, date
    """
    df = _duck_query(sql, params)
    if df is None or df.empty:
        raise RuntimeError("DuckDB 面板为空")
    return _finalize_panel_df(df)


def _pg_parquet_end() -> str:
    """quant_dataset 最新年度 stock_daily 的最新交易日。"""
    latest = _cne_latest_year_file()
    if latest is None:
        return ""
    dates = pd.read_parquet(latest, columns=["trade_date"])
    return str(pd.Timestamp(dates["trade_date"].max()).date())

def _code_to_ts_map() -> dict[str, str]:
    """6 位代码 -> 完整 ts_code（从 cne 最新年度日线 ts_code 去重推导）。"""
    latest = _cne_latest_year_file()
    if latest is None:
        return {}
    try:
        df = pd.read_parquet(latest, columns=["ts_code"])
        codes = sorted(df["ts_code"].astype(str).unique())
        return {str(c)[:6].zfill(6): c for c in codes}
    except Exception:
        return {}
    return {}


def _load_panel_pg_parquet(start: str | None = None, end: str | None = None,
                           codes: list[str] | None = None,
                           adj: str = "raw") -> pd.DataFrame:
    """从 CNEquant_dataset 年度 stock_daily 合并构建回测面板。

    使用 DuckDB glob 多文件读取 + 谓词下推，避免把全部年度数据载入内存。

    adj 默认 **raw**（缺陷 EN，§70.65）：这是**引擎面板**，整手取整/最低佣金/
    参与率/涨跌停都要落在真实成交价上。旧默认 qfq 有两个静默后果：
      ① 前复权价让高价股看起来便宜（002594.SZ 2025-07-29 除权前 337 元 →
         qfq 111 元），10 万本金能买的名数被系统性放大 ⇒ 可执行性被高估；
      ② 前复权锚点是最新 adj_factor，**每拉一次新分红，历史回测数字就会漂移**
         ⇒ 同一窗口不可复现。
    """
    years = _cne_daily_years()
    if not years:
        raise FileNotFoundError(f"quant_dataset 下无日频数据: {_CNE_DAILY_GLOB}")
    if end is None:
        end = _pg_parquet_end()
    calc_start = start or PANEL_START
    if start:
        calc_start = (pd.Timestamp(start)
                      - pd.Timedelta(days=FACTOR_BUFFER_DAYS)).date().isoformat()
    filters: list = []
    if codes:
        code_map = _code_to_ts_map()
        ts_codes = [code_map.get(str(c).zfill(6), f"{str(c).zfill(6)}.SZ")
                    for c in codes]
        filters.append(("ts_code", "in", ts_codes))
    filters.append(("trade_date", ">=", pd.Timestamp(calc_start).date()))
    filters.append(("trade_date", "<=", pd.Timestamp(end).date()))
    cols = ["ts_code", "trade_date", "open", "high", "low", "close",
            "vol", "amount", "turnover_rate", "adj_factor", "is_st"]

    # 只读覆盖查询区间的年度文件，减少 IO
    y0 = max(int(str(calc_start)[:4]), years[0])
    y1 = min(int(str(end)[:4]), years[-1])
    selected_years = [y for y in years if y0 <= y <= y1]
    if not selected_years:
        raise RuntimeError("cne quant_dataset 无覆盖该日期范围的日频文件")
    files = [str(QUANT_DATASET_DIR / str(y) / str(y) / "day" / "stock_daily.parquet")
             for y in selected_years]
    col_list = ", ".join(cols)
    ts_filter = ""
    params: list = []
    if codes:
        code_map = _code_to_ts_map()
        ts_codes = [code_map.get(str(c).zfill(6), f"{str(c).zfill(6)}.SZ")
                    for c in codes]
        marks = ", ".join(["?"] * len(ts_codes))
        ts_filter = f" AND ts_code IN ({marks})"
        params = ts_codes
    file_list = ", ".join(f"'{f}'" for f in files)
    # 未显式指定股票池时按开关排除板块（北交所/科创板/创业板）
    board_filter = ""
    if not codes:
        excluded: list[str] = []
        if _exclude_bse_enabled():
            excluded += ["92", "83", "87", "43"]
        if _exclude_kechuang_enabled():
            excluded += ["688", "689"]
        if _exclude_chinext_enabled():
            excluded += ["300", "301"]
        if excluded:
            like = " OR ".join(f"ts_code LIKE '{p}%'" for p in excluded)
            board_filter = f" AND NOT ({like})"
    sql = (
        f"SELECT {col_list} FROM read_parquet([{file_list}]) "
        f"WHERE trade_date >= ? AND trade_date <= ?{ts_filter}{board_filter}"
    )
    import duckdb
    con = duckdb.connect()
    try:
        df = con.execute(sql, [calc_start, end] + params).df()
    finally:
        con.close()
    if len(df) == 0:
        raise RuntimeError("cne 面板为空")
    df = df.rename(columns={"trade_date": "date", "vol": "volume",
                            "turnover_rate": "turnover"})
    return _backfill_is_st(_finalize_stock_df(df, adj=adj))


def _load_panel_precomputed(start: str | None = None, end: str | None = None,
                            codes: list[str] | None = None) -> pd.DataFrame:
    """读预计算 panel.parquet（已含 turn20/am20），pyarrow 下推区间/股票池过滤。"""
    if PANEL_FILE.exists():
        path = PANEL_FILE
    elif PANEL_PATH.exists():
        path = PANEL_PATH
    else:
        raise FileNotFoundError(f"面板数据不存在: {PANEL_PATH} 或 {PANEL_FILE}")
    filters: list = []
    if codes:
        filters.append(("code", "in", [str(c).zfill(6) for c in codes]))
    if start:
        filters.append(("date", ">=", pd.Timestamp(start)))
    if end:
        filters.append(("date", "<=", pd.Timestamp(end)))
    try:
        panel = pd.read_parquet(path, filters=filters or None)
    except Exception:
        panel = pd.read_parquet(path)
        if start:
            panel = panel[panel["date"] >= pd.Timestamp(start)]
        if end:
            panel = panel[panel["date"] <= pd.Timestamp(end)]
        if codes:
            panel = panel[panel["code"].isin([str(c).zfill(6) for c in codes])]
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    panel["date"] = pd.to_datetime(panel["date"])
    for c in ("turn20", "am20", "volume"):
        if c in panel.columns and panel[c].dtype == "float64":
            panel[c] = panel[c].astype("float32")
    # is_st 与价格口径无关，有就透传（缺陷 EO，§70.66）：这条回退路径是**前复权**
    # 面板，`adjfactor` 必须继续缺席（否则 EC 双算），但 ST 标记缺席会让引擎
    # 退回 10% 板块幅度判涨跌停（缺陷 ED 老口径，超额偏乐观 6.0~14.5pp）。
    if "is_st" in panel.columns:
        panel["is_st"] = pd.to_numeric(panel["is_st"], errors="coerce").fillna(0.0).astype("int8")
    if "adjfactor" in panel.columns:
        # 纪律㊹：`adjfactor` 与已复权价格**不得共存**——这条路径是前复权刻度，
        # 因子若被引擎看到就会把企业行为再记一次（双算）。宁可丢掉并告警。
        panel = panel.drop(columns=["adjfactor"])
        print("警告: 预计算面板是前复权口径，已丢弃 adjfactor（避免除权记账双算）",
              file=sys.stderr)
    panel["code"] = panel["code"].astype("category")
    return panel


def _load_panel_impl(start: str | None = None, end: str | None = None,
                     codes: list[str] | None = None,
                     price_basis: str = "raw") -> pd.DataFrame:
    unbounded = start is None and end is None and codes is None
    # CNE 优先：QUANT_USE_CNE=1 时先走 CNE reader（读同一份文件，口径已验证一致），
    # 失败回退旧路径。全量（无任何过滤）仍用预计算 panel 避免整表构造。
    if _USE_CNE and not unbounded:
        try:
            from ..cne_reader import load_stock_daily
            return load_stock_daily(codes=codes, start=start, end=end,
                                    adjust=price_basis)
        except Exception as exc:
            print(f"[cne] CNE 面板加载失败，回退旧路径: {exc}", file=sys.stderr)
    if DATA_SOURCE in ("cne", "pg", "pg_parquet"):
        if unbounded:
            # 全量面板直接用预计算文件（已有 turn20/am20），避免把
            # 1170 万行 stock_daily 重新构造成 pandas（3.6G 机器会 OOM）。
            try:
                return _load_panel_precomputed()
            except Exception as exc:
                print(f"预计算面板加载失败: {exc}", file=sys.stderr)
        try:
            return _load_panel_pg_parquet(start=start, end=end, codes=codes,
                                          adj=price_basis)
        except Exception as exc:
            print(f"Tushare parquet 面板加载失败: {exc}", file=sys.stderr)
    return _load_panel_precomputed(start=start, end=end, codes=codes)


def load_panel(start: str | None = None, end: str | None = None,
               codes: list[str] | None = None,
               price_basis: str = "raw") -> pd.DataFrame:
    """加载回测引擎股票面板，并对面板契约做软校验。

    price_basis（缺陷 EN，§70.65）：**默认 `raw`**（不复权真实成交价 + `adjfactor`）。
    引擎是「按真实价格下单、按 adjfactor 比值记账」的记账链（缺陷 EC/EL），
    只有 raw 口径才成立；`qfq` 只用于前端画图/信号面板这类「只要收益率形状」的场景。
    预计算 panel.parquet 回退路径仍是前复权且无 adjfactor，此时引擎会打印
    可见告警并退回旧口径（纪律⑭）。

    软校验：结构不满足 ENGINE_PANEL_SPEC 时打印警告但不中断，
    避免存量数据/个别分支破坏现有调用；新写数据路径（panel_schema
    转换器）仍是硬校验。
    """
    panel = _load_panel_impl(start=start, end=end, codes=codes,
                             price_basis=price_basis)
    try:
        from ..panel_schema import validate_engine_panel
        validate_engine_panel(panel)
    except ValueError as exc:
        print(f"[data] 引擎面板契约校验未通过（继续使用）: {exc}",
              file=sys.stderr)
    return panel


def _prefer_fresh_signal_panel(df: pd.DataFrame, start: str | None,
                               end: str | None,
                               codes: list[str]) -> pd.DataFrame:
    """预计算面板明显落后日线湖时，改读日线湖（缺陷 JF，§70.166）。

    `_duck_panel_slice` 读的是 `data/stock/panel.parquet`（每日刷新产物，含 turn20/am20）。
    刷新一停，这份文件就静止不动，而名单链路对照的仍是它自己的右端 ⇒ 所有「滞后」
    校验（缺陷 JD 的 `lag_trading_days`）都读到 0，页面完全看不出名单是三个月前的。
    湖的右端由 `_pg_parquet_end()` 给出（与回测/面板缓存同源），差距超阈值就换源。
    """
    if df is None or df.empty or "date" not in df.columns:
        return df
    pre_edge = pd.Timestamp(pd.to_datetime(df["date"]).max())
    try:
        lake_edge = pd.Timestamp(_pg_parquet_end())
    except Exception as exc:
        print(f"警告: 信号面板新鲜度校验失败（{exc}）⇒ 继续用预计算面板，"
              f"右端 {pre_edge.date()}（缺陷 JF）", file=sys.stderr)
        return df
    lag_days = int((lake_edge - pre_edge).days)
    if lag_days <= SIGNAL_PANEL_STALE_DAYS:
        return df
    print(f"警告: 名单链路的预计算面板停在 {pre_edge.date()}，日线湖已到 "
          f"{lake_edge.date()}（落后 {lag_days} 个自然日 > {SIGNAL_PANEL_STALE_DAYS}）"
          f"⇒ 改读日线湖现算行情（缺陷 JF，§70.166）", file=sys.stderr)
    try:
        fresh = _load_panel_pg_parquet(start=start, end=end, codes=codes)
    except Exception as exc:
        print(f"警告: 日线湖读取失败（{exc}）⇒ 退回预计算面板，名单仍停在 "
              f"{pre_edge.date()}（缺陷 JF）", file=sys.stderr)
        return df
    if fresh is None or fresh.empty:
        print(f"警告: 日线湖返回空面板 ⇒ 退回预计算面板，名单仍停在 "
              f"{pre_edge.date()}（缺陷 JF）", file=sys.stderr)
        return df
    return fresh


def load_signal_panel(codes: list[str], end: str | None = None) -> pd.DataFrame:
    """信号面板轻量加载：只拉最近 ~2 年行情，不加载 2020 年至今全量。

    信号因子最长只看 60 个交易日，2 年窗口（约 550 个交易日）足够覆盖。
    科技TMT（约 90 只）只需 5~6 万行，内存有界，响应也快。
    """
    if not codes:
        raise RuntimeError("信号股票池为空")
    if DATA_SOURCE in ("cne", "pg", "pg_parquet"):
        calc_start = (pd.Timestamp(end or pd.Timestamp.today())
                      - pd.Timedelta(days=SIGNAL_LOOKBACK_DAYS + FACTOR_BUFFER_DAYS * 2)
                      ).date().isoformat()
        if PANEL_FILE.exists():
            try:
                df = _duck_panel_slice(start=calc_start, end=end, codes=codes)
                return _prefer_fresh_signal_panel(df, calc_start, end, codes)
            except Exception as exc:
                print(f"[duck] 信号面板加载失败，改读日线湖: {exc}",
                      file=sys.stderr)
        return _load_panel_pg_parquet(start=calc_start, end=end, codes=codes)
    return _load_panel_precomputed(start=calc_start, end=end, codes=codes)


def load_panel_codes() -> set[str]:
    """轻量返回股票面板全部代码（不加载整张面板），用于构建股票池。"""
    global _panel_codes_cache
    # 缓存键含板块过滤开关状态：开关切换后自动重建，避免返回错误口径的股票池
    cache_key = "|".join([
        "bse1" if _exclude_bse_enabled() else "bse0",
        "kc1" if _exclude_kechuang_enabled() else "kc0",
        "cyb1" if _exclude_chinext_enabled() else "cyb0",
    ])
    if _panel_codes_cache is not None and _panel_codes_cache[0] == cache_key:
        return _panel_codes_cache[1]
    codes: set[str] = set()
    if DATA_SOURCE in ("cne", "pg", "pg_parquet"):
        try:
            latest = _cne_latest_year_file()
            if latest is not None:
                df = pd.read_parquet(latest, columns=["ts_code"])
                codes = {str(c)[:6].zfill(6) for c in df["ts_code"]}
                codes = _excluded_code_mask(codes)
        except Exception:
            codes = set()
    if not codes:
        path = PANEL_FILE if PANEL_FILE.exists() else PANEL_PATH
        if path.exists():
            codes = set(pd.read_parquet(path, columns=["code"])
                        ["code"].astype(str).str.zfill(6).unique())
            codes = _excluded_code_mask(codes)
    _panel_codes_cache = (cache_key, codes)
    return codes


def load_stock_detail(code: str, days: int = 250, adj: str = "qfq") -> pd.DataFrame:
    """单只股票复权行情 + turn20/am20，只查 Tushare parquet 单股，避免加载整张面板。

    adj: qfq/hfq/raw，见 _finalize_stock_df。raw/hfq 的历史价不随最新分红漂移，
    适合需要稳定历史图的展示场景；回测/信号仍使用 qfq（默认）。
    """
    code = str(code).zfill(6)
    adj = (adj or "qfq").strip().lower()
    if adj not in ("qfq", "hfq", "raw"):
        adj = "qfq"
    if _USE_CNE:
        try:
            from ..cne_reader import load_stock_daily_single
            return load_stock_daily_single(code, days=days, adjust=adj)
        except Exception as exc:
            print(f"[cne] CNE 单股读取失败，回退旧路径: {exc}", file=sys.stderr)
    if DATA_SOURCE in ("cne", "pg", "pg_parquet"):
        try:
            code_map = _code_to_ts_map()
            ts_codes = [code_map.get(code, f"{code}.SZ"), f"{code}.SH", f"{code}.BJ"]
            cols = ["ts_code", "trade_date", "open", "high", "low", "close",
                    "vol", "amount", "turnover_rate", "adj_factor"]
            years = _cne_daily_years()
            if not years:
                raise FileNotFoundError("quant_dataset 下无日频数据")
            file_list = ", ".join(
                f"'{QUANT_DATASET_DIR / str(y) / str(y) / 'day' / 'stock_daily.parquet'}'"
                for y in years)
            col_list = ", ".join(cols)
            marks = ", ".join(["?"] * len(ts_codes))
            import duckdb
            con = duckdb.connect()
            try:
                df = con.execute(
                    f"SELECT {col_list} FROM read_parquet([{file_list}]) "
                    f"WHERE ts_code IN ({marks})",
                    ts_codes,
                ).df()
            finally:
                con.close()
            if not df.empty:
                df = df.rename(columns={"trade_date": "date", "vol": "volume",
                                        "turnover_rate": "turnover"})
                return _finalize_stock_df(df, adj=adj).tail(days).reset_index(drop=True)
        except Exception:
            pass
    panel = load_panel()
    sub = panel[panel["code"] == code].sort_values("date")
    return sub.tail(days).reset_index(drop=True)


def pred_code_key(code) -> str:
    """把任意代码标签归一成 pred 文件里的 6 位数字键（缺陷 HH / §70.160）。

    容忍 `'000001'` / `'000001.SZ'` / `600000.SH` / `'1'` 等写法：取第一个 6 位数字段，
    取不到就退回原串并补齐 6 位（与 `scripts/predict_ml_composite.py` 的写入口径一致）。
    """
    s = str(code).strip()
    m = re.search(r"(\d{6})", s)
    if m:
        return m.group(1)
    return s.zfill(6)


def load_pred_scores(codes: list[str] | None = None,
                     cal: pd.DatetimeIndex | None = None,
                     channel: str | None = None) -> pd.DataFrame | None:
    """读 ML 预测分数（默认通道 data/pred_demo.parquet）。

    ``channel`` 指定其它通道（读 ``data/pred_<channel>.parquet``），
    None 时按环境变量 ``QUANT_PRED_CHANNEL`` 解析，再回落 demo。
    返回 date x code 的 score 矩阵，对齐到 cal 交易日历；文件不存在返回 None。
    """
    from ..store import pred_file

    path = pred_file(channel)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.empty or "score" not in df.columns:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # code 规范为 6 位数字：容忍 '000001.SZ' 后缀格式（与 write_pred_parquet 同口径）
    df["code"] = df["code"].map(pred_code_key)
    mat = df.pivot_table(index="date", columns="code", values="score",
                         aggfunc="last").sort_index()
    if cal is not None:
        mat = mat.reindex(cal)
    if codes is not None:
        # 缺陷 HH（§70.160）：请求侧的代码格式必须与写入侧同样归一。
        # `str("000001.SZ").zfill(6)` 还是 `"000001.SZ"`（长度 9 > 6，zfill 是空操作）
        # ⇒ 与 pivot 出来的 6 位列名一个都对不上 ⇒ **整份分数矩阵变全 NaN**，而上游
        # 只看到「没有分数」（修 HG 前完全静默）。凡走
        # `core/panel_schema.alpha_panel_to_engine_frame`（instrument 带 `.SZ/.SH`
        # 后缀）的链路都会撞上它。归一后**列名还原成调用方传入的标签**，
        # 否则下游按 `close.columns` 对齐会二次失配。
        wanted: list[str] = [str(c) for c in codes]
        labels: dict[str, str] = {}
        for c in wanted:
            labels.setdefault(pred_code_key(c), c)   # 同一只票两种写法只留一份
        mat = mat.reindex(columns=pd.Index(list(labels), name=mat.columns.name))
        if list(labels.values()) != list(labels):
            mat.columns = pd.Index(list(labels.values()), name=mat.columns.name)
    return mat


def reset_caches() -> None:
    """数据更新后清空面板/代码缓存，避免 stale。"""
    global _panel_codes_cache
    _panel_codes_cache = None
    reset_last_adj_cache()


def duck_query(sql: str, params=None) -> pd.DataFrame:
    """DuckDB SQL 查询（基于 data/ 下 parquet/csv 的视图）。"""
    from ..db import query
    return query(sql, params)
