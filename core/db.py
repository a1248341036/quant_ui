"""DuckDB 查询层：直接在 data/ 下的 parquet/csv 上提供 SQL 视图。

不复制数据、不依赖外部服务；迁移 = 整个项目目录拷走。
视图基于文件路径，每次查询读取文件最新内容。

并发说明（3.6G 小机）：读进程每次打开只读连接、用完即关；写进程
（每日刷新/本地导入）把新视图写进临时 duck.db 后原子替换正式文件，
避免读进程常驻连接把 duck.db 锁死导致“DuckDB 视图刷新失败”。

Windows 上的两条硬事实（2026-12 实测，缺陷 JI）：
  1. 只要有**任何**进程/线程持有 duck.db 的只读连接，`os.replace` 立刻抛
     `PermissionError [WinError 5]`——跨进程 3 次重试全败、读者一退出就成功。
     所以重试必须装在**写侧**（`_replace_with_retry`），读侧那 3 次重试救不了写侧。
  2. 建库路径必须**进程内互斥**：临时文件名只带 pid 时，同进程两个线程会拿到同一个
     tmp 路径，实测 4 线程冷启动 5/5 轮全失败（3 个 `TransactionException:
     Catalog write-write conflict` + 1 个 `FileNotFoundError`）。
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Sequence

import pandas as pd

try:
    import duckdb
except ImportError:  # pragma: no cover
    duckdb = None

from .store import (DATA_DIR, DB_DIR, INDEX_FILE, PANEL_FILE, QUANT_DATASET_DIR,
                    TECH_FILE, UNIVERSE_FILE)


PG_PARQUET_DIR = DATA_DIR / "pg_parquet"
DUCKDB_FILE = DB_DIR / "duck.db"
DUCKDB_WAL = DB_DIR / "duck.db.wal"
PG_TABLE_NAMES = [
    "stock_daily",
    "stock_basic",
    "share_float",
    "fina_indicator",
    "income",
    "balancesheet",
    "cashflow",
    "dividend",
    "stk_surv",
    "forecast",
    "express",
    "namechange",
    "trade_cal",
    "report_rc",
    "index_weight",
]

# 建库/替换的重试预算（缺陷 JI）。写侧是被读者挡住的一方，必须自己重试；
# 总时长约 7s（0.1+0.15+…+0.5 后进入 0.5 上限），足够覆盖一条图表面板查询
# （实测 panel-info 聚合 0.073s）以及一次导入脚本的自身重叠。
REPLACE_ATTEMPTS = 20
REPLACE_BACKOFF_S = 0.05
REPLACE_BACKOFF_MAX_S = 0.5

# 同进程内串行化「建 tmp + 注册视图 + 原子替换」，避免多线程共用同一个 tmp 文件。
_BUILD_LOCK = threading.Lock()


def _view_sql(name: str, file: Path, columns: dict[str, str] | None = None) -> str | None:
    r"""生成一个视图。**读法按文件后缀选**，不按文件名猜。

    这里曾经写死 `read_csv`，而 `INDEX_FILE` 在 47f91ab4（2026-08-27）已从
    `stock/index.csv` 改成 `stock/index.parquet`（缺陷 JK）⇒ 每次 `refresh_views()` 都在
    `read_csv('…index.parquet')` 上抛 `InvalidInputException: Error when sniffing file …
    It was not possible to automatically detect the CSV parsing dialect`，
    整条写路径**一次都没成功过**；而它又被导入脚本吞成一行 stderr + 退出码 0，所以没人发现。
    盘上现役 `index` 视图还是旧 `index.csv` 的绑定（`read_csv('…\index.csv')`），靠那份
    CSV 还在才活着。
    """
    if not file.exists():
        return None
    path = str(file).replace("'", "''")
    if file.suffix.lower() == ".parquet":
        return f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')"
    cols = ", ".join(f"'{k}': '{v}'" for k, v in (columns or {}).items())
    return (
        f"CREATE OR REPLACE VIEW {name} AS "
        f"SELECT * FROM read_csv('{path}', header=true, columns={{ {cols} }})"
    )


def _pg_parquet_view_sql(name: str) -> str | None:
    if name == "stock_daily":
        # CNEquant_dataset 日频按年分目录，用 DuckDB glob 多文件视图
        glob = str(QUANT_DATASET_DIR / "*" / "*" / "day" / "stock_daily.parquet")
        return (f"CREATE OR REPLACE VIEW {name} AS "
                f"SELECT * FROM read_parquet('{glob}')")
    path = PG_PARQUET_DIR / f"{name}.parquet"
    if not path.exists():
        return None
    p = str(path).replace("'", "''")
    return f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{p}')"


def _register(conn) -> None:
    stmts = [
        _view_sql("panel", PANEL_FILE),
        _view_sql("universe", UNIVERSE_FILE, {"code": "VARCHAR", "name": "VARCHAR"}),
        _view_sql("tech", TECH_FILE, {"code": "VARCHAR", "name": "VARCHAR", "industry": "VARCHAR"}),
        _view_sql(
            "index",
            INDEX_FILE,
            {"date": "DATE", "code": "VARCHAR", "name": "VARCHAR", "open": "DOUBLE", "close": "DOUBLE"},
        ),
    ]
    stmts.extend(_pg_parquet_view_sql(name) for name in PG_TABLE_NAMES)
    for stmt in stmts:
        if stmt:
            conn.execute(stmt)


def _replace_with_retry(src: Path, dst: Path) -> None:
    """原子替换 duck.db；被读者占住时按退避重试，重试耗尽抛具名错误。

    只有「文件被别的连接占住」值得重试：`PermissionError` / `OSError`（Windows 上是
    `[WinError 5] 拒绝访问`）。`FileNotFoundError`（src 已被别的线程替换掉）说明竞争在
    更上层，直接上抛，让调用方看到真实原因而不是一条「占用」文案。
    """
    last_exc: OSError | None = None
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except FileNotFoundError:
            raise
        except OSError as exc:  # PermissionError 是它的子类
            last_exc = exc
            time.sleep(min(REPLACE_BACKOFF_S * (attempt + 1), REPLACE_BACKOFF_MAX_S))
    raise RuntimeError(
        f"duck.db 视图文件替换失败：{REPLACE_ATTEMPTS} 次尝试均被拒绝"
        f"（最后一次 {type(last_exc).__name__}: {last_exc}）。"
        "多半是有进程/线程正持有 duck.db 的只读连接（后端在服务、query_db.py 在跑）；"
        "等它结束后重跑 refresh_views()"
    ) from last_exc


def _build_db_file(force: bool = True) -> None:
    """把当前 parquet/csv 视图写入临时 duck.db，再原子替换正式文件。

    `force=False` 表示「只在文件不存在时补建」：多个线程同时冷启动时，先拿到锁的那个
    建好就返回，后来者看到文件已存在直接跳过，不会重复注册 18 个视图。
    """
    if duckdb is None:
        raise RuntimeError("duckdb 未安装，请先 pip install duckdb")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with _BUILD_LOCK:
        if not force and DUCKDB_FILE.exists():
            return
        # tmp 名带线程 id：即使将来有人绕开 _BUILD_LOCK，也不会两个线程写同一个文件
        tmp = DUCKDB_FILE.with_name(
            f".{DUCKDB_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            if tmp.exists():
                tmp.unlink()
            conn = duckdb.connect(str(tmp))
            try:
                _register(conn)
            finally:
                conn.close()
            _replace_with_retry(tmp, DUCKDB_FILE)
            # 旧文件残留的 WAL 不属于新文件；读进程只读打开不会写盘
            if DUCKDB_WAL.exists():
                try:
                    DUCKDB_WAL.unlink()
                except OSError:
                    pass
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _open(read_only: bool = True):
    if duckdb is None:
        raise RuntimeError("duckdb 未安装，请先 pip install duckdb")
    return duckdb.connect(str(DUCKDB_FILE), read_only=read_only)


def get_conn():
    """兼容接口：返回一个只读连接，调用方负责 close。"""
    if not DUCKDB_FILE.exists():
        _build_db_file(force=False)
    return _open(read_only=True)


def refresh_views() -> None:
    """文件被刷新后重建视图文件（原子替换 duck.db，不依赖已有连接）。

    读者在场时会按 `REPLACE_ATTEMPTS`/`REPLACE_BACKOFF_S` 退避重试；仍然失败则抛
    `RuntimeError`（消息里说明「有进程持有只读连接」），**不要**把它当成「这次没刷新」
    默默放过——新上线的表在 DuckDB 里会一直缺视图。
    """
    _build_db_file()


def query(sql: str, params: Sequence | None = None) -> pd.DataFrame:
    """执行 SQL，返回 pandas DataFrame（每次新建只读连接，用完即关）。"""
    if not DUCKDB_FILE.exists():
        _build_db_file(force=False)
    last_exc = None
    for attempt in range(3):
        try:
            conn = _open(read_only=True)
            try:
                return conn.execute(sql, params or []).df()
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001 - 文件可能正被原子替换
            last_exc = exc
            time.sleep(0.1 * (attempt + 1))
    raise last_exc


def tables() -> list[str]:
    if not DUCKDB_FILE.exists():
        _build_db_file(force=False)
    conn = _open(read_only=True)
    try:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY 1"
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()
