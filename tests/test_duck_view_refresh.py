"""缺陷 JI 回归：DuckDB 视图文件的替换必须重试（写侧），建库必须进程内互斥。

两条病（均已在 `core/db.py` + `scripts/import_local_data.py` 修掉）：

A. **重试装在了不会失败的一侧。** `duck.db` 的刷新方式是「写 tmp → `os.replace` 原子替换」，
   而 Windows 上只要**任何**进程/线程持有该文件的只读连接，`os.replace` 立刻抛
   `PermissionError [WinError 5]`（实测：跨进程读者挂 6 秒，3 次重试全败；读者一退出即刻成功）。
   修前 `query()` 有 3 次重试（注释写着「文件可能正被原子替换」），而真正会被读者挡住的
   `_build_db_file()` **零重试**——于是刷新失败，读侧重试得再勤也没用。

B. **建库路径没有进程内互斥，tmp 名只带 pid。** 同进程两个线程同时发现 `duck.db` 缺失时
   拿到**同一个** tmp 路径：实测 4 线程冷启动 5/5 轮全部失败，3 个
   `TransactionException: Catalog write-write conflict on create …` + 1 个
   `FileNotFoundError`（先完成者已经把 tmp 替换走了）。而且 `refresh_views()` 失败后
   `import_local_data.py` 只往 stderr 打一行、**照常 `return 0`** ⇒ 新增/改名的数据表在
   DuckDB 里没有视图这件事，对机器（同步脚本、退出码、日志扫描）完全不可见。
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import duckdb
import pytest

from core import db

DB_SRC = Path(db.__file__).read_text(encoding="utf-8")
IMPORT_SRC = (
    Path(db.__file__).resolve().parent.parent / "scripts" / "import_local_data.py"
).read_text(encoding="utf-8")


@pytest.fixture()
def duck_in_tmp(tmp_path, monkeypatch):
    """把 `core.db` 的三个模块级路径指到 tmp_path，并清掉重试预算让用例跑得快。"""
    db_file = tmp_path / "db" / "duck.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(db, "DUCKDB_FILE", db_file)
    monkeypatch.setattr(db, "DUCKDB_WAL", db_file.with_name("duck.db.wal"))
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "REPLACE_ATTEMPTS", 20)
    monkeypatch.setattr(db, "REPLACE_BACKOFF_S", 0.02)
    monkeypatch.setattr(db, "REPLACE_BACKOFF_MAX_S", 0.05)
    monkeypatch.setattr(db, "_register", _tiny_register)
    return db_file


def _tiny_register(conn) -> None:
    """等价体：真实 `_register` 建 18 个视图，这里 2 个够用。"""
    conn.execute("CREATE OR REPLACE VIEW panel AS SELECT 1 AS x")
    conn.execute("CREATE OR REPLACE VIEW universe AS SELECT '000001' AS code")


def _leftover_tmp(db_file: Path) -> list[str]:
    return sorted(p.name for p in db_file.parent.glob(f".{db_file.name}.*.tmp"))


def _views(db_file: Path) -> list[str]:
    conn = duckdb.connect(str(db_file), read_only=True)
    try:
        return [r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY 1"
        ).fetchall()]
    finally:
        conn.close()


# ── ① 无占用：直通 ────────────────────────────────────────────────────────────

def test_build_succeeds_when_nobody_holds_a_reader(duck_in_tmp):
    db.refresh_views()
    assert duck_in_tmp.exists()
    assert _views(duck_in_tmp) == ["panel", "universe"]
    assert _leftover_tmp(duck_in_tmp) == []


# ── ② 读者短暂在场：写侧重试最终成功（修前必 PermissionError） ────────────────

def test_replace_retries_until_reader_goes_away(duck_in_tmp):
    db.refresh_views()  # 先有一份文件，才能让读者「占住」它
    holder = duckdb.connect(str(duck_in_tmp), read_only=True)

    def release_later():
        time.sleep(0.3)
        holder.close()

    releaser = threading.Thread(target=release_later)
    releaser.start()
    try:
        db.refresh_views()  # 修前：当场 PermissionError [WinError 5]
    finally:
        releaser.join(timeout=10)
    assert _views(duck_in_tmp) == ["panel", "universe"]
    assert _leftover_tmp(duck_in_tmp) == []


# ── ③ 读者永不释放：具名异常 + tmp 被清理 + 消息说明占用原因 ──────────────────

def test_replace_gives_up_with_named_error_and_cleans_tmp(duck_in_tmp, monkeypatch):
    db.refresh_views()
    monkeypatch.setattr(db, "REPLACE_ATTEMPTS", 3)
    holder = duckdb.connect(str(duck_in_tmp), read_only=True)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            db.refresh_views()
    finally:
        holder.close()
    msg = str(excinfo.value)
    assert "duck.db" in msg and "只读连接" in msg
    assert str(db.REPLACE_ATTEMPTS) in msg
    # 原始 WinError 作为 cause 留档（不是被换成一句「刷新失败」）
    assert isinstance(excinfo.value.__cause__, OSError)
    assert _leftover_tmp(duck_in_tmp) == []


# ── ④ 冷启动补建：文件不存在 → 建好并留下视图 ────────────────────────────────

def test_query_builds_missing_file(duck_in_tmp):
    assert not duck_in_tmp.exists()
    df = db.query("SELECT count(*) AS n FROM panel")
    assert int(df.iloc[0]["n"]) == 1
    assert duck_in_tmp.exists()
    assert _views(duck_in_tmp) == ["panel", "universe"]


# ── ⑤ 并发冷启动：8 线程同时进来，全部成功且只建一次 ─────────────────────────

def test_concurrent_cold_start_builds_once(duck_in_tmp, monkeypatch):
    replaces: list[int] = []
    real_replace = db._replace_with_retry

    def counting_replace(src, dst):
        replaces.append(1)
        return real_replace(src, dst)

    def slow_register(conn) -> None:
        _tiny_register(conn)
        time.sleep(0.05)  # 放大竞争窗口：修前这里就是 write-write conflict

    monkeypatch.setattr(db, "_register", slow_register)
    monkeypatch.setattr(db, "_replace_with_retry", counting_replace)

    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker():
        try:
            barrier.wait(timeout=10)
            db.query("SELECT count(*) AS n FROM panel")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert errors == []
    assert len(replaces) == 1  # 后来者看到文件已存在直接跳过，不重复注册视图
    assert _views(duck_in_tmp) == ["panel", "universe"]


# ── ⑥ 导入脚本：视图刷新失败必须给非零退出码（修前恒 0） ─────────────────────

def _run_import(tmp_path, monkeypatch, refresh_fails: bool) -> int:
    sys.path.insert(0, str(Path(db.__file__).resolve().parent.parent / "scripts"))
    import import_local_data as imp  # noqa: PLC0415

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    src_root = tmp_path / "staging"
    (src_root / "stock").mkdir(parents=True, exist_ok=True)
    (src_root / "stock" / "universe.csv").write_text(
        "code,name\n000001,PA\n", encoding="utf-8")

    monkeypatch.setattr(imp, "DATA_DIR", data_dir)
    monkeypatch.setattr(imp, "LOCAL_FILES", ["stock/universe.csv"])

    if refresh_fails:
        def boom():
            raise RuntimeError("duck.db 视图文件替换失败：20 次尝试均被拒绝")

        monkeypatch.setattr(db, "refresh_views", boom)
    else:
        monkeypatch.setattr(db, "refresh_views", lambda: None)

    monkeypatch.setattr(sys, "argv", [
        "import_local_data.py",
        "--src", str(src_root),
        "--backup-dir", str(tmp_path / "backup"),
    ])
    return imp.main()


def test_import_returns_3_when_view_refresh_fails(tmp_path, monkeypatch, capfd):
    assert _run_import(tmp_path, monkeypatch, refresh_fails=True) == 3
    err = capfd.readouterr().err
    assert "duck.db 视图未刷新" in err
    # 原始异常类型要留在日志里，不能只剩一句废话
    assert "RuntimeError" in err


def test_import_returns_0_when_view_refresh_ok(tmp_path, monkeypatch):
    assert _run_import(tmp_path, monkeypatch, refresh_fails=False) == 0


# ── ⑦ 源码结构锁：不许再出现「写侧零重试」与「无锁建库」 ─────────────────────

def test_os_replace_only_lives_in_the_retry_helper():
    assert DB_SRC.count("os.replace(") == 1, "原子替换只允许出现在 _replace_with_retry 内"
    helper_at = DB_SRC.index("def _replace_with_retry")
    call_at = DB_SRC.index("os.replace(")
    build_at = DB_SRC.index("def _build_db_file")
    assert helper_at < call_at < build_at, "os.replace 必须在 _replace_with_retry 体内"


def test_build_is_serialized_in_process():
    body = DB_SRC[DB_SRC.index("def _build_db_file"):DB_SRC.index("def _open(")]
    assert "with _BUILD_LOCK:" in body, "建库/替换必须在进程内互斥"
    assert "threading.get_ident()" in body, "tmp 名必须逐线程唯一，否则同进程互写"
    assert "_replace_with_retry(tmp, DUCKDB_FILE)" in body, "替换必须走带重试的助手"
    # 三处「文件不存在才补建」的调用都必须是非强制版，否则并发时会重复注册全部视图
    for caller in ("def get_conn(", "def query(", "def tables("):
        seg = DB_SRC[DB_SRC.index(caller):]
        assert "_build_db_file(force=False)" in seg[:400], f"{caller} 应传 force=False"


def test_import_script_does_not_swallow_view_failure():
    seg = IMPORT_SRC[IMPORT_SRC.index("views_ok = True"):]
    assert "return 3" in seg, "视图刷新失败必须改变退出码"
    assert "views_ok = False" in seg
    assert "{type(exc).__name__}" in seg, "异常类型必须进日志"


# ── ⑧ 缺陷 JK：视图的读法必须按后缀选（index 已是 parquet，仍被 read_csv 读） ──

def test_view_sql_picks_reader_by_suffix(tmp_path):
    parquet = tmp_path / "index.parquet"
    parquet.write_bytes(b"PAR1")  # 只看生成的 SQL，不需要真数据
    csv = tmp_path / "universe.csv"
    csv.write_text("code,name\n", encoding="utf-8")
    assert "read_parquet(" in db._view_sql("index", parquet)
    assert "read_csv(" in db._view_sql("universe", csv, {"code": "VARCHAR"})
    assert db._view_sql("index", tmp_path / "nope.parquet") is None


def test_real_register_works_with_parquet_index(tmp_path, monkeypatch):
    """修前这条必红：`_register` 拿 `read_csv` 去 sniff `index.parquet`。"""
    panel = tmp_path / "panel.parquet"
    index = tmp_path / "index.parquet"
    tech = tmp_path / "tech.csv"
    universe = tmp_path / "universe.csv"
    tech.write_text("code,name,industry\n000001,PA,bank\n", encoding="utf-8")
    universe.write_text("code,name\n000001,PA\n", encoding="utf-8")

    conn = duckdb.connect()
    try:
        conn.execute("COPY (SELECT CAST('2024-01-02' AS DATE) AS date, '000001' AS code, "
                     "'PA' AS name, 10.0 AS open, 10.5 AS \"close\") "
                     f"TO '{str(index).replace(chr(92), '/')}' (FORMAT PARQUET)")
        conn.execute("COPY (SELECT 1 AS x) "
                     f"TO '{str(panel).replace(chr(92), '/')}' (FORMAT PARQUET)")

        monkeypatch.setattr(db, "PANEL_FILE", panel)
        monkeypatch.setattr(db, "INDEX_FILE", index)
        monkeypatch.setattr(db, "TECH_FILE", tech)
        monkeypatch.setattr(db, "UNIVERSE_FILE", universe)
        monkeypatch.setattr(db, "PG_TABLE_NAMES", [])  # 只验 4 个文件视图

        db._register(conn)
        names = [r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY 1").fetchall()]
        assert names == ["index", "panel", "tech", "universe"]
        assert conn.execute('SELECT count(*) FROM "index"').fetchone()[0] == 1
        assert conn.execute('SELECT "close" FROM "index"').fetchone()[0] == 10.5
    finally:
        conn.close()
