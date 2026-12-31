"""归档层的三种「静默」（缺陷 JJ）。

为什么需要这组测试
------------------
`core/backtest_archive.py` 是回测记录的读写口，修前三处行为都会让调用方拿到错误信息：

1. **删除说谎**：`delete_run` 无条件 `return True`（注释称「DuckDB 不报告 rowcount」），
   接口 `/api/backtest/runs/{id}` 直接 `{"ok": True}`。实测在 quant.db 副本上
   `delete_run(999999)` 对一条**不存在**的记录也回 `True` ⇒ 不可逆动作分不清
   「删掉了」与「本来就没有」。
2. **一条坏行打死整张列表**：`list_runs` 对 `params`/`summary` 裸 `json.loads`，
   任何非 JSON 文本直接抛 `JSONDecodeError` ⇒ 列表接口 500；而**同一行** `get_run`
   是容错的（返回原文）。同一个坏行两个入口两套行为。
3. **指纹每次整份哈希**：`data_snapshot_hash` 在 INSERT 的参数元组里算 ⇒ panel.parquet
   实测 **205 MB / 一次 ~150 ms**，每条归档都白读一遍盘，而且这份读发生在**写连接已开**
   之后；文件不存在时静默返回 `None`（盘点存量 39 条归档里 **21 条**该列为空）。

守卫分两类：证据型（真 sqlite 临时库跑 `delete_run`/`list_runs`/`get_run`）与
结构锁（指纹必须在 `with pg.get_conn()` 之前算、列表必须走宽松解析）。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core import backtest_archive as ba
from core import sqldb

TABLE_SQL = """
CREATE TABLE backtest_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT,
    created_at TEXT,
    params TEXT,
    metrics TEXT,
    bench_metrics TEXT,
    nav TEXT,
    bench TEXT,
    drawdown TEXT,
    holdings TEXT,
    trades TEXT,
    summary TEXT,
    data_version TEXT,
    error TEXT,
    data_snapshot_hash TEXT
)
"""


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """把 sqldb 指向临时 sqlite 库（不碰真实 data/quant.db）。"""
    path = tmp_path / "quant.db"
    con = sqlite3.connect(str(path))
    con.execute(TABLE_SQL)
    con.commit()
    con.close()
    monkeypatch.setattr(sqldb, "DB_PATH", path)
    return path


def _insert(path: Path, run_id: int, params: str, summary: str = '{"a": 1}',
            created_at: str = "2026-12-11 10:00:00") -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        "INSERT INTO backtest_runs (run_id, kind, created_at, params, summary, "
        "data_version) VALUES (?, 'backtest', ?, ?, ?, '2026-12-11')",
        (run_id, created_at, params, summary))
    con.commit()
    con.close()


def _count(path: Path, run_id: int) -> int:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return con.execute(
            "SELECT count(*) FROM backtest_runs WHERE run_id = ?", (run_id,)).fetchone()[0]
    finally:
        con.close()


# ── 1. 删除必须区分「删掉了」与「本来就没有」 ────────────────────────────────
def test_delete_run_reports_missing_record(db):
    _insert(db, 1, '{"universe": "全部A股"}')
    assert ba.delete_run(999999) is False
    assert _count(db, 999999) == 0


def test_delete_run_true_only_when_row_was_there(db):
    _insert(db, 42, '{"universe": "全部A股"}')
    assert ba.delete_run(42) is True
    assert _count(db, 42) == 0
    # 幂等：第二次删同一条必须是 False，否则「已删除」永远为真
    assert ba.delete_run(42) is False


def test_delete_run_does_not_touch_other_rows(db):
    _insert(db, 1, "{}")
    _insert(db, 2, "{}")
    assert ba.delete_run(2) is True
    assert _count(db, 1) == 1


def test_delete_endpoint_publishes_both_keys():
    from backend.routers import backtest as bt

    src = Path(bt.__file__).read_text(encoding="utf-8")
    assert '"ok": deleted' in src and '"deleted": deleted' in src
    assert '"run_not_found"' in src


# ── 2. 一条坏行的 JSON 不许打死整张列表 ───────────────────────────────────────
def test_list_runs_survives_broken_json_row(db):
    _insert(db, 1, '{"universe": "全部A股"}')
    _insert(db, 2, "{broken")
    df = ba.list_runs(limit=10)
    assert len(df) == 2
    got = {int(r.run_id): r.params for r in df.itertuples(index=False)}
    assert got[1] == {"universe": "全部A股"}
    assert got[2] == "{broken"          # 原文保留，至少能看出这条记录存在


def test_list_runs_and_get_run_agree_on_bad_row(db):
    """同一个坏行，两个入口必须同一口径（修前一个抛、一个容错）。"""
    _insert(db, 7, "{broken")
    listed = ba.list_runs(limit=5).iloc[0]["params"]
    fetched = ba.get_run(7)["params"]
    assert listed == fetched == "{broken"


def test_get_run_still_parses_good_json(db):
    _insert(db, 8, '{"universe": "ETF", "top_n": 10}')
    assert ba.get_run(8)["params"] == {"universe": "ETF", "top_n": 10}


def test_loads_lenient_truth_table():
    assert ba._loads_lenient(None) is None
    assert ba._loads_lenient([1, 2]) == [1, 2]
    assert ba._loads_lenient('{"a": 1}') == {"a": 1}
    assert ba._loads_lenient("") == ""
    assert ba._loads_lenient("{broken") == "{broken"
    assert ba._loads_lenient('"nan"') == "nan"


# ── 3. 指纹：按 (size, mtime_ns) 缓存、缺文件要出声 ──────────────────────────
class _Counter:
    def __init__(self):
        self.n = 0


@pytest.fixture()
def snap(tmp_path, monkeypatch):
    """伪造一份 panel 文件并统计 sha256 实际被算了几次。"""
    import hashlib as _hashlib

    panel = tmp_path / "panel.parquet"
    panel.write_bytes(b"x" * 4096)
    monkeypatch.setattr(ba, "PANEL_FILE_FOR_TEST", panel, raising=False)

    from core import store
    monkeypatch.setattr(store, "PANEL_FILE", panel)
    monkeypatch.setattr(store, "ETF_PANEL_FILE", tmp_path / "etf_panel.parquet")
    monkeypatch.setattr(store, "FUND_NAV_FILE", tmp_path / "fund_nav.parquet")

    counter = _Counter()
    real = _hashlib.sha256

    class _Wrapped:
        def __new__(cls, *a, **kw):
            counter.n += 1
            return real(*a, **kw)

    monkeypatch.setattr(ba.hashlib, "sha256", _Wrapped)
    ba._SNAPSHOT_CACHE.clear()
    ba._SNAPSHOT_MISS_WARNED.clear()
    return panel, counter


def test_snapshot_hash_cached_across_calls(snap):
    panel, counter = snap
    h1 = ba._data_snapshot_hash({"universe": "全部A股"})
    h2 = ba._data_snapshot_hash({"universe": "全部A股"})
    assert h1 == h2 and len(h1) == 64
    assert counter.n == 1, "同一份文件第二次必须命中缓存（205 MB 不许重读）"


def test_snapshot_hash_recomputed_when_file_changes(snap):
    panel, counter = snap
    first = ba._data_snapshot_hash({"universe": "全部A股"})
    panel.write_bytes(b"y" * 8192)      # size 变
    second = ba._data_snapshot_hash({"universe": "全部A股"})
    assert counter.n == 2 and second != first


def test_snapshot_hash_missing_file_is_none_and_warns_once(snap, capsys, monkeypatch):
    from core.data import panel as panel_mod

    panel, counter = snap
    panel.unlink()
    monkeypatch.setattr(panel_mod, "_cne_latest_year_file", lambda: None)
    assert ba._data_snapshot_hash({"universe": "全部A股"}) is None
    assert ba._data_snapshot_hash({"universe": "全部A股"}) is None
    err = capsys.readouterr().out
    assert err.count("数据快照指纹缺测") == 1     # 只喊一次，不刷屏
    assert counter.n == 0


# ── 4. 结构锁 ────────────────────────────────────────────────────────────────
def _fn_body(name: str) -> str:
    import ast, inspect
    src = inspect.getsource(ba)
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"{name} 不在源码里")


def test_snapshot_hash_is_computed_before_opening_connection():
    body = _fn_body("save_run")
    i_hash = body.find("_data_snapshot_hash(params)")
    i_conn = body.find("pg.get_conn()")
    assert -1 < i_hash < i_conn, "指纹必须在开写连接之前算（205 MB 读不许占着连接）"
    assert "data_snapshot_hash or _data_snapshot_hash" not in body


def test_list_runs_uses_lenient_loader():
    body = _fn_body("list_runs")
    assert "_loads_lenient" in body
    assert "json.loads(" not in body, "列表里不许再有裸 json.loads"


def test_delete_run_checks_existence_first():
    body = _fn_body("delete_run")
    assert "SELECT 1 FROM backtest_runs WHERE run_id" in body
    assert body.count("return False") >= 2
    assert "DuckDB 不报告 rowcount" not in body
