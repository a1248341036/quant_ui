"""账本写侧回归（缺陷 IZ / docs\\audit_platform_20261213.md §1.36）。

修前 `core/ledger.py` 的写侧有三处静默分叉，全部**不报错**，只在「查不到这笔账」时
才发现：

1. `add_transaction` / `add_deposit` 在 DB 写入失败时「回退 CSV」——而
   `load_transactions` 的路径是「DB 有行就用 DB」，CSV 只在 DB 完全不可用时才被读
   ⇒ 那一笔订单接口里永远看不见，`POST /transactions` 照样返回 `{"status":"ok"}`。
2. `migrate_legacy_csv` 靠 `count(*) == 0` 守卫：迁移半途失败（磁盘/锁）后表已非空，
   剩余行**永远**不再迁；重启也救不回来，因为守卫只看「表空不空」。
3. 同一份账本两种日期形状：DB 路 `pd.Timestamp(date).date()`（截到日）、CSV 路
   `pd.Timestamp(date)`（保留 `15:00:00`）。

修后口径：写不进读侧会读的那个存储就抛 `LedgerWriteError`；迁移逐行去重且包在
一个事务里（失败回滚、下次读账本可续）；两侧日期都归一成 `YYYY-MM-DD`。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import core.ledger as L
import core.sqldb as pg

_CSV_HEAD = "date,code,name,action,shares,price,fee,note\n"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """隔离的 DB + 两个 CSV 账本文件，且清掉进程内迁移标记。"""
    db = tmp_path / "q.db"
    monkeypatch.setattr(pg, "DB_PATH", db)
    monkeypatch.setattr(L, "TRANSACTIONS_FILE", tmp_path / "transactions.csv")
    monkeypatch.setattr(L, "DEPOSITS_FILE", tmp_path / "deposits.csv")
    monkeypatch.setattr(L, "_migrated", False)
    pg.create_schema()
    return tmp_path


def _count(table: str) -> int:
    return len(pg.query_df(f"SELECT * FROM {table}"))


def _fail_inserts(fail_on: int | None = 1, exc=None):
    """让第 `fail_on` 次 INSERT 抛错（`None` = 每次都抛）。

    **用独立的 `pytest.MonkeyPatch()`**：与 `env` 夹具共用同一个 `monkeypatch`
    实例时，测试里 `monkeypatch.undo()` 会把夹具的 `DB_PATH` 隔离一起撤销。
    """
    mp = pytest.MonkeyPatch()
    orig = pg._Cursor.execute
    seen = {"n": 0}
    err = exc or sqlite3.OperationalError("database is locked")

    def flaky(self, sql, params=None):
        if "INSERT INTO ledger_" in sql:
            seen["n"] += 1
            if fail_on is None or seen["n"] == fail_on:
                raise err
        return orig(self, sql, params)

    mp.setattr(pg._Cursor, "execute", flaky)
    return mp, seen


# ---------------------------------------------------------------- ① 写失败必须报错
def test_write_failure_raises_and_writes_nowhere(env):
    """DB 写失败 ⇒ 抛 LedgerWriteError；**不许**改道写进读侧不读的 CSV。"""
    L.add_transaction("2024-07-01", "600000", "浦发", "buy", 100, 7.0, 5.0, "先入一笔")
    mp, _ = _fail_inserts(fail_on=1)
    with pytest.raises(L.LedgerWriteError):
        L.add_transaction("2024-07-02", "000001", "平安", "buy", 100, 11.0, 5.0, "PG 故障期间")
    mp.undo()
    assert _count("ledger_transactions") == 1
    assert not L.TRANSACTIONS_FILE.exists(), "修前这一笔会落进 CSV 且接口永远读不到"
    assert list(L.load_transactions()["code"]) == ["600000"]


def test_deposit_write_failure_raises(env):
    mp, _ = _fail_inserts(fail_on=None)
    with pytest.raises(L.LedgerWriteError):
        L.add_deposit("2024-07-01", 10000.0, "首次入金")
    mp.undo()
    assert _count("ledger_deposits") == 0
    assert not L.DEPOSITS_FILE.exists()


def test_bad_fee_fails_before_any_storage(env):
    """`'-'` 这类非数字在**写入口**就失败（修前两侧各 float 一次、都炸，日志还印「回退 CSV」）。"""
    with pytest.raises(L.LedgerWriteError, match="fee"):
        L.add_transaction("2024-07-01", "600000", "浦发", "buy", 100, 7.0, "-", "")
    assert _count("ledger_transactions") == 0
    assert not L.TRANSACTIONS_FILE.exists()


def test_bad_amount_and_bad_date_fail(env):
    with pytest.raises(L.LedgerWriteError, match="amount"):
        L.add_deposit("2024-07-01", "abc")
    with pytest.raises(L.LedgerWriteError, match="日期"):
        L.add_deposit("not-a-date", 100.0)


# ---------------------------------------------------------------- ② 迁移可续且幂等
def _write_legacy_csv(path: Path, n: int = 3) -> None:
    rows = "".join(
        f"2024-06-0{i + 1},60000{i},x,buy,{(i + 1) * 100},7.0,5,\n" for i in range(n)
    )
    path.write_text(_CSV_HEAD + rows, encoding="utf-8")


def test_migration_resumes_after_partial_failure(env):
    """半途失败 ⇒ 事务回滚（DB 仍空）+ 读侧回落 CSV（一笔不丢）+ 下次读账本补齐。"""
    _write_legacy_csv(L.TRANSACTIONS_FILE, 3)
    mp, _ = _fail_inserts(fail_on=2)
    during = L.load_transactions()
    mp.undo()
    assert _count("ledger_transactions") == 0, "迁移必须在一个事务里，失败要整体回滚"
    assert len(during) == 3, "迁移失败时读侧要回落 CSV，不许少行"
    after = L.load_transactions()          # 进程重启后的形态：再迁一次
    assert _count("ledger_transactions") == 3
    assert sorted(after["code"]) == ["600000", "600001", "600002"]
    assert len(L.load_transactions()) == 3


def test_migration_is_idempotent(env):
    _write_legacy_csv(L.TRANSACTIONS_FILE, 3)
    L.load_transactions()
    L._migrated = False                    # 每次「进程重启」都会重进一次
    L.load_transactions()
    assert _count("ledger_transactions") == 3, "去重键失效会产生重复行"


def test_migration_does_not_duplicate_rows_written_directly(env):
    L.add_transaction("2024-06-01", "600000", "x", "buy", 100, 7.0, 5.0, "")
    _write_legacy_csv(L.TRANSACTIONS_FILE, 3)
    L._migrated = False
    df = L.load_transactions()
    assert _count("ledger_transactions") == 3      # 首行与已存在那笔同键 ⇒ 跳过
    assert len(df) == 3


def test_migration_keeps_legacy_dash_fee(env):
    """旧 CSV 里 `fee` 是手工编辑的 `'-'`：迁移侧**宽容**当 0（历史数据不得因一处脏值整批迁不动）。"""
    L.TRANSACTIONS_FILE.write_text(
        _CSV_HEAD + "2024-06-01,600000,x,buy,100,7.0,-\n", encoding="utf-8")
    df = L.load_transactions()
    assert len(df) == 1 and float(df["fee"].iloc[0]) == 0.0


def test_pending_csv_rows_are_reported(env, capsys):
    """DB 非空时 CSV 就没人读 ⇒ 迁移没补齐必须打印可见告警。"""
    L.add_transaction("2024-07-01", "600000", "x", "buy", 100, 7.0, 5.0, "")
    _write_legacy_csv(L.TRANSACTIONS_FILE, 3)
    L._migrated = False
    mp, _ = _fail_inserts(fail_on=1)
    df = L.load_transactions()
    mp.undo()
    assert len(df) == 1
    out = capsys.readouterr().out
    assert "未进库" in out and "2 笔" in out, out


# ---------------------------------------------------------------- ③ 两侧日期同形状
def test_date_normalized_on_db_path(env):
    L.add_transaction("2024-07-03 15:00:00", "600000", "x", "buy", 100, 7.0, 5.0, "")
    row = pg.query_df("SELECT date FROM ledger_transactions")
    assert str(row["date"].iloc[0]) == "2024-07-03"


def test_date_normalized_on_csv_path(env, monkeypatch):
    monkeypatch.setattr(L.pg, "configured", lambda: False)
    L.add_transaction("2024-07-03 15:00:00", "600000", "x", "buy", 100, 7.0, 5.0, "")
    body = L.TRANSACTIONS_FILE.read_text(encoding="utf-8").strip().splitlines()
    assert body[1].startswith("2024-07-03,"), body[1]


def test_deposit_date_normalized(env):
    L.add_deposit(pd.Timestamp("2024-07-03 09:31:00"), 10000.0, "")
    row = pg.query_df("SELECT date FROM ledger_deposits")
    assert str(row["date"].iloc[0]) == "2024-07-03"


# ---------------------------------------------------------------- ④ 接口层不再吞错
def test_router_does_not_swallow_write_errors():
    """`POST /transactions` / `POST /deposits` 必须把 LedgerWriteError 翻成 HTTP 错误。"""
    src = (Path(__file__).resolve().parent.parent
           / "backend" / "routers" / "ledger.py").read_text(encoding="utf-8")
    assert src.count("except LedgerWriteError") == 2
    assert "HTTPException(status_code=400" in src
