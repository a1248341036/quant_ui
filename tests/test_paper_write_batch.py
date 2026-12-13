"""模拟盘落库的批量事务（缺陷 JX，§4 性能热点 ③）回归测试。

背景：`core/paper/storage.py::_ex` / `_ex_id` 修前每条语句都 `pg.get_conn()`
——新开 sqlite 连接 + 三条 PRAGMA。实测成本（`.temp/au_r22_conn.py`，本机
WAL / synchronous=NORMAL，2000 条 INSERT）：

| 写法 | 总耗时 | 每条 |
|---|---|---|
| 每条语句一次连接（修前） | 7444.8 ms | **3.722 ms** |
| 单连接不显式事务 | 58.8 ms | 0.029 ms |
| 单连接 + 单事务（修后） | 6.8 ms | 0.003 ms |

模拟盘一次全量重放要落 7~9 百条估值 + 上千条订单/成交/持仓 ⇒ 纯连接开销
≈ 10 秒以上。修法不是改任何一条 SQL 的语义，而是把**一段**落库收进一个连接
+ 一个事务（`storage.batch_writes`），并让两条重放路径（事件腿 / 因子腿）
各自的「清空 → 重放 → 估值 → 持仓 → 记事件 → 推进日期」整段走它。

本测试钉住五条：
  1. 批内 N 条写入只开 **1** 个连接（修前 N 个）；
  2. 正常结束**可见**：批后另开连接能读到全部行；
  3. 异常**整段回滚**：抛错后一行都不留，且回滚有可见打印；
  4. 嵌套复用最外层事务，不多开连接；
  5. 批外行为不变（逐条各自提交），且 `_ex_id` 在批内仍返回自增 id；
外加一条结构性锁定：两条重放路径的落库段确实被 `batch_writes` 包住，
且批内没有 `_q` 读（批内读不到未提交行，这是刻意边界）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core import sqldb as pg
from core.paper import account as pacct
from core.paper import details as pdet
from core.paper import storage as st


@pytest.fixture()
def paper_db(tmp_path, monkeypatch):
    """临时 sqlite 库 + 临时 JSON 回退目录（不碰 data/quant.db）。"""
    monkeypatch.setattr(pg, "DB_PATH", tmp_path / "paper_test.db")
    monkeypatch.setattr(st, "PAPER_DIR", tmp_path / "paper")
    monkeypatch.setattr(st, "PAPER_FILE", tmp_path / "paper" / "paper_store.json")
    monkeypatch.setattr(st, "_cols_checked", False, raising=False)
    pg.create_schema()
    st._ensure_columns()
    acc = pacct.create_account(name="JX-批事务", strategy_name="s", factor="close",
                            ascending=True, top_n=3, strategy_type="factor")
    return int(acc["id"])


def _count_connects(monkeypatch) -> list[int]:
    """把 `pg._connect` 包一层计数（不改变行为）。"""
    box = [0]
    real = pg._connect

    def _wrapped():
        box[0] += 1
        return real()

    monkeypatch.setattr(pg, "_connect", _wrapped)
    return box


def _snap(i: int) -> dict:
    return {"date": f"2024-03-{i + 1:02d}", "cash": 1000.0 + i,
            "market_value": 500.0, "equity": 1500.0 + i, "pnl": 500.0,
            "pnl_pct": 0.5}


def _snap_count(aid: int) -> int:
    df = pg.query_df("SELECT COUNT(*) AS n FROM paper_equity_snapshots"
                     " WHERE account_id=%s", (aid,))
    return int(df.iloc[0]["n"])


def test_batch_uses_single_connection(paper_db, monkeypatch):
    aid = paper_db
    box = _count_connects(monkeypatch)
    n = 40
    with st.batch_writes("测试批"):
        for i in range(n):
            pdet._add_snapshot(aid, _snap(i))
    assert box[0] == 1, f"批内 {n} 条写入应只开 1 个连接，实测 {box[0]}"
    assert _snap_count(aid) == n


def test_without_batch_each_statement_opens_connection(paper_db, monkeypatch):
    """批外行为不变：仍是逐条各自提交（对照组，防止把批量语义扩散到全局）。"""
    aid = paper_db
    box = _count_connects(monkeypatch)
    for i in range(5):
        pdet._add_snapshot(aid, _snap(i))
    assert box[0] == 5, f"批外应每条一次连接，实测 {box[0]}"
    assert _snap_count(aid) == 5


def test_batch_commits_and_is_visible(paper_db):
    aid = paper_db
    with st.batch_writes("提交"):
        pdet._add_snapshot(aid, _snap(0))
        pdet._add_snapshot(aid, _snap(1))
    # 另开连接（批外）读到，说明 COMMIT 生效而非留在未提交事务里
    assert _snap_count(aid) == 2


def test_batch_rollback_leaves_no_partial_state(paper_db, capsys):
    aid = paper_db
    with pytest.raises(RuntimeError):
        with st.batch_writes("回滚"):
            for i in range(10):
                pdet._add_snapshot(aid, _snap(i))
            raise RuntimeError("模拟落库到一半失败")
    assert _snap_count(aid) == 0, "事务回滚后不应留下半成品行"
    out = capsys.readouterr().out
    assert "事务回滚" in out and "模拟落库到一半失败" in out, (
        "回滚必须可见（纪律⑭：静默降级等于没有降级）")


def test_nested_batch_reuses_outer_transaction(paper_db, monkeypatch):
    aid = paper_db
    box = _count_connects(monkeypatch)
    with st.batch_writes("外层"):
        pdet._add_snapshot(aid, _snap(0))
        with st.batch_writes("内层"):
            pdet._add_snapshot(aid, _snap(1))
        pdet._add_snapshot(aid, _snap(2))
    assert box[0] == 1, f"嵌套批应复用最外层事务，实测开连接 {box[0]} 次"
    assert _snap_count(aid) == 3


def test_ex_id_returns_row_id_inside_batch(paper_db):
    aid = paper_db
    with st.batch_writes("自增 id"):
        # 每次换 code：paper_orders 对 (account_id, code, exec_date, side) 有唯一约束，
        # 重复插入会走幂等分支返回 0，那就测不出自增 id 了
        ids = [pdet._add_order(aid, {
            "code": f"60000{i}", "side": "buy", "target_pct": None,
            "signal_date": "2024-03-01", "exec_date": "2024-03-01",
            "shares": 100.0, "status": "filled", "reject_reason": "",
        }) for i in range(3)]
    assert ids == sorted(ids) and len(set(ids)) == 3, f"订单 id 异常: {ids}"
    df = pg.query_df("SELECT COUNT(*) AS n FROM paper_orders WHERE account_id=%s",
                     (aid,))
    assert int(df.iloc[0]["n"]) == 3


def test_replay_write_phases_are_wrapped():
    """结构锁定：两条重放路径的落库段被 batch_writes 包住，且批内无 `_q` 读。"""
    src = Path(__file__).resolve().parents[1] / "core" / "paper" / "rebalance.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))

    def _call_name(node) -> str:
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                return fn.id
            if isinstance(fn, ast.Attribute):
                return fn.attr
        return ""

    wrapped: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if not any(_call_name(it.context_expr) == "batch_writes" for it in node.items):
            continue
        label = ast.unparse(node.items[0].context_expr)
        names = {_call_name(n) for n in ast.walk(node)}
        assert "_add_snapshot" in names, f"{label} 批内没有估值写入，包错了段"
        assert "_q" not in names, f"{label} 批内出现 `_q` 读——读不到本批未提交的行"
        wrapped.append(label)

    assert len(wrapped) == 2, f"应有事件腿/因子腿两处落库批，实测 {wrapped}"
    assert any("事件账户" in w for w in wrapped), wrapped
    assert any("因子账户" in w for w in wrapped), wrapped
