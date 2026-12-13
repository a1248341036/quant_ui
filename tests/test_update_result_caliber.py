"""缺陷 JG（docs §1.39）：一键更新的完成读数与失败可见性。

修前的三处病：

1. `core/fetcher/update.update_data` 的返回字典里**没有 `rows_written`**，
   而唯一消费者 `backend/services/common.py` 读 `result.get("rows_written", 0)`
   ⇒ manifest.db 里每次一键更新都写 0 行（真实行数是百万级）。
2. `refresh_all` 默认参数（`include_stocks=True, rebuild_panel=True`）会把
   `include_stocks` 强制成 `False`，于是 `n_codes / n_rows` 恒 0 ⇒ 前端固定印
   「更新完成：0 只 · 0 行」。
3. `sync_market_data` / `rebuild_stock_panel` / `rebuild_fund_panel` 修前是
   `-> None`，子进程退出码非 0 与异常都只 print ⇒ `refresh_all` 照常返回、
   `common.py` 写 `status="success", error=None`、`scripts/refresh_data.py`
   发「数据刷新完成 ✅」、前端印「更新完成」。

本文件只测**控制流与返回值口径**：`subprocess.run` 与 fetcher 全部 mock，
不跑任何真实抓取/面板重建（整份 CNE panel 重建峰值 7~19GB）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import updater  # noqa: E402
from core.fetcher import update as fetcher_update  # noqa: E402


def _completed(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode,
                                       stdout=stdout, stderr=stderr)


@pytest.fixture()
def fake_run(monkeypatch):
    """把子进程换成可编排的假实现，并记录每次调用的 argv。"""
    calls: list[list[str]] = []
    state: dict[str, object] = {"returncode": 0, "stdout": "", "stderr": "",
                                "raise": None}

    def _run(argv, **_kw):
        calls.append(list(argv))
        if state["raise"] is not None:
            raise state["raise"]
        return _completed(int(state["returncode"]),
                          str(state["stdout"]), str(state["stderr"]))

    monkeypatch.setattr(updater.subprocess, "run", _run)
    return {"calls": calls, "state": state}


# ---------------------------------------------------------------- 子步骤失败

def test_sync_market_data_failure_is_reported(fake_run):
    fake_run["state"].update(returncode=1, stderr="Traceback (most recent call last):\n"
                                                 "FileNotFoundError: boom\n")
    got = updater.sync_market_data("2026-12-16")
    assert got["ok"] is False
    assert got["returncode"] == 1
    assert got["error"] and "退出码 1" in got["error"]
    assert "boom" in got["stderr_tail"]
    # 尾部判据：不许只剩下 `Traceback (most recent call last):`
    assert got["stderr_tail"].strip().endswith("boom")


def test_sync_market_data_success(fake_run):
    fake_run["state"].update(returncode=0, stdout="done", stderr="")
    got = updater.sync_market_data("2026-12-16")
    assert got["ok"] is True
    assert got["returncode"] == 0
    assert got["error"] is None
    assert got["stderr_tail"] == ""


def test_stock_panel_failure_is_reported(fake_run):
    fake_run["state"].update(returncode=2, stderr="KeyError: 'amount'\n")
    got = updater.rebuild_stock_panel()
    assert got["ok"] is False
    assert got["returncode"] == 2
    assert "amount" in got["stderr_tail"]


def test_run_script_never_raises_on_exception(fake_run):
    fake_run["state"]["raise"] = TimeoutExpired_for_test()
    got = updater.rebuild_stock_panel()
    assert got["ok"] is False
    assert got["returncode"] is None
    assert "失败" in got["error"]


def TimeoutExpired_for_test():
    return subprocess.TimeoutExpired(cmd=["x"], timeout=1)


def test_stderr_tail_keeps_tail_not_head():
    long_text = "HEAD-" + "x" * 2000 + "-REAL_ERROR"
    tail = updater._tail(long_text, chars=800)
    assert "REAL_ERROR" in tail
    assert "HEAD-" not in tail
    assert len(tail) <= 800 + len("…[前述省略]…")


# ------------------------------------------------------------- 基金面板三态

def test_fund_panel_empty_nav_is_skip_not_failure(monkeypatch):
    monkeypatch.setattr(updater, "load_fund_nav", lambda: pd.DataFrame())
    got = updater.rebuild_fund_panel()
    assert got["ok"] is True
    assert got["skipped"] == "fund_nav_empty"
    assert got["n_rows"] == 0 and got["n_codes"] is None


def test_fund_panel_exception_is_failure(monkeypatch):
    def _boom():
        raise ValueError("fund_nav 损坏")

    monkeypatch.setattr(updater, "load_fund_nav", _boom)
    got = updater.rebuild_fund_panel()
    assert got["ok"] is False
    assert got["n_rows"] is None
    assert "fund_nav 损坏" in got["error"]


def test_fund_panel_measures_rows(monkeypatch):
    nav = pd.DataFrame({"code": ["000001", "000001", "000002"],
                        "date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-01"]),
                        "nav": [1.0, 1.1, 2.0]})
    monkeypatch.setattr(updater, "load_fund_nav", lambda: nav)
    monkeypatch.setattr(updater, "build_fund_panel", lambda n: n)
    monkeypatch.setattr(updater, "save_fund_panel", lambda p: None)
    got = updater.rebuild_fund_panel()
    assert got["ok"] is True
    assert got["n_rows"] == 3
    assert got["n_codes"] == 2


# ------------------------------------------------------------ ok 三态与文案

@pytest.mark.parametrize("steps,expected", [
    ({}, None),
    ({"a": None}, None),
    ({"a": {"ok": True}}, True),
    ({"a": {"ok": True}, "b": {"ok": True}}, True),
    ({"a": {"ok": False}}, False),
    ({"a": {"ok": False}, "b": {"ok": True}}, False),
    # 有一步没测到：不许算成功，也不许算失败
    ({"a": {"ok": True}, "b": None}, None),
    ({"a": {"ok": False}, "b": None}, False),
    ({"a": {"ok": None}}, None),
    ({"a": {}}, None),
])
def test_aggregate_ok_truth_table(steps, expected):
    assert updater.aggregate_ok(steps) is expected


def test_failed_steps_only_lists_failures():
    steps = {
        "market_data": {"ok": False, "error": "CNE 日线同步失败：退出码 1",
                        "stderr_tail": "FileNotFoundError: boom"},
        "stock_panel": {"ok": True, "error": None, "stderr_tail": ""},
        "fund_panel": None,
    }
    lines = updater.failed_steps(steps)
    assert len(lines) == 1
    assert lines[0].startswith("market_data:")
    assert "退出码 1" in lines[0]
    assert "boom" in lines[0]


# ------------------------------------------------------ refresh_all 汇总口径

def _patch_steps(monkeypatch, market=None, stock=None, fund=None):
    def _fixed(value):
        return lambda *a, **kw: value

    monkeypatch.setattr(updater, "sync_market_data", _fixed(market))
    monkeypatch.setattr(updater, "rebuild_stock_panel", _fixed(stock))
    monkeypatch.setattr(updater, "rebuild_fund_panel", _fixed(fund))


def test_refresh_all_default_path_forces_include_stocks_false(monkeypatch):
    seen = {}

    def _update_data(**kw):
        seen.update(kw)
        return {"n_codes": None, "n_rows": None, "rows_written": None,
                "panel_measured": False, "etf": {}, "fund": {}}

    monkeypatch.setattr(updater, "update_data", _update_data)
    _patch_steps(monkeypatch,
                 market={"ok": True}, stock={"ok": True}, fund={"ok": True})
    result = updater.refresh_all()
    # 默认（include_stocks=True, rebuild_panel=True）必须让腾讯股票抓取让位给重建
    assert seen["include_stocks"] is False
    assert result["ok"] is True
    assert set(result["steps"]) == {updater.STEP_MARKET_DATA,
                                    updater.STEP_STOCK_PANEL,
                                    updater.STEP_FUND_PANEL}


def test_refresh_all_failure_aggregates(monkeypatch):
    monkeypatch.setattr(updater, "update_data", lambda **kw: {
        "n_codes": None, "n_rows": None, "rows_written": None,
        "panel_measured": False, "etf": {}, "fund": {}})
    _patch_steps(monkeypatch,
                 market={"ok": False, "error": "CNE 日线同步失败：退出码 1",
                         "stderr_tail": "boom"},
                 stock={"ok": True}, fund={"ok": True})
    result = updater.refresh_all()
    assert result["ok"] is False
    assert result["steps"][updater.STEP_MARKET_DATA]["ok"] is False
    assert updater.failed_steps(result["steps"])[0].startswith("market_data:")


def test_refresh_all_skipped_steps_are_not_success(monkeypatch):
    monkeypatch.setattr(updater, "update_data", lambda **kw: {
        "n_codes": 1, "n_rows": 1, "rows_written": 1,
        "panel_measured": True, "etf": {}, "fund": {}})
    _patch_steps(monkeypatch, market={"ok": True}, stock={"ok": True},
                 fund={"ok": True})
    result = updater.refresh_all(sync_tushare=False, rebuild_panel=False)
    assert result["steps"][updater.STEP_MARKET_DATA] is None
    assert result["steps"][updater.STEP_STOCK_PANEL] is None
    assert result["ok"] is None  # 没做的步骤不许算及格


def test_refresh_all_tolerates_non_dict_update_data(monkeypatch):
    monkeypatch.setattr(updater, "update_data", lambda **kw: None)
    _patch_steps(monkeypatch, market={"ok": True}, stock={"ok": True},
                 fund={"ok": True})
    result = updater.refresh_all()
    assert isinstance(result, dict)
    assert result["ok"] is True
    assert result["steps"][updater.STEP_FUND_PANEL] == {"ok": True}


# ------------------------------------------------- update_data 的返回键契约

@pytest.fixture()
def offline_fetchers(monkeypatch):
    """把 update_data 里所有网络与落盘副作用换成哑的。"""
    monkeypatch.setattr(fetcher_update, "fetch_universe",
                        lambda: pd.DataFrame({"code": ["000001", "000002"]}))
    monkeypatch.setattr(fetcher_update, "fetch_tech_universe",
                        lambda u: pd.DataFrame({"code": ["000001"]}))
    monkeypatch.setattr(fetcher_update, "save_csv", lambda *a, **kw: None)
    monkeypatch.setattr(fetcher_update, "save_meta", lambda *a, **kw: None)
    monkeypatch.setattr(fetcher_update, "fetch_etf_universe",
                        lambda: pd.DataFrame({"code": ["510300"]}))
    monkeypatch.setattr(fetcher_update, "fetch_etf_daily_bars",
                        lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(fetcher_update, "fetch_fund_universe",
                        lambda: pd.DataFrame({"code": ["000001"]}))
    monkeypatch.setattr(fetcher_update, "ETF_PANEL_FILE",
                        Path("__definitely_not_here__/etf.parquet"))


def test_update_data_skip_stocks_returns_none_rows(offline_fetchers):
    got = fetcher_update.update_data(include_stocks=False)
    assert got["n_codes"] is None
    assert got["n_rows"] is None
    assert got["rows_written"] is None
    assert got["panel_measured"] is False
    # ETF / 基金池两段是**独立读数**，不受股票面板跳过影响
    assert got["etf"]["ok"] is True and got["etf"]["n_rows"] == 0
    assert got["fund"]["ok"] is True and got["fund"]["n_codes"] == 1


def test_update_data_has_rows_written_key(offline_fetchers):
    """结构锁：`rows_written` 必须由生产者在场（修前是幽灵键，下游 `.get(...,0)` 恒 0）。"""
    got = fetcher_update.update_data(include_stocks=False)
    assert "rows_written" in got
    assert "panel_measured" in got


def test_update_data_etf_failure_is_none_not_zero(offline_fetchers, monkeypatch):
    def _boom():
        raise RuntimeError("ETF 源不可达")

    monkeypatch.setattr(fetcher_update, "fetch_etf_universe", _boom)
    got = fetcher_update.update_data(include_stocks=False)
    assert got["etf"]["ok"] is False
    assert got["etf"]["n_rows"] is None
    assert got["etf"]["n_codes"] is None
    assert "ETF 源不可达" in got["etf"]["error"]
    # 场外基金是独立读数，不该被 ETF 失败带崩
    assert got["fund"]["ok"] is True


# --------------------------------------- 消费侧：manifest 三态与刷新脚本抛错

def test_finish_run_passes_none_rows_through(monkeypatch):
    """manifest 的 rows_* 列是 `INTEGER DEFAULT 0`（可空）⇒ 未测到必须能写 NULL。

    修前调用方写 `result.get("rows_written", 0)`，而那个键根本不存在 ⇒ 恒 0；
    现在把 `None` 一路透传到 manifest，`0` 与「没测到」在盘上可区分。
    """
    from core import run_log

    captured: dict[str, object] = {}

    class _Manifest:
        def finish_run(self, run_id, **kw):
            captured["run_id"] = run_id
            captured.update(kw)

    monkeypatch.setattr(run_log, "_resolve_manifest", lambda: _Manifest())
    run_log.finish_run("run-x", status="failed", rows_written=None,
                       rows_read=None, error_message="boom")
    assert captured["rows_written"] is None
    assert captured["rows_read"] is None
    assert captured["status"] == "failed"

    # 真的写了 0 行仍要如实写 0（`None` 不许吞掉真零）
    captured.clear()
    run_log.finish_run("run-y", status="success", rows_written=0, rows_read=0)
    assert captured["rows_written"] == 0


# ------------------------------------------------------------ 消费侧源码锁

def test_backend_does_not_default_rows_written_to_zero():
    """结构锁：`result.get("rows_written", 0)` 是幽灵键的指纹，不许回来。"""
    src = (ROOT / "backend" / "services" / "common.py").read_text(encoding="utf-8")
    assert '"rows_written", 0' not in src
    assert "'rows_written', 0" not in src
    # 反过来必须在场：失败判据与失败步骤展开
    assert "failed_steps" in src
    assert 'result.get("ok")' in src


def test_refresh_script_raises_on_failed_steps():
    """结构锁：CLI 一侧不许在 ok=False 时继续印 `ok:` 并发「完成」通知。"""
    src = (ROOT / "scripts" / "refresh_data.py").read_text(encoding="utf-8")
    assert 'result.get("ok") is False' in src
    assert "failed_steps" in src


def test_frontend_gates_row_display_on_panel_measured():
    """结构锁：前端不许在面板行数未测到时印「0 只 · 0 行」。"""
    src = (ROOT / "static" / "src" / "views" / "Data.vue").read_text(encoding="utf-8")
    assert "panel_measured" in src
