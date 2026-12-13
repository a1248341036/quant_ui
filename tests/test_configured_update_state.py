"""缺陷 JH 回归：配置化数据更新任务的参数透传与状态释放。

两条病（均已在 `backend/services/common.py` 修掉）：

A. `_configured_task_command` 用 `supplied[name] in (None, "", False)` 判「有没有提供」，
   而 Python 里 `0 == False` / `0.0 == False` ⇒ **数值 0 / 0.0 被静默丢弃**、回落脚本默认值。
   UI 走 `<input type="number">` + 无 `.number` 修饰符 ⇒ 传的是字符串 `"0"`（不受影响），
   但 API 的 JSON 天然是数值 ⇒ 直传 `{"sleep": 0}`（明确的「不节流」）会变成走
   `TUSHARE_SLEEP` 环境默认值，没有任何提示。

B. `run_configured_update_background` 的 worker 把 `DATA_UPDATE_LOG_DIR.mkdir()` 放在
   `try` **之外** ⇒ 日志目录建不出来（只读盘 / 同名文件占位 / 权限）时线程直接死掉：
   `CONFIG_UPDATE_STATES[task_id]["running"]` 永久 `True` ⇒ 前端按钮永久禁用、
   之后每次派发都被「another configured data update is already running」挡住
   （整个功能到重启后端为止不可用），且 run_log 记录停在 running 没人记账。
   `start_run` 同病：它在锁外且无失败处理。
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from backend.services import common

SERVICE_SRC = Path(common.__file__).read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def clean_states():
    """每个用例前后清空派发状态，避免相互污染（模块级 dict + 全局锁）。"""
    common.CONFIG_UPDATE_STATES.clear()
    yield
    common.CONFIG_UPDATE_STATES.clear()


def _tail(argv: list[str], flag: str) -> list[str]:
    """取 argv 里 `--flag` 及其值；没有该 flag 就回空列表。"""
    if flag not in argv:
        return []
    idx = argv.index(flag)
    return argv[idx: idx + 2]


# ---------------------------------------------------------------- A：数值 0 透传

@pytest.mark.parametrize("value", [0, 0.0, "0"])
def test_zero_float_param_is_forwarded(value):
    """`sleep=0` 是「不节流」的明确请求，必须出现为 `--sleep 0.0`（不能回落环境默认）。"""
    argv = common._configured_task_command("sync-basic", {"sleep": value})
    assert _tail(argv, "--sleep") == ["--sleep", "0.0"]


def test_zero_int_param_is_forwarded():
    argv = common._configured_task_command("refresh-fund-fees", {"limit": 0})
    assert _tail(argv, "--limit") == ["--limit", "0"]


def test_zero_int_param_forwarded_for_rebuild_panel():
    argv = common._configured_task_command("rebuild-panel", {"batch": 0})
    assert _tail(argv, "--batch") == ["--batch", "0"]


def test_nonzero_numeric_unchanged():
    """旧行为不许回退：正常数值照旧透传。"""
    assert _tail(common._configured_task_command("sync-basic", {"sleep": 5}), "--sleep") == ["--sleep", "5.0"]
    assert _tail(common._configured_task_command("refresh-fund-fees", {"limit": 7}), "--limit") == ["--limit", "7"]


def test_bool_param_only_true_emits_flag():
    """布尔开关只看 `is True`；`False` / `0` 都不算「提供了」。"""
    on = common._configured_task_command("refresh-data", {"skip_stock_panel": True})
    assert "--skip-stock-panel" in on
    off = common._configured_task_command("refresh-data", {"skip_stock_panel": False})
    assert "--skip-stock-panel" not in off
    zero = common._configured_task_command("refresh-data", {"skip_stock_panel": 0})
    assert "--skip-stock-panel" not in zero


@pytest.mark.parametrize("value", [None, ""])
def test_empty_values_are_still_skipped(value):
    """空串 / None 仍然按「没提供」处理（前端初始值就是 ''）。"""
    argv = common._configured_task_command("sync-basic", {"sleep": value})
    assert "--sleep" not in argv


def test_unknown_param_is_ignored():
    """目录里没有的参数不进 argv（旧行为保留）。"""
    argv = common._configured_task_command("healthcheck", {"not_a_param": 1})
    assert "not_a_param" not in " ".join(argv)


def test_invalid_numeric_names_the_param():
    """`int("abc")` 的原始报错看不出是哪个参数 ⇒ 必须带参数名（路由转 400 靠这句）。"""
    with pytest.raises(ValueError) as ei:
        common._configured_task_command("refresh-fund-fees", {"limit": "abc"})
    assert "limit" in str(ei.value)


def test_missing_required_still_raises():
    """该任务没有 required 参数，这里用未知任务验证前置校验路径没被改坏。"""
    with pytest.raises(ValueError):
        common._configured_task_command("no-such-task", {})


# ---------------------------------------------------------------- B：状态释放

def _wait_idle(task_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = dict(common.CONFIG_UPDATE_STATES.get(task_id, {}))
        if state and not state.get("running"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"worker 没有在 {timeout}s 内释放 {task_id}: {state if (state := common.CONFIG_UPDATE_STATES.get(task_id)) else None!r}")


def test_worker_releases_lock_when_log_dir_unusable(tmp_path, monkeypatch):
    """日志目录建不出来（这里用一个同名文件占位）时，state 必须落 failed 并释放锁。"""
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(common, "DATA_UPDATE_LOG_DIR", blocker)
    monkeypatch.setattr(common, "start_run", lambda *a, **k: "run-jh-1")
    calls: list[tuple] = []
    monkeypatch.setattr(common, "finish_run", lambda *a, **k: calls.append((a, k)))

    common.run_configured_update_background("healthcheck", {})
    state = _wait_idle("healthcheck")
    assert state["status"] == "failed"
    assert "FileExistsError" in (state["error"] or "")
    assert state["log"] is None
    assert calls and calls[0][1]["status"] == "failed"

    # 锁已释放 ⇒ 第二次派发能通过（修前这里 raise "already running"）
    common.run_configured_update_background("healthcheck", {})
    assert _wait_idle("healthcheck")["status"] == "failed"


def test_dispatch_failure_releases_state(tmp_path, monkeypatch):
    """`start_run` 抛异常时不许把 state 留在 running（修前会永久锁死）。"""
    monkeypatch.setattr(common, "DATA_UPDATE_LOG_DIR", tmp_path)
    monkeypatch.setattr(common, "start_run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("manifest 打不开")))

    with pytest.raises(RuntimeError, match="manifest"):
        common.run_configured_update_background("healthcheck", {})

    state = common.CONFIG_UPDATE_STATES["healthcheck"]
    assert state["running"] is False
    assert state["status"] == "failed"
    assert "无法创建运行记录" in (state["error"] or "")


def test_success_path_records_log_and_state(tmp_path, monkeypatch):
    """正常路径：写日志文件、status=success、finish_run 记 success。"""
    class Completed:
        returncode = 0

    monkeypatch.setattr(common, "DATA_UPDATE_LOG_DIR", tmp_path)
    monkeypatch.setattr(common, "start_run", lambda *a, **k: "run-jh-2")
    monkeypatch.setattr(common, "finish_run", lambda *a, **k: None)
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: Completed())
    monkeypatch.setattr(common, "invalidate_data", lambda: None)

    common.run_configured_update_background("healthcheck", {})
    state = _wait_idle("healthcheck")
    assert state["status"] == "success" and state["error"] is None
    log_path = Path(state["log"])
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8").startswith("$ ")


def test_nonzero_exit_is_failure(tmp_path, monkeypatch):
    """退出码非零 ⇒ failed，且错误串带退出码（不许再静默成功）。"""
    class Completed:
        returncode = 3

    monkeypatch.setattr(common, "DATA_UPDATE_LOG_DIR", tmp_path)
    monkeypatch.setattr(common, "start_run", lambda *a, **k: "run-jh-3")
    monkeypatch.setattr(common, "finish_run", lambda *a, **k: None)
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: Completed())
    monkeypatch.setattr(common, "invalidate_data", lambda: None)

    common.run_configured_update_background("healthcheck", {})
    state = _wait_idle("healthcheck")
    assert state["status"] == "failed"
    assert "exit code 3" in (state["error"] or "")


def test_finish_run_failure_does_not_block_release(tmp_path, monkeypatch):
    """记账失败也不许把 state 留在 running，原因要落在 state 上。"""
    class Completed:
        returncode = 0

    monkeypatch.setattr(common, "DATA_UPDATE_LOG_DIR", tmp_path)
    monkeypatch.setattr(common, "start_run", lambda *a, **k: "run-jh-4")
    monkeypatch.setattr(common, "finish_run", lambda *a, **k: (_ for _ in ()).throw(OSError("db locked")))
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: Completed())
    monkeypatch.setattr(common, "invalidate_data", lambda: None)

    common.run_configured_update_background("healthcheck", {})
    state = _wait_idle("healthcheck")
    assert state["running"] is False
    assert "db locked" in (state.get("run_log_error") or "")


def test_second_dispatch_rejected_while_running(monkeypatch):
    """并发保护仍然有效：正在跑时第二个派发必须被拒（修法不许把锁一起删了）。"""
    common.CONFIG_UPDATE_STATES["healthcheck"] = {"running": True, "status": "running"}
    monkeypatch.setattr(common, "start_run", lambda *a, **k: "run-jh-5")
    with pytest.raises(RuntimeError, match="already running"):
        common.run_configured_update_background("healthcheck", {})


# ---------------------------------------------------------------- 源码结构锁

def test_source_has_no_falsy_membership_guard():
    """`supplied[name] in (...)` 这个形状不许回来（`0 == False` 的入口）。"""
    assert "or supplied[name] in (" not in SERVICE_SRC


def test_worker_prepares_log_dir_inside_try():
    """`mkdir` 必须出现在 worker 的 try 之后（修前在 try 之外）。"""
    worker = SERVICE_SRC.index("def worker() -> None:")
    body = SERVICE_SRC[worker:]
    try_idx = body.index("        try:")
    # 注释里也提到这句，所以只在 try 之后找「代码行」
    mkdir_idx = body.index("\n            DATA_UPDATE_LOG_DIR.mkdir")
    assert try_idx < mkdir_idx, "log 目录准备必须在 try 里"
    assert "\n        finally:" in body, "worker 必须有 finally 释锁"


def test_dispatch_guards_start_run():
    """派发侧必须包住 `start_run` 并在失败时释放 state。"""
    idx = SERVICE_SRC.index('run_id = start_run(f"quant_ui:{task_id}"')
    around = SERVICE_SRC[max(0, idx - 400): idx + 900]
    assert "try:" in around and "except Exception as exc" in around
    assert '"running": False' in around
    assert "raise" in around
