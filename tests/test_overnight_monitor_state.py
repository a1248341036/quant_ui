"""整夜挖掘监控状态判读回归（缺陷 OW，docs §70.287）。

守的东西只有一件：**读数的每个事实都有自己的 token 与主语**。

- 状态文件「宣称在跑」但进程已不在 ⇒ `stale`（不是 `idle`，也不是 `running`）
- `completed` / `failed` / `stopped` 各有自己的 token，且**第二次读还在**
- pid 复用（创建时间对不上）不许被当成「仍在跑」
- 一次空转「停止」不许把上一段的收尾记录抹掉
- 量不到就说量不到（`unknown` + `liveness_basis`），不拿 False/True 顶
- 启动脚本 v2 优先，退回 v1 必须可见
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from backend import overnight_monitor_service as svc


# ── 夹具 ──────────────────────────────────────────────────────────────

@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    """把状态文件与日志目录搬到 tmp，脚本候选留空由各测试自填。"""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setattr(svc, "LOG_DIR", log_dir)
    monkeypatch.setattr(svc, "STATE_FILE", log_dir / "overnight_monitor_state.json")
    monkeypatch.setattr(svc, "_current", None)
    monkeypatch.setattr(svc, "_active_runs", lambda tail=40: [])
    return log_dir


def _write_raw(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _state_file(isolated: Path) -> Path:
    return isolated / "overnight_monitor_state.json"


class _FakeProc:
    """最小 Popen 替身：poll() 返回退出码或 None。"""

    def __init__(self, code=None, pid=4321):
        self._code = code
        self.pid = pid
        self.killed = False

    def poll(self):
        return self._code

    def kill(self):
        self.killed = True
        self._code = -9


# ── 状态文件读取：缺失 ≠ idle ─────────────────────────────────────────

def test_read_state_missing_returns_empty(isolated):
    assert svc._read_state() == {}


def test_read_state_corrupt_is_not_idle(isolated):
    _state_file(isolated).write_text("{not json", encoding="utf-8")
    assert svc._read_state() == {"_error": "state_unreadable"}


def test_read_state_non_dict_is_error(isolated):
    _state_file(isolated).write_text("[1, 2, 3]", encoding="utf-8")
    assert svc._read_state() == {"_error": "state_unreadable"}


def test_read_state_valid_roundtrip(isolated):
    _write_raw(_state_file(isolated), {"status": "stopped", "pid": 1})
    assert svc._read_state()["status"] == "stopped"


# ── 合并写：上一段收尾不许被抹掉 ──────────────────────────────────────

def test_write_state_preserves_previous_terminal(isolated):
    _write_raw(_state_file(isolated), {
        "status": "failed", "exit_code": 2, "finished_at": "2026-01-02T03:04:05",
        "started_at": "2026-01-01T22:00:00", "params": {"deadline": "07:00"},
    })
    svc._write_state("idle", idle_at="2026-01-03T00:00:00")
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["status"] == "idle"
    assert snap["last_terminal"]["status"] == "failed"
    assert snap["last_terminal"]["exit_code"] == 2
    assert snap["last_terminal"]["finished_at"] == "2026-01-02T03:04:05"
    # 顶层不再挂上一段的收尾键（避免「finished_at 属于哪一段」歧义）
    assert "exit_code" not in snap
    assert "finished_at" not in snap


def test_write_state_terminal_does_not_nest(isolated):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 9})
    svc._write_state("completed", exit_code=0, finished_at="2026-01-02T07:00:00")
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["status"] == "completed"
    assert snap["exit_code"] == 0
    assert "last_terminal" not in snap


def test_write_state_running_to_running_keeps_params(isolated):
    svc._write_state("running", pid=11, params={"deadline": "07:00"})
    svc._write_state("running", pid=11, stop_error="x")
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["params"] == {"deadline": "07:00"}
    assert snap["stop_error"] == "x"
    assert snap["updated_at"]  # 每次写都刷新


# ── pid 存活证据 ──────────────────────────────────────────────────────

def test_pid_liveness_without_pid_is_unmeasurable():
    alive, basis, note = svc._pid_liveness(None, None)
    assert alive is None
    assert basis == "no_pid"
    assert note


def test_pid_liveness_reused_pid_is_dead(monkeypatch):
    fake = types.SimpleNamespace(
        NoSuchProcess=type("NoSuchProcess", (Exception,), {}),
        Process=lambda pid: types.SimpleNamespace(create_time=lambda: 1000.0),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    alive, basis, note = svc._pid_liveness(1234, 500.0)
    assert alive is False
    assert basis == "psutil_create_time"
    assert "复用" in note


def test_pid_liveness_matching_create_time_is_alive(monkeypatch):
    fake = types.SimpleNamespace(
        NoSuchProcess=type("NoSuchProcess", (Exception,), {}),
        Process=lambda pid: types.SimpleNamespace(create_time=lambda: 1000.0),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    alive, basis, _ = svc._pid_liveness(1234, 1000.5)
    assert alive is True
    assert basis == "psutil_create_time"


def test_pid_liveness_missing_process_is_dead(monkeypatch):
    class _NoSuch(Exception):
        pass

    def _raise(pid):
        raise _NoSuch()

    fake = types.SimpleNamespace(NoSuchProcess=_NoSuch, Process=_raise)
    monkeypatch.setitem(sys.modules, "psutil", fake)
    alive, basis, _ = svc._pid_liveness(1234, None)
    assert alive is False
    assert basis == "psutil"


def test_pid_liveness_without_psutil_says_pid_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(svc, "_pid_alive", lambda pid: True)
    alive, basis, note = svc._pid_liveness(1234, None)
    assert alive is True
    assert basis == "pid_only"
    assert "复用不可辨" in note


# ── 状态判读：每个事实一个 token ──────────────────────────────────────

def test_status_missing_state_is_idle_with_note(isolated):
    info = svc._proc_status()
    assert info["status"] == "idle"
    assert info["state_note"] == "state_missing"


def test_status_corrupt_state_is_unknown(isolated):
    _state_file(isolated).write_text("{", encoding="utf-8")
    info = svc._proc_status()
    assert info["status"] == "unknown"
    assert info["state_note"] == "state_unreadable"


def test_status_claims_running_but_process_gone_is_stale(isolated, monkeypatch):
    """真语料就是这个形态：状态文件写着 running，pid 早在 81 天前就没了。"""
    _write_raw(_state_file(isolated), {
        "status": "running", "pid": 42424, "started_at": "2026-09-23T22:43:19",
        "updated_at": "2026-09-23T22:43:19",
    })
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    info = svc._proc_status()
    assert info["status"] == "stale"
    assert info["state_note"] == "process_gone_without_terminal_record"
    assert info["pid_alive"] is False
    assert info["state_age_s"] > 0


def test_status_running_with_live_pid(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (True, "psutil_create_time", None))
    info = svc._proc_status()
    assert info["status"] == "running"
    assert info["pid_alive"] is True
    assert info["liveness_basis"] == "psutil_create_time"


def test_status_running_pid_only_is_flagged(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (True, "pid_only", "无 psutil"))
    info = svc._proc_status()
    assert info["status"] == "running"
    assert info["state_note"] == "liveness_pid_only"


def test_status_unmeasurable_is_unknown(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (None, "no_pid", "没记录"))
    info = svc._proc_status()
    assert info["status"] == "unknown"
    assert info["state_note"] == "liveness_unmeasurable"


@pytest.mark.parametrize("token", ["completed", "failed", "stopped", "idle"])
def test_status_terminal_tokens_survive_readback(isolated, monkeypatch, token):
    _write_raw(_state_file(isolated), {"status": token, "pid": 42})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    assert svc._proc_status()["status"] == token


def test_status_terminal_payload_is_surfaced(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {
        "status": "failed", "exit_code": 3, "finished_at": "2026-01-02T07:00:00",
    })
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    info = svc._proc_status()
    assert info["status"] == "failed"
    assert info["exit_code"] == 3
    assert info["finished_at"] == "2026-01-02T07:00:00"


def test_status_last_terminal_is_surfaced(isolated):
    _write_raw(_state_file(isolated), {
        "status": "idle",
        "last_terminal": {"status": "stopped", "stopped_at": "2026-01-02T07:00:00"},
    })
    info = svc._proc_status()
    assert info["status"] == "idle"
    assert info["last_terminal"]["status"] == "stopped"


def test_status_without_status_key_is_unknown(isolated):
    _write_raw(_state_file(isolated), {"pid": 42})
    info = svc._proc_status()
    assert info["status"] == "unknown"
    assert info["state_note"] == "state_without_status"


def test_status_unknown_token_is_not_silently_idle(isolated):
    _write_raw(_state_file(isolated), {"status": "starting_soon"})
    info = svc._proc_status()
    assert info["status"] == "unknown"
    assert "starting_soon" in info["state_note"]


def test_status_keys_are_stable(isolated, monkeypatch):
    required = {
        "status", "pid", "pid_alive", "liveness_basis", "liveness_note",
        "started_at", "finished_at", "exit_code", "stopped_at", "updated_at",
        "last_terminal", "params", "log_file", "script", "script_kind",
        "state_age_s", "state_note",
    }
    assert required <= set(svc._proc_status())

    _write_raw(_state_file(isolated), {"status": "completed"})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    assert required <= set(svc._proc_status())


# ── 内存句柄路径 ──────────────────────────────────────────────────────

def test_memory_running_uses_process_handle(isolated):
    svc._current = {"proc": _FakeProc(None), "started_at": "2026-01-01T22:00:00",
                    "params": {}, "log_file": str(isolated / "mon.txt"), "pid": 4321}
    info = svc._proc_status()
    assert info["status"] == "running"
    assert info["liveness_basis"] == "process_handle"
    assert info["pid_alive"] is True


def test_memory_exit_code_zero_is_completed_and_survives_next_poll(isolated):
    svc._current = {"proc": _FakeProc(0), "started_at": "2026-01-01T22:00:00",
                    "params": {"deadline": "07:00"}, "log_file": str(isolated / "mon.txt"),
                    "pid": 4321}
    first = svc._proc_status()
    assert first["status"] == "completed"
    assert first["exit_code"] == 0
    assert svc._current is None
    # 关键回归：第二次轮询走状态文件，**不许折回 idle**
    second = svc._proc_status()
    assert second["status"] == "completed"
    assert second["exit_code"] == 0
    assert second["finished_at"]


def test_memory_nonzero_exit_is_failed(isolated):
    svc._current = {"proc": _FakeProc(7), "started_at": "2026-01-01T22:00:00",
                    "params": {}, "log_file": str(isolated / "mon.txt"), "pid": 4321}
    info = svc._proc_status()
    assert info["status"] == "failed"
    assert info["exit_code"] == 7


# ── 日志尾 ────────────────────────────────────────────────────────────

def test_tail_log_reads_tail_only(isolated):
    log = isolated / "mon.log"
    log.write_text("\n".join(f"line{i}" for i in range(500)) + "\n", encoding="utf-8")
    tail = svc._tail_log(log, 3)
    assert tail == ["line497", "line498", "line499"]


def test_tail_log_missing_file(isolated):
    assert svc._tail_log(isolated / "nope.log", 5) == []


def test_tail_log_lines_zero(isolated):
    log = isolated / "mon.log"
    log.write_text("a\n", encoding="utf-8")
    assert svc._tail_log(log, 0) == []


# ── 脚本身份 ──────────────────────────────────────────────────────────

def test_resolve_script_prefers_v2(isolated, tmp_path, monkeypatch):
    v1 = tmp_path / "overnight_mining_monitor.py"
    v2 = tmp_path / "overnight_mining_monitor.v2.py"
    v1.write_text("", encoding="utf-8")
    v2.write_text("", encoding="utf-8")
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES", (v2, v1))
    assert svc._resolve_script() == (v2, "v2")


def test_resolve_script_falls_back_to_legacy(isolated, tmp_path, monkeypatch):
    v1 = tmp_path / "overnight_mining_monitor.py"
    v1.write_text("", encoding="utf-8")
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES",
                        (tmp_path / "missing.v2.py", v1))
    assert svc._resolve_script() == (v1, "legacy_v1")


def test_resolve_script_none(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES", (tmp_path / "a.py", tmp_path / "b.py"))
    assert svc._resolve_script() == (None, None)


def test_start_monitor_reports_missing_script(isolated, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES", (tmp_path / "a.py", tmp_path / "b.py"))
    out = svc.start_monitor({"deadline": "07:00"})
    assert "error" in out
    assert out["error"].startswith("script_not_found")


def test_start_monitor_warns_on_legacy_script(isolated, tmp_path, monkeypatch):
    v1 = tmp_path / "overnight_mining_monitor.py"
    v1.write_text("", encoding="utf-8")
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES", (tmp_path / "no.v2.py", v1))
    monkeypatch.setattr(svc.subprocess, "Popen", lambda *a, **k: _FakeProc(None))
    out = svc.start_monitor({"deadline": "07:00", "restart_backend": True})
    assert out["ok"] is True
    assert out["script_kind"] == "legacy_v1"
    assert out["warning"] == "legacy_monitor_script"
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["status"] == "running"
    assert snap["script_kind"] == "legacy_v1"


# ── 停止语义：杀不掉就说杀不掉 ────────────────────────────────────────

def test_stop_without_anything_is_idle_note(isolated):
    out = svc.stop_monitor()
    assert out == {"ok": True, "status": "idle", "note": "monitor_not_running"}


def test_stop_keeps_previous_terminal_record(isolated):
    _write_raw(_state_file(isolated), {
        "status": "completed", "exit_code": 0, "finished_at": "2026-01-02T07:00:00",
    })
    out = svc.stop_monitor()
    assert out["status"] == "idle"
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["last_terminal"]["status"] == "completed"


def test_stop_dead_pid_reports_process_not_found(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42424})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    out = svc.stop_monitor()
    assert out["ok"] is True
    assert out["note"] == "process_not_found"


def test_stop_kill_failure_does_not_claim_stopped(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42424})

    class _Boom:
        def kill(self):
            raise OSError("access denied")

    fake = types.SimpleNamespace(Process=lambda pid: _Boom())
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (True, "psutil", None))
    out = svc.stop_monitor()
    assert out["ok"] is False
    assert out["note"] == "kill_failed"
    assert out["status"] == "running"
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["status"] == "running"          # 不许写成 stopped
    assert "access denied" in snap["stop_error"]


def test_stop_live_pid_is_stopped(isolated, monkeypatch):
    _write_raw(_state_file(isolated), {"status": "running", "pid": 42424,
                                       "params": {"deadline": "07:00"}})
    killed = {}

    class _Proc:
        def kill(self):
            killed["yes"] = True

    fake = types.SimpleNamespace(Process=lambda pid: _Proc())
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (True, "psutil", None))
    out = svc.stop_monitor()
    assert out == {"ok": True, "status": "stopped"}
    assert killed["yes"] is True
    snap = json.loads(_state_file(isolated).read_text(encoding="utf-8"))
    assert snap["status"] == "stopped"
    assert snap["stopped_at"]


# ── get_status 合并视图 ───────────────────────────────────────────────

def test_get_status_surfaces_script_and_log_meta(isolated, tmp_path, monkeypatch):
    log = isolated / "mon.log"
    log.write_text("hello\nworld\n", encoding="utf-8")
    v2 = tmp_path / "overnight_mining_monitor.v2.py"
    v2.write_text("", encoding="utf-8")
    monkeypatch.setattr(svc, "MONITOR_SCRIPT_CANDIDATES", (v2, tmp_path / "v1.py"))
    _write_raw(_state_file(isolated), {"status": "stopped", "log_file": str(log)})
    monkeypatch.setattr(svc, "_pid_liveness", lambda pid, start=None: (False, "psutil", None))
    out = svc.get_status(tail_lines=10)
    assert out["status"] == "stopped"
    assert out["script_kind"] == "v2"
    assert out["log_tail"] == ["hello", "world"]
    assert out["log_size"] == log.stat().st_size  # 字节数，不做换行换算
    assert out["log_mtime"]
    assert out["log_age_s"] is not None


def test_get_status_without_log_file_has_empty_tail(isolated):
    out = svc.get_status()
    assert out["log_tail"] == []
    assert "log_mtime" not in out
