"""整夜挖掘监控服务：以后端子进程托管 overnight_mining_monitor 脚本。

与 stacking_service 同模式：subprocess.Popen + threading 管理，
提供启动/停止/状态查询能力，前端悬浮窗通过 REST API 交互。

脚本身份（缺陷 OW）：桌面目录里同时留着 `overnight_mining_monitor.py`（v1）与
`overnight_mining_monitor.v2.py`，而 AGENTS.md 自 2026-10-04 起以 v2 为标准做法
（stall 探针 / `--backend-hidden` 无窗口 / preflight）。本服务旧版写死 v1 ⇒
面板上的「启动监控」按钮跑的是被取代的旧脚本。现在 v2 优先、v1 只作后备，
且解析结果（`script` / `script_kind`）随状态一起返回，降级要说得出来。

状态判读（缺陷 OW）：`status` 旧版只有 idle/running 两个真值——五段收尾
（completed / failed / stopped / 进程消失 / 量不到）全被折成 `idle`；
状态文件缺失也返回 `{"status": "idle"}`，与「记过且确实空闲」同形；
「是否在跑」的唯一证据是 pid 存活（pid 复用即永久「运行中」）。
这里给每个事实一个独立 token，并让读数自报证据来源与新鲜度。
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXECUTABLE = ROOT / ".venv" / "Scripts" / "python.exe"
# 桌面目录：缺陷 OV 之一原为硬编码 `C:\Users\zhoubw\Desktop\quant`（换机器/换账号、
# 或把脚本挪进仓库后，面板启动的监控会 `FileNotFoundError`）。改为可覆盖：
#   QUANT_MONITOR_DIR = 监控脚本所在目录（默认仍是桌面那份，行为不变）
#   QUANT_LOG_DIR     = 监控日志/状态目录（缺省 = <QUANT_MONITOR_DIR>/logs）
DEFAULT_MONITOR_DIR = Path(r"C:\Users\zhoubw\Desktop\quant")


def _env_path(name: str, default: Path) -> Path:
    """读环境变量覆盖（空串按未设置处理，与 `os.environ.get(...) or default` 同义但显式）。"""
    raw = (os.environ.get(name) or "").strip()
    return Path(raw) if raw else default


MONITOR_DIR = _env_path("QUANT_MONITOR_DIR", DEFAULT_MONITOR_DIR)
# v2 在前：AGENTS.md「后端一律无窗口启动（2026-10-04 定调）」以 v2 为真源
MONITOR_SCRIPT_CANDIDATES: tuple[Path, ...] = (
    MONITOR_DIR / "overnight_mining_monitor.v2.py",
    MONITOR_DIR / "overnight_mining_monitor.py",
)
# 兼容旧引用（老代码/文档里的常量名）；真正启动走 _resolve_script()
MONITOR_SCRIPT = MONITOR_SCRIPT_CANDIDATES[0]
LOG_DIR = _env_path("QUANT_LOG_DIR", MONITOR_DIR / "logs")
# 状态快照（供前端轮询）：monitor 子进程状态 + 日志尾 + 最近 run 概要
STATE_FILE = LOG_DIR / "overnight_monitor_state.json"

# 状态词表（唯一真源）
STATUS_RUNNING = "running"
STATUS_STARTING = "starting"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_STOPPED = "stopped"
STATUS_IDLE = "idle"
STATUS_STALE = "stale"       # 状态文件宣称在跑，但进程已不在、且没有收尾记录
STATUS_UNKNOWN = "unknown"   # 量不到（无 pid / 无 psutil 且 pid 探测失败 / 状态文件损坏）
RUNNING_TOKENS = frozenset({STATUS_RUNNING, STATUS_STARTING})
TERMINAL_TOKENS = (STATUS_COMPLETED, STATUS_FAILED, STATUS_STOPPED)
TERMINAL_KEYS = ("finished_at", "exit_code", "stopped_at")
# pid 创建时间与记录值允许的秒级偏差（psutil 在各平台上的取整差别）
PID_START_TOLERANCE_S = 1.0

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_current: dict[str, Any] | None = None  # {proc, started_at, params, log_file, script...}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _parse_iso(value: Any) -> float | None:
    """ISO 时间串 → epoch 秒。读不出 ⇒ None（不拿 0 兜底）。"""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _age_s(value: Any) -> float | None:
    """某个 ISO 时刻距今多少秒；读不出 ⇒ None。"""
    stamped = _parse_iso(value)
    if stamped is None:
        return None
    return round(max(0.0, datetime.now().timestamp() - stamped), 1)


def _read_state() -> dict[str, Any]:
    """读状态快照。**缺失与损坏都不许伪装成 idle**（缺陷 OW）。

    - 文件不存在       → ``{}``（调用方靠「有没有 status 键」区分「没记录」）
    - 不可读 / 非 JSON → ``{"_error": "state_unreadable"}``
    """
    if not STATE_FILE.is_file():
        return {}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {"_error": "state_unreadable"}
    if not isinstance(data, dict):
        return {"_error": "state_unreadable"}
    return data


def _write_state(status: str, **extra: Any) -> None:
    """合并写状态快照。

    旧版整份覆盖：任何一次写入都会把上一段的收尾记录（``finished_at`` /
    ``exit_code`` / ``stopped_at``）连同它的主语一起抹掉——在空闲时点一次
    「停止」就够（缺陷 OW）。现在收尾记录降级进 ``last_terminal``，顶层只描述
    当前这一段，谁都没被删掉。
    """
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        prev = _read_state()
        prev.pop("_error", None)
        snap: dict[str, Any] = dict(prev)
        prev_status = prev.get("status")
        if prev_status in TERMINAL_TOKENS and status not in TERMINAL_TOKENS:
            snap["last_terminal"] = {
                "status": prev_status,
                "params": prev.get("params"),
                **{key: prev.get(key) for key in TERMINAL_KEYS},
            }
            for key in TERMINAL_KEYS:
                snap.pop(key, None)
        snap.update(extra)
        snap["status"] = status
        snap["updated_at"] = _now_iso()
        STATE_FILE.write_text(
            json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as exc:  # 纪律①：降级必须留一行可见告警
        logger.warning("整夜监控状态快照写入失败: %s (%s)", STATE_FILE, exc)


def _pid_alive(pid: int | None) -> bool:
    """pid 对应的进程是否存在（优先 psutil，回退 ctypes）。"""
    if not pid:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001 — psutil 不可用时回退 ctypes
        pass
    try:
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    except Exception:  # noqa: BLE001
        return False


def _pid_start_time(pid: int | None) -> float | None:
    """进程创建时间（epoch 秒）。取不到 ⇒ None（不编一个数出来）。"""
    if not pid:
        return None
    try:
        import psutil
        return float(psutil.Process(int(pid)).create_time())
    except Exception:  # noqa: BLE001 — NoSuchProcess / 权限 / 无 psutil
        return None


def _pid_liveness(
    pid: Any, recorded_start: Any = None,
) -> tuple[bool | None, str, str | None]:
    """pid 存活判定 → ``(alive, basis, note)``。

    旧版只问「pid 存不存在」：Windows 上 pid 复用极其常见，一个 81 天前就死掉的
    监控会被**用户后来开的任意进程**顶成「运行中」，而且它读起来与真的在跑完全
    同形（缺陷 OW）。有 psutil 且记过创建时间时用创建时间对账；
    ``alive=None`` 表示**量不到**，不许当 False（更不许当 True）用。
    """
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return None, "no_pid", "状态文件没有记录 pid"
    psutil = None
    try:
        import psutil  # noqa: PLC0415 — 可选依赖，按需导入
    except Exception:  # noqa: BLE001
        psutil = None
    if psutil is not None:
        try:
            proc = psutil.Process(pid_int)
            started = float(proc.create_time())
        except psutil.NoSuchProcess:
            return False, "psutil", None
        except Exception:  # noqa: BLE001 — 权限等：退回 pid 存在性
            started = None
        else:
            expected = _parse_iso(recorded_start) if isinstance(recorded_start, str) else recorded_start
            try:
                expected = float(expected) if expected is not None else None
            except (TypeError, ValueError):
                expected = None
            if expected is not None and abs(started - expected) > PID_START_TOLERANCE_S:
                return False, "psutil_create_time", "pid 已被其它进程复用"
            return True, ("psutil_create_time" if expected is not None else "psutil"), None
    alive = _pid_alive(pid_int)
    return alive, "pid_only", "无 psutil：只能按 pid 是否存在判断，pid 复用不可辨"


def _info_from_segment(seg: dict[str, Any]) -> dict[str, Any]:
    """状态片段（内存 ``_current`` 或状态文件）→ 统一读数骨架（键形状恒定）。"""
    return {
        "pid": seg.get("pid"),
        "pid_alive": None,
        "liveness_basis": None,
        "liveness_note": None,
        "started_at": seg.get("started_at"),
        "finished_at": seg.get("finished_at"),
        "exit_code": seg.get("exit_code"),
        "stopped_at": seg.get("stopped_at"),
        "updated_at": seg.get("updated_at"),
        "last_terminal": seg.get("last_terminal"),
        "params": seg.get("params"),
        "log_file": seg.get("log_file"),
        "script": seg.get("script"),
        "script_kind": seg.get("script_kind"),
        "state_age_s": _age_s(seg.get("updated_at") or seg.get("started_at")),
        "state_note": None,
    }


def _proc_status() -> dict[str, Any]:
    """监控进程状态（唯一实现，缺陷 OW）。

    返回值恒含 ``_info_from_segment`` 的全部键 + ``status``；``status`` 取值见
    状态词表常量。**五段收尾各有自己的 token**，不许再折成 ``idle``。
    """
    global _current
    with _lock:
        cur = _current
        if cur is not None:
            code = cur["proc"].poll()
            if code is None:
                info = _info_from_segment(cur)
                info.update(
                    status=STATUS_RUNNING,
                    pid=cur["proc"].pid,
                    pid_alive=True,
                    liveness_basis="process_handle",
                    state_age_s=_age_s(cur.get("started_at")),
                )
                return info
            status = STATUS_COMPLETED if code == 0 else STATUS_FAILED
            finished = _now_iso()
            cur["exit_code"] = code
            cur["finished_at"] = finished
            _write_state(
                status,
                exit_code=code,
                finished_at=finished,
                started_at=cur.get("started_at"),
                params=cur.get("params"),
                log_file=cur.get("log_file"),
                script=cur.get("script"),
                script_kind=cur.get("script_kind"),
            )
            info = _info_from_segment(cur)
            info.update(
                status=status,
                pid=cur["proc"].pid,
                pid_alive=False,
                liveness_basis="process_handle",
                state_age_s=_age_s(finished),
            )
            _current = None
            return info

        # 内存丢失（后端重启过）→ 状态文件 + pid 证据
        saved = _read_state()
        if not saved:
            info = _info_from_segment({})
            info.update(status=STATUS_IDLE, state_note="state_missing")
            return info
        if saved.get("_error"):
            info = _info_from_segment({})
            info.update(status=STATUS_UNKNOWN, state_note=str(saved["_error"]))
            return info

        info = _info_from_segment(saved)
        alive, basis, note = _pid_liveness(saved.get("pid"), saved.get("pid_create_time"))
        info.update(pid_alive=alive, liveness_basis=basis, liveness_note=note)
        record = saved.get("status")
        if record in RUNNING_TOKENS:
            if alive is True:
                info["status"] = STATUS_RUNNING
                if basis == "pid_only":
                    info["state_note"] = "liveness_pid_only"
            elif alive is False:
                # 宣称在跑、进程已不在、且没有任何收尾记录落盘
                info["status"] = STATUS_STALE
                info["state_note"] = "process_gone_without_terminal_record"
            else:
                info["status"] = STATUS_UNKNOWN
                info["state_note"] = "liveness_unmeasurable"
        elif record in TERMINAL_TOKENS:
            info["status"] = str(record)
        elif record == STATUS_IDLE:
            info["status"] = STATUS_IDLE
        elif record is None:
            info["status"] = STATUS_UNKNOWN
            info["state_note"] = "state_without_status"
        else:
            info["status"] = STATUS_UNKNOWN
            info["state_note"] = f"unknown_token:{record}"
        return info


def _tail_log(log_path: Path, lines: int = 80) -> list[str]:
    """读日志尾。只从文件末尾按块读——整夜日志可以长到几十 MB，不要整份读。"""
    if lines <= 0 or not log_path.is_file():
        return []
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            block = min(size, max(4096, int(lines) * 200))
            fh.seek(size - block)
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-int(lines):]


def _resolve_script() -> tuple[Path | None, str | None]:
    """选真正要启动的脚本 → ``(path, kind)``。kind ∈ {v2, legacy_v1, None}。"""
    for index, candidate in enumerate(MONITOR_SCRIPT_CANDIDATES):
        if candidate.is_file():
            return candidate, ("v2" if index == 0 else "legacy_v1")
    return None, None


def start_monitor(params: dict[str, Any]) -> dict[str, Any]:
    """启动整夜挖掘监控子进程。

    参数映射到 overnight_mining_monitor 的 CLI 参数：
      deadline:   --deadline（HH:MM，或完整日期时间，由脚本自己解释）
      max_runs:   --max-runs（0=不限）
      focus_facets: --focus-facets（逗号分隔，空=自由探索）
      message:    --message（覆盖初始用户消息）
      max_turns:  --max-turns（0=后端默认）
      restart_backend: --no-restart-backend（关掉时）
      keep_awake: --no-keep-awake（关掉时）
      poll:       --poll（轮询秒数）
    """
    global _current
    with _lock:
        if _current is not None and _current["proc"].poll() is None:
            return {"error": "monitor_already_running"}

        script, script_kind = _resolve_script()
        if script is None:
            return {"error": f"script_not_found: {MONITOR_SCRIPT_CANDIDATES[0]}"}

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOG_DIR / f"overnight_monitor_{datetime.now().strftime('%Y%m%d')}.log"

        command = [
            str(PYTHON_EXECUTABLE), str(script),
            "--repo", str(ROOT),
            "--deadline", str(params.get("deadline") or "07:00"),
            "--poll", str(int(params.get("poll") or 60)),
        ]
        max_runs = int(params.get("max_runs") or 0)
        if max_runs > 0:
            command += ["--max-runs", str(max_runs)]
        focus = params.get("focus_facets")
        if focus:
            if isinstance(focus, list):
                focus = ",".join(str(f) for f in focus)
            if focus.strip():
                command += ["--focus-facets", str(focus)]
        message = params.get("message")
        if message:
            command += ["--message", str(message)]
        max_turns = int(params.get("max_turns") or 0)
        if max_turns > 0:
            command += ["--max-turns", str(max_turns)]
        if params.get("restart_backend") is False:
            command += ["--no-restart-backend"]
        if params.get("keep_awake") is False:
            command += ["--no-keep-awake"]

        # 日志追加写入（脚本自己也写同一文件，但 stdout 可能有些行不同步）
        log_handle = log_file.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        finally:
            log_handle.close()

        _current = {
            "proc": proc,
            "started_at": _now_iso(),
            "params": params,
            "log_file": str(log_file),
            "pid": proc.pid,
            "script": str(script),
            "script_kind": script_kind,
            "pid_create_time": _pid_start_time(proc.pid),
        }
        _write_state(
            STATUS_RUNNING,
            pid=proc.pid,
            pid_create_time=_current["pid_create_time"],
            started_at=_current["started_at"],
            params=params,
            log_file=str(log_file),
            script=str(script),
            script_kind=script_kind,
        )
        out: dict[str, Any] = {
            "ok": True,
            "status": STATUS_RUNNING,
            "log_file": str(log_file),
            "script": str(script),
            "script_kind": script_kind,
        }
        if script_kind == "legacy_v1":
            # 纪律①：降级必须可见——v2 才是「无窗口 / stall 探针 / preflight」那一版
            out["warning"] = "legacy_monitor_script"
            out["warning_detail"] = (
                f"v2 脚本不存在，退回旧版 {script.name}：没有 stall 探针、"
                "后端窗口不会被隐藏、也没有 preflight")
        return out


def stop_monitor() -> dict[str, Any]:
    global _current
    with _lock:
        cur = _current
        # 内存里有进程句柄：直接 kill
        if cur is not None:
            if cur["proc"].poll() is None:
                cur["proc"].kill()
                _write_state(
                    STATUS_STOPPED,
                    params=cur.get("params"),
                    stopped_at=_now_iso(),
                    started_at=cur.get("started_at"),
                    log_file=cur.get("log_file"),
                    script=cur.get("script"),
                    script_kind=cur.get("script_kind"),
                    pid=cur["proc"].pid,
                )
                _current = None
                return {"ok": True, "status": STATUS_STOPPED}
            _current = None
            _write_state(STATUS_IDLE, idle_at=_now_iso())
            return {"ok": True, "status": STATUS_IDLE, "note": "monitor_not_running"}

        # 内存丢失（后端重启过）→ 用状态文件 pid 兜底杀进程
        saved = _read_state()
        pid = saved.get("pid")
        alive, basis, _note = _pid_liveness(pid, saved.get("pid_create_time"))
        if saved.get("status") in RUNNING_TOKENS and alive is True:
            try:
                import psutil
                psutil.Process(int(pid)).kill()
            except Exception as exc:  # noqa: BLE001 — 杀不掉就**如实说杀不掉**
                # 旧版在这里写 `stopped`：一个还活着的监控被报成已停止，与缺陷
                # OW 同族（读数撒谎比读数缺失更坏）。保留 running + 记下失败原因。
                message = f"{type(exc).__name__}: {exc}"[:160]
                _write_state(
                    STATUS_RUNNING,
                    stop_failed_at=_now_iso(),
                    stop_error=message,
                )
                logger.warning("整夜监控停止失败（pid=%s）: %s", pid, message)
                return {"ok": False, "status": STATUS_RUNNING,
                        "note": "kill_failed", "error": message,
                        "liveness_basis": basis}
            _write_state(
                STATUS_STOPPED,
                params=saved.get("params"),
                stopped_at=_now_iso(),
                started_at=saved.get("started_at"),
                log_file=saved.get("log_file"),
                pid=pid,
            )
            return {"ok": True, "status": STATUS_STOPPED}

        _write_state(STATUS_IDLE, idle_at=_now_iso())
        if saved.get("status") in RUNNING_TOKENS:
            # 宣称在跑但进程不在：停止动作本身成功，但要说清「没有进程可停」
            return {"ok": True, "status": STATUS_IDLE, "note": "process_not_found",
                    "liveness_basis": basis}
        return {"ok": True, "status": STATUS_IDLE, "note": "monitor_not_running"}


def _active_runs(tail: int = 40) -> list[dict[str, Any]]:
    """当前活跃挖掘 run 摘要（starting/running/stopping），供悬浮窗停止单个 run。

    懒惰导入 alphaagent_service：避免模块级循环依赖（routers 同时加载两者）。
    并发数本身受 alphaagent_service 准入控制约束，这里只做只读查询。
    """
    try:
        from backend import alphaagent_service as svc

        runs = svc.list_runs(include_archived=True)
    except Exception:  # noqa: BLE001 — 查询失败不影响监控状态返回
        return []
    active = [
        r for r in runs
        if r.get("status") in {"starting", "running", "stopping"}
        and not r.get("archived")
    ]
    out: list[dict[str, Any]] = []
    for r in active:
        evs = r.get("events") or []
        out.append({
            "run_id": r.get("run_id"),
            "status": r.get("status"),
            "title": (r.get("title") or "")[:60],
            "started_at": r.get("created_at"),
            "event_count": r.get("event_count") or len(evs),
            "last_event": ((evs[-1] or {}).get("event") if evs else None),
            "outcome": r.get("outcome"),
        })
    return out


def get_status(tail_lines: int = 80) -> dict[str, Any]:
    """当前监控状态 + 日志尾 + 脚本日志尾（合并视图）。

    五行读数各带主语（纪律 367）：状态是「状态文件/进程句柄说的」，日志尾是
    「`log_mtime` 那一刻的文件」，脚本是「这次启动真会跑的那份」。
    """
    result: dict[str, Any] = dict(_proc_status())

    # 当前仍在运行的挖掘 run（供悬浮窗「停止当前 run」逐条操作）
    result["active_runs"] = _active_runs()

    script, script_kind = _resolve_script()
    result["script"] = str(script) if script is not None else None
    result["script_kind"] = script_kind

    log_path = None
    if result.get("log_file"):
        log_path = Path(str(result["log_file"]))
    if log_path is not None and log_path.is_file():
        result["log_tail"] = _tail_log(log_path, tail_lines)
        try:
            stat = log_path.stat()
        except OSError:
            stat = None
        if stat is not None:
            result["log_size"] = stat.st_size
            result["log_mtime"] = datetime.fromtimestamp(
                stat.st_mtime).isoformat(timespec="seconds")
            result["log_age_s"] = round(
                max(0.0, datetime.now().timestamp() - stat.st_mtime), 1)
    else:
        result["log_tail"] = []

    return result
