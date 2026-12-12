from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from alphaagent.factor.types import (
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
)
from alphaagent.factor.mining.research_spec import build_run_research_spec, default_research_spec, normalize_research_spec

from alphaagent.factor.mining.research_memory import ResearchMemoryStore
from alphaagent.factor.mining.infra.jsonutil import json_safe
from alphaagent.factor.mining.toolresults import resolve_tool_result_rows
from backend.logging_decorators import log_function_call
from backend.logging_config import backtest_logger
from core import factor_categories, trading_config
from core.jsonutil import json_safe
from core.store import ALL_A_UNIVERSE
from backend.services import (
    SessionManager,
    FactorEvaluator,
    FactorRepository,
    FactorSubmitter,
)

logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXECUTABLE = ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON_EXECUTABLE.exists():
    PYTHON_EXECUTABLE = Path(sys.executable)
DEFAULT_PANEL = "cne://"
DEFAULT_FACTORLIB = factor_categories.production_dir("technical")  # 向后兼容
RESEARCH_MEMORY_FILE = ROOT / "artifacts" / "alphaagent" / "research_memory.db"
LOG_ROOT = ROOT / "logs" / "factor_mining" / "ui"

# ── 服务管理器（使用 LRU 缓存） ──────────────────────────────────────
_session_manager: SessionManager | None = None
_factor_evaluator: FactorEvaluator | None = None
_factor_repository: FactorRepository | None = None
# 必须用 RLock：_get_factor_evaluator() 在持锁状态下会调用
# _get_session_manager()，普通 Lock 同线程二次获取会死锁（接口卡死、CPU 0）。
_service_lock = threading.RLock()


from alphaagent.core.code_identity import code_identity
from alphaagent.core.timeutil import utc_now_iso

_now = utc_now_iso


def _pid_is_alive(pid: int | None) -> bool | None:
    """进程是否存活。返回 None = 无法探测（无 pid / CLI run / psutil 缺失）。

    pid 判定用于后端重启后的孤儿进程恢复：run_meta 里记了 spawn 时的 pid，
    若 pid 已不存在即可立即断定子进程死于强制重启/断电，不必等日志静默 15 分钟。
    """
    if pid is None or int(pid) <= 0:
        return None
    try:
        import psutil  # 懒加载：启动路径不引入额外依赖成本

        return bool(psutil.pid_exists(int(pid)))
    except Exception:  # noqa: BLE001
        logger.warning("pid 存活探测失败 pid=%s，按未知处理", pid)
        return None


def bootstrap_research_memory() -> int:
    """Recover historical evaluation evidence only when the memory store is empty."""
    return ResearchMemoryStore(RESEARCH_MEMORY_FILE).backfill_from_logs(LOG_ROOT)


def run_research_mode(params: dict[str, Any]) -> str | None:
    """run 的研究档位（technical/fundamental/report），前端页头 chip 显示用。

    内存态从 research_spec 取；后端重启后由 hydrate_runs 从 run_meta.params 恢复，
    而子进程写的那份 run_meta 只落 research_mode（不落整份 spec），故两条路都读。
    """
    spec = params.get("research_spec")
    if isinstance(spec, dict) and spec.get("research_mode"):
        return str(spec["research_mode"])
    mode = params.get("research_mode")
    return str(mode) if mode else None


@dataclass
class AgentRun:
    run_id: str
    command: list[str]
    log_dir: Path
    params: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    process: subprocess.Popen[str] | None = None
    pid: int | None = None  # spawn 时持久化到 run_meta，供后端重启后探测存活
    status: str = "starting"
    error: str | None = None
    console_log: Path | None = None
    parent_run_id: str | None = None
    title: str = ""
    archived: bool = False
    pinned: bool = False
    # 代码身份（缺陷 OV / §70.286）：**构造时现采一次**，落进 run_meta.json。
    # 不放在 save_meta 里现采——那份文件还会在状态变更时被重写，而「这条读数是哪份
    # 代码算出来的」必须固定在 run 启动那一刻（之后的 git 状态与它无关）。
    code_meta: dict[str, Any] = field(default_factory=lambda: code_identity())

    @property
    def control_file(self) -> Path:
        return self.log_dir / "continuations.jsonl"

    @property
    def meta_file(self) -> Path:
        return self.log_dir / "run_meta.json"

    def save_meta(self) -> None:
        self.meta_file.write_text(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "created_at": self.created_at,
                    "params": self.params,
                    "parent_run_id": self.parent_run_id,
                    "title": self.title,
                    "archived": self.archived,
                    "pinned": self.pinned,
                    "status": self.status,
                    "pid": self.process.pid if self.process is not None else self.pid,
                    # 代码身份四键**形状恒定**（未知写 None/"unknown"），读侧不用猜
                    # （缺陷 OV / §70.286：修前 284 个 run 目录里 273 个连这一格都没有）。
                    "code_commit": self.code_meta.get("code_commit"),
                    "code_dirty": self.code_meta.get("code_dirty"),
                    "code_branch": self.code_meta.get("code_branch"),
                    "code_source": self.code_meta.get("code_source"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _jsonl(self) -> Path | None:
        files = sorted(self.log_dir.glob("run_*.jsonl"))
        return files[-1] if files else None

    def _jsonl_all(self) -> list[Path]:
        """全部轨迹段（原地续跑后同目录有多段，按文件名时间戳即时间序）。"""
        return sorted(self.log_dir.glob("run_*.jsonl"))

    def _maybe_generate_scorecard(self) -> None:
        """终态兜底：若尚未生成 scorecard.json，尝试自动生成一次。"""
        sc_path = self.log_dir / "scorecard.json"
        if not sc_path.is_file():
            try:
                from alphaagent.factor.mining.run_metrics import generate_scorecard
                generate_scorecard(self.run_id, self.log_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("run %s 终态兜底生成 scorecard.json 失败: %s", self.run_id, exc)

    def refresh(self) -> None:
        jsonl = self._jsonl()

        def _terminal_from_events() -> str | None:
            # 日志已写入终态事件（session_end/session_error/run_summary）则跟随终态。
            # 终态优先于任何 running 判定：session_end 发出后进程未退出（挂住）
            # 或后端重启后 mtime 仍新鲜，都不应永远显示 running。
            if jsonl is None or not jsonl.exists():
                return None
            status = _status_from_events(_tail_events(jsonl))
            return None if status == "interrupted" else status

        # 有进程句柄：以进程退出码为准。
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                # 进程活着，但若终态事件已写入且日志 120 秒无新增，
                # 视为子进程在 session_end 后挂住，跟随终态结束。
                try:
                    stale = jsonl is not None and jsonl.exists() and (
                        time.time() - jsonl.stat().st_mtime > 120
                    )
                except OSError:
                    stale = False
                if stale:
                    terminal = _terminal_from_events()
                    if terminal is not None:
                        self.status = terminal
                        return
                self.status = "running"
            elif code == 0:
                self.status = "completed"
                self._maybe_generate_scorecard()
            else:
                self.status = "failed"
                self._maybe_generate_scorecard()
                if not self.error:
                    detail = ""
                    if self.console_log and self.console_log.exists():
                        try:
                            lines = self.console_log.read_text(encoding="utf-8", errors="replace").splitlines()
                            detail = " ".join(line.strip() for line in lines[-4:] if line.strip())
                        except OSError:
                            pass
                    self.error = f"AlphaAgent exited with code {code}" + (f": {detail[-1200:]}" if detail else "")
            return
        # 无进程句柄（后端重启后从磁盘恢复，或 CLI 启动）：
        # 显式终态优先于一切推断——stop_run 已写入 stopped 的 run 不得被
        # 时间窗口推断拉回 running（否则前端永远卡绿"运行中"）。
        if self.status in {"stopped", "completed", "failed"}:
            return
        if self.status == "stopping":
            # 停止请求已落盘、进程可能还没退出：**不得**被 mtime 启发式拉回 running
            # （后端重启后 run_meta 是唯一真相）。2026-10-04 实测两次复活事故。
            self.status = "stopped"
            self.save_meta()
            return
        # 终态事件优先，其次若轨迹仍在推进（15 分钟内有新事件）视为 running。
        terminal = _terminal_from_events()
        if terminal is not None:
            self.status = terminal
            self._maybe_generate_scorecard()
            return
        if jsonl is None or not jsonl.exists():
            return
        # run_meta 里 spawn 的 pid 已死（后端/机器重启、断电等把子进程带走了）：
        # 立即降级为 interrupted——不用等 15 分钟日志静默，前端可马上「继续」原地续跑。
        if self.pid is not None and _pid_is_alive(self.pid) is False:
            self.status = "interrupted"
            return
        try:
            if time.time() - jsonl.stat().st_mtime < 900:
                self.status = "running"
            elif self.status == "running":
                # 轨迹已停更 15 分钟且无终态事件：running 不可能再成立
                # （进程死于断电/重启等无终态场景）。显式降级，避免
                # "开机恢复时被标 running、之后永远卡绿"。
                self.status = "interrupted"
        except OSError:
            pass

    def snapshot(self, tail: int = 80) -> dict[str, Any]:
        self.refresh()
        # 多段轨迹：原地续跑后事件数/时间线跨全部段归并
        event_count, recent_events = scan_event_tail_multi(self._jsonl_all(), tail)
        summary_path = self.log_dir / "run_summary.json"
        summary: dict[str, Any] = {}
        if summary_path.exists():
            try:
                loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                # 历史 summary 可能含 NaN（非法 JSON 由 json.loads 容忍读入），
                # Starlette 响应渲染 allow_nan=False 会直接 500，这里统一清洗。
                summary = json_safe(loaded) if isinstance(loaded, dict) else {}
            except (OSError, json.JSONDecodeError):
                summary = {}
        return {
            "run_id": self.run_id,
            "status": self.status,
            "source": "api" if self.command else "cli",
            "outcome": summary.get("outcome"),
            "success": summary.get("success"),
            "failure_counts": summary.get("failure_counts", {}),
            "candidate_funnel": summary.get("candidate_funnel", {}),
            "overfit_audit": summary.get("overfit_audit", {}),
            "created_at": self.created_at,
            "parent_run_id": self.parent_run_id,
            "user_message": self.params.get("user_message", ""),
            "title": self.title,
            "archived": self.archived,
            "pinned": self.pinned,
            "research_spec": self.params.get("research_spec"),
            "research_mode": run_research_mode(self.params),
            "event_count": event_count,
            "events": recent_events,
            "log_dir": str(self.log_dir),
            "error": self.error,
        }


def get_session_cache_stats() -> dict[str, Any]:
    """获取会话缓存统计信息。
    
    用于监控内存使用情况。
    """
    try:
        manager = _get_session_manager()
        stats = manager.get_cache_stats()
        return {
            "success": True,
            "cache_stats": stats,
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


def evict_all_sessions() -> dict[str, Any]:
    """清空所有会话缓存，释放内存。
    
    通常在内存压力大或参数大幅变化时调用。
    """
    try:
        manager = _get_session_manager()
        manager.evict_all()
        return {
            "success": True,
            "message": "All sessions evicted",
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


_RUNS: dict[str, AgentRun] = {}
_LOCK = threading.Lock()

# ── 挖掘 run 准入控制（内存保护）────────────────────────────────────
# 每个挖掘 run 是一个独立子进程，各自持有一份 panel 视图 + 评估工作集；
# 实测（2026-09-10，8.2M×124 列全量面板）：单进程私有内存 4.9GB（零拷贝修复前
# 甚至 8.5GB），起 3 个 run 就能打爆 16GB 机器。此前 start_run 无任何并发闸，
# 前端连点几次就 OOM。这里做两道准入：
#   1) 活跃 run 数上限（ALPHA_MAX_ACTIVE_RUNS，默认 2，0 = 不限）
#   2) 系统可用内存下限（ALPHA_MIN_FREE_GB，默认 2.0，0 = 不检查）
# 被拒时抛 RunAdmissionError，由 router 映射为 HTTP 429（前端可直接展示原因）。
_MAX_ACTIVE_RUNS = int(os.environ.get("ALPHA_MAX_ACTIVE_RUNS", "2") or 0)
_MIN_FREE_GB = float(os.environ.get("ALPHA_MIN_FREE_GB", "2.0") or 0)


class RunAdmissionError(RuntimeError):
    """挖掘 run 准入被拒（并发上限/可用内存不足）。"""


def _active_run_count() -> int:
    hydrate_runs()
    with _LOCK:
        runs = list(_RUNS.values())
    active = 0
    for run in runs:
        try:
            if run.process is not None:
                # 有句柄：以进程真实存活为准（poll() 返回 None = 仍在运行）。
                # spawn 的 run 进程退出后句柄仍留在内存，若只看 process is not None
                # 会永久占用并发额度（2026-09-12 实测：2 个 failed run 退出 2 小时
                # 后 active_runs 仍为 2，新 run 全被 429 拒绝）。
                if run.process.poll() is None:
                    active += 1
                else:
                    run.refresh()  # 顺手刷新终态，与列表页口径一致
            elif run.status in {"running", "starting", "stopping"}:
                # 无句柄（后端重启恢复/外部启动）：以事件轨迹状态为准。
                # status 是上次 refresh 的结果；running 说明轨迹 15 分钟内仍在推进。
                run.refresh()
                if run.status in {"running", "starting", "stopping"}:
                    active += 1
        except Exception:  # noqa: BLE001
            continue
    return active


def _admission_check() -> None:
    """准入校验：超限/内存不足时抛 RunAdmissionError（附可执行建议）。"""
    if _MAX_ACTIVE_RUNS > 0:
        active = _active_run_count()
        if active >= _MAX_ACTIVE_RUNS:
            raise RunAdmissionError(
                f"已有 {active} 个挖掘 run 在运行（上限 {_MAX_ACTIVE_RUNS}）。"
                "每个挖掘进程独立占用一份 panel 与评估内存，超并发会 OOM——"
                "请等待其中一个结束，或调大环境变量 ALPHA_MAX_ACTIVE_RUNS。"
            )
    if _MIN_FREE_GB > 0:
        try:
            import psutil

            free_gb = psutil.virtual_memory().available / 2**30
        except Exception:  # noqa: BLE001 — 探测失败不拦截
            return
        if free_gb < _MIN_FREE_GB:
            raise RunAdmissionError(
                f"系统可用内存仅 {free_gb:.1f}GB（下限 {_MIN_FREE_GB:.1f}GB），"
                "启动挖掘大概率 OOM。请先释放内存，或用「数据面聚焦」缩小 panel 列族"
                "（聚焦面板 0.4~1.2GB vs 全量 3.9GB），也可调小 ALPHA_MIN_FREE_GB。"
            )


def admission_status() -> dict[str, Any]:
    """当前准入配置与余量（供前端展示/排查）。"""
    try:
        import psutil

        free_gb = round(psutil.virtual_memory().available / 2**30, 2)
    except Exception:  # noqa: BLE001
        free_gb = None
    active = _active_run_count()
    return {
        "max_active_runs": _MAX_ACTIVE_RUNS,
        "active_runs": active,
        "min_free_gb": _MIN_FREE_GB,
        "free_gb": free_gb,
        "accepting": (_MAX_ACTIVE_RUNS <= 0 or active < _MAX_ACTIVE_RUNS)
        and (free_gb is None or _MIN_FREE_GB <= 0 or free_gb >= _MIN_FREE_GB),
    }


def _status_from_events(events: list[dict[str, Any]]) -> str:
    names = {str(event.get("event", "")) for event in events}
    if "session_error" in names:
        return "failed"
    if "session_end" in names or "run_summary" in names:
        return "completed"
    return "interrupted"


def _tail_events(jsonl: Path, max_bytes: int = 262144) -> list[dict[str, Any]]:
    """读取 JSONL 尾部事件（refresh 高频调用，避免全量读文件）。"""
    try:
        size = jsonl.stat().st_size
        with jsonl.open("rb") as handle:
            if size > max_bytes:
                handle.seek(-max_bytes, os.SEEK_END)
            data = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = data.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]  # 首行可能是半截 JSON
    out: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def _load_run_from_disk(run_dir: Path) -> AgentRun | None:
    if not run_dir.is_dir():
        return None
    jsonl_files = sorted(run_dir.glob("run_*.jsonl"))
    if not jsonl_files:
        return None
    events = list(read_events(jsonl_files[-1]))
    if not events:
        return None
    metadata: dict[str, Any] = {}
    meta_file = run_dir / "run_meta.json"
    if meta_file.exists():
        try:
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
    first_user = next((event.get("content") for event in events if event.get("event") == "user_message"), "")
    created = str(metadata.get("created_at") or events[0].get("ts") or datetime.fromtimestamp(
        run_dir.stat().st_mtime, tz=timezone.utc
    ).isoformat())
    params = metadata.get("params") if isinstance(metadata.get("params"), dict) else {}
    params.setdefault("user_message", str(first_user or ""))
    # 子进程会用自己的 run_meta.json 覆盖后端写的那份（原样只剩 user_message），所以
    # 后端重启后从磁盘恢复的 run 拿不到 research_spec，前端页头的档位 chip（以及历史会话
    # 的研究规范编辑框）会空。run 目录里的 research_spec.json 是权威副本，用它补回。
    if not isinstance(params.get("research_spec"), dict):
        spec_file = run_dir / "research_spec.json"
        if spec_file.is_file():
            try:
                loaded_spec = json.loads(spec_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded_spec = None
            if isinstance(loaded_spec, dict):
                params["research_spec"] = loaded_spec
                params.setdefault("research_mode", loaded_spec.get("research_mode"))
    status = _status_from_events(events)
    # 2026-10-04 实测：stop 已落盘的 run 在后端重启后被下面的"日志 15 分钟内新鲜"启发式
    # **复活成 running**（当天两次：段 A→B、段 C→D 各害得下一段 monitor 白等 1–2 分钟）。
    # run_meta 里的终态是后端写的、且子进程只在**启动时**重写该文件（启动之后不再动），
    # 所以终态优先于启发式推断。
    persisted_status = str(metadata.get("status") or "")
    if persisted_status in {"stopped", "stopping", "completed", "failed"}:
        status = "stopped" if persisted_status == "stopping" else persisted_status
    restored_pid = metadata.get("pid")
    # 外部启动（CLI/脚本）的 run 没有进程句柄：轨迹仍在推进时视为运行中，
    # 而不是误标 interrupted。15 分钟无新事件才回落到事件推导状态。
    if status == "interrupted" and _pid_is_alive(restored_pid) is not False:
        try:
            if time.time() - jsonl_files[-1].stat().st_mtime < 900:
                status = "running"
        except OSError:
            pass
    return AgentRun(
        run_id=str(metadata.get("run_id") or run_dir.name),
        command=[],
        log_dir=run_dir,
        params=params,
        created_at=created,
        status=status,
        pid=int(restored_pid) if restored_pid else None,
        parent_run_id=metadata.get("parent_run_id"),
        title=str(metadata.get("title") or ""),
        archived=bool(metadata.get("archived", False)),
        pinned=bool(metadata.get("pinned", False)),
    )


def hydrate_runs() -> None:
    """Restore past UI runs after a FastAPI restart from their JSONL logs.

    Dirs already tracked in memory are skipped: their in-process AgentRun stays
    authoritative, so repeated listings never re-parse old trajectories.
    """
    if not LOG_ROOT.exists():
        return
    with _LOCK:
        known_dirs = {run.log_dir for run in _RUNS.values()}
    restored: list[AgentRun] = []
    for path in LOG_ROOT.iterdir():
        if path in known_dirs:
            continue
        run = _load_run_from_disk(path)
        if run is not None:
            restored.append(run)
    with _LOCK:
        for run in restored:
            if run.run_id not in _RUNS:
                _RUNS[run.run_id] = run


def _drain_output(run: AgentRun, stream) -> None:
    path = run.log_dir / "console.log"
    run.console_log = path
    with path.open("a", encoding="utf-8") as out:
        for line in iter(stream.readline, ""):
            out.write(line)
            out.flush()
    stream.close()


def read_events(path: Path | None) -> Iterator[dict[str, Any]]:
    if path is None or not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield json_safe(row)
    except OSError:
        return


_TAIL_CACHE: "OrderedDict[tuple[str, int, int, int], tuple[int, list[dict[str, Any]]]]" = OrderedDict()
_TAIL_CACHE_MAX = 512
_TAIL_CACHE_LOCK = threading.Lock()


def _scan_one_file_cached(path: Path, tail: int) -> tuple[int, list[dict[str, Any]]]:
    """读单个 JSONL 的 ``(行数, 末尾 tail 行)``，按 ``(size, mtime_ns, tail)`` 缓存结果。

    为什么必须缓存（2026-10-04 实测）：``list_runs()`` 对**每个** run 调一次本函数，
    原实现每次都把整份 `run_*.jsonl` 读一遍统计行数 —— 143 个 run 时 `GET /runs` 实测
    **2.8s**，冷盘/负载高时超 20s；monitor 把超时当成"后端挂了"→ 重启后端
    （当天触发 3 次，还会顺带把已 stop 的 run 复活成 running）。缓存后只有**正在写的那个**
    run 会 miss，I/O 从"全部文件"降到"1 个文件"。
    """
    if tail <= 0:
        return 0, []
    try:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, tail)
    except OSError:
        return 0, []
    with _TAIL_CACHE_LOCK:
        hit = _TAIL_CACHE.get(key)
        if hit is not None:
            _TAIL_CACHE.move_to_end(key)
            return hit
    recent: deque[str] = deque(maxlen=tail)
    total = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                total += 1
                recent.append(line)
    except OSError:
        return 0, []
    events: list[dict[str, Any]] = []
    for line in recent:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            total -= 1
            continue
        if isinstance(row, dict):
            events.append(json_safe(row))
        else:
            total -= 1
    result = (total, events)
    with _TAIL_CACHE_LOCK:
        _TAIL_CACHE[key] = result
        _TAIL_CACHE.move_to_end(key)
        while len(_TAIL_CACHE) > _TAIL_CACHE_MAX:
            _TAIL_CACHE.popitem(last=False)
    return result


def scan_event_tail(path: Path | None, tail: int) -> tuple[int, list[dict[str, Any]]]:
    """Count rows in an event JSONL and decode only its last *tail* rows.

    Listing every run must not JSON-decode entire histories: raw lines are
    counted cheaply and only the trailing window is parsed. Non-dict or
    undecodable trailing lines are excluded from the count, matching read_events.
    结果按文件身份缓存（见 ``_scan_one_file_cached``）。
    """
    if path is None or not path.exists() or tail <= 0:
        return 0, []
    return _scan_one_file_cached(path, tail)


def scan_event_tail_multi(files: list[Path], tail: int) -> tuple[int, list[dict[str, Any]]]:
    """多段轨迹版 scan_event_tail：原地续跑后同一 run 目录含多个 run_*.jsonl 段。

    计数 = 各段行数之和（口径与单文件一致，逐段走 ``_scan_one_file_cached`` → 同样享受缓存）；
    尾部窗口从最后一段向前回溯，直到凑满 tail 行。
    """
    files = [f for f in files if f.exists()]
    if not files or tail <= 0:
        return 0, []
    total = 0
    rows: list[dict[str, Any]] = []
    for path in reversed(files):
        count, events = _scan_one_file_cached(path, tail)
        total += count
        need = tail - len(rows)
        if need > 0:
            rows = events[-need:] + rows
    return total, rows


def _build_run_command(params: dict[str, Any], log_dir: Path, control_file: Path) -> tuple[list[str], dict[str, Any]]:
    """从运行参数构建挖掘子进程命令行。start_run 与原地续跑共用。

    返回 (command, 处理后的 params)。原地续跑复用同一目录/控制文件，
    参数口径（spec/label/聚焦面/基本功加载）与全新启动完全一致。
    """
    params = dict(params)
    raw_spec = params.get("research_spec")
    raw_spec = dict(raw_spec) if isinstance(raw_spec, dict) else {}
    # 表单模式开关是权威来源；spec 内缺失时回填，保证模式/label/基本面加载三者一致。
    mode = str(params.get("research_mode") or raw_spec.get("research_mode") or "technical")
    raw_spec["research_mode"] = mode
    # 运行口径：注册表默认 < 用户保存覆盖（前端门槛文件）< 本次显式 spec。
    # 前端传回的有效 spec 本身已含保存值，幂等；显式 spec 缺键也从保存覆盖补齐。
    spec = build_run_research_spec(raw_spec)
    params["research_spec"] = spec
    # 研究模式决定评估 label：慢因子模式（needs_fundamentals=True）必须配慢 label，
    # 调用方传了不匹配的 label 时强制覆盖并记录警告。
    from core.research_modes import get_research_mode
    mode_spec = get_research_mode(mode)
    recommended = mode_spec.recommended_label_col
    caller_label = str(params.get("label_col") or "").strip()
    if mode_spec.needs_fundamentals and caller_label != recommended:
        logger.warning(
            "label_col 覆盖: 基本面模式要求 %s，调用方传了 %s → 已强制覆盖",
            recommended, caller_label,
        )
        params["label_col"] = recommended
    elif not caller_label:
        params["label_col"] = recommended
    params["max_tool_calls_per_round"] = min(
        int(params.get("max_tool_calls_per_round") or 8),
        int(spec["search_policy"]["max_candidates_per_round"]),
    )
    spec_path = log_dir / "research_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 因子库路径按 research_mode 路由到对应类别目录
    factorlib_path = factor_categories.production_dir(mode)
    command = [
        str(PYTHON_EXECUTABLE), str(ROOT / "scripts" / "run_alphaagent.py"),
        "--panel", str(DEFAULT_PANEL),
        "--factorlib", str(factorlib_path),
        "--train-start", str(params["train_start"]),
        "--train-end", str(params["train_end"]),
        "--val-start", str(params["val_start"]),
        "--val-end", str(params["val_end"]),
        "--label-col", str(params["label_col"]),
        "--max-turns", str(params["max_turns"]),
        "--max-tool-calls-per-round", str(params["max_tool_calls_per_round"]),
        "--max-tool-workers", str(params.get("max_tool_workers") or 8),
        "--max-tokens", str(params.get("max_tokens") or 16384),
        "--log-dir", str(log_dir),
        "--control-file", str(control_file),
        "--research-memory-file", str(RESEARCH_MEMORY_FILE),
        "--research-spec-file", str(spec_path),
        "--user-message", str(params["user_message"]),
    ]
    if params.get("max_parallel_eval") is not None:
        command.extend(["--max-parallel-eval", str(params["max_parallel_eval"])])
    if params.get("population_max") is not None:
        command.extend(["--population-max", str(int(params["population_max"]))])
    # 测试段窗口：显式传值才覆盖 CLI 默认（test_end 缺省动态解析数据源最新
    # 交易日，会超出 panel 缓存右端触发全量重建 —— 调度脚本显式对齐缓存）。
    if params.get("test_start"):
        command.extend(["--test-start", str(params["test_start"])])
    if params.get("test_end"):
        command.extend(["--test-end", str(params["test_end"])])
    # 思考强度：显式传值才覆盖 MiningConfig 默认（medium）；None 走 CLI/配置默认。
    if params.get("reasoning_effort"):
        command.extend(["--reasoning-effort", str(params["reasoning_effort"])])
    # 研究模式决定是否载入基本面列：needs_fundamentals=True 的模式必须载入
    # funda_* 字段（如基本面模式）；其余省内存。
    wants_fundamentals = bool(get_research_mode(mode).needs_fundamentals)
    # 数据面聚焦联动：选中非价量面（基本面/股东/事件/资金等）时 panel 必须
    # 载入对应列族——当前列族随 funda_* 开关一起加载，故强制不省略。
    focus_facets_raw = params.get("focus_facets") or []
    if isinstance(focus_facets_raw, list):
        command.extend(["--focus-facets", ",".join(str(s) for s in focus_facets_raw)])
        if any(str(s) not in ("价量面", "量能面", "筹码面", "拥挤面") for s in focus_facets_raw):
            wants_fundamentals = True
    # 研报课题联动（2026-09-28）：自由探索（未聚焦）且 technical 档时，课题由
    # 1200 题题库按轮随机派发，其中 45% 的题面点名 eps/roe/net_profit 等基本面
    # 字段；不载 funda_* 时这些课题必然报"不可用字段"白跑一轮。故只要题库含
    # 基本面组课题就载入（可用 ALPHA_FUNDAMENTALS_AUTO=0 或显式 no_fundamentals
    # 关掉；代价是面板多约 3.2GiB）。
    if not wants_fundamentals and not params.get("no_fundamentals"):
        if os.environ.get("ALPHA_FUNDAMENTALS_AUTO", "1") != "0" and _question_bank_needs_fundamentals():
            wants_fundamentals = True
            params["fundamentals_auto"] = True
            logger.info("基本面列自动载入：研报课题库含基本面组课题（ALPHA_FUNDAMENTALS_AUTO=0 可关）")
    loaded = bool(wants_fundamentals) and not params.get("no_fundamentals")
    # 落进 run_meta.json（save_meta 写 self.params）→ API/UI 可查这次为什么吃内存
    params["fundamentals_loaded"] = loaded
    if not loaded:
        command.append("--no-fundamentals")
    return command, params


def _question_bank_needs_fundamentals() -> bool:
    """研报课题库是否含基本面组课题（决定自由探索是否自动载入 funda_*）。"""
    try:
        from alphaagent.factor.mining.agent.question_queue import load_question_queue

        bank = load_question_queue(None) or []
    except Exception as exc:  # noqa: BLE001 — 判定失败不影响 run 启动，退回旧行为
        logger.warning("课题库基本面判定失败，退回 --no-fundamentals: %s", exc)
        return False
    return any("基本面" in (q.get("facets") or []) for q in bank)


def start_run(
    params: dict[str, Any],
    *,
    parent_run_id: str | None = None,
    resume_context_file: Path | None = None,
) -> AgentRun:
    # 准入控制：并发上限 + 可用内存下限（超限抛 RunAdmissionError → HTTP 429）
    _admission_check()
    # 口径准入（2026-10-04 用户定调）：label 与调仓频率强制一致（daily↔1d/weekly↔5d/monthly↔20d）。
    # 放在这里是因为这是**所有** API/监控启动路径的唯一收口（含脚本/monitor 传参），
    # 不一致直接拒绝，避免"跑起来才发现门槛与 label 不是同一把尺子"。
    from alphaagent.factor.mining.research_spec import ensure_label_freq_consistency

    _spec = params.get("research_spec") if isinstance(params.get("research_spec"), dict) else {}
    try:
        ensure_label_freq_consistency(_spec, label_col=params.get("label_col"))
    except ValueError as exc:
        raise RunAdmissionError(str(exc)) from exc
    run_id = uuid.uuid4().hex[:12]
    log_dir = LOG_ROOT / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    command, params = _build_run_command(params, log_dir, log_dir / "continuations.jsonl")
    if resume_context_file is not None:
        command.extend(["--resume-context-file", str(resume_context_file)])
    env = os.environ.copy()
    env.setdefault("ALPHA_LLM_PROVIDER", "codex")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # 板块过滤 per-run 覆盖：前端复选框 → 子进程环境变量 QUANT_EXCLUDE_*
    #（core/data/panel.py 与 cnequity.py 读这些变量做股票池过滤）。
    # None = 不覆盖（沿用后端进程已有的环境变量默认）。
    for _field, _envname in (
        ("exclude_bse", "QUANT_EXCLUDE_BSE"),
        ("exclude_kechuang", "QUANT_EXCLUDE_KECHUANG"),
        ("exclude_chinext", "QUANT_EXCLUDE_CHINEXT"),
    ):
        _val = params.get(_field)
        if _val is not None:
            env[_envname] = "1" if _val else "0"
    run = AgentRun(
        run_id=run_id,
        command=command,
        log_dir=log_dir,
        params=dict(params),
        parent_run_id=parent_run_id,
        title=str(params.get("user_message", ""))[:64],
    )
    run.save_meta()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    run.process = process
    run.pid = process.pid
    run.save_meta()  # spawn 后持久化 pid，供后端重启后探测孤儿进程存活
    threading.Thread(target=_drain_output, args=(run, process.stdout), daemon=True).start()
    with _LOCK:
        _RUNS[run_id] = run
    return run


def list_runs(*, include_archived: bool = False, archived_only: bool = False) -> list[dict[str, Any]]:
    hydrate_runs()
    with _LOCK:
        runs = list(_RUNS.values())
    if archived_only:
        visible = [run for run in runs if run.archived]
    elif include_archived:
        visible = runs
    else:
        visible = [run for run in runs if not run.archived]
    return [run.snapshot(tail=20) for run in sorted(visible, key=lambda x: (x.pinned, x.created_at), reverse=True)]


def get_run(run_id: str) -> AgentRun | None:
    hydrate_runs()
    with _LOCK:
        return _RUNS.get(run_id)


def stop_run(run_id: str) -> bool:
    run = get_run(run_id)
    if run is None:
        return False
    run.refresh()
    if run.status in {"completed", "failed", "stopped"}:
        return True
    if run.process is None:
        # 无进程句柄：磁盘轨迹已终态时视为已结束；否则标记为停止（进程可能已死）。
        run.status = "stopped"
        run.save_meta()
        return True
    if run.process.poll() is not None:
        run.refresh()
        run.save_meta()   # 2026-10-04：终止路径也必须落盘，否则重启后复活（见下）
        return True
    run.process.terminate()
    run.status = "stopping"
    # 2026-10-04 实测：原实现只在"无句柄"分支 save_meta，终止分支不落盘 →
    # run_meta 仍写着 running → **后端一重启，已 stop 的 run 就被复活成 running**
    # （当天两次：段 A→B、段 C→D 各害得下一段 monitor 白等 1–2 分钟）。
    run.save_meta()
    return True



def queue_message(run_id: str, content: str) -> bool:
    run = get_run(run_id)
    if run is None:
        return False
    run.refresh()
    if run.status not in {"running", "starting", "stopping"}:
        return False
    row = {"ts": _now(), "content": content.strip()}
    with run.control_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def rename_run(run_id: str, title: str) -> AgentRun | None:
    run = get_run(run_id)
    if run is None:
        return None
    run.title = title.strip()
    run.save_meta()
    return run


def archive_run(run_id: str, *, archived: bool = True) -> AgentRun | None:
    run = get_run(run_id)
    if run is None:
        return None
    run.archived = bool(archived)
    run.save_meta()
    return run


def pin_run(run_id: str, pinned: bool) -> AgentRun | None:
    run = get_run(run_id)
    if run is None:
        return None
    run.pinned = pinned
    run.save_meta()
    return run


_RUN_QUIET_SEC = 900  # 轨迹静默多久算"不再推进"（批量归档与删除共用口径）


def run_is_active(run: AgentRun) -> bool:
    """run 是否仍在推进（批量归档/删除据此跳过）。

    有进程句柄看进程是否退出；后端重启后恢复的、CLI/脚本直启的 run 没有句柄，
    只能看轨迹新鲜度：15 分钟内有新事件即视为活跃。两处共用同一口径，避免出现
    "删除跳过它、归档却把它藏起来"这类漂移。
    """
    if run.process is not None:
        return run.process.poll() is None
    jsonl = run._jsonl()
    if jsonl is None or not jsonl.exists():
        return False
    try:
        return time.time() - jsonl.stat().st_mtime < _RUN_QUIET_SEC
    except OSError:
        return False


def delete_run(run_id: str) -> dict[str, Any] | None:
    """删除一个任务：从内存移除并清掉它的日志目录。

    仍在推进时拒绝删除——先 stop 再删，避免边写边删。
    """
    run = get_run(run_id)
    if run is None:
        return None
    if run_is_active(run):
        return {"run_id": run_id, "deleted": False, "reason": "run_still_running"}
    shutil.rmtree(run.log_dir, ignore_errors=True)
    with _LOCK:
        _RUNS.pop(run_id, None)
    return {"run_id": run_id, "deleted": True}


def archive_all_runs() -> dict[str, Any]:
    """一键归档全部"最近任务"（archived=False）；仍在推进的跳过。

    跳过运行中的 run 与一键删除同一口径：归档后它会从最近任务列表消失，正在跑的
    任务失联比"列表里多留一行"麻烦得多。
    """
    hydrate_runs()
    with _LOCK:
        targets = [run for run in _RUNS.values() if not run.archived]
    archived: list[str] = []
    skipped: list[str] = []
    for run in targets:
        if run_is_active(run):
            skipped.append(run.run_id)
            continue
        run.archived = True
        run.save_meta()
        archived.append(run.run_id)
    return {"ok": True, "archived": archived, "skipped": skipped, "count": len(archived)}


def delete_archived_runs() -> dict[str, Any]:
    """一键删除全部已归档任务；仍在运行的归档任务跳过。"""
    hydrate_runs()
    with _LOCK:
        targets = [run for run in _RUNS.values() if run.archived]
    deleted: list[str] = []
    skipped: list[str] = []
    for run in targets:
        outcome = delete_run(run.run_id)
        if outcome is not None and outcome.get("deleted"):
            deleted.append(outcome["run_id"])
        else:
            skipped.append(run.run_id)
    return {"ok": True, "deleted": deleted, "skipped": skipped, "count": len(deleted)}


def _run_resume_context(run: AgentRun) -> str:
    # 多段轨迹：原地续跑过一次后，上下文要跨全部段（时间序）拼接
    events: list[dict[str, Any]] = []
    for path in (run._jsonl_all() or [run._jsonl()]):
        if path is not None and path.exists():
            events.extend(read_events(path))
    lines = [f"# 历史研究轨迹 · {run.run_id}"]
    for event in events:
        kind = event.get("event")
        if kind in {"user_message", "agent_thinking", "assistant_message"}:
            content = str(event.get("content", "")).strip()
            if content:
                lines.append(f"## {kind}\n{content}")
        elif kind == "assistant_tool_call":
            lines.append(
                "## 工具调用\n"
                f"{event.get('name', '')}\n{event.get('arguments_raw', '')}"
            )
        elif kind == "tool_results":
            # 大 payload 被外置成 .gz 工件（缺陷 LY / 纪律 227）：不读回来就会把一次
            # 真提交渲染成「IC=None RankIC=None 状态: ok」喂给续跑的模型。
            rows, _ref_source = resolve_tool_result_rows(event, run.log_dir)
            for row in rows:
                result = row.get("result") if isinstance(row, dict) else None
                if not isinstance(result, dict):
                    result = {}  # 键存在但为 null（工件读不回来时保留旧行为，不编造读数）
                summary = result.get("summary", {}) if isinstance(result, dict) else {}
                lines.append(
                    "## 评估结果\n"
                    f"工具: {row.get('name', '')}\n"
                    f"IC={summary.get('ic')} RankIC={summary.get('rank_ic')} "
                    f"ICIR={summary.get('icir')} Coverage={summary.get('factor_coverage')}\n"
                    f"状态: {result.get('error') or result.get('skipped_reason') or 'ok'}"
                )
    text = "\n\n".join(lines)
    return text


def _resume_context(run: AgentRun) -> str:
    """Include every ancestor so branching a branch retains the original research."""
    lineage: list[AgentRun] = []
    seen: set[str] = set()
    current: AgentRun | None = run
    while current is not None and current.run_id not in seen:
        lineage.append(current)
        seen.add(current.run_id)
        current = get_run(current.parent_run_id) if current.parent_run_id else None
    return "\n\n".join(_run_resume_context(item) for item in reversed(lineage))[-24000:]


_CONTINUE_DEFAULT_PARAMS: dict[str, Any] = {
    "train_start": DEFAULT_TRAIN_START,
    "train_end": DEFAULT_TRAIN_END,
    "val_start": DEFAULT_VAL_START,
    "val_end": DEFAULT_VAL_END,
    "label_col": "",  # 空 → start_run 按研究模式回填推荐 label
    "max_turns": 6,
    "max_tool_calls_per_round": 12,
    "max_tool_workers": 8,
    "max_parallel_eval": 6,
    "max_tokens": 16384,
    "population_max": 24,
    "no_fundamentals": False,
}


def _start_from_history(parent: AgentRun, content: str) -> AgentRun:
    context_path = parent.log_dir / "resume_context.md"
    context_path.write_text(_resume_context(parent), encoding="utf-8")
    # parent.params 只持久化了 user_message 等增量；continue 必须回填完整运行
    # 参数（当前默认值）+ 父 run 落盘的 research_spec（研究模式/门槛随谱系延续）。
    spec_file = parent.log_dir / "research_spec.json"
    if spec_file.exists():
        try:
            saved_spec = json.loads(spec_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            saved_spec = {}
    else:
        saved_spec = {}
    params = {
        **_CONTINUE_DEFAULT_PARAMS,
        "research_spec": saved_spec,
        **parent.params,
        "user_message": content,
    }
    return start_run(params, parent_run_id=parent.run_id, resume_context_file=context_path)


def _respawn_in_place(parent: AgentRun, content: str) -> AgentRun:
    """原地续跑：新进程写进父会话同一目录、复用同一 run_id。

    与 fork（_start_from_history/branch）的区别：侧栏仍是同一条会话，
    时间线在同一 run 下按段追加（每段一个 run_<时间戳>.jsonl）。
    - 控制文件是 offset 语义（新进程从 0 读）：续跑前必须清空残留，
      否则上一段未消费的旧消息会被当首轮指令重放；
    - resume 上下文取父会话全部段（不只最新一段）；
    - run_meta.json 不重写，created_at/标题保持原会话身份。
    """
    # 续跑同样是拉起一个新挖掘进程：与新建 run 共用准入控制（父 run 进程已死，
    # 但其它 run 可能仍在跑，超并发照样 OOM）。
    _admission_check()
    control_file = parent.log_dir / "continuations.jsonl"
    try:
        if control_file.exists():
            control_file.unlink()
    except OSError:
        pass
    context_path = parent.log_dir / "resume_context.md"
    context_path.write_text(_resume_context(parent), encoding="utf-8")
    params = {
        **_CONTINUE_DEFAULT_PARAMS,
        **parent.params,
        "user_message": content,
    }
    command, params = _build_run_command(params, parent.log_dir, control_file)
    command.extend(["--resume-context-file", str(context_path)])
    env = os.environ.copy()
    env.setdefault("ALPHA_LLM_PROVIDER", "codex")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # 板块过滤 per-run 覆盖（与 start_run 同口径，继承父 run 的 params）。
    for _field, _envname in (
        ("exclude_bse", "QUANT_EXCLUDE_BSE"),
        ("exclude_kechuang", "QUANT_EXCLUDE_KECHUANG"),
        ("exclude_chinext", "QUANT_EXCLUDE_CHINEXT"),
    ):
        _val = params.get(_field)
        if _val is not None:
            env[_envname] = "1" if _val else "0"
    run = AgentRun(
        run_id=parent.run_id,
        command=command,
        log_dir=parent.log_dir,
        params=dict(parent.params),
        created_at=parent.created_at,
        parent_run_id=parent.parent_run_id,
        title=parent.title,
        archived=parent.archived,
        pinned=parent.pinned,
    )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    run.process = process
    run.pid = process.pid
    # 原地续跑覆盖旧 pid：崩溃/重启后旧 pid 已死，meta 必须指向新进程，
    # 否则恢复态会误判上一段孤儿进程已死。created_at/title 等身份字段保持原值。
    run.save_meta()
    threading.Thread(target=_drain_output, args=(run, process.stdout), daemon=True).start()
    with _LOCK:
        _RUNS[run.run_id] = run
    return run


def branch_run(run_id: str, content: str) -> AgentRun | None:
    parent = get_run(run_id)
    if parent is None:
        return None
    return _start_from_history(parent, content)


def continue_run(run_id: str, content: str) -> AgentRun | None:
    parent = get_run(run_id)
    if parent is None:
        return None
    parent.refresh()
    if parent.status in {"starting", "running"}:
        return parent if queue_message(run_id, content) else None
    if parent.status not in {"completed", "failed", "interrupted"}:
        return None
    # 原地续跑：同 run_id/同目录，前端仍是同一条会话；分支（branch）才 fork 新会话
    return _respawn_in_place(parent, content)


async def event_stream(run_id: str):
    run = get_run(run_id)
    if run is None:
        yield {"event": "error", "error": "run_not_found"}
        return
    offset = 0
    idle_after_exit = 0
    stream_path: Path | None = None
    yield {"event": "stream_start", "run_id": run_id, "status": run.status}
    while True:
        run.refresh()
        path = run._jsonl()
        # 原地续跑后写入新的段文件：切换到新段、从零重放（旧段已在时间线里）
        if path != stream_path:
            stream_path = path
            offset = 0
        emitted = False
        if path and path.exists():
            with path.open("r", encoding="utf-8") as handle:
                handle.seek(offset)
                lines = handle.readlines()
                offset = handle.tell()
                for line in lines:
                    try:
                        # json.loads 容忍 NaN；SSE 输出前必须清洗，
                        # 否则 json.dumps 会把 NaN 原样写进事件流，前端 JSON.parse 失败。
                        row = json_safe(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        emitted = True
                        yield row
        # interrupted/stopped 也是流终点：对死会话无限心跳只会把前端状态钉死
        if run.status in {"completed", "failed", "interrupted", "stopped"}:
            idle_after_exit += 1
            if not emitted and idle_after_exit >= 3:
                yield {"event": "stream_end", "status": run.status}
                return
        if not emitted:
            yield {"event": "heartbeat", "status": run.status}
        await asyncio.sleep(0.5)


# ══════════════════════════════════════════════════════════════════════
#  单因子评估（独立于挖掘流程）
# ══════════════════════════════════════════════════════════════════════

def _get_session_manager() -> SessionManager:
    """获取会话管理器（LRU 缓存）。
    
    全局单例，自动管理多个会话的生命周期。
    """
    global _session_manager
    with _service_lock:
        if _session_manager is None:
            # 最多缓存 3 个会话（约 6-15GB 内存）
            _session_manager = SessionManager(max_cached_sessions=3)
        return _session_manager


def _get_factor_evaluator() -> FactorEvaluator:
    """获取因子评估器。
    
    全局单例，使用 LRU 缓存管理会话。
    """
    global _factor_evaluator
    with _service_lock:
        if _factor_evaluator is None:
            session_manager = _get_session_manager()
            _factor_evaluator = FactorEvaluator(session_manager)
        return _factor_evaluator


def _get_factor_repository() -> FactorRepository:
    """获取因子仓库。
    
    全局单例。
    """
    global _factor_repository
    with _service_lock:
        if _factor_repository is None:
            _factor_repository = FactorRepository()
        return _factor_repository


def evaluate_single_factor(
    *,
    multi_line_expr: str,
    factor_name: str = "expr",
    profile_id: str = "train_screen",
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    label_col: str = "label_1d_open_to_open",
    include_fundamentals: bool = True,
) -> dict[str, Any]:
    """独立评估一个因子表达式。

    优先通过 WorkerPoolClient 将任务派发到后台算力工作池子进程中执行，
    避免主 Web 服务进程发生重度 Pandas/Numpy GIL 阻塞或内存争用。
    如果工作池未启动或派发异常，自动优雅回落到本地一次性会话评估。
    """
    # 构造 session_key 参数哈希与 spec
    panel_spec = {
        "panel_path": DEFAULT_PANEL,
        "train_start": train_start,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "label_col": label_col,
        "include_fundamentals": include_fundamentals,
    }
    session_key = hashlib.sha256(json.dumps(panel_spec, sort_keys=True).encode()).hexdigest()[:16]

    try:
        from alphaagent.compute import WorkerPoolClient, get_global_worker_pool
        pool = get_global_worker_pool()
        if pool.is_running:
            client = WorkerPoolClient(pool)
            return client.evaluate_factor(
                session_key=session_key,
                panel_spec=panel_spec,
                multi_line_expr=multi_line_expr,
                factor_name=factor_name,
                profile_id=profile_id,
                label_quantile_n=10,
                include_charts=True,
                include_detail_tables=False,
                priority=1,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("WorkerPoolClient 评估失败，回落到本地评估: %s", exc)

    from alphaagent.factor.mining.schemas import (
        EvalProfileRequest,
        SessionCreateRequest,
    )
    from alphaagent.factor.mining.service import StockEvalService

    service = StockEvalService()
    create_req = SessionCreateRequest(
        panel_path=DEFAULT_PANEL,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_end=val_end,
        label_col=label_col,
        include_fundamentals=include_fundamentals,
    )
    create_resp = service.create_session(create_req)
    session_id = create_resp.session_id

    try:
        eval_req = EvalProfileRequest(
            session_id=session_id,
            profile_id=profile_id,
            multi_line_expr=multi_line_expr,
            factor_name=factor_name,
        )
        return service.eval_profile(eval_req)
    finally:
        service.release_session(session_id)


@log_function_call(logger=backtest_logger)
def evaluate_multi_profile(
    *,
    multi_line_expr: str,
    factor_name: str = "expr",
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    label_col: str = "label_1d_open_to_open",
    include_fundamentals: bool = True,
) -> dict[str, Any]:
    """一次评估多个 profile（train_screen + validation + size_neutral_validation）。

    优先派发到 WorkerPool 计算，失败回落本地评估。
    """
    profiles = ("train_screen", "validation", "size_neutral_validation")
    panel_spec = {
        "panel_path": DEFAULT_PANEL,
        "train_start": train_start,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "label_col": label_col,
        "include_fundamentals": include_fundamentals,
    }
    session_key = hashlib.sha256(json.dumps(panel_spec, sort_keys=True).encode()).hexdigest()[:16]

    try:
        from alphaagent.compute import WorkerPoolClient, get_global_worker_pool
        pool = get_global_worker_pool()
        if pool.is_running:
            client = WorkerPoolClient(pool)
            res = {}
            for pid in profiles:
                res[pid] = client.evaluate_factor(
                    session_key=session_key,
                    panel_spec=panel_spec,
                    multi_line_expr=multi_line_expr,
                    factor_name=factor_name,
                    profile_id=pid,
                    label_quantile_n=10,
                    include_charts=True,
                    include_detail_tables=False,
                    priority=1,
                )
            return res
    except Exception as exc:  # noqa: BLE001
        logger.warning("WorkerPoolClient 批量评估失败，回落到本地评估: %s", exc)

    from alphaagent.factor.mining.schemas import (
        EvalProfileRequest,
        SessionCreateRequest,
    )
    from alphaagent.factor.mining.service import StockEvalService

    service = StockEvalService()
    create_req = SessionCreateRequest(
        panel_path=DEFAULT_PANEL,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_end=val_end,
        label_col=label_col,
        include_fundamentals=include_fundamentals,
    )
    create_resp = service.create_session(create_req)
    session_id = create_resp.session_id

    results: dict[str, Any] = {}
    try:
        for profile_id in profiles:
            eval_req = EvalProfileRequest(
                session_id=session_id,
                profile_id=profile_id,
                multi_line_expr=multi_line_expr,
                factor_name=factor_name,
            )
            results[profile_id] = service.eval_profile(eval_req)
    finally:
        service.release_session(session_id)

    return results


# ══════════════════════════════════════════════════════════════════════
#  因子库管理
# ══════════════════════════════════════════════════════════════════════

def _candidate_root(category: str = "technical") -> Path:
    return factor_categories.candidate_dir(category)


def _entry_matches_facet(entry: dict[str, Any], facet: str) -> bool:
    """registry 条目的数据面匹配：facets 交集，或 "融合" 匹配 is_fusion。

    复用 _classify_facets 的 facets 现算兜底（与记忆层同口径，单一事实源）。
    """
    facets = entry.get("facets")
    if not isinstance(facets, list) or not facets:
        facets = _classify_facets(entry, str(entry.get("expr") or ""))["facets"]
    if facet == "融合":
        return entry.get("is_fusion") if isinstance(entry.get("is_fusion"), bool) else len(facets) >= 2
    return facet in facets


def _candidate_registry(category: str = "technical") -> dict[str, Any]:
    path = _candidate_root(category) / "mining_candidate_registry.json"
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _removed_registry(category: str = "technical") -> dict[str, Any]:
    """已删除因子回收站 registry（统一 removed_main，跨模式共享）。"""
    return _load_json_dict(factor_categories.removed_registry_path(category))


def _archive_to_removed(
    factor_id: str,
    entry: dict[str, Any],
    *,
    category: str,
    source_library: str,
    reason: str,
    expr_text: str | None = None,
) -> None:
    """把被删因子归档进回收站（removed_main/），返回前确保 registry 已写盘。

    - removed registry 条目 = 原条目 + removed_at / removed_from / removed_reason
    - 表达式落盘顺序：entry.expr → 原 expression_file（DSL 尚未删）→ expr_text；
      落盘到 removed_main/expressions/，前端"已删除因子库"页签可直接展示与对比；
      已存在删除库的同名因子不做二次归档（幂等，防止重复删除时数据丢失）。
    """
    removed_root = factor_categories.removed_dir(category)
    removed_root.mkdir(parents=True, exist_ok=True)
    registry = _removed_registry(category)
    if factor_id in registry:
        return  # 已归档，幂等
    arch = dict(entry)
    arch.setdefault("factor_uid", str(entry.get("factor_uid") or ""))
    arch["removed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    arch["removed_from"] = source_library
    arch["removed_reason"] = reason

    # 表达式落盘：entry.expr 优先，否则按原 expression_file（DSL 尚未删除）补读，
    # 再回落显式传入的 expr_text；确保所有条目表达式随归档落盘、不依赖原库存活。
    expr = str(arch.get("expr") or "").strip()
    if not expr:
        rel = str(entry.get("expression_file") or "")
        if rel:
            rel_path = ROOT / rel
            if rel_path.is_file():
                try:
                    expr = rel_path.read_text(encoding="utf-8").strip()
                except OSError:
                    expr = ""
    if not expr and expr_text:
        expr = expr_text.strip()
    if expr:
        dsl_dir = removed_root / "expressions"
        dsl_dir.mkdir(parents=True, exist_ok=True)
        (dsl_dir / f"{factor_id}.dsl").write_text(expr + "\n", encoding="utf-8")
        arch["expr"] = expr
        arch["expression_file"] = str(removed_root / "expressions" / f"{factor_id}.dsl")

    registry[factor_id] = arch
    path = factor_categories.removed_registry_path(category)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


_FREQ_MAP_CACHE: dict[str, Any] = {"stamp": None, "map": {}}


def factor_freq_meta(entry: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """registry 条目 → (rebalance_freq, research_mode, freq_source)；老条目按 label_col 推导。

    复用 _freq_trace（单一事实源），避免语句级重复（此前两处各写一遍）。
    """
    _t = _freq_trace(entry)
    return _t["rebalance_freq"], _t["research_mode"], _t["freq_source"]


def factor_freq_map() -> dict[str, dict[str, Any]]:
    """factor_id/name → {rebalance_freq, research_mode, freq_source}（候选+正式库）。

    研究记忆条目无频率字段，按 factor_name 关联 registry 补齐；mtime 缓存避免
    研究总结分页请求反复解析大 JSON。
    """
    paths: list[Path] = []
    for category in ("technical", "fundamental"):
        paths.append(factor_categories.candidate_registry_path(category))
        paths.append(factor_categories.production_registry_path(category))
    stamp = tuple((p, p.stat().st_mtime) if p.exists() else (p, None) for p in paths)
    if _FREQ_MAP_CACHE["stamp"] == stamp:
        return _FREQ_MAP_CACHE["map"]
    out: dict[str, dict[str, Any]] = {}
    for category in ("technical", "fundamental"):
        registries = (
            _candidate_registry(category),
            _load_json_dict(factor_categories.production_registry_path(category)),
        )
        for registry in registries:
            for fid, entry in registry.items():
                if not isinstance(entry, dict):
                    continue
                meta = factor_freq_meta(entry)
                if meta[0] is None and meta[1] is None:
                    continue
                payload = {"rebalance_freq": meta[0], "research_mode": meta[1], "freq_source": meta[2]}
                out[str(fid)] = payload
                name = str(entry.get("name") or "")
                if name:
                    out[name] = payload
    _FREQ_MAP_CACHE["stamp"] = stamp
    _FREQ_MAP_CACHE["map"] = out
    return out


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _candidate_expr(entry: dict[str, Any], factor_id: str, *, category: str = "technical") -> str:
    expr = str(entry.get("expr") or "")
    if expr:
        return expr
    rel = str(entry.get("expression_file") or "")
    path = ROOT / rel if rel else _candidate_root(category) / "expressions" / f"{factor_id}.dsl"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def _split_factor_metrics(metrics: dict[str, Any], ee: dict[str, Any]) -> dict[str, Any]:
    """从 registry entry 的 metrics + evaluation_evidence 提取 train/val/test
    三段视图字段（单一事实源）。

    2026-09-12 收敛：此前 candidate_view / production_list(_merge_production_entry)
    / production_detail(get_factor_detail) 三处各自手工挑字段，缺 test_ic 等
    导致前端"盲测 IC"列恒空、反复打补丁。此后新增/修改字段只改此处，三类入口
    同步生效。metrics 优先（submit 写入的完整分窗口口径），缺失回退
    evaluation_evidence。<summary ic> 为评估证据包格式。
    """
    train_ic = _safe_float(metrics.get("train_ic"))
    val_ic = _safe_float(metrics.get("val_ic"))
    val_icir = _safe_float(metrics.get("val_icir"))
    val_retention = _safe_float(metrics.get("val_ic_retention"))
    val_rank_ic = _safe_float(metrics.get("val_rank_ic"))
    val_long_excess = _safe_float(metrics.get("val_long_excess"))
    test_ic = _safe_float(metrics.get("test_ic"))
    test_icir = _safe_float(metrics.get("test_icir"))
    test_rank_ic = _safe_float(metrics.get("test_rank_ic"))
    test_retention = _safe_float(metrics.get("test_ic_retention"))
    test_sign = metrics.get("test_sign_consistent")

    def _ee_ic(split_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for split_entry in ee.get(split_key, []):
            s = split_entry.get("summary") or {}
            out.setdefault("ic", _safe_float(s.get("ic")))
            out.setdefault("icir", _safe_float(s.get("icir")))
            out.setdefault("retention", _safe_float(s.get("ic_retention")))
            break
        return out

    if train_ic is None:
        train_ic = _ee_ic("train").get("ic")
    if val_ic is None:
        _v = _ee_ic("validation")
        val_ic = _v.get("ic")
        if val_icir is None:
            val_icir = _v.get("icir")
    if test_ic is None:
        _t = _ee_ic("test")
        test_ic = _t.get("ic")
        if test_icir is None:
            test_icir = _t.get("icir")
        if test_retention is None:
            test_retention = _t.get("retention")

    return {
        "train_ic": train_ic,
        "train_icir": _safe_float(metrics.get("train_icir")),
        "train_rank_ic": _safe_float(metrics.get("train_rank_ic")),
        "val_ic": val_ic,
        "val_icir": val_icir,
        "val_rank_ic": val_rank_ic,
        "val_ic_retention": val_retention,
        "val_long_excess": val_long_excess,
        "test_ic": test_ic,
        "test_icir": test_icir,
        "test_rank_ic": test_rank_ic,
        "test_ic_retention": test_retention,
        "test_sign_consistent": test_sign,
    }


def _entry_metrics(entry: dict[str, Any] | None) -> dict[str, Any]:
    """解析 registry entry 的 metrics 源（全站统一入口）。

    production 的 delivered registry 存 ingest_metrics，candidate registry 存
    metrics——此前各视图用 `entry.get("ingest_metrics") or entry.get("metrics")`
    二选一，散落 5 处。统一在此解析，避免口径漂移（如某处只读 metrics 而
    production 因子显示不出来）。
    """
    if not isinstance(entry, dict):
        return {}
    m = entry.get("ingest_metrics")
    if not isinstance(m, dict) or not m:
        m = entry.get("metrics")
    return m if isinstance(m, dict) else {}


def _classify_facets(entry: dict[str, Any], expr_text: str | None) -> dict[str, Any]:
    """数据面分类单一事实源：facets / facets_label / is_fusion / family / eval_label。

    老条目缺 facets 时按表达式现算兜底；candidate 与 production 此前各写一遍
    （expr_facets/classify_family_ex 散落 6 处），统一在此。
    """
    from alphaagent.factor.mining.memory.expressions import classify_family_ex, expr_facets

    facets = entry.get("facets") if isinstance(entry.get("facets"), list) else None
    if not facets:
        facets = sorted(expr_facets(str(entry.get("name") or "") + " " + str(expr_text or "")))
    is_fusion = entry.get("is_fusion") if isinstance(entry.get("is_fusion"), bool) else len(facets) >= 2
    family = str(entry.get("family") or "") or (
        classify_family_ex(str(entry.get("name") or ""), str(expr_text or ""))
        if expr_text
        else ""
    )
    return {
        "facets": facets,
        "facets_label": "×".join(facets) if facets else "—",
        "is_fusion": is_fusion,
        "family": family,
        "eval_label": str(entry.get("eval_label") or "") or None,
    }


def _freq_trace(entry: dict[str, Any]) -> dict[str, Any]:
    """调仓频率/研究档位溯源单一事实源：新条目 records，老条目按 label_col 推导。

    label_col 从 ingest_config 取、缺时回退 eval_label（candidate/production
    同口径）；freq_source 区分 recorded/derived/None。此前散落 4 处推导，统一。
    """
    from alphaagent.factor.mining.infra.registry_io import derive_freq_from_label_col

    entry_freq = str(entry.get("rebalance_freq") or "") or None
    entry_mode = str(entry.get("research_mode") or "") or None
    if entry_freq or entry_mode:
        return {
            "rebalance_freq": entry_freq,
            "research_mode": entry_mode,
            "freq_source": "recorded",
        }
    cfg = entry.get("ingest_config") if isinstance(entry.get("ingest_config"), dict) else {}
    label_col = str(cfg.get("label_col") or "") or str(entry.get("eval_label") or "")
    research_mode, rebalance_freq = derive_freq_from_label_col(label_col)
    return {
        "rebalance_freq": rebalance_freq,
        "research_mode": research_mode,
        "freq_source": "derived" if (research_mode or rebalance_freq) else None,
    }


# ── 组合层口径登记（缺陷 GP，2026-12-09）──
# `_portfolio_view` 此前**固定**从 `quantile_portfolio` 取「多头年化 / 超额 / 夏普」，
# 于是同一个字段名 `annualized_excess_return` 在两类页面上指两个量：
#   · 因子库（本文件 list/detail）＝十分位**组内**宽截面（无整手/拒单）；
#   · 研究总结（缺陷 GO 之后）＝登记表优先级，engine_gate 引擎净值优先。
# 因子库 CSV 的「超额年化」列还不带任何口径标记，两页同名不同义（纪律 78）。
#
# 现在优先级**只从** memory/constants 的 EXCESS_CALIBERS / RETURN_CALIBERS 读
# （顺序即优先级，纪律 89/90），下面这张表只登记「素材形状」（字段名），
# 标注复用同一套 `annotate_metric_calibers` —— 与记忆层读侧同一条规则。
_PV_CALIBER_FIELDS: dict[str, dict[str, Any]] = {
    "engine_gate": {          # metrics["engine_gate"]（registry 里是摊平后的 gate.metrics）
        "nested": "engine_gate",
        "return": ("annual_return",),
        "excess": ("excess_annual",),
        "sharpe": ("sharpe",),
        # 缺陷 LA（§70.198）：`excess_sharpe` 此前**不是**块字段 ⇒ 页面上「超额夏普」这一格
        # 任何页面都拿不到口径来源（KW 已把四列 `*_source` 落库，读侧只搬了 sharpe/回撤/换手）。
        "excess_sharpe": ("excess_sharpe",),
        "drawdown": ("max_drawdown",),
        "overlap": ("daily_overlap",),
        # 缺陷 HE（§70.132）：换手**不在** `gate.metrics` 里（`run_engine_gate` 的 metrics
        # 只有收益/夏普/回撤/重叠五项），而在同级的 `engine_gate_diagnostics`；
        # 键名由 `ENGINE_TURNOVER_CALIBERS` 提供（顺序即优先级），这张表不手写第二份。
        "turnover": (),
        "turnover_alt": "engine_gate_diagnostics",
    },
    "topn_portfolio": {       # evaluate 插件产物
        "nested": "topn_portfolio",
        "return": ("annualized_return",),
        "excess": ("annualized_excess_return",),
        "sharpe": ("sharpe",),
        "excess_sharpe": ("excess_sharpe",),
        "drawdown": ("max_drawdown",),
        "overlap": ("daily_overlap",),
        "turnover": ("avg_daily_side_turnover",),
    },
    "quantile_top_group": {   # 十分位组内（宽截面，不能当组合净值读）
        "nested": "quantile_portfolio",
        "return": ("top_group_annualized_return",),
        "excess": ("top_group_annualized_excess_return",),
        "sharpe": ("top_group_sharpe",),
        "excess_sharpe": ("top_group_excess_sharpe",),
        "drawdown": ("top_group_max_drawdown",),
        "overlap": (),
        "turnover": ("avg_daily_side_turnover",),
    },
    "long_group": {           # 只有毛值超额，无嵌套字典
        "nested": None,
        "return": (),
        "excess": (),
        "sharpe": (),
        "excess_sharpe": (),
        "drawdown": (),
        "overlap": (),
        "turnover": (),
    },
}

_PV_BLOCK_FIELDS: tuple[str, ...] = (
    "return", "excess", "sharpe", "excess_sharpe", "drawdown", "overlap", "turnover"
)


def _portfolio_caliber_blocks(metrics: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """按登记表顺序（=优先级）摊平每个口径来源的 return/excess/sharpe/回撤/换手。

    取值先看**显式落库键**（记忆层形状，如 `excess_annual_engine_gate`），再看嵌套字典
    （registry 形状）。`_safe_float` 把 NaN 归 None —— `topn_portfolio` 不可用时写的是
    NaN，按「没有这个口径」处理，不当成 0 参与优先级竞争（红线 2 同族）。

    缺陷 HE（§70.132）：`engine_gate` 的换手不在 `nested` 字典里，而在同级的
    `engine_gate_diagnostics`（`_PV_CALIBER_FIELDS[*]["turnover_alt"]` 指向它），键名按
    `ENGINE_TURNOVER_CALIBERS` 的顺序取（每日 → 每次调仓），不在这里手写键名。
    """
    from alphaagent.factor.mining.memory.constants import (
        ENGINE_TURNOVER_CALIBERS,
        EXCESS_CALIBERS,
        RETURN_CALIBERS,
    )

    explicit: dict[str, dict[str, str]] = {}
    for key, label, _sem in EXCESS_CALIBERS:
        explicit.setdefault(label, {})["excess"] = key
    for key, label, _sem in RETURN_CALIBERS:
        explicit.setdefault(label, {})["return"] = key

    blocks: dict[str, dict[str, float | None]] = {}
    for _key, label, _sem in EXCESS_CALIBERS:        # 顺序即优先级
        fields = _PV_CALIBER_FIELDS.get(label) or {}
        nested_key = fields.get("nested")
        nested = metrics.get(nested_key) if nested_key else None
        if isinstance(nested, dict) and isinstance(nested.get("metrics"), dict):
            nested = nested["metrics"]        # engine_gate 的两种落盘形态
        nested = nested if isinstance(nested, dict) else {}
        names = explicit.get(label) or {}
        block: dict[str, float | None] = {}
        for field in _PV_BLOCK_FIELDS:
            value = metrics.get(names[field]) if names.get(field) else None
            if value is None:
                for name in tuple(fields.get(field) or ()):
                    value = nested.get(name)
                    if value is not None:
                        break
            if value is None:
                # 缺陷 HE：该字段的真源是**另一个**同级字典（如引擎换手在 diagnostics 里）
                alt_key = fields.get(f"{field}_alt")
                alt = metrics.get(alt_key) if alt_key else None
                if isinstance(alt, dict):
                    alt_names = (tuple(k for k, _l, _n in ENGINE_TURNOVER_CALIBERS)
                                 if field == "turnover" else ())
                    for name in alt_names:
                        value = alt.get(name)
                        if value is not None:
                            break
            block[field] = _safe_float(value)
        blocks[label] = block
    return blocks


def _annotated_portfolio_calibers(blocks: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    """把各口径块写成登记表键，再交给 `annotate_metric_calibers` 补规范键 + 来源 + flag。

    标注函数是记忆层读侧那一个（缺陷 GO）：同一个量在所有页面上因此叫同一个名字、
    带同一个 `_source` 标签，避免出现「服务端一套优先级、页面另一套」。
    """
    from alphaagent.factor.mining.memory.constants import EXCESS_CALIBERS, RETURN_CALIBERS
    from alphaagent.factor.mining.memory.schema import annotate_metric_calibers

    annotated: dict[str, Any] = {}
    for key, label, _sem in EXCESS_CALIBERS:
        value = (blocks.get(label) or {}).get("excess")
        if value is not None:
            annotated[key] = value
    for key, label, _sem in RETURN_CALIBERS:
        value = (blocks.get(label) or {}).get("return")
        if value is not None:
            annotated[key] = value
    return annotate_metric_calibers(annotated)


def _dig_path(payload: dict[str, Any] | None, path: str) -> Any:
    """按点号路径取值（缺陷 KU）：`"engine_gate_ruler.direction_source"`。

    方向来源散在四种形状里（顶层扁平键 / 嵌套 dict / 再嵌一层 ruler），登记表
    `DIRECTION_CALIBERS` 只记路径，取值统一走这里。中间层不是 dict 就返回 None，
    不抛异常——口径标签缺不该让整页 500。
    """
    if not isinstance(payload, dict) or not path:
        return None
    node: Any = payload
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _flat_text(payload: dict[str, Any] | None, key: str) -> str | None:
    """取扁平字符串键（缺陷 KV）：缺键/空串/非字符串一律 None，不猜默认值。"""
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _portfolio_caliber_directions(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """按 `DIRECTION_CALIBERS` 登记表取出各口径「建仓方向是怎么定的」（缺陷 KU，§70.192）。

    KR / KS / KT 从 2026-12 起让方向来源随读数落库，但**读侧一个键都没返回**：
    这一层（`_PV_CALIBER_FIELDS` / `_PV_BLOCK_FIELDS` / `caliber`）只搬 6 个浮点字段
    ⇒ 页面上「这个超额是拿哪段 IC 定的方向」不可见，方向标签止步于数据库。
    这里有两条硬要求：①**表驱动**——键路径写在 `constants.DIRECTION_CALIBERS`，
    不在这里手写第二份（手挑白名单必漏第 N+1 个来源，纪律 196）；
    ②**只回传存在的**——缺键就是缺，不补默认值（`in_sample_ic` 不该被读侧猜出来）。
    """
    from alphaagent.factor.mining.memory.constants import DIRECTION_CALIBERS

    out: dict[str, dict[str, Any]] = {}
    for label, src_path, stat_path, _note in DIRECTION_CALIBERS:
        source = _dig_path(metrics, src_path)
        if not (isinstance(source, str) and source):
            continue
        entry: dict[str, Any] = {"source": source}
        stat = _safe_float(_dig_path(metrics, stat_path)) if stat_path else None
        if stat is not None:
            entry["ic"] = stat
        out[label] = entry
    return out


def _turnover_readout(
    metrics: dict[str, Any],
) -> tuple[float | None, str | None, str | None, float | None, str | None]:
    """换手两个量的「值 + 口径标签 + 标记」（缺陷 LB，§70.199）。

    为什么与 `_derived("turnover", ...)` 分开：那个函数取的是**口径块**里的换手
    （`topn_portfolio.avg_daily_side_turnover` / `engine_gate_diagnostics`），
    语义是「该来源的组合日频/每次调仓换手」；库里 1,817 条记录的换手是**扁平键**
    `annual_turnover` + KZ 补的 `_source=legacy_daily` + `_flag=daily_caliber`，
    既不在任何口径块里，也没有显式年化键 ⇒ `caliber` 里换手那一格对存量是**全空**的
    （`avg_daily_side_turnover` 块腿 0 命中）。这里按两张登记表点名取值：

    ① `TURNOVER_CALIBERS`（年化，顺序即优先级）→ `annual_turnover` + 标签；
    ② 扁平 `annual_turnover`（存量/摊平形状）→ 值照样回传，标签读 `_source`，
       标记读 `_flag`（**不猜来源**：缺标签就回 None，纪律 204）；
    ③ `DAILY_TURNOVER_CALIBERS` → `daily_side_turnover` + 标签；登记表第 2 行是存量键
       `annual_turnover`，**只有带 `daily_caliber` 标记时才认**（否则单位错 244/holding_days 倍）。

    默认读数一字不改：只多回传两个已经落库的量与其标签，不动任何优先级。
    """
    from alphaagent.factor.mining.memory.constants import (
        DAILY_TURNOVER_CALIBERS,
        TURNOVER_CALIBERS,
        TURNOVER_LEGACY_DAILY_FLAG,
    )

    flag = _flat_text(metrics, "annual_turnover_flag")
    annual: float | None = None
    annual_src: str | None = None
    for key, label, _note in TURNOVER_CALIBERS:
        value = _safe_float(metrics.get(key))
        if value is not None:
            annual, annual_src = value, label
            break
    if annual is None:
        annual = _safe_float(metrics.get("annual_turnover"))
        if annual is not None:
            annual_src = _flat_text(metrics, "annual_turnover_source")

    daily = _safe_float(metrics.get("daily_side_turnover"))
    daily_src = _flat_text(metrics, "daily_side_turnover_source") if daily is not None else None
    if daily is None and annual is not None and flag == TURNOVER_LEGACY_DAILY_FLAG:
        # 存量形状：被标成日频的 `annual_turnover` 就是日频事实（GQ 的键语义）。
        legacy_label = next(
            (label for key, label, _note in DAILY_TURNOVER_CALIBERS if key == "annual_turnover"),
            None,
        )
        daily, daily_src = annual, annual_src or legacy_label
    return annual, annual_src, flag, daily, daily_src


def _portfolio_view(metrics: dict[str, Any]) -> dict[str, Any]:
    """组合层指标单一事实源：口径登记表优先级 + 三段组合 + 换手。

    candidate 与 production 此前各自 metrics.get("quantile_portfolio") 取
    avg_daily_side_turnover / annualized_*，口径分散，统一在此。

    2026-12-09（缺陷 GP）：头条四项不再固定读十分位组内，而是走登记表优先级
    （engine_gate > topn_portfolio > quantile_top_group > long_group），
    并随读数返回 `*_source`（口径标签）与 `*_flag`（爆表标记）。
    派生指标（夏普/回撤/换手）**跟着超额选中的那个来源走**——否则同一行里
    「超额=引擎净值」而「夏普=十分位组内」，两个量根本不在同一张表里（纪律 91）。
    """
    blocks = _portfolio_caliber_blocks(metrics)
    annotated = _annotated_portfolio_calibers(blocks)
    directions = _portfolio_caliber_directions(metrics)

    excess_src = annotated.get("annualized_excess_return_source")
    primary_label = str(excess_src) if excess_src else ""
    primary = blocks.get(primary_label) or {}
    # 缺陷 KU：方向标签跟**超额选中的那个来源**走（纪律 91 的同一条要求）。
    # 摊平过的记录（`_flatten_backtest_metrics` 写的规范键）优先，其次查登记表路径。
    primary_direction = directions.get(primary_label) or {}
    # 缺陷 KV（§70.193）：兜底要读 `metrics`——`_annotated_portfolio_calibers` 返回的是
    # **只含登记表键的新 dict**，库里的扁平方向键不在里面（KU 的 `annotated.get(...)`
    # 因此恒为 None，扁平形状的记录方向标签实际没接上）。
    direction_source = primary_direction.get("source") or _flat_text(
        metrics, "annualized_excess_return_direction_source"
    )
    direction_ic = primary_direction.get("ic")
    if direction_ic is None:
        direction_ic = _safe_float(metrics.get("annualized_excess_return_direction_ic"))

    # 缺陷 KV（§70.193）：**绝对年化那一列同样是方向调整量**（`direction=-1` 时那一侧
    # 是最低分组/Q1）。方向是同一个组合的属性，但各自跟着**自己选中的来源**走
    # ——两列的胜出来源可能是不同档（纪律 89/91），所以不共用上面那一份。
    return_src = annotated.get("annualized_return_source")
    return_label = str(return_src) if return_src else ""
    return_direction = directions.get(return_label) or {}
    return_direction_source = return_direction.get("source") or _flat_text(
        metrics, "annualized_return_direction_source"
    )
    return_direction_ic = return_direction.get("ic")
    if return_direction_ic is None:
        return_direction_ic = _safe_float(metrics.get("annualized_return_direction_ic"))

    def _derived(field: str, fallback_label: str | None = None) -> tuple[float | None, str | None]:
        value = primary.get(field)
        if value is not None:
            return value, primary_label or None
        if fallback_label:
            fb = blocks.get(fallback_label) or {}
            value = fb.get(field)
            if value is not None:
                return value, fallback_label
        return None, None

    def _derived_labelled(
        field: str, canonical: str, fallback_label: str | None = None
    ) -> tuple[float | None, str | None]:
        """派生量取「值 + 口径标签」，两块素材按优先级取。

        ① 口径块（registry 形状：`quantile_portfolio` / `topn_portfolio` / `engine_gate`）；
        ② 扁平规范键 + 其 `_source`（记忆层形状：`_flatten_backtest_metrics` 写的
           `sharpe` / `excess_sharpe` / `max_drawdown` / `daily_overlap` 与四个标签，缺陷 KW）。
        没有第 ② 步时，摊平过的记录这四格全是 None —— 库里明明有值和标签，页面上
        却是空的（写侧交付了、读侧没接，纪律 198）。标签缺就回 None，不猜来源。
        """
        value, src = _derived(field, fallback_label)
        if value is not None:
            return value, src
        flat = _safe_float(metrics.get(canonical))
        if flat is None:
            return None, None
        return flat, _flat_text(metrics, f"{canonical}_source")

    sharpe, sharpe_src = _derived_labelled("sharpe", "sharpe", "quantile_top_group")
    # 缺陷 LA（§70.198）：四列派生量的口径标签此前止步于数据库（KW 把它们写进了
    # `metrics_json`）——`caliber` 只搬了 sharpe/回撤/换手三个，`excess_sharpe` 与
    # `daily_overlap` 既没有块字段也没有返回值 ⇒ 页面上「超额夏普」「日重叠」两格
    # 永远是裸数字（同一列里 engine_gate 净值 / topn 净值 / 十分位组内是三个量，
    # 差着成本与整手，纪律 91 同族）。
    excess_sharpe, excess_sharpe_src = _derived_labelled(
        "excess_sharpe", "excess_sharpe", "quantile_top_group"
    )
    drawdown, drawdown_src = _derived_labelled("drawdown", "max_drawdown", "quantile_top_group")
    overlap, overlap_src = _derived_labelled("overlap", "daily_overlap", "quantile_top_group")
    turnover, turnover_src = _derived("turnover", "quantile_top_group")
    # 缺陷 LB（§70.199）：换手在四个消费面上此前是 0/4——DB 扁平键有（KZ 补了标签）、
    # 排序有（`advisory` 按登记表 COALESCE）、研究总结有（读 `annual_turnover` + `_source`），
    # **API `caliber` 面一个都没有**（只有口径块的 `avg_daily_side_turnover`，存量 0 命中）
    # ⇒ 因子库/候选视图拿不到「组合年换手」这个量与它的「日频旧」标记。
    annual_turnover, annual_turnover_src, annual_turnover_flag, daily_side_turnover, daily_side_src = (
        _turnover_readout(metrics)
    )

    qp = metrics.get("quantile_portfolio") if isinstance(metrics.get("quantile_portfolio"), dict) else {}
    portfolio_by_segment = metrics.get("portfolio_by_segment") if isinstance(metrics.get("portfolio_by_segment"), dict) else None

    caliber: dict[str, Any] = {
        "annualized_return": annotated.get("annualized_return"),
        "annualized_return_source": annotated.get("annualized_return_source"),
        "annualized_return_flag": annotated.get("annualized_return_flag"),
        "annualized_excess_return": annotated.get("annualized_excess_return"),
        "annualized_excess_return_source": annotated.get("annualized_excess_return_source"),
        "annualized_excess_return_flag": annotated.get("annualized_excess_return_flag"),
        # 缺陷 KU（§70.192）：这个超额的方向是**谁定的**——`in_sample_ic`（拿被评估窗口
        # 自己的 IC 抽了更好的那一边）/ `train_ic`（交付门禁，诚实样本外）/ `override`。
        # 不带这个标签，「+12%」到底是 Q10 多头还是 Q1 反向、是样本内挑的还是 train 定的，
        # 页面上一律看不出来（KS 存量 1,755 条里 467 条=26.6% 站在反向那一边）。
        "annualized_excess_return_direction_source": direction_source,
        "annualized_excess_return_direction_ic": direction_ic,
        # 缺陷 KV（§70.193）：绝对年化那一列的方向也随读数返回——`direction=-1` 时
        # 「年化 +30%」说的是**最低分组/Q1** 的收益，不是高分侧；存量 1,817 条带年化的
        # 记录里 467 条（25.7%）站在反向那一边，且带方向键的 0 条。
        "annualized_return_direction_source": return_direction_source,
        "annualized_return_direction_ic": return_direction_ic,
        "sharpe": sharpe,
        "sharpe_source": sharpe_src,
        "excess_sharpe": excess_sharpe,
        "excess_sharpe_source": excess_sharpe_src,
        "max_drawdown": drawdown,
        "max_drawdown_source": drawdown_src,
        # 缺陷 LA（§70.198）：日重叠同理——它是「相邻调仓持仓重合度」，只有组合层有
        # （十分位组内是空元组 ⇒ 组内记录这一格必然缺值），不带标签会被当成同一把尺。
        "daily_overlap": overlap,
        "daily_overlap_source": overlap_src,
        "avg_daily_side_turnover": turnover,
        "avg_daily_side_turnover_source": turnover_src,
        # 缺陷 LB（§70.199）：换手两个规范量 + 标签 + 「日频旧」标记。`avg_daily_side_turnover`
        # 保留原义（**该口径块**的换手），这两个是库里摊平的那一对（存量 1,817 条全是
        # `legacy_daily` + `daily_caliber`）。前端 `metricCaliber(metrics,'annual_turnover')`
        # 因此对存量记录第一次能读出「值 + 标签 + suspect」三件套。
        "annual_turnover": annual_turnover,
        "annual_turnover_source": annual_turnover_src,
        "annual_turnover_flag": annual_turnover_flag,
        "daily_side_turnover": daily_side_turnover,
        "daily_side_turnover_source": daily_side_src,
        # 全部口径的原始读数：页面上要「两个数一起看」时有据可查，不必再回 registry 翻
        "portfolio_calibers": {
            label: dict(block) for label, block in blocks.items()
            if any(block.get(f) is not None for f in _PV_BLOCK_FIELDS)
        },
        # 各口径各自的方向来源（缺陷 KU）：不跟超额走的那几档也要能读，
        # 「同一列里三档超额的符号约定可能相反」这句话得能被验证（KR/KS/KT 三处来源不同）。
        "portfolio_directions": directions,
    }
    return {
        "qp": qp,
        "portfolio_by_segment": portfolio_by_segment,
        "caliber": caliber,
        **{
            k: v
            for k, v in caliber.items()
            if k not in ("portfolio_calibers", "portfolio_directions")
        },
    }


def _candidate_factor_view(factor_id: str, entry: dict[str, Any], *, category: str = "technical") -> dict[str, Any]:
    metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
    fingerprint = entry.get("data_fingerprint") if isinstance(entry.get("data_fingerprint"), dict) else {}
    finite_count: int | None = None
    if metrics.get("finite_ratio") is not None and fingerprint.get("n_rows") is not None:
        finite_count = int(float(metrics["finite_ratio"]) * int(fingerprint["n_rows"]))
    review = entry.get("review") if isinstance(entry.get("review"), dict) else {}

    # ── 提取 train/val/test 分拆指标：单一事实源（metrics 优先，回退评估证据包）──
    ee = entry.get("evaluation_evidence") if isinstance(entry.get("evaluation_evidence"), dict) else {}
    _sp = _split_factor_metrics(metrics, ee)
    train_ic = _sp["train_ic"]
    val_ic = _sp["val_ic"]
    val_icir = _sp["val_icir"]
    val_retention = _sp["val_ic_retention"]
    test_ic = _sp["test_ic"]
    test_icir = _sp["test_icir"]
    test_rank_ic = _sp["test_rank_ic"]
    test_retention = _sp["test_ic_retention"]
    test_sign_consistent = _sp["test_sign_consistent"]

    # ── 组合层收益指标（quantile_portfolio）+ 三段组合：单一事实源 ──
    _pv = _portfolio_view(metrics)
    qp = _pv["qp"]
    portfolio_by_segment = _pv["portfolio_by_segment"]

    # ── label 与研究模式 ──
    ingest_cfg = entry.get("ingest_config") or {}
    label_col = str(ingest_cfg.get("label_col") or "")

    # ── 数据面分类：单一事实源 ──
    expr_text = _candidate_expr(entry, factor_id, category=category)
    _fc = _classify_facets(entry, expr_text)

    # ── 调仓频率/研究档位溯源：单一事实源 ──
    _fq = _freq_trace(entry)

    # ── comment 预览 ──
    comment_full = str(entry.get("comment") or "")
    comment_preview = comment_full[:150] + ("…" if len(comment_full) > 150 else "")

    # ── reviewer 意见摘要 ──
    reasons_list = review.get("reasons") or []
    review_summary = "; ".join(str(r) for r in reasons_list[:3]) if reasons_list else ""

    return {
        "factor_id": factor_id,
        "name": str(entry.get("name") or factor_id),
        "factor_uid": str(entry.get("factor_uid") or "") or None,
        "expr": _candidate_expr(entry, factor_id),
        "col_idx": None,
        "status": str(entry.get("review_status") or "pending_review"),
        "promotion_status": str(entry.get("promotion_status") or "pending"),
        "review_verdict": str(review.get("verdict") or ""),
        "facets": _fc["facets"],
        "facets_label": _fc["facets_label"],
        "is_fusion": _fc["is_fusion"],
        "family": _fc["family"],
        "eval_label": _fc["eval_label"],
        "rebalance_freq": _fq["rebalance_freq"],
        "research_mode": _fq["research_mode"],
        "freq_source": _fq["freq_source"],
        "finite_count": finite_count or 0,
        # 入库门槛口径（2026-10-26）：standard=完整统计门；ic_icir_only=
        # 统计门全关（cov/autocorr/retention/blind）仅按 IC/ICIR 判定入库。
        "gate_scope": str(entry.get("gate_scope") or "standard"),
        "created_at": str(entry.get("ingested_at") or ""),
        "comment_preview": comment_preview,
        "comment_full": comment_full,
        "label_col": label_col,
        "train_ic": train_ic,
        "val_ic": val_ic,
        "val_icir": val_icir,
        "val_ic_retention": val_retention,
        "test_ic": test_ic,
        "test_icir": test_icir,
        "test_rank_ic": test_rank_ic,
        "test_ic_retention": test_retention,
        "test_sign_consistent": test_sign_consistent,
        "annualized_return": _pv["annualized_return"],
        "annualized_excess_return": _pv["annualized_excess_return"],
        "sharpe": _pv["sharpe"],
        "avg_daily_side_turnover": _pv["avg_daily_side_turnover"],
        "review_reasons": review_summary,
        "metrics": {
            "ic": _safe_float(metrics.get("ic")),
            "icir": _safe_float(metrics.get("icir")),
            "rank_ic": _safe_float(metrics.get("rank_ic")),
            "factor_coverage": _safe_float(metrics.get("factor_coverage", metrics.get("coverage"))),
            "portfolio_by_segment": portfolio_by_segment,
            "engine_gate": metrics.get("engine_gate"),
            "engine_gate_test": metrics.get("engine_gate_test"),
            # 口径标注随读数走（缺陷 GP）：与记忆层读侧同一个 annotate，前端
            # `metricCaliber(metrics, 'annualized_return')` 直接读出值与标签。
            **(_pv.get("caliber") or {}),
        },
        "extra": entry,
    }


def _removed_factor_view(factor_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """已删除因子视图：复用候选库字段口径 + 删除元数据。

    表达式已随删除归档在 removed_main/expressions/（entry.expr 有值），
    不需要（也不应）回退读原库 DSL。
    """
    view = _candidate_factor_view(factor_id, entry)  # extra 里已含完整归档条目
    view["removed_at"] = str(entry.get("removed_at") or "")
    view["removed_from"] = str(entry.get("removed_from") or "")
    view["removed_reason"] = str(entry.get("removed_reason") or "")
    return view


def list_factors(*, library: str = "production", category: str = "technical", facet: str | None = None) -> dict[str, Any]:
    """列出因子库中的所有因子。

    使用 FactorRepository 服务，支持缓存和统一接口。

    library:
      - "production": 正式因子库
      - "candidate": 候选因子库
    category:
      - "technical"/"fundamental"：统一大库下仅作为门槛档位语义保留，
        两模式现指向同一物理目录（candidate_main/production_main）。
    facet: 数据面筛选（如 "基本面"）；支持 "融合" 关键字过滤 is_fusion 因子。
    """
    from alphaagent.factor.zoo import FactorZoo

    prod_root = factor_categories.production_dir(category)
    cand_root = _candidate_root(category)

    root = prod_root if library == "production" else cand_root

    # 候选库仍使用原有逻辑（包含 registry）
    if library == "candidate":
        registry = _candidate_registry(category)
        if facet:
            registry = {
                fid: e for fid, e in registry.items()
                if isinstance(e, dict) and _entry_matches_facet(e, facet)
            }
        factors = [_candidate_factor_view(fid, entry, category=category) for fid, entry in sorted(registry.items())]
        return {
            "library": library,
            "category": category,
            "root": str(root),
            "n_factors": len(factors),
            "factors": factors,
            "registry": registry,
        }

    # 已删除因子回收站（2026-10-11 起）：条目含 removed_at/removed_from/removed_reason
    if library == "removed":
        registry = _removed_registry(category)
        if facet:
            registry = {
                fid: e for fid, e in registry.items()
                if isinstance(e, dict) and _entry_matches_facet(e, facet)
            }
        factors = [_removed_factor_view(fid, entry) for fid, entry in sorted(registry.items())]
        return {
            "library": library,
            "category": category,
            "root": str(factor_categories.removed_dir(category)),
            "n_factors": len(factors),
            "factors": factors,
            "registry": registry,
        }

    # 正式库使用 FactorRepository
    repo = _get_factor_repository()
    factors = repo.list_factors(root, category)

    # 读取 delivered registry（submit 晋级时落盘的完整指标），合并进每个因子视图。
    # 此前只把 registry 原样附带、不合并，前端 f.train_ic/f.val_ic 全空 —— 正式库
    # 因子"指标不显示"的根因。
    registry_path = root / "mining_delivered_registry.json"
    registry: dict[str, Any] = {}
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    def _merge_production_entry(item: dict[str, Any]) -> dict[str, Any]:
        from alphaagent.factor.identity import factor_uid

        entry = (
            registry.get(str(item.get("factor_id")))
            or registry.get(str(item.get("name")))
            or {}
        )
        if not isinstance(entry, dict) or not entry:
            # 无 registry 条目的正式库因子：uid 由名称确定性派生，始终可展示
            return {
                **item,
                "factor_uid": factor_uid(str(item.get("name") or item.get("factor_id") or "")),
            }
        metrics = _entry_metrics(entry)
        expr_text = entry.get("expr")
        if not expr_text:
            # delivered registry 只存 expression_file 路径，读 DSL 文件补齐
            rel = str(entry.get("expression_file") or "")
            expr_file = ROOT / rel if rel else None
            if expr_file and expr_file.is_file():
                try:
                    expr_text = expr_file.read_text(encoding="utf-8")
                except OSError:
                    expr_text = None
        merged = {
            **item,
            "expr": expr_text,
            "comment": (str(entry.get("comment") or "")[:200] or None),
            "ingest_config": entry.get("ingest_config"),
            "ingested_at": entry.get("ingested_at"),
            "metrics": metrics,
            "status": entry.get("ingest_status") or item.get("status"),
            "gate_scope": str(entry.get("gate_scope") or "standard"),
        }
        # 三段指标 + 组合指标 + 数据面 + 调仓溯源：全部走单一事实源
        _ee = entry.get("evaluation_evidence") if isinstance(entry.get("evaluation_evidence"), dict) else {}
        merged.update(_split_factor_metrics(metrics, _ee))
        _pv2 = _portfolio_view(metrics)
        _caliber = _pv2.pop("caliber", None) or {}
        merged.update(_pv2)
        # 口径标注随读数走（缺陷 GP）：与 candidate 路径、记忆层读侧同一条规则
        merged["metrics"] = {**metrics, **_caliber}
        merged.update(_classify_facets(entry, expr_text))
        merged.update(_freq_trace(entry))
        merged["factor_uid"] = str(entry.get("factor_uid") or "") or factor_uid(
            str(entry.get("name") or item.get("name") or "")
        )
        return merged

    factors = [_merge_production_entry(item) for item in factors]

    if facet:
        factors = [
            item for item in factors
            if _entry_matches_facet(
                registry.get(str(item.get("factor_id"))) or registry.get(str(item.get("name"))) or item,
                facet,
            )
        ]

    return {
        "library": library,
        "category": category,
        "root": str(root),
        "n_factors": len(factors),
        "factors": factors,
        "registry": registry,
    }


def get_factor_detail(factor_id: str, *, library: str = "production", category: str = "technical") -> dict[str, Any]:
    """获取单个因子详情。
    
    使用 FactorRepository 服务。
    """
    from alphaagent.factor.zoo import FactorZoo

    prod_root = factor_categories.production_dir(category)
    cand_root = _candidate_root(category)

    root = prod_root if library == "production" else cand_root

    # 候选库仍使用原有逻辑
    if library == "candidate":
        entry = _candidate_registry(category).get(factor_id)
        if not isinstance(entry, dict):
            return {"error": "factor_not_found"}
        view = _candidate_factor_view(factor_id, entry, category=category)
        view["registry_entry"] = entry
        return view

    # 已删除因子回收站
    if library == "removed":
        entry = _removed_registry(category).get(factor_id)
        if not isinstance(entry, dict):
            return {"error": "factor_not_found"}
        view = _removed_factor_view(factor_id, entry)
        view["registry_entry"] = entry
        return view

    # 正式库使用 FactorRepository + delivered registry 富化（与 list_factors 同口径）
    repo = _get_factor_repository()
    try:
        detail = repo.get_factor_detail(factor_id, root)
    except Exception as e:
        return {"error": f"factor_not_found: {str(e)}"}
    registry_path = root / "mining_delivered_registry.json"
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            registry = {}
        entry = registry.get(factor_id) or registry.get(str(detail.get("name") or "")) or {}
        if isinstance(entry, dict) and entry:
            metrics = _entry_metrics(entry)
            detail.update({
                "expr": entry.get("expr") or detail.get("expr"),
                "comment": entry.get("comment") or detail.get("comment"),
                "metrics": {**(detail.get("metrics") or {}), **metrics},
                "factor_uid": str(entry.get("factor_uid") or "") or detail.get("factor_uid"),
            })
            # 三段 + 组合 + 调仓溯源：单一事实源（与 list/candidate 同口径）
            _ee = entry.get("evaluation_evidence") if isinstance(entry.get("evaluation_evidence"), dict) else {}
            detail.update(_split_factor_metrics(metrics, _ee))
            _pv3 = _portfolio_view(metrics)
            _caliber3 = _pv3.pop("caliber", None) or {}
            detail.update(_pv3)
            detail["metrics"] = {**(detail.get("metrics") or {}), **_caliber3}
            detail.update(_freq_trace(entry))
    return detail


def delete_factor(
    factor_id: str, *, library: str = "production", category: str = "technical",
    reason: str = "",
) -> dict[str, Any]:
    """删除一个因子，并同步清除研究记忆/RAG 中的相关条目。

    删除口径以 factor_uid（中台 ID，identity.factor_uid 确定性派生）为主，
    name/expression 文本匹配仅作存量未回填行的兜底；同时从 factor_index.db 移除。

    reason: 用户填写的删除原因（前端必填），归档进回收站 removed_reason；
            为空时回落默认标记（存量调用方/脚本兼容）。
    """
    from alphaagent.factor.identity import factor_uid
    from alphaagent.factor.index import get_factor_index
    from alphaagent.factor.mining.research_memory import ResearchMemoryStore
    from core import trading_config
    from alphaagent.factor.zoo import FactorZoo

    prod_root = factor_categories.production_dir(category)
    cand_root = _candidate_root(category)

    # 回收站只读：不接受对 removed 库的删除（前端已禁用，后端防御性拒绝）
    if library == "removed":
        return {"error": "readonly_library"}

    root = prod_root if library == "production" else cand_root
    factor_names: list[str] = []
    expressions: list[str] = []
    factor_uid_value: str | None = None

    if library == "candidate":
        registry = _candidate_registry(category)
        if factor_id not in registry:
            return {"error": "factor_not_found"}
        entry = registry.pop(factor_id)
        _archive_to_removed(
            factor_id, entry, category=category, source_library="candidate",
            reason=reason.strip() or "deleted_from_candidate",
        )
        if str(entry.get("name") or "").strip():
            factor_names.append(str(entry["name"]).strip())
        if str(entry.get("expr") or "").strip():
            expressions.append(str(entry["expr"]))
        factor_uid_value = str(entry.get("factor_uid") or "") or factor_uid(factor_names[0] if factor_names else factor_id)
        registry_path = root / "mining_candidate_registry.json"
        registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rel = str(entry.get("expression_file") or "")
        dsl_path = ROOT / rel if rel else root / "expressions" / f"{factor_id}.dsl"
        if dsl_path.exists():
            dsl_path.unlink()
    else:
        try:
            zoo = FactorZoo.open(root, verify_hash=False)
        except FileNotFoundError:
            return {"error": "library_not_initialized"}

        try:
            meta = zoo.catalog.get(factor_id)
            if meta is not None:
                if str(meta.name or "").strip():
                    factor_names.append(str(meta.name).strip())
                if str(meta.expr or "").strip():
                    expressions.append(str(meta.expr))
            zoo.delete_factor(factor_id)
            # 归档到回收站（生产库条目：zoo meta + delivered registry 合并）。
            # 必须在 zoo.delete_factor 成功之后：避免僵尸条目（meta 为 None 但
            # registry 残留）删除失败却先写入回收站，造成两侧状态矛盾。
            if meta is not None:
                arch_entry: dict[str, Any] = {
                    "name": str(getattr(meta, "name", "") or ""),
                    "expr": str(getattr(meta, "expr", "") or ""),
                }
                # 带原 expression_file（相对项目根 ROOT，与候选库口径一致）：
                # zoo.delete_factor 不删 expressions/ 目录，即使 expr 为空也能
                # 在归档时按原 DSL 补读，避免表达式静默丢失。
                prod_dsl = root / "expressions" / f"{factor_id}.dsl"
                if prod_dsl.is_file():
                    arch_entry["expression_file"] = str(prod_dsl.relative_to(ROOT))
                prod_reg_path = root / "mining_delivered_registry.json"
                if prod_reg_path.is_file():
                    try:
                        _prod_reg = json.loads(prod_reg_path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        _prod_reg = {}
                    reg_entry = _prod_reg.get(factor_id)
                    if isinstance(reg_entry, dict):
                        arch_entry = {**arch_entry, **reg_entry}
                # 归档失败不阻断删除主流程：因子已从正式库删除，后续 delivered
                # registry 清理 / memory purge / index 清理必须照常执行，否则
                # 删除不可追溯且研究记忆残留陈旧数据。
                try:
                    if arch_entry.get("name") or arch_entry.get("expr"):
                        _archive_to_removed(
                            factor_id, arch_entry, category=category,
                            source_library="production", reason=reason.strip() or "deleted_from_production",
                        )
                except Exception as exc:
                    logger.warning("delete_factor: production archive to removed failed for %s: %s", factor_id, exc)
        except KeyError:
            return {"error": "factor_not_found"}

        # 从 registry 中删除
        registry_path = root / "mining_delivered_registry.json"
        if registry_path.is_file():
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            removed = registry.pop(factor_id, None)
            if isinstance(removed, dict):
                if str(removed.get("name") or "").strip():
                    factor_names.append(str(removed["name"]).strip())
                if str(removed.get("expr") or "").strip():
                    expressions.append(str(removed["expr"]))
                factor_uid_value = str(removed.get("factor_uid") or "") or None
            registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not factor_uid_value:
            factor_uid_value = factor_uid(factor_names[0] if factor_names else factor_id)

    purged = ResearchMemoryStore(RESEARCH_MEMORY_FILE).purge_factor(
        factor_uids=[factor_uid_value],
        factor_names=factor_names,
        expressions=expressions,
    )
    try:
        get_factor_index().delete_factor(factor_uid_value)
    except Exception:
        pass
    return {
        "ok": True,
        "factor_id": factor_id,
        "deleted": True,
        "factor_uid": factor_uid_value,
        "memory_purged": purged,
    }


from core.numutil import to_float

_safe_float = to_float


# ══════════════════════════════════════════════════════════════════════
#  因子实验室：保存因子到因子库
# ══════════════════════════════════════════════════════════════════════

# 候选池门槛不在这里写死：**唯一真源是 `CandidateCriteria`**（
# `alphaagent/factor/mining/delivery/delivery_criteria.py`，逐项标了「【唯一真源】」）。
# 修前本钩子自写 0.015/0.25/0.85/0.6 并声明「与挖掘流程 stage_one 对齐」，而 stage_one
# 读的是 0.020/0.28/0.85/0.50 ⇒ **四项里三项漂移、且全部漂向宽松**（缺陷 NL，§70.251）：
# 同一份因子在实验室拿到 `approve`，走挖掘链路却过不了 stage_one。
_LAB_REVIEW_RULE = "candidate_criteria"
_LAB_DISPLAY = {"ic": "|IC|", "icir": "ICIR", "coverage": "coverage"}


@lru_cache(maxsize=1)
def _lab_thresholds() -> dict[str, float]:
    """候选池门槛（继承唯一真源，进程内缓存；导入成本约 1s 只付一次）。"""
    from alphaagent.factor.mining.delivery.delivery_criteria import CandidateCriteria

    criteria = CandidateCriteria()
    return {
        "min_abs_ic": float(criteria.min_abs_ic),
        "min_icir": float(criteria.min_icir),
        "min_coverage": float(criteria.min_coverage),
        "max_abs_corr": float(criteria.max_abs_corr),
    }


def _lab_metric(
    metrics: dict | None, *keys: str
) -> tuple[float | None, str | None, str | None]:
    """按 ``keys`` 顺序取第一个存在的键，返回 ``(值, 键名, 不可判原因)``。

    三态（缺陷 NL，docs §70.251）：``(数值, key, None)`` = 可判；
    ``(None, key, "non_finite")`` = 有键但值是 NaN/inf；``(None, None, "missing")`` =
    整族键都不在。**绝不用 ``or 0`` 回落**——那会把「这次没算出 IC」读成
    「IC 恰好为零」，再落进「不通过」那一侧，凭空造出一条 `|IC|=0.0000` 的理由。
    真 ``0.0`` 照原样返回，由调用方走正常比较。
    """
    src = metrics or {}
    for key in keys:
        if key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, bool):  # bool 是 int 的子类，别把 True 当 1.0
            return None, key, "non_finite"
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None, key, "non_finite"
        if not math.isfinite(value):
            return None, key, "non_finite"
        return value, key, None
    return None, None, "missing"


def _lab_save_review_hook(metrics: dict, similarity: dict | None) -> dict[str, any]:
    """因子实验室保存时的规则评审钩子（模拟挖掘流程的 LLM Reviewer）。

    基于统计门槛自动判断因子质量，返回评审意见。

    判定是**三态**的（缺陷 NL，docs §70.251）：每条门槛先答「这个量有没有值」，
    再答「达没达」，最后才汇总——

    * 有可判证据且全部达标、没有未测量项 ⇒ ``approve``；
    * 有 1 条可判证据不达标 ⇒ ``revise``；≥2 条 ⇒ ``reject``；
    * **没有一条不达标，但有量没测出来 ⇒ ``pending_review``**（不是 ``approve``，
      也不是 ``revise``）。修前 ``float(nan)`` 因为 ``abs(nan) < x`` 恒为 ``False``
      ⇒ 「IC 算不出来」被读成「IC 达标」，一份没测过的因子拿到
      `因子达到候选池门槛，建议入库` 并写进 `review_status="approved"`。

    门槛**不在这里定义**：全部继承 `CandidateCriteria`（唯一真源，见 `_lab_thresholds`）。

    ``abs()`` 在这里是**合法**的（纪律 302 的例外）：这两条门槛问的是量级
    （「够不够强」），方向由入库侧的 `long_group_annual_excess_direction` 单独管。
    """
    th = _lab_thresholds()
    # (标签, 键候选, 门槛, 比较方式)
    checks: list[tuple[str, tuple[str, ...], float, str]] = [
        ("ic", ("ic", "train_ic"), th["min_abs_ic"], "min_abs"),
        ("icir", ("icir", "train_icir"), th["min_icir"], "min_abs"),
        ("coverage", ("factor_coverage", "coverage"), th["min_coverage"], "min"),
    ]

    issues: list[str] = []
    measured: list[str] = []
    unmeasured: list[str] = []
    evidence: dict[str, Any] = {}

    for label, keys, threshold, mode in checks:
        value, key, reason = _lab_metric(metrics, *keys)
        if value is None:
            unmeasured.append(label)
            evidence[label] = {"source_key": key, "status": reason}
            continue
        measured.append(label)
        probe = abs(value) if mode == "min_abs" else value
        evidence[label] = {"source_key": key, "value": probe, "threshold": threshold}
        if probe < threshold:
            issues.append(f"{_LAB_DISPLAY[label]}={probe:.4f} < {threshold}")

    corr, corr_key, corr_reason = _lab_metric(similarity, "max_abs_corr")
    if corr is None:
        unmeasured.append("max_cs_corr")
        evidence["max_cs_corr"] = {"source_key": corr_key, "status": corr_reason}
    else:
        measured.append("max_cs_corr")
        evidence["max_cs_corr"] = {
            "source_key": corr_key,
            "value": corr,
            "threshold": th["max_abs_corr"],
        }
        if corr > th["max_abs_corr"]:
            issues.append(f"max_cs_corr={corr:.4f} > {th['max_abs_corr']}")

    evidence["rule"] = _LAB_REVIEW_RULE
    evidence["measured"] = measured
    evidence["unmeasured"] = unmeasured

    common = {
        "reviewer": "lab_auto_review",
        "rule": _LAB_REVIEW_RULE,
        "evidence": evidence,
        "evidence_used": measured,
        "evidence_missing": unmeasured,
    }

    if issues:
        verdict = "revise" if len(issues) == 1 else "reject"
        head = "因子存在小问题" if verdict == "revise" else "因子未达门槛"
        tail = "建议修订后重新提交" if verdict == "revise" else "建议重新设计"
        # 有未测量项时必须说清「已判的这几条基于哪些证据、还有哪些没测」
        suffix = (
            f"（另有未测量项未参与判定：{'、'.join(unmeasured)}）" if unmeasured else ""
        )
        return {**common, "verdict": verdict,
                "conclusion": f"{head}：{'；'.join(issues)}{suffix}，{tail}",
                "issues": issues}

    if unmeasured:
        return {
            **common,
            "verdict": "pending_review",
            "conclusion": (
                "证据不足，未做门槛判定：" + "、".join(unmeasured) + " 未测出或不适用"
                + (f"（已达标的：{'、'.join(measured)}）" if measured else "")
            ),
            "issues": [],
        }

    return {**common, "verdict": "approve",
            "conclusion": "因子达到候选池门槛，建议入库", "issues": []}


def save_factor(
    *,
    multi_line_expr: str,
    factor_name: str,
    comment: str = "",
    library: str = "candidate",
    category: str = "technical",
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    label_col: str = "label_1d_open_to_open",
    include_fundamentals: bool = True,
) -> dict[str, Any]:
    """将因子表达式保存到因子库（候选池或正式库）。

    复用挖掘流程的 ingest_factor + upsert_mining_registry 链路。
    category 按 research_mode 路由到对应类别的目录。
    include_fundamentals 参数已废弃（保留兼容），见 evaluate_single_factor。
    """
    from alphaagent.factor.mining.submit import slug_factor_id
    from alphaagent.factor.ingest import ingest_factor, prepare_stored_values
    from alphaagent.factor.types import IngestPolicy
    from alphaagent.factor.zoo import FactorZoo
    from alphaagent.factor.mining.registry_io import upsert_mining_registry, write_candidate_registry

    factor_id = slug_factor_id(factor_name)
    name = str(factor_name).strip() or factor_id

    # 单次请求使用一次性会话：panel 用后即释放（不缓存），避免多份全量
    # panel 常驻内存占用 10GB+。
    from alphaagent.factor.mining.schemas import SessionCreateRequest
    from alphaagent.factor.mining.service import StockEvalService

    service = StockEvalService()
    create_req = SessionCreateRequest(
        panel_path=DEFAULT_PANEL,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        label_col=label_col,
        include_fundamentals=include_fundamentals,
    )
    create_resp = service.create_session(create_req)
    session_id = create_resp.session_id

    session = service.sessions.get(session_id)
    ctx = session.ctx

    # Candidate records are registry-only; production remains a dense FactorZoo.
    if library == "production":
        zoo_root = factor_categories.production_dir(category)
        registry_path = zoo_root / "mining_delivered_registry.json"
        expr_dir = zoo_root / "expressions"
    else:
        zoo_root = _candidate_root(category)
        registry_path = zoo_root / "mining_candidate_registry.json"
        expr_dir = zoo_root / "expressions"

    try:
        zoo = FactorZoo.open(zoo_root)
    except FileNotFoundError:
        service.release_session(session_id)
        return {"ok": False, "factor_id": factor_id, "error": f"factorlib_not_initialized:{zoo_root}"}

    # 复用 session 中已加载的 panel（避免重复加载 cne:// 数据源）
    panel = session.panel

    # 构建 ingest policy
    policy = IngestPolicy.from_context(ctx, max_cs_corr=1.0, similar_top_k=3)

    prepared_values, _, _, _ = prepare_stored_values(multi_line_expr.strip(), panel, zoo, policy)
    assessment = ingest_factor(
        zoo,
        factor_id=factor_id,
        name=name,
        expr=multi_line_expr.strip(),
        panel=panel,
        policy=policy,
        stored_values=prepared_values,
        dry_run=library == "candidate",
        overwrite=True,
    )

    # 合并分位组合（纯多头）夏普/年化指标到入库 metrics：compute_ingest_metrics
    # 只产出 IC/ICIR/coverage 等统计量，不包含 quantile_portfolio；
    # 若不补，因子库"多头年化/夏普"列与导出 CSV 将缺失。
    try:
        from alphaagent.factor.mining.schemas import EvalProfileRequest
        profile_req = EvalProfileRequest(
            session_id=session_id,
            profile_id="validation",
            multi_line_expr=multi_line_expr.strip(),
            factor_name=factor_id,
        )
        profile_result = service.eval_profile(profile_req)
        qp = profile_result.get("metrics", {}).get("quantile_portfolio")
        if isinstance(qp, dict):
            assessment.metrics["quantile_portfolio"] = qp
    except Exception:
        # 组合评估失败不应阻断入库（统计口径指标仍有效）
        pass

    if library == "candidate":
        # 模拟挖掘流程的评审钩子：基于统计门槛的规则评审
        metrics = assessment.metrics
        review = _lab_save_review_hook(metrics, assessment.similarity)
        review_verdict = str((review or {}).get("verdict") or "").lower()
        # 第四个取值 `pending_review` 是**有意的第三态**（缺陷 NL，docs §70.251）：
        # 修前它只是「未知 verdict」的兜底，而真正走到的路径是 `approve`（NaN 被当达标）
        # 或 `revise`（缺值被当 0）。现在证据不足就明确落在这一档，且 candidates
        # 的 review_status 与 review 正文都留着 `evidence_missing` 供人复核。
        review_status = (
            {"approve": "approved", "revise": "revise", "reject": "rejected"}.get(review_verdict, "pending_review")
        )

        fingerprint = {
            "panel_path": str(ctx.panel_path),
            "index_hash": zoo.manifest.index_hash,
            "n_rows": int(zoo.manifest.n_rows),
        }
        reg_path, dsl_path = write_candidate_registry(
            registry_path,
            factor_id=factor_id,
            name=name,
            comment=comment or name,
            expr=multi_line_expr.strip(),
            expr_dir=expr_dir,
            repo_root=ROOT,
            policy=policy,
            metrics=metrics,
            similarity=assessment.similarity,
            source="lab_save",
            data_fingerprint=fingerprint,
            evaluation_evidence={"metrics": metrics, "similarity": assessment.similarity},
        )
        
        # 记录评审结果
        if review:
            from alphaagent.factor.mining.registry_io import set_candidate_review
            set_candidate_review(
                registry_path,
                factor_id=factor_id,
                review=review,
                promotion_status=review_status,
            )

        service.release_session(session_id)
        return {
            "ok": True,
            "factor_id": factor_id,
            "factor_name": name,
            "library": library,
            "review_status": review_status,
            "review_verdict": review_verdict,
            "review": review,
            "candidate_stored": True,
            "candidate_storage": "registry_only",
            "stored": False,
            "metrics": assessment.metrics,
            "similarity": assessment.similarity,
            "registry_path": reg_path,
            "dsl_path": dsl_path,
        }

    if not assessment.stored and assessment.skipped_reason not in (None, "already_exists"):
        service.release_session(session_id)
        return {
            "ok": False,
            "factor_id": factor_id,
            "error": assessment.skipped_reason or "production_ingest_failed",
        }

    reg_path, dsl_path = upsert_mining_registry(
        registry_path,
        factor_id=factor_id,
        name=name,
        comment=comment or name,
        expr=multi_line_expr.strip(),
        expr_dir=expr_dir,
        repo_root=ROOT,
        policy=policy,
        metrics=assessment.metrics,
        similarity=assessment.similarity,
        ingest_status="production",
        source="lab_save",
    )

    service.release_session(session_id)
    return {
        "ok": True,
        "factor_id": factor_id,
        "factor_name": name,
        "library": library,
        "stored": True,
        "metrics": assessment.metrics,
        "similarity": assessment.similarity,
        "registry_path": reg_path,
        "dsl_path": dsl_path,
    }


# ══════════════════════════════════════════════════════════════════════
#  因子实验室：因子回测
# ══════════════════════════════════════════════════════════════════════


def _eval_factor_matrix(
    *,
    multi_line_expr: str,
    factor_name: str,
    calc_start: str,
    end: str,
    panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Evaluate a DSL expression and return a date × code score matrix.

    如果传入 panel（已加载的回测面板），直接复用，避免重复加载 CNE 数据源。
    """
    import time as _time
    import numpy as np
    from alphaagent.dsl import eval_factor
    from alphaagent.dsl.eval import referenced_column_names
    from alphaagent.factor.align import align_series_to_panel
    from backend.logging_config import get_logger
    _log = get_logger("alphaagent_service")

    _t0 = _time.perf_counter()
    if panel is None:
        _log.info("[_eval_factor_matrix] panel=None, loading from CNE...")
        from alphaagent.data.adapters.cnequity import load_panel_from_cne

        # 按需取列（内存红线，AGENTS.md）：本函数在每次因子回测请求里物化面板，
        # 不传 keep_columns 就是全量 232 列（实测 819 万行 × 232 列 ≈ 3.4GB / 单次）。
        # DSL 只通过 `$col` 引用面板列，`referenced_column_names` 给出表达式实际
        # 用到的列；系统必需列（is_trade/not_st/adjfactor/float_cap/行业/风格…）
        # 由 `_ALWAYS_KEEP_COLUMNS` 自动补齐，不需要在这里罗列。
        # 表达式没有任何 `$` 引用时返回空 tuple ⇒ 传 None ⇒ 回退全量（与修前一致）。
        keep_cols = tuple(referenced_column_names(multi_line_expr))
        panel = load_panel_from_cne(start=calc_start, end=end, universe_mask=False,
                                    keep_columns=keep_cols or None)
        panel = panel.sort_index()
        _log.info("[_eval_factor_matrix] keep_columns=%s", keep_cols or "ALL")
        _log.info("[_eval_factor_matrix] CNE panel loaded: shape=%s in %.2fs",
                  panel.shape, _time.perf_counter() - _t0)
    else:
        _log.info("[_eval_factor_matrix] using provided panel: shape=%s, index type=%s",
                  panel.shape, type(panel.index).__name__)
    if panel.empty:
        raise ValueError(f"面板在区间内无数据: {calc_start} ~ {end}")

    _t1 = _time.perf_counter()
    _log.info("[_eval_factor_matrix] calling eval_factor, expr=%r", multi_line_expr[:100])
    raw = eval_factor(multi_line_expr, panel)
    _log.info("[_eval_factor_matrix] eval_factor done in %.2fs, result type=%s, len=%d",
              _time.perf_counter() - _t1, type(raw).__name__, len(raw) if hasattr(raw, '__len__') else -1)
    if not isinstance(raw, pd.Series):
        raise TypeError(f"factor_output_must_be_series:{type(raw)!r}")

    _t1 = _time.perf_counter()
    values = align_series_to_panel(raw, panel)
    factor = pd.Series(values, index=panel.index, name=factor_name, dtype=np.float32)
    factor_df = factor.unstack(level="instrument")
    factor_df.index.name = "date"
    factor_df.columns.name = "code"
    _log.info("[_eval_factor_matrix] align+unstack done in %.2fs, factor_df shape=%s",
              _time.perf_counter() - _t1, factor_df.shape)

    # AlphaAgent 使用 000001.SZ，本地回测面板使用六位代码。
    factor_df.columns = [str(code).split(".")[0] for code in factor_df.columns]
    _log.info("[_eval_factor_matrix] TOTAL done in %.2fs", _time.perf_counter() - _t0)
    return factor_df


def backtest_factor(
    *,
    multi_line_expr: str,
    factor_name: str = "expr",
    start: str = DEFAULT_VAL_START,
    end: str = DEFAULT_VAL_END,
    top_n: int = 5,
    freq: str = "monthly",
    capital: float = 100000.0,
    ascending: bool = False,
    universe: str = ALL_A_UNIVERSE,
    exclude_kechuang: bool = False,
    warmup_days: int = 400,
) -> dict[str, Any]:
    """用因子表达式驱动主回测引擎 core.engine.run_backtest。"""
    import time as _time
    from backend import services as sv
    from core.assets import STOCK_PROFILE
    from core.engine import run_backtest
    from backend.logging_config import get_logger
    _log = get_logger("alphaagent_service")

    _t0 = _time.perf_counter()
    _log.info("[backtest_factor] START expr=%r universe=%s start=%s end=%s top_n=%d",
              multi_line_expr[:80], universe, start, end, top_n)

    start_ts = pd.Timestamp(start)
    calc_ts = (start_ts - pd.Timedelta(days=max(0, int(warmup_days)))
               if warmup_days > 0 else start_ts)
    calc_start = calc_ts.date().isoformat()

    _t1 = _time.perf_counter()
    codes = sv.build_codes(universe=universe, exclude_kechuang=exclude_kechuang)
    if not codes:
        raise ValueError(f"股票池为空: {universe}")
    _log.info("[backtest_factor] build_codes done: %d codes in %.2fs", len(codes), _time.perf_counter() - _t1)

    _t1 = _time.perf_counter()
    data = sv.load_data(
        start=calc_start,
        end=end,
        codes=codes,
        need_panel=True,
        need_heavy=False,
    )
    bt_panel = data.get("panel")
    if bt_panel is None or bt_panel.empty:
        raise ValueError("本地回测面板在区间内无数据")
    _log.info("[backtest_factor] load_data done: panel shape=%s in %.2fs", bt_panel.shape, _time.perf_counter() - _t1)

    _t1 = _time.perf_counter()
    factor_df = _eval_factor_matrix(
        multi_line_expr=multi_line_expr,
        factor_name="_lab_factor",
        calc_start=calc_start,
        end=end,
        panel=None,  # 让 _eval_factor_matrix 自己加载 CNE 面板（有 MultiIndex）
    )
    _log.info("[backtest_factor] _eval_factor_matrix done: factor_df shape=%s in %.2fs", factor_df.shape, _time.perf_counter() - _t1)

    _t1 = _time.perf_counter()
    bt_dates = pd.DatetimeIndex(sorted(bt_panel["date"].unique()))
    bt_codes = [str(code) for code in bt_panel["code"].unique()]
    factor_df = factor_df.reindex(index=bt_dates, columns=bt_codes)
    _log.info("[backtest_factor] reindex done in %.2fs", _time.perf_counter() - _t1)

    # 因子矩阵包含预热段；run_backtest 只从 start 开始输出净值。
    _t1 = _time.perf_counter()
    _log.info("[backtest_factor] calling run_backtest...")
    res = run_backtest(
        panel=bt_panel,
        codes=codes,
        factor="pred",
        external_scores=factor_df,
        ascending=ascending,
        start=start,
        end=end,
        capital=capital,
        top_n=top_n,
        freq=freq,
        affordable=True,
        amount_q=trading_config.AMOUNT_Q,
        warmup_days=int(warmup_days),
        cash_mode=True,
        limit_flags=True,
        lot_size=100,
        buy_cost=trading_config.BUY_COST,
        sell_cost=trading_config.SELL_COST,
        slippage_bps=trading_config.SLIPPAGE_BPS,
        max_participation=trading_config.MAX_PARTICIPATION,
        execution_profile=STOCK_PROFILE,
    )
    _log.info("[backtest_factor] run_backtest done in %.2fs, metrics keys=%s",
              _time.perf_counter() - _t1, list(res.get("metrics", {}).keys())[:5])

    _t1 = _time.perf_counter()
    nm = sv.get_name_map()
    holdings = res["holdings"].copy()
    holdings["name"] = [nm.get(str(c), "") for c in holdings["code"]]

    metrics = {k: _safe_float(v) for k, v in res["metrics"].items()}
    bench_metrics = {k: _safe_float(v) for k, v in res["bench_metrics"].items()}

    nav_points = sv.series_to_points(res["nav"])
    bench_points = sv.series_to_points(res["bench"])
    dd_points = sv.series_to_points(res["drawdown"])

    _log.info("[backtest_factor] post-processing done in %.2fs", _time.perf_counter() - _t1)
    _log.info("[backtest_factor] TOTAL done in %.2fs", _time.perf_counter() - _t0)

    return {
        "ok": True,
        "metrics": metrics,
        "bench_metrics": bench_metrics,
        "nav": nav_points,
        "bench": bench_points,
        "drawdown": dd_points,
        "holdings": json_safe(holdings.to_dict(orient="records")),
        "trades": json_safe(res["trades"].to_dict(orient="records")),
        "last_signal_date": str(res["last_signal_date"].date()) if res["last_signal_date"] else None,
        "config": {
            "universe": universe,
            "n_codes": len(codes),
            "start": start,
            "end": end,
            "top_n": top_n,
            "freq": freq,
            "capital": capital,
            "warmup_days": int(warmup_days),
            "cash_mode": True,
        },
    }
