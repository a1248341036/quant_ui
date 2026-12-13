"""把 quant_ui 脚本的运行记录写入 CNE 的 manifest.db。

复用 CNEquity.orchestrator.manifest.Manifest 的 start_run / finish_run，
让 ETF/基金/一键刷新等脚本的执行历史统一出现在 CNE runs 页面
（http://127.0.0.1:8787/#/runs）。

设计约定
--------
* job_name 统一加 ``quant_ui:`` 前缀，与 CNE 自身的 run 区分。
* manifest.db 路径来自 CNE 配置（data_root/meta/manifest.db），
  与 cne_reader 共享同一套懒加载逻辑。
* **静默降级**：CNE 不可用时只打印 warning，不影响脚本正常执行。
  run 记录是"锦上添花"，不能让日志系统拖垮数据刷新。
* 提供上下文管理器 ``job(...)`` 自动处理 start/finish/异常。

用法
-----
.. code-block:: python

    from core.run_log import job

    with job("quant_ui:refresh_etf", metadata={"mode": "incremental"}) as run:
        # ... 刷新逻辑 ...
        run.set_rows(rows_written=len(etf_panel))
        # 如果出错，上下文管理器自动 finish_run(status="failed")

手动调用::

    from core.run_log import start_run, finish_run
    run_id = start_run("quant_ui:refresh_etf")
    try:
        ...
        finish_run(run_id, status="success", rows_written=1000)
    except Exception as exc:
        finish_run(run_id, status="failed", error_message=str(exc))
        raise
"""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# CNE manifest.db 路径（与 cne_reader 同源）
_CNE_ROOT = Path(__file__).resolve().parent.parent / "CNEquity"
_CNE_CONFIG = _CNE_ROOT / "configs" / "cnequity.quant_dataset.toml"

_manifest: Any = None
_manifest_path: Path | None = None
_init_error: str | None = None
_init_error_at: float | None = None
_init_attempts: int = 0

# 失败原因落库的长度预算（缺陷 JB / §1.38）。`traceback.format_exc()` 的顺序是
# 「最外层 frame → 最内层 frame → 异常行」，**真正的异常类名与消息永远在最后一行**；
# 因此从头部截会把唯一有诊断价值的那一行切掉（实测 `astype` 失败的 traceback 3739 字符、
# `.loc` 缺列 2088 字符，`[:2000]` 里连 `ValueError:` 都不剩）。改为「保头部上下文 +
# 保尾部异常行」，超长时中间用标记说明省略了多少字符。
ERROR_MESSAGE_MAX_CHARS = 2000
ERROR_MESSAGE_HEAD_CHARS = 400
ERROR_MESSAGE_TAIL_CHARS = 1400

# 初始化失败后多久允许重试（秒）。修前 `_init_error` 一旦置位就**永久**返回 None：
# CNE 起晚/配置临时不可读一次，整个 uvicorn 进程此后一条运行记录都不写，且只有一行
# warning（多数启动方式下没配 logging，等于静默）。
INIT_RETRY_SECONDS = 60.0


def clip_error_message(message: str | None, max_chars: int = ERROR_MESSAGE_MAX_CHARS) -> str | None:
    """把失败原因裁到 ``max_chars`` 内，**保证尾部（异常行）优先保留**。

    - 不超长：原样返回，不加任何标记。
    - 超长：``头 400 字符 + 省略标记 + 尾 (预算余下) 字符``；尾部含
      ``ValueError: ...`` 这类真正的失败原因，头部保留「哪一层先出事」。
    """
    if message is None:
        return None
    if len(message) <= max_chars:
        return message
    head = message[:ERROR_MESSAGE_HEAD_CHARS]
    tail_budget = max_chars - ERROR_MESSAGE_HEAD_CHARS
    # 标记本身占位，先按最长形态预留，再定实际尾部长度
    marker = f"\n…[省略 {len(message)} 字符中的中段]…\n"
    tail_budget -= len(marker)
    if tail_budget <= 0:  # 预算被压到比标记还小：只留尾部
        return message[-max_chars:]
    tail = message[-tail_budget:]
    omitted = len(message) - len(head) - len(tail)
    marker = f"\n…[省略 {omitted} 字符]…\n"
    return f"{head}{marker}{tail}"


def _resolve_manifest() -> Any:
    """懒加载 Manifest 实例；CNE 不可用时返回 None。

    直接用 importlib 从文件路径加载 manifest.py 模块，绕过
    cnequity.__init__ 的链式 import（会拉起 polars/pyarrow）。
    Manifest 类本身只用 sqlite3 + 标准库，无第三方依赖。
    """
    global _manifest, _manifest_path, _init_error, _init_error_at, _init_attempts
    if _manifest is not None:
        return _manifest
    if _init_error is not None:
        # 修前：置位即永久返回 None（一次临时失败 = 本进程终生不记运行）。
        # 现在按 INIT_RETRY_SECONDS 冷却重试；冷却中不重试，避免每次调用都去打日志。
        if _init_error_at is None:
            return None  # 标记在但没记时间（外部直接置位）⇒ 保守不重试
        if (time.monotonic() - _init_error_at) < INIT_RETRY_SECONDS:
            return None
    _init_attempts += 1
    try:
        import importlib.util

        manifest_py = _CNE_ROOT / "src" / "cnequity" / "orchestrator" / "manifest.py"
        if not manifest_py.is_file():
            raise FileNotFoundError(f"manifest.py not found: {manifest_py}")

        # 直接从文件加载模块，跳过 cnequity/__init__.py 的链式 import
        spec = importlib.util.spec_from_file_location("_cne_manifest", manifest_py)
        mod = importlib.util.module_from_spec(spec)
        # dataclass 装饰器需要 sys.modules 里有该模块名
        sys.modules["_cne_manifest"] = mod
        spec.loader.exec_module(mod)
        Manifest = mod.Manifest

        # manifest.db 路径 = CNEquity/data/quant_dataset/_cnequity/meta/manifest.db
        # CNE 配置 [data] root = "data/quant_dataset/_cnequity" 是相对 CNEquity/ 目录
        # 解析的（cne serve 从 CNEquity/ 目录启动），所以真实路径在 CNEquity 下。
        _manifest_path = (
            _CNE_ROOT / "data" / "quant_dataset" / "_cnequity" / "meta" / "manifest.db"
        )
        if not _manifest_path.exists():
            # 备选：项目根目录下的同名路径
            alt = (
                Path(__file__).resolve().parent.parent
                / "data" / "quant_dataset" / "_cnequity" / "meta" / "manifest.db"
            )
            if alt.exists():
                _manifest_path = alt
        _manifest = Manifest(_manifest_path)
        _init_error = None
        _init_error_at = None
        logger.info("run_log: manifest.db @ %s", _manifest_path)
        return _manifest
    except Exception as exc:  # noqa: BLE001
        _init_error = str(exc)
        _init_error_at = time.monotonic()
        logger.warning(
            "run_log: manifest.db 初始化失败（第 %d 次尝试，%s 秒后允许重试），"
            "本次运行记录将不写入: %s",
            _init_attempts, INIT_RETRY_SECONDS, exc,
        )
        return None


def get_manifest() -> Any:
    """获取 Manifest 实例（可能为 None）。"""
    return _resolve_manifest()


def start_run(job_name: str, metadata: dict[str, Any] | None = None) -> str | None:
    """开始一个 run，返回 run_id；CNE 不可用时返回 None。"""
    m = _resolve_manifest()
    if m is None:
        return None
    try:
        return m.start_run(job_name, metadata=metadata)
    except Exception as exc:  # noqa: BLE001
        logger.warning("run_log: start_run 失败: %s", exc)
        return None


def finish_run(
    run_id: str | None,
    status: str,
    rows_read: int | None = 0,
    rows_written: int | None = 0,
    error_message: str | None = None,
) -> None:
    """结束一个 run；run_id 为 None 时直接跳过。

    ``rows_read`` / ``rows_written`` 接受 ``None`` 表「**没测到**」（缺陷 JG / §1.39）：
    manifest.db 的这两列是 `INTEGER DEFAULT 0`（可空），写 ``None`` 与写 ``0`` 在
    盘上可区分，而修前调用方拿一个不存在的键 `.get("rows_written", 0)` 兜出 0
    ⇒ 「一次都没测」与「真的写了 0 行」同形。

    ``error_message`` 在这里统一裁剪（缺陷 JB / §1.38）：所有写入口
    （``RunContext`` 与 ``services.common`` 的直接调用）都必须经过这一层，
    裁剪规则见 :func:`clip_error_message`——**保尾部异常行**，不保头部 frame 链。
    """
    if run_id is None:
        return
    m = _resolve_manifest()
    if m is None:
        return
    error_message = clip_error_message(error_message)
    try:
        m.finish_run(
            run_id,
            status=status,
            rows_read=rows_read,
            rows_written=rows_written,
            error_message=error_message,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("run_log: finish_run 失败: %s", exc)


class RunContext:
    """上下文管理器：自动 start_run + finish_run。"""

    def __init__(self, job_name: str, metadata: dict[str, Any] | None = None):
        self._job_name = job_name
        self._metadata = metadata
        self._run_id: str | None = None
        self._rows_read = 0
        self._rows_written = 0
        self._error: str | None = None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def set_rows(self, rows_read: int | None = 0, rows_written: int | None = 0) -> None:
        """设置本次 run 的读取/写入行数。

        **覆盖语义，不是累加**：多次调用只有最后一次生效。目前 5 个调用点
        （`scripts/refresh_*.py`）都只在块尾调一次，所以是潜伏行为，未改；
        若将来分阶段上报，必须同时改成 ``+=``（见 docs §1.38）。
        """
        self._rows_read = rows_read
        self._rows_written = rows_written

    def __enter__(self) -> "RunContext":
        self._run_id = start_run(self._job_name, self._metadata)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            error_message = f"{exc_val}\n{traceback.format_exc()}" if exc_val else str(exc_type)
            finish_run(
                self._run_id,
                status="failed",
                rows_read=self._rows_read,
                rows_written=self._rows_written,
                # 裁剪在 finish_run 内统一做（缺陷 JB / §1.38）；此处不再 `[:2000]`，
                # 那个切片保的是 frame 链头部、丢的是最后那行异常消息。
                error_message=error_message or None,
            )
        else:
            finish_run(
                self._run_id,
                status="success",
                rows_read=self._rows_read,
                rows_written=self._rows_written,
            )
        # 不吞异常
        return False


def job(job_name: str, metadata: dict[str, Any] | None = None) -> RunContext:
    """便捷工厂：``with job("quant_ui:refresh_etf") as run:``"""
    return RunContext(job_name, metadata)
