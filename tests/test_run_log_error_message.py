"""运行记录里的失败原因必须留到最后一行（缺陷 JB / docs §1.38）。

为什么需要这组测试
------------------
`RunContext.__exit__` 曾把 `f"{exc_val}\\n{traceback.format_exc()}"` 直接
`[:2000]` 送进 manifest.db。`traceback.format_exc()` 的顺序是
**「最外层 frame → 最内层 frame → 异常行」**，异常类名与消息**永远在最后一行**
⇒ 从头截 = 把唯一有诊断价值的那一行扔掉。

真语料实测（`.temp/au_runlog_len.py`，Python 3.x + 本仓 pandas）：

| 失败 | traceback 长度 | `[:2000]` 里还有异常行吗 |
|---|---|---|
| `pd.read_parquet` 缺文件 | 1198 | 有 |
| `groupby.apply` 缺列 | 2196 | 有（异常行恰在前 2000 内）|
| `pd.to_datetime` 脏值 | 2243 | 有（同上，勉强）|
| `merge` 缺键 | 1150 | 有 |
| **`astype` 类型不符** | **3739** | **没有** |
| **`.loc` 缺列** | **2088** | **没有** |

所以这不是「窗口太小」的问题，是**截错端**的问题：任何让 frame 链变长的
调用（本仓脚本 → service → loader → pandas）都会把异常行挤出头部窗口。

守卫分三层：
1. `clip_error_message` 的纯函数真值表（短消息原样、长消息保尾、标记带省略数）；
2. `finish_run` 是**唯一写入口** —— `RunContext` 不再自己截，直接调用者
   （`backend/services/common.py`）也走同一层；
3. `_resolve_manifest` 的失败可重试（修前 `_init_error` 置位即本进程终生返回
   `None`，CNE 起晚一次 ⇒ 此后一条运行记录都不写，且只留一行 warning）。
"""

from __future__ import annotations

import traceback
from pathlib import Path

import pytest

from core import run_log


# --------------------------------------------------------------------------
# 夹具：模块级全局状态必须逐例复位，否则 `_init_error` / `_manifest` 会串场
# --------------------------------------------------------------------------
@pytest.fixture()
def clean_globals():
    saved = (
        run_log._manifest,
        run_log._manifest_path,
        run_log._init_error,
        run_log._init_error_at,
        run_log._init_attempts,
    )
    run_log._manifest = None
    run_log._manifest_path = None
    run_log._init_error = None
    run_log._init_error_at = None
    run_log._init_attempts = 0
    try:
        yield
    finally:
        (
            run_log._manifest,
            run_log._manifest_path,
            run_log._init_error,
            run_log._init_error_at,
            run_log._init_attempts,
        ) = saved


class FakeManifest:
    """记录写入参数的假 manifest（只实现 run_log 真正调用的两个方法）。"""

    def __init__(self, run_id: str = "run-test") -> None:
        self.run_id = run_id
        self.starts: list[tuple[str, dict | None]] = []
        self.finishes: list[dict] = []

    def start_run(self, job_name, metadata=None):  # noqa: ANN001
        self.starts.append((job_name, metadata))
        return self.run_id

    def finish_run(self, run_id, *, status, rows_read, rows_written, error_message):  # noqa: ANN001
        self.finishes.append(
            {
                "run_id": run_id,
                "status": status,
                "rows_read": rows_read,
                "rows_written": rows_written,
                "error_message": error_message,
            }
        )


@pytest.fixture()
def fake_manifest(clean_globals, monkeypatch):
    fake = FakeManifest()
    monkeypatch.setattr(run_log, "_manifest", fake)
    monkeypatch.setattr(run_log, "_manifest_path", Path("manifest.db"))
    return fake


def _deep_traceback(frames: int = 60, payload: str = "trading calendar missing") -> str:
    """造一条真实形状的长 traceback：入口 frame 在前、异常行在最后。

    注意不能靠递归帧数堆长度——CPython 会把重复帧折叠成
    ``[Previous line repeated N more times]``（递归 40 层实测只有 1253 字符），
    所以这里按真实调用链的形态逐帧拼（每帧名字不同，不会被折叠）。
    """
    head = f"ValueError: {payload}\nTraceback (most recent call last):\n"
    body = "".join(
        f'  File "D:\\\\Quant\\\\quant_ui\\\\core\\\\layer{i:02d}.py", line {100 + i}, in step_{i:02d}\n'
        f"    return step_{i + 1:02d}(panel, window, scores)\n"
        for i in range(frames)
    )
    tail = f"ValueError: {payload}\n"
    msg = head + body + tail
    assert len(msg) > run_log.ERROR_MESSAGE_MAX_CHARS
    return msg


# --------------------------------------------------------------------------
# 一、clip_error_message 真值表
# --------------------------------------------------------------------------
def test_short_message_is_returned_verbatim():
    msg = "ValueError: boom\nTraceback (most recent call last):\n  ...\n"
    assert run_log.clip_error_message(msg) == msg


def test_none_stays_none():
    assert run_log.clip_error_message(None) is None


def test_empty_string_stays_empty():
    assert run_log.clip_error_message("") == ""


def test_long_message_keeps_exception_line_in_tail():
    msg = _deep_traceback()
    assert len(msg) > run_log.ERROR_MESSAGE_MAX_CHARS  # 前提：这条确实超长
    clipped = run_log.clip_error_message(msg)
    last_line = msg.rstrip().splitlines()[-1]
    assert last_line in clipped, "异常行必须仍在裁剪结果里"
    assert "ValueError" in clipped


def test_long_message_respects_budget():
    clipped = run_log.clip_error_message(_deep_traceback())
    assert len(clipped) <= run_log.ERROR_MESSAGE_MAX_CHARS


def test_truncation_marker_reports_omitted_count():
    import re

    msg = _deep_traceback()
    clipped = run_log.clip_error_message(msg)
    m = re.search(r"\n…\[省略 (\d+) 字符\]…\n", clipped)
    assert m is not None, "超长时必须带省略标记"
    omitted = int(m.group(1))
    marker_len = len(m.group(0))
    # 「剩下的字符数 + 被省略的字符数 = 原长度」
    assert (len(clipped) - marker_len) + omitted == len(msg)


def test_head_is_preserved_for_entry_context():
    msg = "ENTRY-POINT\n" + _deep_traceback()
    clipped = run_log.clip_error_message(msg)
    assert clipped.startswith("ENTRY-POINT"), "头部保留是为了看出哪个入口先出事"


def test_tiny_budget_falls_back_to_pure_tail():
    msg = "HEAD" + "y" * 500 + "ValueError: tail"
    clipped = run_log.clip_error_message(msg, max_chars=50)
    assert len(clipped) == 50
    assert clipped.endswith("ValueError: tail")


def test_real_pandas_astype_traceback_survives():
    """复现修前的真实漏诊场景：`astype` 失败的 traceback 3739 字符。"""
    import pandas as pd

    try:
        pd.DataFrame({"a": ["x", "y"]}).astype({"a": "datetime64[ns]"})
    except Exception as exc:  # noqa: BLE001
        raw = f"{exc}\n{traceback.format_exc()}"
    else:
        pytest.skip("当前 pandas 版本未抛错")

    last_line = raw.rstrip().splitlines()[-1]
    # 修前的行为：头部切片里没有异常行
    if len(raw) > run_log.ERROR_MESSAGE_MAX_CHARS:
        assert last_line not in raw[: run_log.ERROR_MESSAGE_MAX_CHARS]
    # 修后：异常行一定在
    assert last_line in run_log.clip_error_message(raw)


# --------------------------------------------------------------------------
# 二、finish_run 是唯一写入口
# --------------------------------------------------------------------------
def test_finish_run_clips_before_writing(fake_manifest):
    msg = _deep_traceback()
    run_log.finish_run("run-1", status="failed", error_message=msg)
    written = fake_manifest.finishes[-1]["error_message"]
    assert len(written) <= run_log.ERROR_MESSAGE_MAX_CHARS
    assert msg.rstrip().splitlines()[-1] in written


def test_finish_run_leaves_short_message_untouched(fake_manifest):
    run_log.finish_run("run-1", status="failed", error_message="ValueError: boom")
    assert fake_manifest.finishes[-1]["error_message"] == "ValueError: boom"


def test_finish_run_none_error_is_fine(fake_manifest):
    run_log.finish_run("run-1", status="success")
    assert fake_manifest.finishes[-1]["error_message"] is None


def test_finish_run_skips_when_no_run_id(fake_manifest):
    run_log.finish_run(None, status="failed", error_message="x")
    assert fake_manifest.finishes == []


# --------------------------------------------------------------------------
# 三、RunContext 端到端：失败记录的末行就是那条异常
# --------------------------------------------------------------------------
def test_run_context_records_exception_line(fake_manifest):
    with pytest.raises(ValueError):
        with run_log.job("quant_ui:test_job") as run:
            run.set_rows(rows_read=7, rows_written=3)
            raise ValueError("trading calendar missing")
    rec = fake_manifest.finishes[-1]
    assert rec["run_id"] == "run-test"
    assert rec["status"] == "failed"
    assert rec["rows_read"] == 7 and rec["rows_written"] == 3
    assert rec["error_message"].rstrip().endswith("ValueError: trading calendar missing")


def test_run_context_long_failure_still_names_the_error(fake_manifest):
    with pytest.raises(ValueError):
        with run_log.job("quant_ui:test_job"):
            raise ValueError(_deep_traceback().splitlines()[0].removeprefix("ValueError: "))
    msg = fake_manifest.finishes[-1]["error_message"]
    assert len(msg) <= run_log.ERROR_MESSAGE_MAX_CHARS
    assert "ValueError" in msg


def test_run_context_success_has_no_error(fake_manifest):
    with run_log.job("quant_ui:ok", metadata={"k": "v"}) as run:
        run.set_rows(rows_read=1, rows_written=2)
    rec = fake_manifest.finishes[-1]
    assert rec["status"] == "success"
    assert rec["error_message"] is None
    assert fake_manifest.starts[0] == ("quant_ui:ok", {"k": "v"})


def test_set_rows_is_overwrite_semantics(fake_manifest):
    """潜伏行为记录：多次调用只有最后一次生效（未改，只在 docstring 里写明）。"""
    with run_log.job("quant_ui:rows") as run:
        run.set_rows(rows_read=10, rows_written=10)
        run.set_rows(rows_read=20, rows_written=5)
    rec = fake_manifest.finishes[-1]
    assert (rec["rows_read"], rec["rows_written"]) == (20, 5)


# --------------------------------------------------------------------------
# 四、初始化失败必须可重试（修前 = 本进程终生放弃）
# --------------------------------------------------------------------------
FAKE_MANIFEST_MODULE = (
    "class Manifest:\n"
    "    def __init__(self, path):\n"
    "        self.path = path\n"
    "    def start_run(self, job_name, metadata=None):\n"
    "        return 'run-x'\n"
    "    def finish_run(self, *a, **k):\n"
    "        return None\n"
)


def test_init_error_is_retried_after_cooldown(clean_globals, monkeypatch, tmp_path):
    # 阶段一：CNE 根目录不存在 ⇒ 初始化失败，但在冷却窗口内不重试
    monkeypatch.setattr(run_log, "_CNE_ROOT", tmp_path)
    assert run_log.get_manifest() is None
    assert run_log._init_error is not None
    assert run_log._init_attempts == 1

    assert run_log.get_manifest() is None
    assert run_log._init_attempts == 1, "冷却期内不许反复重试（否则每次调用都打日志）"

    # 阶段二：CNE 就位（manifest.py 出现）且冷却已过 ⇒ 重试即恢复
    manifest_py = tmp_path / "src" / "cnequity" / "orchestrator" / "manifest.py"
    manifest_py.parent.mkdir(parents=True)
    manifest_py.write_text(FAKE_MANIFEST_MODULE, encoding="utf-8")
    run_log._init_error_at -= run_log.INIT_RETRY_SECONDS + 1.0

    got = run_log.get_manifest()
    assert got is not None
    assert run_log._init_attempts == 2
    assert run_log._init_error is None, "成功后必须清掉失败标记"
    assert run_log._init_error_at is None


def test_init_error_without_timestamp_still_returns_none(clean_globals, monkeypatch, tmp_path):
    """`_init_error_at` 没记到（外部直接置标记）⇒ 保守不重试。"""
    monkeypatch.setattr(run_log, "_CNE_ROOT", tmp_path)
    run_log._init_error = "pre-set"
    run_log._init_error_at = None
    assert run_log.get_manifest() is None
    assert run_log._init_attempts == 0


# --------------------------------------------------------------------------
# 五、源码结构锁：截断只能有一处，且不能再出现头部切片
# --------------------------------------------------------------------------
def _source() -> str:
    return Path(run_log.__file__).read_text(encoding="utf-8")


def test_exit_no_longer_slices_error_message():
    src = _source()
    assert "error_message[:2000]" not in src
    assert "error_message=error_message or None" in src


def test_finish_run_clips_via_helper():
    src = _source()
    body = src.split("def finish_run(", 1)[1].split("\ndef ", 1)[0]
    assert "clip_error_message(error_message)" in body
