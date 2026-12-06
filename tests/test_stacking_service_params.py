"""ML 组合训练入口的数值参数回落口径（AGENTS 红线 2：`or <默认>` 会吃掉 0.0）。

背景（指示见 `backend/stacking_service.py::_num` 的 docstring）：`--max-corr` 的合法取值含
**0.0**（跨库冗余剔除阈值压到最狠 = 只留 ~1 个因子），旧写法
`float(params.get("max_corr") or 0.6)` 把「请求 0.0」静默变成 0.6 ——
`params.json` 记的是 0.0、子进程收到的是 0.6，两处不一致且事后无法复盘（纪律 63）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import stacking_service  # noqa: E402


class _FakeProc:
    pid = 12345

    def poll(self):
        return 0


def _capture_start_training(monkeypatch, tmp_path, params: dict) -> list[str]:
    """跑一次 `start_training`，只截获子进程命令行，不真的起训练。"""
    captured: list[list[str]] = []

    def fake_popen(command, **kwargs):  # noqa: ANN001, ANN003
        captured.append([str(c) for c in command])
        return _FakeProc()

    monkeypatch.setattr(stacking_service, "STACKING_ROOT", tmp_path / "stacking")
    monkeypatch.setattr(stacking_service.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(stacking_service, "_current", None)
    try:
        out = stacking_service.start_training(params)
    finally:
        monkeypatch.setattr(stacking_service, "_current", None)
    assert "error" not in out, out
    assert captured, "start_training 没有拼出命令行"
    return captured[0]


def _value_after(command: list[str], flag: str) -> str:
    assert flag in command, f"{flag} 不在命令行里：{command}"
    return command[command.index(flag) + 1]


def test_num_only_falls_back_on_missing():
    assert stacking_service._num({}, "max_corr", 0.6) == pytest.approx(0.6)
    assert stacking_service._num({"max_corr": None}, "max_corr", 0.6) == pytest.approx(0.6)
    assert stacking_service._num({"max_corr": ""}, "max_corr", 0.6) == pytest.approx(0.6)
    assert stacking_service._num({"max_corr": "   "}, "max_corr", 0.6) == pytest.approx(0.6)
    # 0.0 是值，不是「没给」
    assert stacking_service._num({"max_corr": 0.0}, "max_corr", 0.6) == 0.0
    assert stacking_service._num({"max_corr": "0"}, "max_corr", 0.6) == 0.0
    assert stacking_service._num({"max_corr": 0.42}, "max_corr", 0.6) == pytest.approx(0.42)


def test_start_training_passes_zero_max_corr(monkeypatch, tmp_path):
    command = _capture_start_training(
        monkeypatch, tmp_path, {"scheme": "ml", "max_corr": 0.0, "purge_days": 0}
    )
    # 请求 0.0 ⇒ 命令行必须是 0.0（修复前是 0.6）
    assert float(_value_after(command, "--max-corr")) == 0.0
    # `--purge-days 0`（不做 purge）同样不能被 `or 5` 吃掉
    assert int(_value_after(command, "--purge-days")) == 0


def test_start_training_defaults_when_absent(monkeypatch, tmp_path):
    command = _capture_start_training(monkeypatch, tmp_path, {"scheme": "ml"})
    assert float(_value_after(command, "--max-corr")) == pytest.approx(0.6)
    assert int(_value_after(command, "--purge-days")) == 5
