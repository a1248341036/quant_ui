"""后端三处高危输入/并发缺陷的回归（2026-12-13）。

对应 `docs/audit_platform_20261213.md` §2：

1. `POST /paper/accounts` 的 `module` 原样落进账户记录，调仓时被
   `core/paper/storage.py::_load_module` 用 `exec_module` 执行 ⇒ 任意本地 `.py`
   执行链。修复分两层：API 层 `_resolve_event_module` + 存储层 `_assert_module_path`。
2. `GET /stacking/trainings/{train_id}` 零校验且读路径 `mkdir(parents=True)`
   ⇒ 一次读请求即可在任意目录建目录（Windows `\\` 是分隔符）。
3. `load_data` 的 miss 分支无 single-flight，并发同 key 双份全量加载 + 互清缓存。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── 1. 事件策略模块路径收束 ────────────────────────────────────────────────

def test_resolve_event_module_rejects_traversal():
    from backend.routers import paper as router

    for bad in ("../../evil.py", "../evil", "/etc/passwd", "C:/Windows/system32/x.py",
                "labs/../../evil.py", "sub/dir/x.py"):
        assert router._resolve_event_module(bad) is None, bad


def test_resolve_event_module_rejects_empty_and_non_py(tmp_path):
    from backend.routers import paper as router

    assert router._resolve_event_module("") is None
    assert router._resolve_event_module("   ") is None
    stray = tmp_path / "note.txt"
    stray.write_text("x", encoding="utf-8")
    assert router._resolve_event_module(str(stray)) is None


def test_resolve_event_module_only_inside_roots(tmp_path, monkeypatch):
    from backend.routers import paper as router

    labs = tmp_path / "labs"
    labs.mkdir()
    good = labs / "demo.py"
    good.write_text("EVENT_STRATEGIES = {'a': 1}\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("EVENT_STRATEGIES = {'a': 1}\n", encoding="utf-8")
    monkeypatch.setattr(router, "_EVENT_MODULE_ROOTS", (labs,))

    assert router._resolve_event_module(str(good)) == good.resolve()
    assert router._resolve_event_module("demo") == good.resolve()      # 裸文件名
    assert router._resolve_event_module("demo.py") == good.resolve()
    assert router._resolve_event_module(str(outside)) is None          # 根外
    sub = labs / "sub"
    sub.mkdir()
    nested = sub / "n.py"
    nested.write_text("x", encoding="utf-8")
    assert router._resolve_event_module(str(nested)) is None           # 子目录也不放行


def test_storage_assert_module_path(tmp_path, monkeypatch):
    from core.paper import storage

    root = tmp_path / "labs"
    root.mkdir()
    ok = root / "x.py"
    ok.write_text("VALUE = 1\n", encoding="utf-8")
    bad = tmp_path / "y.py"
    bad.write_text("VALUE = 2\n", encoding="utf-8")
    monkeypatch.setattr(storage, "_MODULE_ROOTS", (str(root),))

    assert storage._assert_module_path(str(ok)) == ok.resolve()
    with pytest.raises(PermissionError):
        storage._assert_module_path(str(bad))
    with pytest.raises(PermissionError):
        storage._assert_module_path(str(root / "missing.py"))
    with pytest.raises(PermissionError):
        storage._load_module(str(bad))


def test_load_module_still_executes_inside_root(tmp_path, monkeypatch):
    from core.paper import storage

    root = tmp_path / "labs"
    root.mkdir()
    mod_file = root / "good.py"
    mod_file.write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.setattr(storage, "_MODULE_ROOTS", (str(root),))

    mod = storage._load_module(str(mod_file))
    assert mod.VALUE == 42


# ── 2. train_id 校验 ──────────────────────────────────────────────────────

def test_resolve_train_id_truth_table():
    from backend import stacking_service as svc

    assert svc._resolve_train_id("20261213_091500") == "20261213_091500"
    assert svc._resolve_train_id(" 20261213_091500 ") == "20261213_091500"
    # 历史/实验命名照样能用（只锁「单级目录名」这一条，不锁格式）
    assert svc._resolve_train_id("ab_freq_A_daily") == "ab_freq_A_daily"
    for bad in ("", None, "..", "../../etc", r"..\..\windows\temp",
                "20261213_091500/x", r"20261213_091500\x", "x.py", "C:evil",
                "a" * 65):
        assert svc._resolve_train_id(bad) is None, bad


def test_get_training_illegal_id_does_not_create_dirs(tmp_path, monkeypatch):
    from backend import stacking_service as svc

    monkeypatch.setattr(svc, "STACKING_ROOT", tmp_path / "stacking")
    (tmp_path / "stacking").mkdir()
    target = tmp_path / "pwned"

    out = svc.get_training(f"../../{target.name}")
    assert out["status"] == "unknown"
    assert out["progress_tail"] == []
    assert "非法 train_id" in out["error"]
    assert not target.exists()
    assert list((tmp_path / "stacking").iterdir()) == []


def test_get_training_legal_id_reads_without_mkdir(tmp_path, monkeypatch):
    from backend import stacking_service as svc

    payload = tmp_path / "payload"
    payload.mkdir()
    monkeypatch.setattr(svc, "ROOT", payload)
    root = payload / "artifacts" / "alphaagent" / "stacking"
    log_dir_root = payload / "artifacts" / "alphaagent" / "stacking_ui"
    root.mkdir(parents=True)
    monkeypatch.setattr(svc, "STACKING_ROOT", root)

    d = root / "20261213_091500"
    d.mkdir()
    log_dir_root.mkdir(parents=True)
    (log_dir_root / "20261213_091500").mkdir()
    (log_dir_root / "20261213_091500" / "progress.log").write_text(
        "line1\nline2\n", encoding="utf-8")

    out = svc.get_training("20261213_091500")
    assert out["progress_tail"] == ["line1", "line2"]
    # 不存在的合法 id：读接口不许建目录
    svc.get_training("20260101_000000")
    assert not (log_dir_root / "20260101_000000").exists()


def test_get_training_events_illegal_id_empty():
    from backend import stacking_service as svc

    assert svc.get_training_events("../../x") == []


# ── 3. load_data single-flight ────────────────────────────────────────────

def test_load_data_single_flight_same_key(monkeypatch):
    from backend.services import common

    calls = {"panel": 0}
    lock = threading.Lock()

    def fake_panel(start=None, end=None, codes=None):
        with lock:
            calls["panel"] += 1
        time.sleep(0.15)
        return f"panel:{start}:{end}"

    monkeypatch.setattr(common, "load_panel", fake_panel)
    for name in ("load_universe", "load_tech", "load_index", "load_etf", "load_fund",
                 "load_etf_panel", "load_fund_nav", "load_fund_panel"):
        monkeypatch.setattr(common, name, lambda *a, **k: None)
    monkeypatch.setattr(common, "_mtimes", lambda: (1, 2, 3))
    monkeypatch.setattr(common, "DATA_CACHE", {})

    out: list[dict] = []
    threads = [threading.Thread(
        target=lambda: out.append(common.load_data(force=False, start="2024-01-01",
                                                   end="2024-12-31", need_heavy=False))
    ) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(out) == 4
    assert calls["panel"] == 1, f"同 key 并发应只加载一次，实测 {calls['panel']} 次"
    assert all(o["panel"] == "panel:2024-01-01:2024-12-31" for o in out)


def test_load_data_keeps_bounded_cache(monkeypatch, ):
    from backend.services import common

    monkeypatch.setattr(common, "load_panel", lambda start=None, end=None, codes=None: start)
    for name in ("load_universe", "load_tech", "load_index", "load_etf", "load_fund",
                 "load_etf_panel", "load_fund_nav", "load_fund_panel"):
        monkeypatch.setattr(common, name, lambda *a, **k: None)
    monkeypatch.setattr(common, "_mtimes", lambda: (9,))
    monkeypatch.setattr(common, "DATA_CACHE", {})
    monkeypatch.setattr(common, "LOAD_CACHE_MAX", 2)

    for s in ("2020", "2021", "2022", "2023"):
        common.load_data(force=False, start=s, end="2024", need_heavy=False)

    assert len(common.DATA_CACHE) == 2
    starts = sorted(k[0] for k in common.DATA_CACHE)
    assert starts == ["2022", "2023"]      # LRU：最旧的两个被淘汰
