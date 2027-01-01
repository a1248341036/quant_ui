"""Client wrapper for the on-demand resident_probe.py worker.

- Spawns worker lazily on first eval_batch / ping (0 MB RAM when idle).
- Never pipes stderr (inherits parent stderr so Windows pipe buffers never deadlock).
- Auto-restarts cleanly when worker reports recycle=true or exits unexpectedly.
- Validates eval_end <= 2024-12-31 client-side via assert_visible_window.
- close() sends shutdown, closes stdin, waits up to 10s, then terminates if needed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

DEFAULT_WORKER = Path(__file__).resolve().parent / "resident_probe.py"


class ResidentProbeClient:
    def __init__(
        self,
        *,
        eval_end: str = "2024-12-31",
        worker_script: Path | str = DEFAULT_WORKER,
        dry_run_protocol: bool = False,
        reject_style_dominated: bool = False,
        idle_timeout: float = 600.0,
        max_batches: int = 20,
        request_timeout: float = 300.0,
        python_exe: str | None = None,
    ) -> None:
        from alphaagent.factor.mining.rsi.policy import assert_visible_window

        self.eval_end = assert_visible_window(eval_end)
        self.worker_script = Path(worker_script)
        self.dry_run_protocol = bool(dry_run_protocol)
        self.reject_style_dominated = bool(reject_style_dominated)
        self.idle_timeout = float(idle_timeout)
        self.max_batches = int(max_batches)
        self.request_timeout = float(request_timeout)
        self.python_exe = python_exe or sys.executable
        self._proc: subprocess.Popen[str] | None = None
        self.spawn_count = 0
        self.last_meta: dict[str, Any] = {}

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_started(self) -> None:
        if self._is_alive():
            return
        self.close()
        cmd = [
            self.python_exe,
            "-u",
            str(self.worker_script),
            "--eval-end",
            self.eval_end,
            "--idle-timeout",
            str(self.idle_timeout),
            "--max-batches",
            str(self.max_batches),
        ]
        if self.dry_run_protocol:
            cmd.append("--dry-run-protocol")
        if self.reject_style_dominated:
            cmd.append("--reject-style-dominated")
        # Intentionally do NOT pipe stderr so worker warnings cannot block pipe buffers.
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.spawn_count += 1
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            rc = self._proc.poll()
            self.close()
            raise RuntimeError(f"resident_probe exited before ready (rc={rc})")
        ready = json.loads(ready_line)
        if ready.get("event") != "ready":
            self.close()
            raise RuntimeError(f"resident_probe unexpected ready message: {ready!r}")
        self.last_meta = dict(ready)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = dict(payload)
        req.setdefault("id", uuid.uuid4().hex[:8])
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            rc = self._proc.poll()
            self.close()
            raise RuntimeError(f"resident_probe closed stdout unexpectedly (rc={rc})")
        resp = json.loads(line)
        if resp.get("id") != req["id"]:
            raise RuntimeError(f"resident_probe id mismatch: sent={req['id']} got={resp.get('id')}")
        return resp

    def ping(self) -> dict[str, Any]:
        resp = self._rpc({"cmd": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"resident_probe ping failed: {resp!r}")
        return resp

    def eval_batch(self, candidates: list[dict[str, Any]], *, label_days: int = 20) -> list[dict[str, Any]]:
        if not candidates:
            return []
        try:
            resp = self._rpc({
                "cmd": "eval_batch",
                "candidates": candidates,
                "label_days": int(label_days),
                "eval_end": self.eval_end,
            })
        except RuntimeError:
            # One transparent retry on fresh worker if previous worker died mid-run.
            self.close()
            resp = self._rpc({
                "cmd": "eval_batch",
                "candidates": candidates,
                "label_days": int(label_days),
                "eval_end": self.eval_end,
            })
        if not resp.get("ok"):
            raise RuntimeError(f"resident_probe eval_batch failed: {resp.get('error')}")
        self.last_meta = {
            k: resp.get(k) for k in ("batches", "batch_s", "load_s", "rss_mb", "recycle")
        }
        if resp.get("recycle"):
            self.close()
        return list(resp.get("results") or [])

    def make_evaluator(self):
        """Return evaluator(passed, *, arm, eval_end) compatible with run_rsi_round."""

        def evaluator(passed: list[dict[str, Any]], *, arm: dict[str, Any], eval_end: str) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            for rec in passed:
                item = rec.get("item") if isinstance(rec.get("item"), dict) else {}
                name = item.get("name") or rec.get("name") or f"cand_{rec.get('index', len(items))}"
                items.append({
                    "index": rec.get("index", len(items)),
                    "name": str(name),
                    "expr": str(rec.get("expr") or item.get("expr") or ""),
                })
            return self.eval_batch(items, label_days=int(arm.get("label_days", 20)))

        return evaluator

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"id": "bye", "cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            for stream in (proc.stdin, proc.stdout):
                try:
                    if stream is not None and not stream.closed:
                        stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "ResidentProbeClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
