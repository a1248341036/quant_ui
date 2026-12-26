"""RSI probe evaluator 适配器：dgate_probe8 子进程与外部 JSON 文件。"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from alphaagent.factor.mining.rsi.policy import assert_visible_window


def load_gate8_results(path) -> list[dict]:
    """UTF-8 读取 dgate_probe8 输出 JSON（兼容 list 或 {results/items: [...]}）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("results") or data.get("items") or []
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict)]


def make_dgate_probe8_evaluator(
    *,
    script_path=None,
    out_dir=None,
    ortho_scope: str = "active_only",
    no_turn: bool = False,
    timeout_s: int = 300,
):
    """构造调用 dgate_probe8 子进程的 evaluator(passed, *, arm, eval_end)。"""

    def evaluator(passed, *, arm, eval_end) -> list[dict]:
        assert_visible_window(eval_end)
        script = Path(script_path) if script_path else Path.cwd() / "artifacts/_tmp/dgate_probe8.py"
        if not script.is_file():
            raise FileNotFoundError(f"dgate_probe8 script not found: {script}")
        base = Path(out_dir) if out_dir else (Path(tempfile.gettempdir()) / f"rsi_probe8_{uuid.uuid4().hex}")
        base.mkdir(parents=True, exist_ok=True)
        cand_path = base / "candidates.json"
        out_path = base / "gate8_results.json"
        cands: list[dict] = []
        for rec in passed or []:
            if not isinstance(rec, dict):
                continue
            item = rec.get("item")
            name = item.get("name") if isinstance(item, dict) else None
            name = name or rec.get("name") or f"cand_{len(cands)}"
            expr = rec.get("expr") or (item if isinstance(item, str) else "")
            cands.append({"name": str(name), "expr": str(expr)})
        cand_path.write_text(
            json.dumps(cands, ensure_ascii=False), encoding="utf-8"
        )
        cmd = [
            sys.executable,
            str(script),
            str(cand_path),
            "--ortho-scope",
            str(ortho_scope),
            "--out",
            str(out_path),
        ]
        if no_turn:
            cmd.append("--no-turn")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"dgate_probe8 timeout after {timeout_s}s") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"dgate_probe8 failed rc={proc.returncode}: {detail}")
        return load_gate8_results(out_path)

    return evaluator


def make_file_evaluator(results_path):
    """构造直接读取外部结果 JSON 的 evaluator。"""

    def evaluator(passed, *, arm, eval_end) -> list[dict]:
        assert_visible_window(eval_end)
        return load_gate8_results(results_path)

    return evaluator
