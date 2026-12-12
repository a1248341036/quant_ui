"""两个并发/一致性缺陷的回归（2026-12-13）。

1. `agent/loop.py`：`max_tool_calls_per_round` 截断 tool_calls 却不补/不裁 assistant 消息
   ⇒ 下一轮请求里存在没有对应 tool 响应的 `tool_call_id`，OpenAI 兼容接口直接 400，
   整轮 run 当场死（日志里只看到一次 `llm_request` 然后 traceback）。
2. `factor/zoo/zoo.py::append_factor`：`next_col_idx` 的 read-modify-write 无锁
   ⇒ 并发入库拿到同一个列号，两个因子互相覆盖同一列样本值，meta 里两个 id 指同一列。
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── 1. tool_calls 截断必须同步裁掉 assistant 消息 ─────────────────────────

class _FakeTC:
    def __init__(self, idx: int):
        self.id = f"call_{idx}"
        self.function = SimpleNamespace(name="evaluate_factor",
                                        arguments=json.dumps({"expression": f"$close+{idx}"}))


class _FakeCompletions:
    def __init__(self, script: list[list[int]]):
        self._script = script
        self._turn = 0
        self.requests: list[dict] = []

    def create(self, **req):
        self.requests.append(req)
        n = self._script[min(self._turn, len(self._script) - 1)]
        self._turn += 1
        tcs = [_FakeTC(i) for i in range(n)]
        msg = SimpleNamespace(content=None, reasoning_content=None, tool_calls=tcs)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _FakeClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=_FakeCompletions(script))


class _FakeTools:
    def __init__(self):
        self.dispatched: list[str] = []

    def schemas(self):
        return [{"type": "function", "function": {"name": "evaluate_factor"}}]

    def dispatch(self, name, arguments):
        self.dispatched.append(arguments)
        return {"ok": True, "value": 1.0}

    def result_to_content(self, res):
        return json.dumps(res)


def test_truncated_tool_calls_have_matching_tool_responses(tmp_path):
    from alphaagent.factor.mining.agent.loop import run_trajectory

    client = _FakeClient(script=[3, 0])
    tools = _FakeTools()
    log = tmp_path / "traj.jsonl"

    run_trajectory(
        client=client,
        model="fake",
        system_prompt="s",
        user_message="u",
        tools=tools,
        log_jsonl=log,
        max_turns=2,
        max_tool_calls_per_round=2,
        max_tool_workers=1,
        min_tool_call_rounds_before_allow_stop=0,
    )

    snapshot = json.loads((tmp_path / "traj.messages.json").read_text(encoding="utf-8"))
    call_ids = [tc["id"] for m in snapshot if m.get("role") == "assistant"
                for tc in (m.get("tool_calls") or [])]
    tool_ids = [m["tool_call_id"] for m in snapshot if m.get("role") == "tool"]

    assert len(tools.dispatched) == 2, "每轮只应执行前 max_tool_calls_per_round 个调用"
    assert sorted(call_ids) == sorted(tool_ids), (
        f"孤儿 tool_call 会让下一轮请求 400：tool_calls={call_ids} responses={tool_ids}")
    assert call_ids == ["call_0", "call_1"]

    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    trunc = [e for e in events if e.get("event") == "tool_calls_truncated"]
    assert len(trunc) == 1
    assert trunc[0]["total"] == 3 and trunc[0]["executed"] == 2


def test_no_truncation_event_when_under_limit(tmp_path):
    from alphaagent.factor.mining.agent.loop import run_trajectory

    log = tmp_path / "traj.jsonl"
    run_trajectory(
        client=_FakeClient(script=[2, 0]), model="fake", system_prompt="s", user_message="u",
        tools=_FakeTools(), log_jsonl=log, max_turns=2, max_tool_calls_per_round=5,
        max_tool_workers=1, min_tool_call_rounds_before_allow_stop=0,
    )
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert not [e for e in events if e.get("event") == "tool_calls_truncated"]


# ── 2. append_factor 并发不许抢同一列 ─────────────────────────────────────

def _panel(n_days: int = 40, n_codes: int = 6) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    codes = [f"{i:06d}.SZ" for i in range(n_codes)]
    rows = [(d, c) for d in dates for c in codes]
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "date": [r[0] for r in rows],
        "instrument": [r[1] for r in rows],
        "close": rng.random(len(rows)) * 10 + 5,
    })
    return df.rename(columns={"date": "datetime"}).set_index(["datetime", "instrument"]).sort_index()


def test_append_factor_allocates_distinct_columns_under_concurrency(tmp_path):
    from alphaagent.factor.zoo import FactorZoo
    from alphaagent.factor.zoo.index import init_library

    panel = _panel()
    init_library(tmp_path / "zoo", panel=panel, n_sample_rows=200, max_factors=32)
    zoo = FactorZoo.open(tmp_path / "zoo")
    n_rows = zoo.manifest.n_rows

    n = 12
    assigned: dict[str, int] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def _one(i: int) -> None:
        vals = np.full(n_rows, float(i), dtype=np.float32)
        try:
            barrier.wait(timeout=10)
            col = zoo.append_factor(factor_id=f"f{i}", name=f"f{i}",
                                    expr=f"$close+{i}", values=vals)
            with lock:
                assigned[f"f{i}"] = col
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"并发入库抛异常: {errors!r}"
    assert len(assigned) == n
    assert len(set(assigned.values())) == n, f"col_idx 被重复分配: {sorted(assigned.values())}"

    meta = json.loads(zoo.paths.sample_summary_meta.read_text(encoding="utf-8"))
    meta_map = {str(k): int(v) for k, v in meta["factor_id_to_col"].items()}
    assert sorted(meta_map.values()) == sorted(range(n))
    assert meta["next_col_idx"] == n and meta["n_factors"] == n

    # meta 的列号与每个因子自己的样本值必须一一对上（抢列会让它们互相覆盖）
    flat = np.memmap(zoo.paths.resolve_sample_summary_memmap(), dtype=np.float32, mode="r")
    summary = flat.reshape(zoo.manifest.max_factors, zoo.index.n_sample_rows)
    for fid, col in meta_map.items():
        expected = float(fid[1:])
        got = summary[col, :]
        assert np.allclose(got[np.isfinite(got)], expected), f"{fid} 列被别的因子覆盖"
