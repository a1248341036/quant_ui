"""Shim: 实现已收敛到 ``core/event_engine/jq/preflight.py``，此处只保留 CLI 入口。

历史原因这是同一份 190 行代码的逐字节副本（2026-12-13 实测 SHA256 相同），
唯一的运行时消费者是 ``backend/routers/code.py`` → ``core.event_engine.jq.preflight``，
所以按仓库既有 shim 惯例（见 ``alphaagent/factor/mining/preflight.py``）收敛为转发，
既保住 ``python scripts/jq_repro/_preflight_api.py <策略.py> [--extract]`` 的用法，又不再两份漂移。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# 同目录的 jq_data.py 只在本目录位于 sys.path 时可见（脚本直跑时由 sys.path[0] 提供）。
# 这里显式补上，保证「被 import」和「被当脚本执行」两种用法等价。
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.event_engine.jq.preflight import (  # noqa: E402,F401
    build_reference_namespace,
    preflight,
)

if __name__ == "__main__":
    from core.event_engine.jq.preflight import main

    sys.exit(main())
